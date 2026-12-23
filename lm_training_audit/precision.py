"""Tell from pairs of checkpoints whether parameters were updated in a 16-bit format, without float32 master weights.

If the parameters themselves are held in bfloat16 (or float16) and every update is rounded to the nearest
representable value, a coordinate whose half-spacing towards zero exceeds the largest possible step can never move:
the rounded result is the old value. Adam bounds one step by `lr * bound(beta1, beta2)`, and decoupled weight decay
adds `lr * wd * |w|`. Such coordinates are *eligible*. Between two checkpoints of a run without master weights, every
eligible coordinate is identical to the bit; with float32 master weights the small updates accumulate and most
eligible coordinates change, even in a 16-bit export of the master copy.

`RULE` holds the thresholds, which the README explains; the JSON output reports them with their version.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

RULE = {
    "version": "2026-12-23b",
    "low_precision_min_identical": 0.99,  # each informative pair at or above: updates lost
    "master_max_identical": 0.50,  # each informative pair at or below: updates kept
    "min_pairs": 2,  # informative pairs needed for a verdict
    "min_eligible": 1000,  # eligible coordinates for a pair to be informative
    "band": 4.0,  # eligible: threshold < half-spacing <= band * threshold
    "movable_max": 0.125,  # movable coordinates: half-spacing <= movable_max * threshold
    "movable_min_changed": 0.1,  # fraction of movable coordinates that must have changed for the pair to count
}

# Mantissa bits and smallest normal exponent of each 16-bit grid.
GRIDS = {"bf16": (7, -126), "fp16": (10, -14)}


def adam_step_bound(beta1: float, beta2: float, horizon: int = 1_000_000) -> float:
    """Largest |m_hat / sqrt(v_hat)| of Adam over any gradient sequence, bias correction included (eps = 0).

    By Cauchy-Schwarz, |m_t| / sqrt(v_t) <= (1 - beta1) / sqrt(1 - beta2) * sqrt(sum_{k<t} (beta1^2 / beta2)^k);
    the bias correction multiplies it by sqrt(1 - beta2^t) / (1 - beta1^t). The maximum over t is returned.
    """
    r = beta1 * beta1 / beta2
    if not 0 <= beta1 < 1 or not 0 < beta2 < 1 or r >= 1:
        raise ValueError("Adam step bound needs 0 <= beta1 < 1, 0 < beta2 < 1 and beta1^2 < beta2")
    t = np.arange(1, horizon + 1, dtype=np.float64)
    corr = np.sqrt(1 - np.power(beta2, t)) / (1 - np.power(beta1, t))
    b = corr * (1 - beta1) / math.sqrt(1 - beta2) * np.sqrt((1 - np.power(r, t)) / (1 - r))
    return float(b.max())


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 values to bfloat16 (nearest, ties to even); returns the 16-bit patterns."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def half_spacing(x: np.ndarray, grid: str) -> np.ndarray:
    """Half the distance from each value of `grid` to its neighbour towards zero; NaN where undefined.

    For |x| in [2^e, 2^(e+1)) the spacing is 2^(e - p); at |x| = 2^e exactly the neighbour towards zero is half as far.
    Zeros and values below the smallest normal number are left out.
    """
    p, emin = GRIDS[grid]
    a = np.abs(np.asarray(x, dtype=np.float64))
    m, k = np.frexp(a)  # a = m * 2^k, m in [0.5, 1)
    e = k - 1
    h = np.ldexp(1.0, e - p - 1) / np.where(m == 0.5, 2.0, 1.0)
    return np.where((a > 0) & (e >= emin) & np.isfinite(a), h, np.nan)


@dataclass
class Sample:
    """The stored bits of some coordinates of one tensor, at one checkpoint."""

    key: str
    dtype: str  # "bf16", "<f2", "<f4"
    bits: np.ndarray  # unsigned integers of the stored width
    where: dict = field(default_factory=dict)  # file, rows, sha256 of the bytes read

    def values(self) -> np.ndarray:
        if self.dtype == "bf16":
            return bf16_to_float(self.bits)
        return self.bits.view(np.dtype(self.dtype)).astype(np.float64)

    def grid(self) -> str:
        """The 16-bit grid of the stored values: their own format, or the one a float32 tensor lies on."""
        if self.dtype == "bf16":
            return "bf16"
        if self.dtype == "<f2":
            return "fp16"
        if self.dtype == "<f4":
            if np.all((self.bits & 0xFFFF) == 0):
                return "bf16"
            v = self.bits.view(np.float32)
            with np.errstate(over="ignore"):
                if np.all(v.astype(np.float16).astype(np.float32) == v):
                    return "fp16"
            return "off-grid"
        return "off-grid"

    def grid_values(self, grid: str) -> np.ndarray:
        """Values on `grid`: the stored ones, or (off-grid) their bfloat16 rounding, as for a bfloat16 state."""
        if grid == "bf16" and self.dtype == "<f4" and not np.all((self.bits & 0xFFFF) == 0):
            return bf16_to_float(to_bf16_bits(self.bits.view(np.float32)))
        return self.values()


def compare_pair(a: list[Sample], b: list[Sample], lr_max: float, step_bound: float, weight_decay: float) -> dict:
    """Eligible and identical coordinates between two checkpoints, pooled over the sampled tensors."""
    by_key = {s.key: s for s in b}
    eligible = identical = above_n = above_same = mov_n = mov_changed = 0
    grids: dict[str, int] = {}
    kinds = {"matrix": [0, 0], "vector": [0, 0]}
    changed_format = []
    for s in a:
        t = by_key.get(s.key)
        if t is None:
            raise KeyError(f"{s.key} missing from the second checkpoint")
        if s.dtype != t.dtype or s.bits.shape != t.bits.shape:
            changed_format.append(s.key)
            continue
        ga, gb = s.grid(), t.grid()
        if ga != gb:
            changed_format.append(s.key)
            continue
        grid = "bf16" if ga == "off-grid" else ga
        x = s.grid_values(grid)
        h = half_spacing(x, grid)
        thr = lr_max * (step_bound + weight_decay * np.abs(x))
        with np.errstate(invalid="ignore"):
            ok = (h > thr) & (h <= RULE["band"] * thr)
            above = h > thr
            movable = h <= RULE["movable_max"] * thr
        same = s.bits == t.bits
        n, k = int(ok.sum()), int((ok & same).sum())
        eligible += n
        identical += k
        above_n += int(above.sum())
        above_same += int((above & same).sum())
        mov_n += int(movable.sum())
        mov_changed += int((movable & ~same).sum())
        grids[ga] = grids.get(ga, 0) + n
        kind = kinds["vector" if s.where.get("vector") else "matrix"]
        kind[0] += n
        kind[1] += k
    out = {
        "lr_max": lr_max,
        "eligible": eligible,
        "identical": identical,
        "fraction_identical": identical / eligible if eligible else None,
        "eligible_by_grid": grids,
        "above_threshold": {"coordinates": above_n, "identical": above_same},  # without the band, for reference
        "movable": {
            "coordinates": mov_n,
            "changed": mov_changed,
            "fraction_changed": mov_changed / mov_n if mov_n else None,
        },
        "by_kind": {k: {"eligible": v[0], "identical": v[1]} for k, v in kinds.items()},
        "format_changed": changed_format,
    }
    out["verdict"] = pair_verdict(out)
    return out


def pair_verdict(p: dict) -> str:
    if p["format_changed"] and not p["eligible"]:
        return "format-change"
    if p["eligible"] < RULE["min_eligible"] or p["movable"]["coordinates"] < RULE["min_eligible"]:
        return "uninformative"
    if p["movable"]["fraction_changed"] < RULE["movable_min_changed"]:
        return "static"  # the parameters barely moved: same weights twice, or too few steps in between
    f = p["fraction_identical"]
    if f >= RULE["low_precision_min_identical"]:
        return "lost"
    if f <= RULE["master_max_identical"]:
        return "kept"
    return "undetermined"


def run_verdict(pairs: list[dict]) -> dict:
    """`low-precision` (no master weights), `updates-kept` (master weights or stochastic rounding), `mixed`,
    or `undetermined`."""
    lost = [i for i, p in enumerate(pairs) if p["verdict"] == "lost"]
    kept = [i for i, p in enumerate(pairs) if p["verdict"] == "kept"]
    grids = sorted({g for i in lost for g in pairs[i]["eligible_by_grid"] if pairs[i]["eligible_by_grid"][g]})
    if len(lost) >= RULE["min_pairs"] and len(kept) >= RULE["min_pairs"]:
        verdict = "mixed"
    elif len(lost) >= RULE["min_pairs"] and not kept:
        verdict = "low-precision"
    elif len(kept) >= RULE["min_pairs"] and not lost:
        verdict = "updates-kept"
    else:
        verdict = "undetermined"
    return {"verdict": verdict, "pairs_lost": lost, "pairs_kept": kept, "grids": grids, "rule": RULE}


def plan(shapes: dict[str, tuple[int, ...]], skip: set[str], matrices: int, rows: int, seed: int) -> dict:
    """Which coordinates to read: `rows` consecutive rows of `matrices` matrices, and every vector.

    The matrices are drawn with `seed` from the sorted keys; the first row of each block depends only on the seed and
    the key, so every checkpoint of a run is read at the same place.
    """
    mats = sorted(k for k, s in shapes.items() if len(s) == 2 and k not in skip and s[0] >= rows)
    vecs = sorted(k for k, s in shapes.items() if len(s) == 1 and k not in skip)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.permutation(len(mats))[:matrices].tolist()) if matrices < len(mats) else range(len(mats))
    out = {}
    for i in chosen:
        k = mats[i]
        r = np.random.default_rng([seed, zlib.crc32(k.encode())])
        start = int(r.integers(0, shapes[k][0] - rows + 1))
        out[k] = (start, start + rows)
    for k in vecs:
        out[k] = (0, 1)
    return out


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def read_samples(index: dict, where: dict[str, tuple[int, int]], workers: int = 1) -> list[Sample]:
    """The stored bits at `where` ({key: (first row, end row)}), with the file and hash of every block read.

    `workers` blocks are read at once; the result keeps the order of `where`.
    """

    def block(item):
        key, (start, stop) = item
        t = index[key]
        if len(t.shape) == 1:
            start, stop = 0, 1
        return key, t, start, stop, t.raw(start, stop)

    items = list(where.items())
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            blocks = list(ex.map(block, items))
    else:
        blocks = [block(i) for i in items]
    out = []
    for key, t, start, stop, raw in blocks:
        bits = np.frombuffer(raw, dtype=np.dtype(UINT[t.itemsize]).newbyteorder("<")).astype(UINT[t.itemsize])
        info = {
            "file": t.filename,
            "shape": list(t.shape),
            "rows": [start, stop],
            "sha256": sha256(raw),
            "vector": len(t.shape) == 1,
        }
        out.append(Sample(key, t.dtype, bits, info))
    return out


def lr_list(lr: list[float], pairs: int) -> list[float]:
    if len(lr) == 1:
        return lr * pairs
    if len(lr) != pairs:
        raise ValueError(f"give one --lr, or one per pair ({pairs})")
    return lr
