"""The precision detector on synthetic AdamW runs whose parameter format is known."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from synthetic import write_safetensors

from lm_training_audit import cli, hub, precision, tensors

try:
    import torch
except ImportError:
    torch = None

LR, BETAS, WD = 2e-4, (0.9, 0.95), 0.1
SHAPES = {f"model.layers.{i}.mlp.up_proj.weight": (64, 256) for i in range(4)}
SHAPES.update({f"model.layers.{i}.input_layernorm.weight": (256,) for i in range(4)})
SHAPES["model.embed_tokens.weight"] = (50, 256)
SHAPES["model.layers.0.self_attn.rotary_emb.inv_freq"] = (64,)  # a buffer: constant, must be left out


def round_bf16(x: np.ndarray) -> np.ndarray:
    return precision.bf16_to_float(precision.to_bf16_bits(x.astype(np.float32)))


def round_sr_bf16(x: np.ndarray, rng) -> np.ndarray:
    """Stochastic rounding to bfloat16: add random low bits, then truncate."""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64) + rng.integers(0, 1 << 16, x.shape, dtype=np.uint64)
    return ((u >> 16) << 16).astype(np.uint32).view(np.float32).astype(np.float64)


def simulate(mode: str, steps: int = 1200, every: int = 200, seed: int = 0) -> list[dict[str, np.ndarray]]:
    """AdamW on a noisy quadratic. `mode`: master (float32 parameters), bf16, fp16 or sr (bfloat16, stochastic)."""
    rng = np.random.default_rng(seed)
    rnd = {
        "master": lambda x: x.astype(np.float32).astype(np.float64),
        "bf16": round_bf16,
        "fp16": lambda x: x.astype(np.float16).astype(np.float64),
        "sr": lambda x: round_sr_bf16(x, rng),
    }[mode]
    w = {}
    for k, s in SHAPES.items():
        if len(s) == 1:
            w[k] = rnd(1.0 + 0.1 * rng.normal(size=s))
        else:  # large and small weights, as in a trained model
            w[k] = rnd(rng.normal(0, 0.5, s) * np.where(rng.random(s) < 0.5, 1.0, 0.01))
    target = {k: v + rng.normal(0, 0.05, v.shape) for k, v in w.items()}
    m = {k: np.zeros_like(v) for k, v in w.items()}
    v2 = {k: np.zeros_like(v) for k, v in w.items()}
    out = []
    for t in range(1, steps + 1):
        for k in w:
            if "inv_freq" in k:
                continue
            g = (w[k] - target[k]) + rng.normal(0, 0.05, w[k].shape)
            m[k] = BETAS[0] * m[k] + (1 - BETAS[0]) * g
            v2[k] = BETAS[1] * v2[k] + (1 - BETAS[1]) * g * g
            u = (m[k] / (1 - BETAS[0] ** t)) / (np.sqrt(v2[k] / (1 - BETAS[1] ** t)) + 1e-8)
            w[k] = rnd(w[k] * (1 - LR * WD) - LR * u)
        if t % every == 0:
            out.append({k: v.copy() for k, v in w.items()})
    return out


def save(root: Path, states: list[dict], dtype: str) -> list[str]:
    """One directory per checkpoint; BF16 exports are rounded to nearest (not truncated)."""
    paths = []
    for i, s in enumerate(states):
        d = root / f"ckpt{i}"
        d.mkdir(parents=True)
        t = {k: round_bf16(v) if dtype == "BF16" else v for k, v in s.items()}
        write_safetensors(d / "model.safetensors", t, dtype)
        (d / "config.json").write_text("{}")
        paths.append(str(d))
    return paths


def run(*argv) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["precision", *argv, "--json"])
    if code:
        raise AssertionError(f"exit code {code}")
    return json.loads(out.getvalue())


def detect(paths: list[str], lr: float = LR) -> dict:
    return run(*paths, "--lr", str(lr), "--betas", *map(str, BETAS), "--weight-decay", str(WD), "--rows", "16")


class Grid(unittest.TestCase):
    def test_adam_bound(self):
        self.assertAlmostEqual(precision.adam_step_bound(0.9, 0.95), 1.16496474502, places=9)
        self.assertAlmostEqual(precision.adam_step_bound(0.9, 0.98), 1.69774937525, places=9)
        self.assertAlmostEqual(precision.adam_step_bound(0.0, 0.95), 0.05**-0.5)  # RMSProp: one large gradient

    def test_half_spacing(self):
        x = np.array([1.0, 1.5, 0.25, 0.0, 1e-40])
        h = precision.half_spacing(x, "bf16")
        np.testing.assert_array_equal(h[:3], [2.0**-9, 2.0**-8, 2.0**-11])  # towards zero from a power of two
        self.assertTrue(np.isnan(h[3:]).all())
        np.testing.assert_array_equal(precision.half_spacing(np.array([1.0, 1.5]), "fp16"), [2.0**-12, 2.0**-11])
        self.assertTrue(np.isnan(precision.half_spacing(np.array([2.0**-15]), "fp16")).all())  # subnormal

    def test_round_to_nearest_even(self):
        x = np.array([1 + 2**-8, 1 + 3 * 2**-8, 1 + 3 * 2**-9], dtype=np.float32)  # ties go to the even neighbour
        np.testing.assert_array_equal(precision.bf16_to_float(precision.to_bf16_bits(x)), [1.0, 1 + 2**-6, 1 + 2**-7])

    def test_grid_of_float32(self):
        bf = precision.Sample("k", "<f4", round_bf16(np.array([0.3, -1.7])).astype(np.float32).view(np.uint32))
        hf = precision.Sample("k", "<f4", np.array([0.3, -1.7], np.float16).astype(np.float32).view(np.uint32))
        free = precision.Sample("k", "<f4", np.array([0.3, -1.7], np.float32).view(np.uint32))
        self.assertEqual((bf.grid(), hf.grid(), free.grid()), ("bf16", "fp16", "off-grid"))

    def test_readme_states_the_rule(self):
        text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
        r = precision.RULE
        for phrase in (
            f"at least {100 * r['low_precision_min_identical']:g} % of the eligible",
            f"at most {100 * r['master_max_identical']:g} % are identical",
            f"fewer than {100 * r['movable_min_changed']:g} % of the movable",
            f"(`h <= T / {1 / r['movable_max']:g}`)",
            f"fewer than {r['min_eligible']} eligible",
            f"`T < h <= {r['band']:g} T`",
        ):
            self.assertIn(phrase, " ".join(text.split()))


class Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.states = {mode: simulate(mode) for mode in ("master", "bf16", "fp16", "sr")}

    def paths(self, mode: str, dtype: str, name: str | None = None) -> list[str]:
        return save(self.dir / (name or f"{mode}-{dtype}"), self.states[mode], dtype)

    def test_bf16_parameters(self):
        for dtype in ("BF16", "F32"):  # stored as they are, or cast to float32 (still on the bfloat16 grid)
            r = detect(self.paths("bf16", dtype))
            self.assertEqual(r["verdict"], "low-precision", dtype)
            self.assertEqual(r["grids"], ["bf16"])
            for p in r["pairs"]:
                self.assertGreaterEqual(p["eligible"], precision.RULE["min_eligible"])
                self.assertEqual(p["identical"], p["eligible"])

    def test_fp16_parameters(self):
        r = detect(self.paths("fp16", "F16"))
        self.assertEqual((r["verdict"], r["grids"]), ("low-precision", ["fp16"]))

    def test_master_weights(self):
        for dtype in ("F32", "BF16", "F16"):  # the master copy, or a 16-bit export of it
            r = detect(self.paths("master", dtype))
            self.assertEqual(r["verdict"], "updates-kept", dtype)
            for p in r["pairs"]:
                self.assertLessEqual(p["fraction_identical"], precision.RULE["master_max_identical"], dtype)

    def test_stochastic_rounding_keeps_updates(self):
        # Stochastic rounding keeps small updates in expectation: from the weights alone it reads like master weights.
        r = detect(self.paths("sr", "BF16"))
        self.assertEqual(r["verdict"], "updates-kept")

    def test_format_change(self):
        a = self.paths("bf16", "BF16", "change-a")[:3]
        b = self.paths("master", "F32", "change-b")[3:]
        r = detect(a + b)
        self.assertEqual([p["verdict"] for p in r["pairs"]][:2], ["lost", "lost"])
        self.assertEqual(r["pairs"][2]["verdict"], "format-change")
        self.assertEqual(r["verdict"], "mixed")

    def test_same_weights_twice(self):
        p = self.paths("bf16", "BF16", "twice")
        r = detect([p[2], p[2], p[2]])
        self.assertEqual([x["verdict"] for x in r["pairs"]], ["static", "static"])
        self.assertEqual(r["verdict"], "undetermined")

    def test_too_few_eligible(self):
        r = detect(self.paths("bf16", "BF16", "few"), lr=1.0)
        self.assertEqual({p["verdict"] for p in r["pairs"]}, {"uninformative"})
        self.assertEqual(r["verdict"], "undetermined")

    def test_embedding_and_head_left_out(self):
        r = detect(self.paths("bf16", "BF16", "keys"))
        self.assertNotIn("model.embed_tokens.weight", r["checkpoints"][0]["tensors"])
        self.assertNotIn("model.layers.0.self_attn.rotary_emb.inv_freq", r["checkpoints"][0]["tensors"])
        where = r["checkpoints"][0]["tensors"]["model.layers.0.mlp.up_proj.weight"]
        self.assertEqual(where["rows"][1] - where["rows"][0], 16)
        self.assertEqual(len(where["sha256"]), 64)

    def test_same_rows_in_every_checkpoint(self):
        r = detect(self.paths("master", "F32", "rows"))
        rows = [{k: v["rows"] for k, v in c["tensors"].items()} for c in r["checkpoints"]]
        self.assertTrue(all(x == rows[0] for x in rows))

    @unittest.skipUnless(torch, "needs torch")
    def test_pytorch_archive(self):
        d = self.dir / "torch"
        d.mkdir()
        s = self.states["fp16"][0]
        torch.save({k: torch.tensor(v, dtype=torch.float16) for k, v in s.items()}, d / "pytorch_model.bin")
        write_safetensors(d / "model.safetensors", s, "F32")
        fmt, index = tensors.tensor_index(hub.LocalSource(d))
        self.assertEqual((fmt, index["model.layers.1.input_layernorm.weight"].dtype), ("pytorch", "<f2"))
        k = "model.layers.2.mlp.up_proj.weight"
        got = precision.read_samples(index, {k: (3, 5)})[0].values().reshape(2, 256)
        np.testing.assert_array_equal(got, s[k][3:5].astype(np.float16))
        fmt, index = tensors.tensor_index(hub.LocalSource(d), prefer="safetensors")
        self.assertEqual((fmt, index[k].dtype), ("safetensors", "<f4"))


class Cache(unittest.TestCase):
    def test_pinned_ranges_are_cached(self):
        calls = []

        class Fake(hub.RemoteFile):
            def __init__(self, url):
                self.url, self.size = url, 100

            def _read(self, offset, n, retry=True):
                calls.append((offset, n))
                return bytes(range(offset, offset + n))

        old = hub.CACHE_DIR
        hub.CACHE_DIR = Path(tempfile.mkdtemp())
        try:
            pinned = Fake("https://huggingface.co/a/b/resolve/" + "0" * 40 + "/model.safetensors")
            self.assertEqual(pinned.read(3, 4), pinned.read(3, 4))
            self.assertEqual(len(calls), 1)
            branch = Fake("https://huggingface.co/a/b/resolve/main/model.safetensors")
            branch.read(3, 4)
            branch.read(3, 4)
            self.assertEqual(len(calls), 3)  # a branch can move: never cached
        finally:
            hub.CACHE_DIR = old


if __name__ == "__main__":
    unittest.main()
