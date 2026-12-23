"""Screening of row groups and reading of rho.

Under decoupled weight decay, a row that never receives a gradient only
shrinks: after training, its norm is its initial norm times
prod_t (1 - lr_t * wd) = exp(-rho). Rows drawn from a Gaussian keep their
direction and their Gaussian shape, so rho can be read from their norms.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

MIN_ROWS = 8
CORE_WIDTH = 0.10  # core: rows within 10 % of the median norm
CORE_SHARE = 0.90  # below this share of rows in the core, the group was trained
OVERWRITTEN_BELOW = 0.25  # core spread below 0.25 x the chi spread: written to a common norm
READABLE_UP_TO = 1.5  # core spread up to 1.5 x the chi spread: an untouched Gaussian draw
# Largest errors measured on releases whose training code is public (Pythia, OLMo 7B):
TOLERANCE_REFERENCE = 0.004  # relative, against a reference checkpoint
TOLERANCE_INIT = 0.011  # absolute, against the initialization


def _json_ready(d: dict) -> dict:
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.items()}


def chi_spread(width: int) -> float:
    """Relative spread of the norms of Gaussian rows of dimension `width`."""
    return 1 / math.sqrt(2 * width)


def _phi(x: float) -> float:
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def truncated_moments(a: float | None) -> tuple[float, float]:
    """Standard deviation and excess kurtosis of a standard normal truncated to [-a, a]."""
    if not a:
        return 1.0, 0.0
    z = math.erf(a / math.sqrt(2))
    m2 = 1 - 2 * a * _phi(a) / z
    m4 = 3 * m2 - 2 * a**3 * _phi(a) / z
    return math.sqrt(m2), m4 / m2**2 - 3


def initial_norm(sigma: float, width: int, truncation: float | None = None) -> float:
    """Expected norm of a row drawn from N(0, sigma^2), optionally truncated at +-truncation sigma."""
    return sigma * math.sqrt(width) * truncated_moments(truncation)[0]


@dataclass
class Group:
    name: str
    rows: int
    verdict: str  # readable, overwritten, trained or too few rows
    median_norm: float = math.nan
    core: int = 0
    spread_over_chi: float = math.nan
    excess_kurtosis: float = math.nan
    kurtosis_stderr: float = math.nan

    def to_dict(self) -> dict:
        return _json_ready(asdict(self))


def screen(name: str, w: np.ndarray) -> Group:
    """Decide whether a group of rows is an untouched (possibly rescaled) Gaussian draw."""
    n, width = len(w), w.shape[1]
    if n < MIN_ROWS:
        return Group(name, n, "too few rows")
    norms = np.linalg.norm(w, axis=1)
    med = float(np.median(norms))
    x = w.ravel()
    rms = math.sqrt(float(np.mean(x**2))) or 1.0
    shape = dict(
        median_norm=med,
        excess_kurtosis=float(np.mean((x / rms) ** 4) - 3),
        kurtosis_stderr=math.sqrt(24 / x.size),
    )
    if med == 0 or norms.std() / norms.mean() < 1e-6:
        return Group(name, n, "overwritten", core=n, spread_over_chi=0.0, **shape)
    core = norms[np.abs(norms / med - 1) <= CORE_WIDTH]
    ratio = float(core.std() / core.mean()) / chi_spread(width) if len(core) > 1 else math.inf
    if len(core) < CORE_SHARE * n:
        verdict = "trained"
    elif ratio < OVERWRITTEN_BELOW:
        verdict = "overwritten"
    elif ratio <= READABLE_UP_TO:
        verdict = "readable"
    else:
        verdict = "trained"
    return Group(name, n, verdict, core=len(core), spread_over_chi=ratio, **shape)


@dataclass
class Reading:
    rho_hat: float
    stderr: float
    rows: int
    method: str  # "init" or "reference"
    initial_norm: float | None = None

    def to_dict(self) -> dict:
        return _json_ready(asdict(self))


MEDIAN_EFFICIENCY = math.sqrt(math.pi / 2)  # stderr of a Gaussian median over that of the mean
IQR_TO_STD = 1.349


def _median_stderr(width: int, n: int) -> float:
    return MEDIAN_EFFICIENCY * chi_spread(width) / math.sqrt(n)


def read_from_init(w: np.ndarray, n0: float) -> Reading:
    """rho_hat = ln(n0 / median norm), with n0 the expected initial norm."""
    med = float(np.median(np.linalg.norm(w, axis=1)))
    return Reading(math.log(n0 / med), _median_stderr(w.shape[1], len(w)), len(w), "init", n0)


def aligned(w: np.ndarray, w_ref: np.ndarray, tol: float) -> np.ndarray:
    """Rows whose direction is unchanged since the reference: 1 - cos <= tol."""
    num = np.sum(w * w_ref, axis=1)
    den = np.linalg.norm(w, axis=1) * np.linalg.norm(w_ref, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - num / den <= tol


def read_from_reference(w: np.ndarray, w_ref: np.ndarray) -> Reading:
    """rho_hat = -ln median(|w| / |w_ref|) over rows of the same draw."""
    ratio = np.linalg.norm(w, axis=1) / np.linalg.norm(w_ref, axis=1)
    rho_hat = -math.log(float(np.median(ratio)))
    q1, q3 = np.quantile(np.log(ratio), [0.25, 0.75])
    stderr = MEDIAN_EFFICIENCY * float(q3 - q1) / IQR_TO_STD / math.sqrt(len(ratio))
    return Reading(rho_hat, stderr, len(ratio), "reference")


def compare(reading: Reading, rho: float, tolerance: float | None = None) -> dict:
    """Compare rho read from the weights with the rho of a recipe.

    The result matches if the difference is within the reading's error. Otherwise
    `sigma_factor` is the factor on the initial standard deviation that would
    close it.
    """
    diff = reading.rho_hat - rho
    if reading.method == "reference":
        tol = TOLERANCE_REFERENCE if tolerance is None else tolerance
        within = abs(diff) <= tol * abs(rho)
    else:
        tol = TOLERANCE_INIT if tolerance is None else tolerance
        within = abs(diff) <= tol
    return {
        "rho_hat": reading.rho_hat,
        "rho": rho,
        "difference": diff,
        "relative": diff / rho if rho else math.nan,
        "tolerance": tol,
        "tolerance_kind": "relative" if reading.method == "reference" else "absolute",
        "verdict": "match" if within else "departs",
        "sigma_factor": math.exp(rho - reading.rho_hat),
    }


def relate(w_a: np.ndarray, w_b: np.ndarray) -> dict:
    """Whether two releases started from the same random draw, and which one can descend from the other.

    Rows of the same draw point in the same directions. Since rows without
    gradient only shrink, the release with the smaller rows can descend from
    the other, never the reverse.
    """
    width = w_a.shape[1]
    cos = np.sum(w_a * w_b, axis=1) / (np.linalg.norm(w_a, axis=1) * np.linalg.norm(w_b, axis=1))
    med_cos = float(np.median(cos))
    if med_cos >= 0.99:
        draw = "same"
    elif abs(med_cos) <= 5 / math.sqrt(width):
        draw = "independent"
    else:
        draw = "unclear"
    out = {
        "rows": len(cos),
        "median_cos": med_cos,
        "min_cos": float(cos.min()),
        "draw": draw,
    }
    if draw == "same":
        ratio = np.linalg.norm(w_b, axis=1) / np.linalg.norm(w_a, axis=1)
        log_ratio = float(np.log(np.median(ratio)))
        out["decay_a_to_b"] = -log_ratio
        out["identical"] = bool(np.array_equal(w_a, w_b))
        if out["identical"]:
            out["descent"] = "identical rows"
        elif log_ratio < 0:
            out["descent"] = "b can descend from a, not the reverse"
        else:
            out["descent"] = "a can descend from b, not the reverse"
    return out
