"""Documented training recipes and the rho they imply."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SHAPES = ("constant", "linear", "cosine", "sqrt")


@dataclass
class Phase:
    shape: str
    steps: int
    start: float
    end: float
    length: int | None = None  # steps over which the shape goes from start to end; default: steps

    def rate(self, x: np.ndarray) -> np.ndarray:
        a, b = self.start, self.end
        if self.shape == "constant":
            return np.full(len(x), a)
        if self.shape == "linear":
            return a + (b - a) * x
        if self.shape == "cosine":
            return b + (a - b) * (1 + np.cos(np.pi * x)) / 2
        if self.shape == "sqrt":
            return b + (a - b) * (1 - np.sqrt(x))
        raise ValueError(f"unknown shape {self.shape!r}; expected one of {', '.join(SHAPES)}")

    def rates(self) -> np.ndarray:
        """Learning rate at each step; x runs from 0 (included) towards 1."""
        return self.rate(np.arange(self.steps) / (self.length or self.steps))

    def next_rate(self) -> float:
        """The rate where the phase stops, at which the next phase starts by default."""
        return float(self.rate(np.array([min(self.steps / (self.length or self.steps), 1.0)]))[0])


@dataclass
class Recipe:
    weight_decay: float
    phases: list[Phase] = field(default_factory=list)
    lr: np.ndarray | None = None  # per-step rates, instead of phases
    sigma: float | str | None = None
    truncation: float | None = None

    def rates(self) -> np.ndarray:
        if self.lr is not None:
            return self.lr
        return np.concatenate([p.rates() for p in self.phases])

    def rho(self) -> dict:
        """rho = wd * sum(lr) and its exact value -sum ln(1 - lr * wd)."""
        lr = self.rates()
        if np.any(lr * self.weight_decay >= 1):
            raise ValueError("lr * weight_decay reaches 1")
        return {
            "steps": int(len(lr)),
            "sum_lr": float(lr.sum()),
            "rho": float(self.weight_decay * lr.sum()),
            "rho_exact": float(-np.log1p(-self.weight_decay * lr).sum()),
        }

    def init_sigma(self, width: int) -> float | None:
        """Initial standard deviation of the embedding, given as a number, "1/sqrt(width)" or "1/width"."""
        if self.sigma is None or isinstance(self.sigma, (int, float)):
            return self.sigma
        forms = {"1/sqrt(width)": 1 / math.sqrt(width), "1/width": 1 / width}
        if self.sigma not in forms:
            raise ValueError(f"sigma: expected a number or one of {', '.join(forms)}")
        return forms[self.sigma]


def _steps(entry: dict, batch_tokens: float | None) -> int:
    if "steps" in entry:
        return int(entry["steps"])
    if "tokens" in entry:
        batch = entry.get("batch_tokens", batch_tokens)
        if not batch:
            raise ValueError("a phase given in tokens needs batch_tokens")
        return round(entry["tokens"] / batch)
    raise ValueError("each phase needs steps or tokens")


def load(path: str | Path) -> Recipe:
    path = Path(path)
    data = tomllib.loads(path.read_text())
    init = data.get("init", {})
    recipe = Recipe(
        weight_decay=float(data["weight_decay"]),
        sigma=init.get("sigma"),
        truncation=init.get("truncation"),
    )
    if "lr_file" in data:
        recipe.lr = np.loadtxt(path.parent / data["lr_file"], dtype=np.float64, ndmin=1)
    else:
        batch_tokens = data.get("batch_tokens")
        for entry in data.get("phase", []):
            if "start" in entry:
                start = float(entry["start"])
            elif recipe.phases:
                start = recipe.phases[-1].next_rate()
            else:
                raise ValueError("the first phase needs start")
            recipe.phases.append(
                Phase(
                    entry.get("shape", "constant"),
                    _steps(entry, batch_tokens),
                    start,
                    float(entry.get("end", start)),
                    entry.get("length"),
                )
            )
        if not recipe.phases:
            raise ValueError(f"{path}: no [[phase]] and no lr_file")
    return recipe
