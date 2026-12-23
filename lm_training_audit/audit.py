"""Screen a checkpoint, read its decay and relate two checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import decay, rows
from .tensors import Embedding, find_embedding

CHUNK_ROWS = 4096


@dataclass
class Checkpoint:
    name: str
    commit: str | None
    embedding: Embedding
    tied: bool
    groups: list[decay.Group] = field(default_factory=list)
    ids: dict[str, list[int]] = field(default_factory=dict)
    weights: dict[str, np.ndarray] = field(default_factory=dict)

    def summary(self) -> dict:
        e = self.embedding
        return {
            "model": self.name,
            "commit": self.commit,
            "file": e.filename,
            "key": e.key,
            "shape": list(e.shape),
            "dtype": e.dtype,
            "tied": self.tied,
            "groups": [g.to_dict() for g in self.groups],
        }


def _tied(config: dict | None, has_head: bool) -> bool:
    for c in (config or {}, (config or {}).get("text_config") or {}):
        for key in ("tie_word_embeddings", "weight_tying"):
            if key in c:
                return bool(c[key])
    # transformers ties by default; a separate head in the weights says otherwise.
    return not has_head


def open_checkpoint(src, unreachable: bool = False) -> Checkpoint:
    """Locate the embedding, find candidate rows and screen each group."""
    emb, has_head = find_embedding(src)
    ckpt = Checkpoint(src.name, src.commit, emb, _tied(src.json("config.json"), has_head))
    if ckpt.tied:
        return ckpt
    tokenizer = src.json("tokenizer.json")
    if tokenizer is None:
        raise FileNotFoundError(f"{src.name}: no tokenizer.json")
    ckpt.ids = rows.candidate_groups(tokenizer, emb.vocab)
    if unreachable:
        ids = [i for i in rows.unreachable_ids(tokenizer) if i < emb.vocab]
        if ids:
            ckpt.ids["unreachable"] = ids
    for name, ids in ckpt.ids.items():
        w = emb.take(ids)
        ckpt.weights[name] = w
        ckpt.groups.append(decay.screen(name, w))
    return ckpt


def read_init(ckpt: Checkpoint, sigma: float, truncation: float | None, groups: list[str] | None = None) -> dict:
    """rho of each readable group, read against the initialization."""
    n0 = decay.initial_norm(sigma, ckpt.embedding.width, truncation)
    out = {}
    for g in ckpt.groups:
        if (groups and g.name not in groups) or (not groups and g.verdict != "readable"):
            continue
        out[g.name] = decay.read_from_init(ckpt.weights[g.name], n0)
    return out


def read_reference(ckpt: Checkpoint, ref: Checkpoint, tol: float, all_rows: bool = False) -> dict:
    """rho against an earlier checkpoint of the same run, over rows still aligned with it."""
    a, b = ckpt.embedding, ref.embedding
    if a.width != b.width:
        raise ValueError("the two checkpoints have different embedding widths")
    out = {}
    for name, ids in ckpt.ids.items():
        inside = np.array([i < b.vocab for i in ids])
        if not inside.any():
            continue
        w = ckpt.weights[name][inside]
        w_ref = b.take([i for i in ids if i < b.vocab])
        keep = decay.aligned(w, w_ref, tol)
        if keep.sum() >= decay.MIN_ROWS:
            out[name] = decay.read_from_reference(w[keep], w_ref[keep])
    if all_rows:
        kept, n = [], min(a.vocab, b.vocab)
        for start in range(0, n, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, n)
            w, w_ref = a.rows(start, stop), b.rows(start, stop)
            keep = decay.aligned(w, w_ref, tol)
            kept.append((w[keep], w_ref[keep]))
        w = np.vstack([k[0] for k in kept])
        w_ref = np.vstack([k[1] for k in kept])
        if len(w) >= decay.MIN_ROWS:
            out["aligned"] = decay.read_from_reference(w, w_ref)
    return out


def relate(a: Checkpoint, b: Checkpoint) -> dict:
    """Compare the rows without gradient that two checkpoints share."""
    out = {}
    readable_b = {g.name for g in b.groups if g.verdict == "readable"}
    for g in a.groups:
        if g.verdict != "readable" or g.name not in readable_b:
            continue
        shared = sorted(set(a.ids[g.name]) & set(b.ids[g.name]))
        if len(shared) < decay.MIN_ROWS or a.embedding.width != b.embedding.width:
            continue
        index_a = {i: k for k, i in enumerate(a.ids[g.name])}
        index_b = {i: k for k, i in enumerate(b.ids[g.name])}
        w_a = a.weights[g.name][[index_a[i] for i in shared]]
        w_b = b.weights[g.name][[index_b[i] for i in shared]]
        out[g.name] = decay.relate(w_a, w_b)
    return out
