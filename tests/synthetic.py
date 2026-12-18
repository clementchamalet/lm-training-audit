"""A small synthetic checkpoint on disk: byte-level tokenizer, untied embedding."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

from lm_training_audit.rows import bytes_to_unicode

WIDTH = 1024
VOCAB = 300  # rows of the embedding
N_RESERVED = 10
SIGMA = 0.02


def tokenizer() -> dict:
    table = bytes_to_unicode()
    vocab = {table[b]: b for b in range(256)}
    vocab["ab"] = 256  # in the vocabulary but without a merge: no text encodes to it
    added = [{"id": 257 + k, "content": f"<|reserved_special_token_{k}|>", "special": True} for k in range(N_RESERVED)]
    for a in added:
        a.update(single_word=False, lstrip=False, rstrip=False, normalized=False)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


TOKENIZER_SIZE = 257 + N_RESERVED
INVALID = [0xC0, 0xC1, *range(0xF5, 0x100)]  # byte b has id b in this vocabulary


def draw(seed: int = 0, sigma: float = SIGMA) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, sigma, (VOCAB, WIDTH))


def never_seen() -> list[int]:
    return INVALID + [256] + list(range(257, VOCAB))


def train(w0: np.ndarray, rho: float, seed: int = 1) -> np.ndarray:
    """Seen rows move and change norm; never-seen rows shrink by exp(-rho)."""
    rng = np.random.default_rng(seed)
    w = w0 * math.exp(-rho)
    seen = sorted(set(range(VOCAB)) - set(never_seen()))
    w[seen] = rng.normal(0, 1, (len(seen), WIDTH)) * rng.lognormal(-4, 0.5, (len(seen), 1))
    return w


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], dtype: str = "F32") -> None:
    header, blobs, offset = {}, [], 0
    for name, t in tensors.items():
        if dtype == "BF16":
            raw = (t.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        else:
            raw = t.astype({"F32": "<f4", "F16": "<f2"}[dtype]).tobytes()
        header[name] = {"dtype": dtype, "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def checkpoint(root: Path, w: np.ndarray, dtype: str = "F32", tied: bool | None = False, head: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tensors = {"model.embed_tokens.weight": w}
    if head:
        tensors["lm_head.weight"] = np.zeros((VOCAB, 8))
    write_safetensors(root / "model.safetensors", tensors, dtype)
    config = {"vocab_size": VOCAB, "hidden_size": WIDTH}
    if tied is not None:
        config["tie_word_embeddings"] = tied
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text(json.dumps(tokenizer()))
    return root
