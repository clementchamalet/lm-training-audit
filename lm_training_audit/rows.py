"""Rows of the input embedding that may never receive a gradient."""

from __future__ import annotations

import json
import re

RESERVED = re.compile(r"reserved|<SPECIAL_\d+>|\[control_\d+\]|<unused\d+>|dummy|<\|extra_\d+\|>", re.I)
# Bytes that valid UTF-8 never contains.
INVALID_UTF8_BYTES = [0xC0, 0xC1, *range(0xF5, 0x100)]


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's map from bytes to the characters of a byte-level BPE vocabulary."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _vocab(tokenizer: dict) -> dict[str, int]:
    vocab = (tokenizer.get("model") or {}).get("vocab") or {}
    if isinstance(vocab, list):  # Unigram: [token, score] pairs
        vocab = {t: i for i, (t, _) in enumerate(vocab)}
    return {**vocab, **{a["content"]: a["id"] for a in tokenizer.get("added_tokens", [])}}


def tokenizer_size(tokenizer: dict) -> int:
    """Largest token id + 1."""
    return max(_vocab(tokenizer).values()) + 1


def _has_byte_level(node) -> bool:
    if isinstance(node, dict):
        return node.get("type") == "ByteLevel" or any(_has_byte_level(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_byte_level(v) for v in node)
    return False


def invalid_byte_ids(tokenizer: dict) -> list[int]:
    """Tokens of the bytes 0xC0, 0xC1 and 0xF5-0xFF, if the vocabulary has all of them."""
    vocab = _vocab(tokenizer)
    if all(f"<0x{b:02X}>" in vocab for b in INVALID_UTF8_BYTES):  # SentencePiece byte fallback
        return [vocab[f"<0x{b:02X}>"] for b in INVALID_UTF8_BYTES]
    if _has_byte_level(tokenizer.get("pre_tokenizer")) or _has_byte_level(tokenizer.get("decoder")):
        table = bytes_to_unicode()
        if all(table[b] in vocab for b in INVALID_UTF8_BYTES):
            return [vocab[table[b]] for b in INVALID_UTF8_BYTES]
    return []


def reserved_ids(tokenizer: dict) -> list[int]:
    """Reserved or unused special tokens."""
    ids = {a["id"] for a in tokenizer.get("added_tokens", []) if RESERVED.search(a["content"])}
    vocab = (tokenizer.get("model") or {}).get("vocab")
    if isinstance(vocab, dict):
        ids |= {i for t, i in vocab.items() if t.startswith(("<", "[")) and RESERVED.search(t)}
    return sorted(ids)


def unreachable_ids(tokenizer: dict) -> list[int]:
    """Ordinary tokens that no text encodes to: decoding them and encoding the result gives other tokens.

    Needs the `tokenizers` package.
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(json.dumps(tokenizer))
    if hasattr(tok, "compile"):  # tokenizers 1.x
        tok = tok.compile()
    special = {a["id"] for a in tokenizer.get("added_tokens", [])}
    out = []
    for i in sorted(set(_vocab(tokenizer).values()) - special):
        text = tok.decode([i], skip_special_tokens=False)
        if text and "\ufffd" not in text and tok.encode(text, add_special_tokens=False).ids != [i]:
            out.append(i)
    return out


def candidate_groups(tokenizer: dict, vocab: int) -> dict[str, list[int]]:
    """Padding rows beyond the tokenizer, reserved tokens and invalid UTF-8 bytes."""
    groups = {}
    n = tokenizer_size(tokenizer)
    if vocab > n:
        groups["padding"] = list(range(n, vocab))
    reserved = [i for i in reserved_ids(tokenizer) if i < vocab]
    if reserved:
        groups["reserved"] = reserved
    invalid = [i for i in invalid_byte_ids(tokenizer) if i < vocab]
    if invalid:
        groups["invalid-bytes"] = invalid
    return groups
