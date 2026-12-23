"""Locate the input embedding of a checkpoint and read some of its rows.

Only the bytes of the requested rows are read: from a safetensors file, after
its JSON header; from a PyTorch zip archive, after its central directory and
`data.pkl`, which is decoded by an unpickler that only rebuilds tensors.
"""

from __future__ import annotations

import collections
import functools
import io
import json
import pickle
import struct
import zipfile
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .hub import LocalFile, RemoteFile

EMBEDDING_SUFFIXES = (
    "embed_tokens.weight",
    "wte.weight",
    "word_embeddings.weight",
    "tok_embeddings.weight",
    "embed_in.weight",
)
EMBEDDING_KEYS = ("backbone.embeddings.weight", "model.embed.weight", "embedding.weight")
OUTPUT_SUFFIXES = ("lm_head.weight", "embed_out.weight", "output.weight")

SAFETENSORS_DTYPES = {"F64": ("<f8", 8), "F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("bf16", 2)}
TORCH_STORAGES = {
    "DoubleStorage": ("<f8", 8),
    "FloatStorage": ("<f4", 4),
    "HalfStorage": ("<f2", 2),
    "BFloat16Storage": ("bf16", 2),
}


@dataclass
class Embedding:
    """Where the input-embedding matrix lies in a file."""

    file: LocalFile | RemoteFile
    filename: str
    key: str
    offset: int
    dtype: str
    itemsize: int
    shape: tuple[int, int]

    @property
    def vocab(self) -> int:
        return self.shape[0]

    @property
    def width(self) -> int:
        return self.shape[1]

    def rows(self, start: int, stop: int) -> np.ndarray:
        """Rows start..stop-1 as float64."""
        d = self.width
        raw = self.file.read(self.offset + start * d * self.itemsize, (stop - start) * d * self.itemsize)
        if self.dtype == "bf16":
            x = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            x = np.frombuffer(raw, dtype=self.dtype)
        return x.reshape(stop - start, d).astype(np.float64)

    def take(self, ids: list[int], max_gap: int = 64) -> np.ndarray:
        """Rows `ids` (sorted or not), reading nearby rows in one request."""
        order = sorted(set(ids))
        blocks, start = [], 0
        for i in range(1, len(order) + 1):
            if i == len(order) or order[i] - order[i - 1] > max_gap:
                blocks.append(order[start:i])
                start = i
        found = {}
        for block in blocks:
            w = self.rows(block[0], block[-1] + 1)
            for j in block:
                found[j] = w[j - block[0]]
        return np.array([found[i] for i in ids]).reshape(len(ids), self.width)


def safetensors_header(f) -> tuple[int, dict]:
    (n,) = struct.unpack("<Q", f.read(0, 8))
    if n > 100_000_000:
        raise ValueError("not a safetensors file")
    return 8 + n, json.loads(f.read(8, n))


def _from_safetensors(f, filename: str, key: str) -> Embedding:
    base, header = safetensors_header(f)
    t = header[key]
    if t["dtype"] not in SAFETENSORS_DTYPES:
        raise ValueError(f"{key}: unsupported dtype {t['dtype']}")
    dtype, size = SAFETENSORS_DTYPES[t["dtype"]]
    return Embedding(f, filename, key, base + t["data_offsets"][0], dtype, size, tuple(t["shape"]))


class _Buffered(io.RawIOBase):
    """Seekable stream over a range reader, with a small block cache (for zipfile)."""

    BLOCK = 1 << 18

    def __init__(self, f):
        self.f, self.pos, self.cache = f, 0, collections.OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.f.size + offset}[whence]
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            start = i * self.BLOCK
            self.cache[i] = self.f.read(start, min(self.BLOCK, self.f.size - start))
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
        return self.cache[i]

    def readinto(self, b):
        n = max(0, min(len(b), self.f.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, j = divmod(self.pos + len(out), self.BLOCK)
            out += self._block(i)[j : j + n - len(out)]
        b[:n] = out
        self.pos += n
        return n


class _TensorUnpickler(pickle.Unpickler):
    """Rebuilds tensor references from a PyTorch state dict; refuses anything else."""

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, stride, *_: (
                "tensor",
                storage,
                int(offset),
                tuple(shape),
                tuple(stride),
            )
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return lambda data, *_: data
        if (module, name) == ("torch._tensor", "_rebuild_from_type_v2"):
            return lambda func, _type, args, _state: func(*args)
        if (module, name) in (("torch.nn.parameter", "Parameter"), ("torch", "Tensor")):
            return name
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"refused: {module}.{name}")

    def persistent_load(self, pid):
        # ('storage', storage type, key, location, numel)
        return (pid[1], str(pid[2]))


def _torch_state(f) -> tuple[zipfile.ZipFile, str, dict]:
    archive = zipfile.ZipFile(_Buffered(f))
    pkl = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
    return archive, pkl, _TensorUnpickler(io.BytesIO(archive.read(pkl))).load()


def _from_torch_zip(f, filename: str, key: str, loaded=None) -> Embedding:
    archive, pkl, state = loaded or _torch_state(f)
    _, (storage, storage_key), offset, shape, stride = state[key]
    if storage not in TORCH_STORAGES:
        raise ValueError(f"{key}: unsupported storage {storage}")
    if len(shape) != 2 or stride != (shape[1], 1):
        raise ValueError(f"{key}: not a contiguous matrix")
    dtype, size = TORCH_STORAGES[storage]
    info = archive.getinfo(pkl[: -len("data.pkl")] + "data/" + storage_key)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{key}: compressed storage")
    local = f.read(info.header_offset, 30)
    if local[:4] != b"PK\x03\x04":
        raise ValueError("unexpected zip entry")
    name_len, extra_len = struct.unpack("<HH", local[26:30])
    start = info.header_offset + 30 + name_len + extra_len + offset * size
    return Embedding(f, filename, key, start, dtype, size, shape)


def _in_layer(key: str) -> bool:
    return any(part.isdigit() for part in key.split("."))


def _heads(keys) -> list[str]:
    return [k for k in keys if k.endswith(OUTPUT_SUFFIXES) and not _in_layer(k)]


def _has_head(keys) -> bool:
    """A separate output matrix, outside the numbered layers."""
    return bool(_heads(keys))


def _shares_storage(state: dict, key: str, heads: list[str]) -> bool:
    """In a PyTorch archive a tied head is saved as a second view of the embedding's storage."""
    ref = state[key]
    return all(h in state and state[h][1] == ref[1] and state[h][2] == ref[2] for h in heads)


def _pick(keys) -> str | None:
    """The input-embedding key, preferring one outside the numbered layers."""
    found = [k for k in keys if k.endswith(EMBEDDING_SUFFIXES) or k in EMBEDDING_KEYS]
    return min(found, key=lambda k: (_in_layer(k), len(k))) if found else None


def find_embedding(src) -> tuple[Embedding, bool]:
    """The input embedding of a checkpoint, and whether the checkpoint has a separate output head."""
    files = src.files()
    for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if index in files:
            weight_map = src.json(index)["weight_map"]
            key = _pick(weight_map)
            if key is None:
                raise KeyError(f"{src.name}: no known input-embedding key in {index}")
            filename = weight_map[key]
            f = src.open(filename)
            if filename.endswith(".safetensors"):
                return _from_safetensors(f, filename, key), _has_head(weight_map)
            loaded = _torch_state(f)
            heads = _heads(weight_map)
            separate = bool(heads) and not (
                all(weight_map[h] == filename for h in heads) and _shares_storage(loaded[2], key, heads)
            )
            return _from_torch_zip(f, filename, key, loaded), separate
    candidates = [n for n in files if n.endswith(".safetensors") and "/" not in n]
    candidates += [n for n in files if n.endswith(".bin") and "/" not in n and "training_args" not in n]
    for filename in candidates:
        f = src.open(filename)
        if filename.endswith(".safetensors"):
            _, header = safetensors_header(f)
            key = _pick(header)
            if key:
                return _from_safetensors(f, filename, key), _has_head(header)
        else:
            loaded = _torch_state(f)
            key = _pick(loaded[2])
            if key:
                heads = _heads(loaded[2])
                separate = bool(heads) and not _shares_storage(loaded[2], key, heads)
                return _from_torch_zip(f, filename, key, loaded), separate
    raise FileNotFoundError(f"{src.name}: no input embedding found")


@dataclass
class Tensor:
    """Where a matrix or vector lies in a file (row-major, uncompressed)."""

    file: LocalFile | RemoteFile
    filename: str
    key: str
    offset: int
    dtype: str
    itemsize: int
    shape: tuple[int, ...]
    base: Callable[[], int] | None = None  # start of the storage, found on first read (PyTorch archives)

    @property
    def row_size(self) -> int:
        return int(np.prod(self.shape[1:], dtype=np.int64)) if len(self.shape) > 1 else int(self.shape[0])

    def raw(self, start: int, stop: int) -> bytes:
        """Bytes of rows start..stop-1 (a vector is one row)."""
        n = self.row_size * self.itemsize
        first = self.offset + (self.base() if self.base else 0)
        return self.file.read(first + start * n, (stop - start) * n)


def _safetensors_tensors(f, filename: str) -> dict[str, Tensor]:
    base, header = safetensors_header(f)
    out = {}
    for key, t in header.items():
        if key == "__metadata__" or t["dtype"] not in SAFETENSORS_DTYPES or len(t["shape"]) not in (1, 2):
            continue
        dtype, size = SAFETENSORS_DTYPES[t["dtype"]]
        out[key] = Tensor(f, filename, key, base + t["data_offsets"][0], dtype, size, tuple(t["shape"]))
    return out


def _torch_tensors(f, filename: str) -> dict[str, Tensor]:
    archive, pkl, state = _torch_state(f)
    prefix = pkl[: -len("data.pkl")] + "data/"
    out, starts = {}, {}
    for key, v in state.items():
        if not (isinstance(v, tuple) and v and v[0] == "tensor"):
            continue
        _, (storage, storage_key), offset, shape, stride = v
        contiguous = (len(shape) == 2 and stride == (shape[1], 1)) or (len(shape) == 1 and stride in ((1,), ()))
        if storage not in TORCH_STORAGES or not contiguous or len(shape) not in (1, 2):
            continue
        dtype, size = TORCH_STORAGES[storage]
        if storage_key not in starts:
            info = archive.getinfo(prefix + storage_key)
            if info.compress_type != zipfile.ZIP_STORED:
                continue
            starts[storage_key] = _storage_start(f, info.header_offset)
        out[key] = Tensor(f, filename, key, offset * size, dtype, size, tuple(shape), starts[storage_key])
    return out


def _storage_start(f, header_offset: int) -> Callable[[], int]:
    """Where a stored zip entry's data begin; the local header is read only when the tensor is."""

    @functools.cache
    def start() -> int:
        local = f.read(header_offset, 30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError("unexpected zip entry")
        name_len, extra_len = struct.unpack("<HH", local[26:30])
        return header_offset + 30 + name_len + extra_len

    return start


def tensor_index(src, prefer: str = "pytorch") -> tuple[str, dict[str, Tensor]]:
    """Every float matrix and vector of a checkpoint, in one format: `pytorch` or `safetensors`.

    When a release holds both, `prefer` picks one: the PyTorch archive is often the original and the safetensors a
    later conversion, which may change the dtype (Pythia: float16 archive, float32 safetensors).
    """
    files = set(src.files())
    formats = {
        "safetensors": (
            "model.safetensors.index.json",
            [n for n in files if n.endswith(".safetensors") and "/" not in n],
        ),
        "pytorch": (
            "pytorch_model.bin.index.json",
            [n for n in files if n.endswith(".bin") and "/" not in n and "training_args" not in n],
        ),
    }
    order = [prefer] + [k for k in formats if k != prefer]
    for fmt in order:
        index, singles = formats[fmt]
        names = sorted(set(src.json(index)["weight_map"].values())) if index in files else sorted(singles)
        if not names:
            continue
        out = {}
        for name in names:
            f = src.open(name)
            out.update(_safetensors_tensors(f, name) if fmt == "safetensors" else _torch_tensors(f, name))
        if out:
            return fmt, out
    raise FileNotFoundError(f"{src.name}: no safetensors or PyTorch weights found")


# Buffers saved with the weights but never trained (rotary frequencies, position ids, attention masks).
BUFFER_PARTS = ("inv_freq", "position_ids", "masked_bias", "_extra_state", "rotary_emb", "cos_cached", "sin_cached")


def is_embedding_or_head(key: str) -> bool:
    return key.endswith(EMBEDDING_SUFFIXES + OUTPUT_SUFFIXES) or key in EMBEDDING_KEYS


def is_buffer(key: str) -> bool:
    return any(part in key for part in BUFFER_PARTS)
