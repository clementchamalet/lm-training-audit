"""Byte-range access to model files, on the Hugging Face Hub or on disk."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
USER_AGENT = f"lm-training-audit/{__version__}"
RETRY_CODES = {429, 500, 502, 503, 504}
# Directory for byte ranges read from the Hub. Files are addressed by commit, so a range never changes.
CACHE_DIR: Path | None = (
    Path(os.environ["LM_TRAINING_AUDIT_CACHE"]) if "LM_TRAINING_AUDIT_CACHE" in os.environ else None
)


def hf_token() -> str | None:
    """Token from HF_TOKEN, or the one saved by `hf auth login`."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var].strip()
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    path = home / "token"
    return path.read_text().strip() if path.exists() else None


def _open(request: urllib.request.Request, retries: int = 7):
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as err:
            if err.code not in RETRY_CODES:
                raise
            wait = float(err.headers.get("Retry-After") or 30) if err.code == 429 else 5 * (attempt + 1)
            time.sleep(min(wait, 300))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5 * (attempt + 1))
    return urllib.request.urlopen(request, timeout=120)


def _denied(name: str, err: urllib.error.HTTPError) -> Exception:
    if err.code in (401, 403):
        return PermissionError(f"{name}: access denied (gated repository or missing token)")
    if err.code == 404:
        return FileNotFoundError(f"{name}: not found")
    return err


class LocalFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.size = self.path.stat().st_size

    def read(self, offset: int, n: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(n)
        if len(data) != n:
            raise OSError(f"{self.path}: short read at {offset}")
        return data


class RemoteFile:
    """A file on the Hub, read by HTTP range requests.

    The first request follows the redirect to storage; later requests go to the
    final URL. The token is never forwarded to another host.
    """

    def __init__(self, url: str, token: str | None):
        self.url, self.token = url, token
        try:
            self._resolve()
        except urllib.error.HTTPError as err:
            raise _denied(url, err) from err

    def _resolve(self) -> None:
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        if self.token:
            req.add_unredirected_header("Authorization", f"Bearer {self.token}")
        with _open(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
            self.final_url = r.geturl()
        same_host = urllib.parse.urlsplit(self.final_url).netloc == urllib.parse.urlsplit(self.url).netloc
        self._auth = bool(self.token) and same_host

    def read(self, offset: int, n: int, retry: bool = True) -> bytes:
        cached = None
        if CACHE_DIR is not None and re.search(r"/resolve/[0-9a-f]{40}/", self.url):  # pinned to a commit
            digest = hashlib.sha256(f"{self.url}|{offset}|{n}".encode()).hexdigest()
            cached = CACHE_DIR / digest[:2] / digest
            if cached.exists():
                return cached.read_bytes()
        data = self._read(offset, n, retry)
        expected = max(0, min(n, self.size - offset))
        for _ in range(3):  # a proxy or storage error can end the body early: never keep or cache a short read
            if len(data) == expected:
                break
            time.sleep(5)
            data = self._read(offset, n, retry)
        else:
            raise OSError(f"{self.url}: {len(data)} bytes read at {offset}, {expected} expected")
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(f"{cached.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # one per reader
            tmp.write_bytes(data)
            tmp.replace(cached)
        return data

    def _read(self, offset: int, n: int, retry: bool = True) -> bytes:
        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={offset}-{offset + n - 1}"}
        if self._auth:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            with _open(urllib.request.Request(self.final_url, headers=headers)) as r:
                data = r.read()
        except urllib.error.HTTPError as err:
            if err.code != 403 or not retry:
                raise
            self._resolve()  # signed storage URLs expire
            return self._read(offset, n, retry=False)
        if len(data) != n:
            raise OSError(f"{self.url}: got {len(data)} bytes instead of {n}")
        return data


class LocalSource:
    """A model directory on disk."""

    def __init__(self, path: str | Path):
        self.root = Path(path)
        self.name = str(self.root)
        self.commit = None

    def files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())

    def json(self, filename: str) -> dict | None:
        path = self.root / filename
        return json.loads(path.read_text()) if path.exists() else None

    def open(self, filename: str) -> LocalFile:
        return LocalFile(self.root / filename)


class HubSource:
    """A model repository on the Hub at a fixed commit."""

    def __init__(self, repo: str, revision: str = "main", token: str | None = None):
        self.repo, self.revision = repo, revision
        self.token = token if token is not None else hf_token()
        info = self._api(f"/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}")
        self.commit = info["sha"]
        self._files = sorted(s["rfilename"] for s in info.get("siblings", []))
        self.name = repo if revision == "main" else f"{repo}@{revision}"

    def _request(self, url: str) -> urllib.request.Request:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if self.token:
            req.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return req

    def _api(self, path: str) -> dict:
        try:
            with _open(self._request(ENDPOINT + path)) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as err:
            raise _denied(f"{self.repo}@{self.revision}", err) from err

    def _url(self, filename: str) -> str:
        return f"{ENDPOINT}/{self.repo}/resolve/{self.commit}/{urllib.parse.quote(filename)}"

    def files(self) -> list[str]:
        return self._files

    def json(self, filename: str) -> dict | None:
        if filename not in self._files:
            return None
        try:
            with _open(self._request(self._url(filename))) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as err:
            raise _denied(f"{self.repo}/{filename}", err) from err

    def open(self, filename: str) -> RemoteFile:
        return RemoteFile(self._url(filename), self.token)


def source(spec: str, token: str | None = None) -> LocalSource | HubSource:
    """`path/to/dir`, `org/name` or `org/name@revision`."""
    if Path(spec).is_dir():
        return LocalSource(spec)
    repo, _, revision = spec.partition("@")
    return HubSource(repo, revision or "main", token)
