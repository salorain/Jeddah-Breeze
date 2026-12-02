"""HTTP plumbing shared by every fetcher: retries, atomic downloads, byte ranges.

All fetchers honour HTTPS_PROXY (requests does by default) and cache under
``jvr.config.DATA_DIR`` so a second run is offline.
"""
from __future__ import annotations

import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = "jeddah-breeze/0.1 (urban climate research; +https://github.com/salorain/Jeddah-Breeze)"

_local = threading.local()


def session() -> requests.Session:
    """A per-thread session with retry/backoff (2, 4, 8, 16 s) on transient errors."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(total=4, backoff_factor=2.0,
                      status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET", "HEAD"))
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers["User-Agent"] = USER_AGENT
        _local.session = s
    return s


def download(url: str, dest: Path, *, overwrite: bool = False, timeout: float = 300.0,
             chunk: int = 1 << 20) -> Path:
    """Stream ``url`` to ``dest`` atomically; skip if it already exists."""
    dest = Path(dest)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session().get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
    tmp.replace(dest)
    return dest


def get_text(url: str, timeout: float = 120.0) -> str:
    r = session().get(url, timeout=timeout)
    r.raise_for_status()
    return r.text


def exists(url: str, timeout: float = 60.0) -> bool:
    try:
        r = session().head(url, timeout=timeout, allow_redirects=True)
    except requests.RequestException:
        return False
    return r.status_code == 200


def get_range(url: str, start: int, end: int, timeout: float = 300.0) -> bytes:
    """Bytes ``[start, end)`` of ``url`` (Python slice semantics)."""
    r = session().get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=timeout)
    r.raise_for_status()
    if r.status_code != 206 and len(r.content) != end - start:
        raise IOError(f"server ignored range request for {url}")
    return r.content


class RangeFS:
    """Minimal fsspec-like object (``size`` + ``cat_file``) backed by HTTP range reads.

    ``omfiles.OmFileReader.from_fsspec`` only needs these two methods, and this
    avoids fsspec/aiohttp proxy configuration differences.
    """

    def __init__(self) -> None:
        self._sizes: dict[str, int] = {}

    def size(self, path: str) -> int:
        if path not in self._sizes:
            r = session().head(path, timeout=60)
            r.raise_for_status()
            self._sizes[path] = int(r.headers["Content-Length"])
        return self._sizes[path]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **_) -> bytes:
        if start is None:
            r = session().get(path, timeout=300)
            r.raise_for_status()
            return r.content
        if end is None:
            end = self.size(path)
        return get_range(path, start, end)


S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def s3_list(bucket_url: str, prefix: str, delimiter: str | None = None) -> Iterator[dict]:
    """List a public S3 bucket anonymously over HTTPS (ListObjectsV2)."""
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        r = session().get(bucket_url, params=params, timeout=120)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall(f"{S3_NS}Contents"):
            yield {"key": c.findtext(f"{S3_NS}Key"), "size": int(c.findtext(f"{S3_NS}Size") or 0)}
        for p in root.findall(f"{S3_NS}CommonPrefixes"):
            yield {"prefix": p.findtext(f"{S3_NS}Prefix")}
        if root.findtext(f"{S3_NS}IsTruncated") == "true":
            token = root.findtext(f"{S3_NS}NextContinuationToken")
        else:
            return
