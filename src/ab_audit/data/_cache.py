"""Download public datasets once, verify them, and keep them in a local cache folder."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CHUNK = 1 << 20


@dataclass(frozen=True)
class RemoteFile:
    filename: str
    url: str
    sha256: str


def data_dir() -> Path:
    """Cache folder: ``$AB_AUDIT_DATA_DIR`` if set, else ``~/.cache/ab-audit``."""
    env = os.environ.get("AB_AUDIT_DATA_DIR")
    path = Path(env) if env else Path.home() / ".cache" / "ab-audit"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(remote: RemoteFile, *, download: bool = True) -> Path:
    """Return the local path of ``remote``, downloading and verifying it if needed."""
    target = data_dir() / remote.filename
    if target.exists():
        return target
    if not download:
        raise FileNotFoundError(f"{target} is missing and download=False")
    part = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(remote.url, timeout=60) as response, part.open("wb") as out:
        while chunk := response.read(CHUNK):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != remote.sha256:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"checksum mismatch for {remote.filename}: expected {remote.sha256}, "
            f"got {digest.hexdigest()}"
        )
    part.replace(target)
    return target


def verify(remote: RemoteFile) -> None:
    """Raise if the cached copy of ``remote`` does not match its pinned checksum."""
    got = sha256_of(data_dir() / remote.filename)
    if got != remote.sha256:
        raise ValueError(f"checksum mismatch for {remote.filename}: got {got}")
