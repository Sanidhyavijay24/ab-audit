from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ab_audit.data._cache import RemoteFile, fetch


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AB_AUDIT_DATA_DIR", str(tmp_path / "cache"))
    src = tmp_path / "remote.csv"
    src.write_bytes(b"a,b\n1,2\n")
    return src


def test_fetch_downloads_and_verifies(source: Path) -> None:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    path = fetch(RemoteFile("x.csv", source.as_uri(), digest))
    assert path.read_bytes() == source.read_bytes()
    assert not path.with_suffix(".csv.part").exists()


def test_fetch_rejects_wrong_checksum(source: Path) -> None:
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch(RemoteFile("x.csv", source.as_uri(), "0" * 64))
    with pytest.raises(FileNotFoundError):
        fetch(RemoteFile("x.csv", source.as_uri(), "0" * 64), download=False)
