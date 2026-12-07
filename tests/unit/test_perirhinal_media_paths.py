"""Unit tests for Perirhinal local media path confinement."""

from __future__ import annotations

import base64
from pathlib import Path

from src.memory.sensory.perirhinal import _to_data_url


def test_media_path_inside_root_is_encoded(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    image = media_dir / "photo.png"
    image.write_bytes(b"fake-png-bytes")

    data_url = _to_data_url({"path": "media/photo.png"}, media_root=tmp_path)

    assert data_url is not None
    assert data_url.startswith("data:image/png;base64,")
    assert base64.b64decode(data_url.split(",", 1)[1]) == b"fake-png-bytes"


def test_media_path_outside_root_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("do-not-read")

    assert _to_data_url({"path": str(secret)}, media_root=root) is None


def test_media_path_traversal_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("do-not-read")

    assert _to_data_url({"path": "../secret.txt"}, media_root=root) is None


def test_media_path_symlink_escape_and_sibling_prefix_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    sibling = tmp_path / "root_evil"
    sibling.mkdir()
    outside_secret = sibling / "secret.png"
    outside_secret.write_bytes(b"secret-bytes")

    # Sibling directory sharing string prefix must be rejected
    assert _to_data_url({"path": str(outside_secret)}, media_root=root) is None
    # Root directory itself must be rejected
    assert _to_data_url({"path": str(root)}, media_root=root) is None

    # Symlink inside root pointing outside root must be rejected
    escape_link = root / "escape.png"
    escape_link.symlink_to(outside_secret)
    assert _to_data_url({"path": "escape.png"}, media_root=root) is None


def test_media_path_missing_file_returns_none(tmp_path: Path) -> None:
    assert _to_data_url({"path": "missing.png"}, media_root=tmp_path) is None


def test_remote_url_and_base64_pass_through(tmp_path: Path) -> None:
    assert _to_data_url({"url": "https://example.com/a.png"}, media_root=tmp_path) == (
        "https://example.com/a.png"
    )
    assert _to_data_url({"base64": "aGk="}, media_root=tmp_path) == "data:image/jpeg;base64,aGk="
