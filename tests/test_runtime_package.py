"""Tests for macOS release archive version selection."""

import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "runtime_package", Path(__file__).parents[1] / "packaging/macos/runtime_package.py"
)
runtime_package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime_package)


@pytest.mark.parametrize("tag", ["v1.2.3", "1.2.3", "v1.2.3-alpha.1", "v1.2.3-beta.2"])
def test_release_version_accepts_release_tags(monkeypatch, tag):
    monkeypatch.setenv("RELEASE_TAG", tag)
    assert runtime_package.release_version() == "1.2.3"


@pytest.mark.parametrize("tag", ["v1.2.3-alpha.0", "v1.2.3-alpha", "v1.2.3-rc.1", "v1.2.3-alpha.1/other"])
def test_release_version_rejects_invalid_tags(monkeypatch, tag):
    monkeypatch.setenv("RELEASE_TAG", tag)
    with pytest.raises(ValueError):
        runtime_package.release_version()


def test_portable_archive_preserves_layout_and_pins_signed_bytes(monkeypatch, tmp_path):
    import hashlib
    import plistlib
    import stat
    import zipfile

    monkeypatch.setenv("RELEASE_TAG", "v1.2.3-alpha.1")
    app = tmp_path / "Kukkiri MLX.app"
    resources = app / "Contents/Resources"
    (resources / "bin").mkdir(parents=True)
    (resources / "lib").mkdir()
    executable = resources / "bin/python3"
    executable.write_bytes(b"signed")
    executable.chmod(0o755)
    (resources / "lib/link").symlink_to("../bin/python3")
    runtime_package.split_runtime(app, portable=True)
    info = plistlib.loads((resources / "Runtime.plist").read_bytes())
    archive = tmp_path / "Kukkiri-Runtime-macOS-arm64-1.2.3.zip"
    assert info["url"].endswith(f"/v1.2.3-alpha.1/{archive.name}")
    assert info["archive"] == archive.name
    assert info["size"] == archive.stat().st_size
    assert info["digest"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert not (resources / "bin").exists()
    assert not (resources / "lib").exists()
    with zipfile.ZipFile(archive) as z:
        assert z.read("bin/python3") == b"signed"
        assert z.getinfo("bin/python3").external_attr >> 16 & stat.S_IXUSR
        assert stat.S_ISLNK(z.getinfo("lib/link").external_attr >> 16)
        assert z.read("lib/link") == b"../bin/python3"
