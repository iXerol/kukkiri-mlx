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
