import os
import tempfile
from pathlib import Path

import pytest

from kukkiri import portable

VARS = ("LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "TEMP", "TMP", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "KUKKIRI_PORTABLE")


@pytest.fixture
def env(monkeypatch):
    for k in VARS:
        monkeypatch.setenv(k, "unchanged")
    yield
    tempfile.tempdir = None


def test_without_a_data_folder_nothing_changes(tmp_path, env):
    assert portable.setup(tmp_path) is None
    assert all(os.environ[k] == "unchanged" for k in VARS)


def test_with_a_data_folder_everything_goes_there(tmp_path, env):
    (tmp_path / "data").mkdir()
    assert portable.setup(tmp_path) == tmp_path / "data"
    for k in VARS:
        assert Path(os.environ[k]).is_relative_to(tmp_path / "data") and Path(os.environ[k]).is_dir(), k
    assert Path(tempfile.gettempdir()) == tmp_path / "data" / "temp"
    assert portable.settings_file() == tmp_path / "data" / "kukkiri.ini"
