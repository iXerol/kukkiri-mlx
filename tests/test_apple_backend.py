import warnings

import numpy as np
import pytest
import torch

from kukkiri import detector, limits, weights


def test_shared_metal_budget(monkeypatch):
    gib = 1 << 30
    monkeypatch.delenv(limits.RAM_ENV, raising=False)
    monkeypatch.setenv(limits.GPU_MEMORY_ENV, "12")
    assert limits.apple_budget(24 * gib, True) == (12 * gib, 9 * gib)
    assert limits.apple_budget(24 * gib, False) == (12 * gib, 0)
    monkeypatch.setenv(limits.GPU_MEMORY_ENV, "48")
    assert limits.apple_budget(24 * gib, True)[0] == 24 * gib
    assert limits.apple_budget(24 * gib, True, 32 * gib, 12 * gib)[0] == 14 * gib
    monkeypatch.setenv(limits.RAM_ENV, "16")
    assert limits.apple_budget(24 * gib, True)[0] == 10 * gib
    with pytest.raises(ValueError):
        limits.apple_budget(7 * gib, True)


def test_read_only_frame():
    src = np.frombuffer(bytes(48), np.uint8).reshape(4, 4, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = detector._frame_tensor(src)
    t.fill_(255)
    assert not src.any()
    writable = src.copy()
    assert detector._frame_tensor(writable).data_ptr() == writable.ctypes.data


def test_detector_uses_checkpoint_class_count(tmp_path):
    path = tmp_path / "detector.pth"
    torch.save({"args": {"resolution": 384}, "model": {"class_embed.bias": torch.zeros(4)}}, path)
    assert detector._checkpoint_options(path) == {"resolution": 384, "num_classes": 3}


def test_vr_weights_without_onnx(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "NEEDS_ONNX", False)
    folder = weights.vr_dir(tmp_path)
    folder.mkdir()
    (folder / "detector.json").touch()
    assert weights.vr_missing(tmp_path)
    (folder / "detector.safetensors").touch()
    assert not weights.vr_missing(tmp_path)
    monkeypatch.setattr(weights, "NEEDS_ONNX", True)
    assert weights.vr_missing(tmp_path)


def test_mps_watermark_includes_mlx(monkeypatch):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    gib = 1 << 30
    mlx = ModuleType("mlx")
    mlx.core = Mock()
    mlx.core.device_info.return_value = {"memory_size": 32 * gib}
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx.core)
    monkeypatch.setenv(limits.GPU_MEMORY_ENV, "16")
    monkeypatch.delenv(limits.RAM_ENV, raising=False)
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "1")
    monkeypatch.setenv("KUKKIRI_FRAME_BUDGET_GB", "1")
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 24 * gib)
    watermark = Mock()
    monkeypatch.setattr(torch.mps, "set_per_process_memory_fraction", watermark)
    limits.configure_apple(True, gib)
    watermark.assert_called_once_with(16 / 24)
    mlx.core.set_memory_limit.assert_called_once_with(12 * gib)
