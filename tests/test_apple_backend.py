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
    monkeypatch.setenv(limits.GPU_MEMORY_ENV, "16")
    with pytest.raises(ValueError, match="effective Metal budget 6.50 GiB") as error:
        limits.apple_budget(24 * gib, True, 32 * gib, int(3.5 * gib))
    assert "RAM budget 16 GiB" in str(error.value)
    assert "video frame reservation 3.50 GiB" in str(error.value)
    assert "GPU memory limit 16 GiB" in str(error.value)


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


@pytest.mark.parametrize("version", ["ltx-v1", "ltx-v1.1", "ltx-v1.2"])
def test_mac_download_uses_only_split_vae(tmp_path, monkeypatch, version):
    import hashlib

    monkeypatch.setattr(weights.sys, "platform", "darwin")
    monkeypatch.delenv("KUKKIRI_MLX_DIR", raising=False)
    monkeypatch.setenv("HF_ENDPOINT", "https://example.invalid")
    monkeypatch.setattr(weights, "NEEDS_ONNX", False)
    dest = tmp_path / version
    other = tmp_path / ("ltx-v1" if version == "ltx-v1.1" else "ltx-v1.1")
    assert "kiyo-ltx-v1-vae.safetensors" not in weights.files(version)
    assert set(weights.MLX_VAE) <= weights.files(version).keys()
    digest = hashlib.sha256(b"abc")
    for name, (local, _, _) in list(weights.MLX_VAE.items()):
        monkeypatch.setitem(weights.MLX_VAE, name, (local, 3, digest.hexdigest()))
    monkeypatch.setitem(weights.RELEASES, version, ("seg_medium", {}))
    urls = []

    def fetch(url, part, size, log):
        urls.append(url)
        part.write_bytes(b"abc")
        return digest, 3

    monkeypatch.setattr(weights, "_fetch", fetch)
    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(OSError()))
    assert weights.pending_bytes(version, dest) == 6
    weights.download(dest, version=version)
    assert urls == [f"https://example.invalid/mlx-community/ltx-2.5-mlx/resolve/{weights.MLX_REVISION}/{name}"
                    for name in weights.MLX_VAE]
    assert weights.verify(dest, version) == []
    assert weights.mlx_codec_dir(other) == dest / "mlx"
    assert weights.pending_bytes(version, dest) == 0
    broken = dest / "mlx/vae_encoder.safetensors"
    broken.write_bytes(b"bad")
    assert weights.verify(dest, version) == [broken.name]
    monkeypatch.setenv("KUKKIRI_MLX_DIR", str(broken.parent))
    with pytest.raises(RuntimeError, match="KUKKIRI_MLX_DIR"):
        weights.download(dest, version=version, repair=True)
    assert broken.read_bytes() == b"bad"


def test_mac_memory_uses_the_unified_pool(monkeypatch):
    from types import SimpleNamespace
    from kukkiri import health

    monkeypatch.setattr(health.sys, "platform", "darwin")
    monkeypatch.setitem(health.sys.modules, "psutil", SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=9 << 30, total=24 << 30)))
    assert health.ram_bytes() == (9 << 30, 24 << 30)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Metal")
def test_detector_metal_resize_matches_torch():
    assert detector._resize_shader() is not None
    rng = np.random.default_rng(31)
    frames = [rng.integers(256, size=(1080, 1920, 3), dtype=np.uint8),
              torch.randint(256, (57, 93, 3), dtype=torch.uint8)[::2, 1::2]]
    frames[0].flags.writeable = False
    actual = detector._model_input(frames, "mps", 384)
    expected = detector._resize_torch(frames, "mps", 384)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("backward", [False, True])
def test_batched_motion_matches_frame_by_frame(backward):
    from kukkiri.basicvsrpp_net import _propagation_grids, flow_warp
    from torch.nn.functional import grid_sample

    flows = torch.randn(2, 5, 2, 8, 12)
    first, second, grids = _propagation_grids(flows, backward)
    x = torch.randn(2, 4, 8, 12)
    for pair in range(4):
        i, j = (pair, pair + 1) if backward else (pair + 1, pair)
        flow = flows[:, i].permute(0, 2, 3, 1)
        composed = flows[:, i] + flow_warp(flows[:, j], flow)
        torch.testing.assert_close(second[:, pair], composed)
        torch.testing.assert_close(grid_sample(x, first[:, i], align_corners=True), flow_warp(x, flow))
        torch.testing.assert_close(grid_sample(x, grids[:, pair], align_corners=True),
                                   flow_warp(x, composed.permute(0, 2, 3, 1)))


@torch.no_grad()
def test_reconstruction_preserves_clip_order_and_partial_batch():
    from kukkiri.basicvsrpp_net import BasicVSRPlusPlusNet

    net = BasicVSRPlusPlusNet(mid_channels=8, num_blocks=1, is_low_res_input=False)
    frames = torch.rand(2, 5, 3, 16, 24)
    features = {key: torch.rand(2, 5, 8, 4, 6) for key in ("spatial", *net.backbone)}

    def reconstruct(batch):
        feats = {key: list(t.unbind(1)) for key, t in features.items()}
        return net._reconstruct(frames, feats, batch)

    torch.testing.assert_close(reconstruct(2), reconstruct(1))
