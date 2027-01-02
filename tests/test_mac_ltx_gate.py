from types import SimpleNamespace

import pytest

from kukkiri import cli
from kukkiri.device import Device


class _Past(Exception):
    pass


def _run(monkeypatch, capsys, gb, full_frame=False, vr=None):
    monkeypatch.setattr(cli, "pick", lambda: Device.MPS)
    monkeypatch.setattr(cli, "_ram_gb", lambda: gb)

    def past(args):
        raise _Past

    monkeypatch.setattr(cli, "_live_problem", past)
    args = SimpleNamespace(model="kiyo-ltx-v1.2", vr=vr, ltx_backend="mps", full_frame=full_frame)
    try:
        code = cli._restore(args)
    except _Past:
        code = "past"
    return code, capsys.readouterr().err


@pytest.mark.parametrize("gb", [16, 24, 32, 35.9])
def test_a_mac_under_36_gb_is_refused(monkeypatch, capsys, gb):
    code, err = _run(monkeypatch, capsys, gb)
    assert code == 1 and "needs 36 GB" in err and "kiyo-v4" in err


@pytest.mark.parametrize("gb", [36, 48, 64, 96, None, -1e-6])
def test_a_36_gb_mac_passes_with_the_experimental_note(monkeypatch, capsys, gb):
    code, err = _run(monkeypatch, capsys, gb)
    assert code == "past" and "experimental" in err


def test_full_frame_is_refused_on_a_mac(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, 96, full_frame=True)
    assert code == 1 and "--full-frame" in err


def test_a_mac_skips_the_warm_up_clips():
    import torch

    from kukkiri.ltx import LtxRestorer

    ltx = LtxRestorer.__new__(LtxRestorer)
    ran = []
    ltx._warm_clips = lambda n: ran.append(n)
    ltx.device = torch.device("mps")
    ltx.warm(96)
    assert ran == []
    ltx.device, ltx.compiled = torch.device("cpu"), False
    ltx.warm(96)
    assert ran == []
    ltx.compiled = True
    ltx.warm(96)
    assert ran == [96]


def test_mps_rejects_vr_before_downloading(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, 64, vr="sbs")
    assert code == 1 and "VR requires" in err


def test_mps_uses_the_combined_vae(monkeypatch, tmp_path):
    from kukkiri import weights

    monkeypatch.setattr(weights.sys, "platform", "darwin")
    monkeypatch.delenv("KUKKIRI_MLX_DIR", raising=False)
    version = "ltx-v1.2"
    for local, _, _ in weights.files(version, ltx_backend="mps").values():
        path = weights.place(tmp_path, version, local)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert "ltx" not in weights.missing(tmp_path, version, ltx_backend="mps")
    assert "ltx" in weights.missing(tmp_path, version)


def test_mps_routes_to_the_pytorch_loader(monkeypatch, tmp_path):
    from unittest.mock import patch
    from kukkiri import remaster

    monkeypatch.setattr(remaster.device, "pick", lambda: Device.MPS)
    cfg = remaster.RemasterConfig(ltx=True, version="ltx-v1.2", ltx_backend="mps")
    (tmp_path / "detector.pth").touch()
    with patch("kukkiri.ltx.LtxRestorer") as model, patch("kukkiri.detector.CensorDetector"), \
            patch("kukkiri.restorer.VideoRestorer"), patch("kukkiri.weights.detector_checkpoint"), \
            patch("kukkiri.weights.restorer_weights"):
        _, restorer = remaster._build_models(tmp_path, cfg, 0.2, 1)
    assert restorer.ltx is model.return_value
    assert model.call_args.args[1] == "mps"
    assert model.call_args.kwargs["resident_blocks"] is None
    assert not model.call_args.kwargs["compile"]


def _int8_layer(device="cpu"):
    import torch

    from kukkiri import ltx

    g = torch.Generator().manual_seed(1)
    lin = ltx.Int8Linear(64, 32, True)
    lin.weight = torch.randint(-127, 128, (32, 64), generator=g, dtype=torch.int8)
    lin.weight_scale = torch.rand(32, generator=g) * 0.01
    lin.bias.data = torch.randn(32, generator=g).bfloat16()
    return lin.to(device), (torch.randn(2, 135, 64, generator=g) * 5).bfloat16().to(device)


def test_the_mac_product_is_the_dequantized_weights_product():
    import torch

    lin, x = _int8_layer()
    rows = x.reshape(-1, 64).float()
    mac = torch._weight_int8pack_mm(rows, lin.weight, lin.weight_scale)
    assert torch.allclose(mac, rows @ (lin.weight.float() * lin.weight_scale[:, None]).t(), rtol=1e-4, atol=1e-4)


def test_an_int8_layer_on_an_apple_gpu_keeps_its_weights_and_matches_the_cpu():
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    lin, x = _int8_layer("mps")
    y = lin(x)
    want = x.float().cpu() @ (lin.weight.float() * lin.weight_scale[:, None]).t().cpu() + lin.bias.float().cpu()
    assert lin.weight.dtype == torch.int8 and y.shape == (2, 135, 32) and y.dtype == x.dtype
    assert (y.float().cpu() - want).norm() / want.norm() < 0.02


def test_without_warm_up_clips_the_first_clip_is_outside_the_gpu_time_share(monkeypatch):
    import torch

    from kukkiri import limits
    from kukkiri.ltx import LtxRestorer

    ltx = LtxRestorer.__new__(LtxRestorer)
    ltx.device, ltx.compiled = torch.device("cpu"), False
    ltx._restore_canvas = lambda crops, lead=None: "restored"
    begun = []
    monkeypatch.setattr(limits, "begin", lambda: begun.append(1) or "token")
    monkeypatch.setattr(limits, "end", lambda token: None)
    ltx.warm(96)
    assert ltx.restore_canvas(None) == "restored" and begun == []
    assert ltx.restore_canvas(None) == "restored" and begun == [1]
