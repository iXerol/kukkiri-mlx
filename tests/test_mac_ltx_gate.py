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


@pytest.mark.parametrize("gb", [32, 48, 63.9])
def test_a_mac_under_64_gb_is_refused(monkeypatch, capsys, gb):
    code, err = _run(monkeypatch, capsys, gb)
    assert code == 1 and "needs 64 GB" in err and "kiyo-v4" in err


@pytest.mark.parametrize("gb", [64, 96, None, -1e-6])
def test_a_64_gb_mac_passes_with_the_experimental_note(monkeypatch, capsys, gb):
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
    assert ran == [96]


def test_mps_rejects_vr_before_downloading(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, 64, vr="sbs")
    assert code == 1 and "VR requires" in err


def test_mps_uses_the_combined_vae(monkeypatch, tmp_path):
    from kukkiri import weights

    monkeypatch.setattr(weights.sys, "platform", "darwin")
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
