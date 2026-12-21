import json
from types import SimpleNamespace

import pytest
import torch

from kukkiri import cli, estimate

GPU = "Some GPU"


@pytest.fixture(autouse=True)
def speeds(tmp_path, monkeypatch):
    monkeypatch.setattr(estimate, "speeds_path", lambda: tmp_path / "kukkiri" / "speeds.json")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_defaults_until_a_restore_was_measured():
    setup_s, frame_s = estimate.DEFAULTS["ltx staged"]
    assert estimate.estimate("kiyo-ltx-v1.1", True, GPU, 1000) == {"seconds": setup_s + 1000 * frame_s, "measured": False}
    assert estimate.estimate("kiyo-v4", False, GPU, 0) == {"seconds": estimate.DEFAULTS["kiyo"][0], "measured": False}


def test_measured_speeds_are_per_model_mode_and_gpu():
    for frame_s in (9.0, 0.1, 0.3, 0.2, 0.1, 0.2):
        estimate.record("kiyo-v4", False, GPU, 20.0, frame_s)
    assert estimate.estimate("kiyo-v4", False, GPU, 100) == {"seconds": 20.0 + 100 * 0.2, "measured": True}
    assert not estimate.estimate("kiyo-v4", False, "Another GPU", 100)["measured"]
    assert not estimate.estimate("kiyo-v4", True, GPU, 100)["measured"]


def test_the_command_counts_the_frames_restored(monkeypatch, capsys):
    info = {"fps": 60.0, "nb_frames": 1200, "video_duration": 20.0, "duration": 20.0, "width": 1920, "height": 1080}
    monkeypatch.setattr("kukkiri.video_io.probe", lambda src: info)
    estimate.record("kiyo-ltx-v1.1", False, "none", 10.0, 0.5)
    assert cli._estimate(SimpleNamespace(input="a.mp4", model="kiyo-ltx-v1.1")) == 0
    assert json.loads(capsys.readouterr().out) == {"seconds": 10.0 + 600 * 0.5, "measured": True}


def test_a_file_without_a_frame_count_goes_by_its_length(monkeypatch, capsys):
    info = {"fps": 30.0, "nb_frames": 0, "video_duration": 20.0, "duration": 20.0, "width": 1920, "height": 1080}
    monkeypatch.setattr("kukkiri.video_io.probe", lambda src: info)
    estimate.record("kiyo-v4", False, "none", 10.0, 0.5)
    assert cli._estimate(SimpleNamespace(input="a.mkv", model=None)) == 0
    assert json.loads(capsys.readouterr().out) == {"seconds": 10.0 + 600 * 0.5, "measured": True}


def test_variable_rate_without_declared_count_uses_the_visible_pictures(monkeypatch, capsys):
    from kukkiri.video_io import _PacketTiming

    info = {"fps": 60.0, "nb_frames": 0, "time_base": "1/60", "video_duration": 20.0, "duration": 20.0, "width": 1920, "height": 1080}
    pts = tuple(i / 60 for i in range(600)) + tuple(10 + i / 30 for i in range(300))
    monkeypatch.setattr("kukkiri.video_io.probe", lambda src: info)
    packets = _PacketTiming(pts, 0, len(pts), tuple(round(t * 60) for t in pts), 2)
    monkeypatch.setattr("kukkiri.video_io._packet_timing", lambda src: packets)
    estimate.record("kiyo-ltx-v1.1", False, "none", 10.0, 0.5)
    assert cli._estimate(SimpleNamespace(input="a.mkv", model="kiyo-ltx-v1.1")) == 0
    assert json.loads(capsys.readouterr().out) == {"seconds": 10.0 + 600 * 0.5, "measured": True}
