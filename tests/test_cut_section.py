import subprocess
from pathlib import Path

import numpy as np
import pytest

from kukkiri import video_io
from kukkiri.video_io import cut_section
from kukkiri.video_io_gpu import _unshown_lead, gpu_readable_source

FPS = 30


def _film(path: Path, *codec: str) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=128x96:rate={FPS}:duration=20", "-f", "lavfi",
         "-i", "aevalsrc=sin(2*PI*t*t*40):d=20", "-c:v", "libx264", "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
         "-bf", "2", "-pix_fmt", "yuv420p", *(codec or ("-c:a", "aac")), str(path)],
        check=True,
    )
    return path


def _packets(path: Path, stream: str) -> list[tuple[float, str]]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0",
         str(path)],
        capture_output=True, text=True, check=True,
    )
    return sorted((float(t), flags) for t, flags in (line.split(",")[:2] for line in out.stdout.split()))


def _frame(path: Path, at: float) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
         "gray", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(out.stdout, np.uint8).astype(np.int16)


def _sound(path: Path, at: float) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-t", "1", "-i", str(path), "-f", "s16le", "-ac", "1", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(out.stdout, np.int16).astype(np.float64)


@pytest.mark.parametrize(("start", "begins"), [(7.0, 6.0), (6.0, 6.0), (0.0, 0.0), (7.5, 6.0)])
def test_copied_from_the_keyframe_before(tmp_path, start, begins):
    src = _film(tmp_path / "in.mp4")
    seen = []
    out, at = cut_section(src, tmp_path / "section.mp4", start, None, progress=seen.append)
    assert at == pytest.approx(begins, abs=1e-3)
    video = _packets(out, "v:0")
    assert len(video) == (20 - begins) * FPS
    assert video[0][0] == pytest.approx(0, abs=1e-3) and "K" in video[0][1]
    assert _unshown_lead(out) == 0 and gpu_readable_source(out, tmp_path, only_check=True) == out
    shown = [t for t, flags in _packets(out, "a:0") if "D" not in flags]
    assert abs(shown[0] - video[0][0]) <= 1 / FPS
    assert seen and seen[-1] == pytest.approx(1, abs=0.05) and seen == sorted(seen)
    assert np.abs(_frame(out, 1.0) - _frame(src, begins + 1.0)).mean() < 2
    a, b = _sound(out, 1.0), _sound(src, begins + 1.0)
    assert np.corrcoef(a[:40000], b[:40000])[0, 1] > 0.99


def test_duration_ends_where_asked(tmp_path):
    src = _film(tmp_path / "in.mp4")
    out, at = cut_section(src, tmp_path / "section.mp4", 7.0, 4.0)
    assert at == pytest.approx(6.0, abs=1e-3)
    video, audio = _packets(out, "v:0"), _packets(out, "a:0")
    assert video[-1][0] + 1 / FPS == pytest.approx(5.0, abs=2 / FPS)
    assert audio[-1][0] == pytest.approx(5.0, abs=0.1)
    assert _unshown_lead(out) == 0


def test_audio_mp4_cannot_hold_is_reencoded_from_the_exact_start(tmp_path):
    src = _film(tmp_path / "in.mkv", "-c:a", "pcm_s16le")
    seen = []
    out, at = cut_section(src, tmp_path / "section.mp4", 7.0, 4.0, progress=seen.append)
    assert at == 7.0
    video = _packets(out, "v:0")
    assert len(video) == 4 * FPS and "K" in video[0][1]
    assert gpu_readable_source(out, tmp_path, only_check=True) == out
    assert seen and seen[-1] == pytest.approx(1, abs=0.05)
    assert np.abs(_frame(out, 1.0) - _frame(src, 8.0)).mean() < 2


def test_reencoded_when_the_copy_would_start_with_frames_it_does_not_show(tmp_path, monkeypatch):
    src = _film(tmp_path / "in.mp4")
    monkeypatch.setattr(video_io, "_keyframe_before", lambda video, t: 5.0)
    out, at = cut_section(src, tmp_path / "section.mp4", 7.0, None)
    assert at == 7.0
    assert len(_packets(out, "v:0")) == 13 * FPS and _unshown_lead(out) == 0


def test_no_keyframe_found_is_reencoded(tmp_path, monkeypatch):
    src = _film(tmp_path / "in.mp4")
    monkeypatch.setattr(video_io, "_keyframe_before", lambda video, t: None)
    out, at = cut_section(src, tmp_path / "section.mp4", 7.0, 2.0)
    assert at == 7.0 and len(_packets(out, "v:0")) == 2 * FPS


def test_copy_holding_frames_before_its_start_is_reencoded(tmp_path, monkeypatch):
    src = tmp_path / "in.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=128x96:rate=25:duration=40", "-f", "lavfi",
         "-i", "sine=duration=40", "-c:v", "libx264", "-bf", "3", "-g", "250", "-pix_fmt", "yuv420p", "-c:a", "aac",
         str(src)],
        check=True,
    )
    monkeypatch.setattr(video_io, "_keyframe_before", lambda video, t: 20.023)
    out, at = cut_section(src, tmp_path / "section.mp4", 25.0, None)
    assert at == 25.0 and video_io._all_frames_read(out)
    assert abs(len(_packets(out, "v:0")) - 15 * 25) <= 1
    assert np.abs(_frame(out, 1.0) - _frame(src, 26.0)).mean() < 2


def test_only_mp4_is_copied(tmp_path):
    src = _film(tmp_path / "in.mp4")
    mkv = tmp_path / "in.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c", "copy", str(mkv)], check=True)
    assert video_io._keyframe_before(src, 7.0) == pytest.approx(6.0, abs=1e-3)
    assert video_io._keyframe_before(mkv, 7.0) is None
    seen = []
    out, at = cut_section(mkv, tmp_path / "section.mp4", 7.0, 4.0, progress=seen.append)
    assert at == 7.0 and len(_packets(out, "v:0")) == 4 * FPS
    assert seen and seen[-1] == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("failure", ["copy", "probe", "packets"])
def test_bad_section_is_not_retried_with_a_video_encoder(tmp_path, monkeypatch, failure):
    from kukkiri import video_io_gpu
    from kukkiri.errors import FFmpegError

    calls = []

    def copy(cmd, length, progress):
        calls.append(cmd)
        if failure == "copy":
            raise FFmpegError("corrupt input packet")

    def check(out, *args, **kwargs):
        if failure == "probe":
            raise FFmpegError("unreadable section")
        return out

    monkeypatch.setattr(video_io, "probe", lambda src: {"duration": 30})
    monkeypatch.setattr(video_io, "_keyframe_before", lambda *a: 0)
    monkeypatch.setattr(video_io, "_run_progress", copy)
    monkeypatch.setattr(video_io_gpu, "gpu_readable_source", check)
    monkeypatch.setattr(video_io, "_all_frames_read", lambda out, **kw: failure != "packets")
    with pytest.raises(FFmpegError):
        cut_section(tmp_path / "input.mp4", tmp_path / "section.mp4", 1, 10)
    assert len(calls) == 1 and "-xerror" in calls[0] and "copy" in calls[0]
