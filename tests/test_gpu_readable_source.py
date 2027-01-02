import json
import subprocess
from pathlib import Path

import pytest

from kukkiri import video_io_gpu
from kukkiri.video_io_gpu import gpu_readable_source


def _format(path: Path) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=format_name", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)["format"]["format_name"]


def _clip(path: Path, pix_fmt: str = "yuv420p", codec: str = "libx264") -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=2", "-c:v",
         codec, "-pix_fmt", pix_fmt, str(path)],
        check=True,
    )
    return path


def _audio_codecs(path: Path) -> list[str]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
         str(path)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.split()


def _two_audio_mkv(path: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=2", "-f", "lavfi",
         "-i", "sine=duration=2", "-f", "lavfi", "-i", "sine=f=880:duration=2", "-map", "0", "-map", "1", "-map", "2",
         "-c:v", "libx264", "-c:a:0", "aac", "-c:a:1", "flac", str(path)],
        check=True,
    )
    return path


def test_mp4_is_read_as_is(tmp_path):
    src = _clip(tmp_path / "in.mp4")
    assert gpu_readable_source(src, tmp_path) == src


@pytest.mark.parametrize("pix_fmt", ["yuv420p10le", "yuv422p", "yuv444p"])
def test_h264_beyond_8bit_420_is_reencoded(tmp_path, pix_fmt):
    out = gpu_readable_source(_clip(tmp_path / "in.mp4", pix_fmt), tmp_path)
    pix = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt", "-of", "csv=p=0",
         str(out)],
        capture_output=True, text=True, check=True,
    )
    assert out.name == "source_readable.mp4" and pix.stdout.strip() == "yuv420p"


def test_full_range_420_is_read_as_is(tmp_path):
    src = _clip(tmp_path / "in.mp4", "yuvj420p")
    assert gpu_readable_source(src, tmp_path) == src


def test_10bit_hevc_is_read_as_is(tmp_path):
    src = _clip(tmp_path / "in.mp4", "yuv420p10le", "libx265")
    assert gpu_readable_source(src, tmp_path) == src


def test_h264_mkv_is_remuxed_to_mp4(tmp_path):
    out = gpu_readable_source(_clip(tmp_path / "in.mkv"), tmp_path)
    assert out.name == "source_readable.mp4" and "mp4" in _format(out).split(",")


def test_mkv_remux_keeps_every_audio_track(tmp_path):
    assert _audio_codecs(gpu_readable_source(_two_audio_mkv(tmp_path / "two_audio.mkv"), tmp_path)) == ["aac", "aac"]


def test_ffprobe_errors_stop_before_conversion(tmp_path, monkeypatch):
    from kukkiri.errors import FFmpegError

    result = subprocess.CompletedProcess([], 0, stdout="{}", stderr="invalid header")
    monkeypatch.setattr(video_io_gpu.subprocess, "run", lambda *a, **kw: result)
    with pytest.raises(FFmpegError, match="invalid header"):
        gpu_readable_source(tmp_path / "bad.mp4", tmp_path)


def _probe_result(stdout: str):
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


@pytest.mark.parametrize(
    "stdout, expected",
    [
        ('{"streams": [{"nb_read_packets": "120", "nb_read_frames": "60"}]}', True),
        ('{"streams": [{"nb_read_packets": "60", "nb_read_frames": "60"}]}', False),
        ('{"streams": [{"nb_read_packets": "120", "nb_read_frames": "0"}]}', True),
        ('{"streams": [{}]}', False),
        ('{"streams": []}', False),
        ("", False),
    ],
)
def test_field_coded(monkeypatch, stdout, expected):
    monkeypatch.setattr(video_io_gpu.subprocess, "run", lambda *a, **k: _probe_result(stdout))
    assert video_io_gpu._field_coded(Path("in.ts")) is expected


def test_field_coded_probe_timeout_counts_as_frame_coded(monkeypatch):
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=30)

    monkeypatch.setattr(video_io_gpu.subprocess, "run", hang)
    assert video_io_gpu._field_coded(Path("in.ts")) is False


def test_field_coded_h264_is_reencoded(tmp_path, monkeypatch):
    monkeypatch.setattr(video_io_gpu, "_field_coded", lambda video: True)
    assert gpu_readable_source(_clip(tmp_path / "in.mp4"), tmp_path).name == "source_readable.mp4"


def test_field_coding_is_only_checked_for_h264(tmp_path, monkeypatch):
    monkeypatch.setattr(video_io_gpu, "_field_coded", lambda video: pytest.fail("probed a non-h264 source"))
    src = _clip(tmp_path / "in.mp4", "yuv420p", "libx265")
    assert gpu_readable_source(src, tmp_path) == src


def test_rocm_reads_any_container_as_is(tmp_path, monkeypatch):
    from kukkiri import device

    monkeypatch.setattr(device, "rocm", lambda: True)
    src = _clip(tmp_path / "in.mkv")
    assert gpu_readable_source(src, tmp_path) == src


def test_rocm_still_converts_field_coded_h264(tmp_path, monkeypatch):
    from kukkiri import device

    monkeypatch.setattr(device, "rocm", lambda: True)
    monkeypatch.setattr(video_io_gpu, "_field_coded", lambda video: True)
    assert gpu_readable_source(_clip(tmp_path / "in.mkv"), tmp_path).name == "source_readable.mp4"


def _cut(tmp_path, at: str, gop: int = 60) -> Path:
    src = tmp_path / "long.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=6", "-f", "lavfi",
                    "-i", "sine=duration=6", "-c:v", "libx264", "-g", str(gop), "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
                   check=True)
    cut = tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", at, "-i", str(src), "-c", "copy", str(cut)], check=True)
    return cut


def _frames(path: Path, *options) -> int:
    from kukkiri.video_io import frame_rate_mode

    out = subprocess.run(["ffmpeg", "-v", "error", *options, "-i", str(path), "-map", "0:v:0", "-vf", "format=gray",
                          *frame_rate_mode("ffmpeg", "passthrough"), "-f", "rawvideo", "-"], capture_output=True,
                         check=True).stdout
    return len(out) // (64 * 64)


def test_a_cut_made_without_re_encoding_is_converted_first(tmp_path, caplog):
    cut = _cut(tmp_path, "2.5")
    assert video_io_gpu._unshown_lead(cut) == 15 and video_io_gpu._unshown_lead(tmp_path / "long.mp4") == 0
    shown = _frames(cut)
    assert _frames(cut, "-ignore_editlist", "1") == shown + 15
    with caplog.at_level("WARNING"):
        out = gpu_readable_source(cut, tmp_path)
    assert out != cut and "starts with 15 frames it does not show" in caplog.text
    assert video_io_gpu._unshown_lead(out) == 0 and _frames(out) == _frames(out, "-ignore_editlist", "1") == shown
    assert _audio_codecs(out) == ["aac"]
    assert gpu_readable_source(tmp_path / "long.mp4", tmp_path) == tmp_path / "long.mp4"


def test_a_single_unshown_frame_is_read_as_is(tmp_path, monkeypatch):
    from kukkiri import device

    monkeypatch.setattr(device, "nv_video", lambda: False)
    monkeypatch.setattr(device, "rocm", lambda: False)
    src = _clip(tmp_path / "in.mp4")
    monkeypatch.setattr(video_io_gpu, "_unshown_lead", lambda video: 1)
    assert gpu_readable_source(src, tmp_path) == src
    monkeypatch.setattr(video_io_gpu, "_unshown_lead", lambda video: 2)
    assert gpu_readable_source(src, tmp_path) != src


def test_rocm_also_converts_a_cut_made_without_re_encoding_first(tmp_path, monkeypatch, caplog):
    from kukkiri import device

    monkeypatch.setattr(device, "rocm", lambda: True)
    cut = _cut(tmp_path, "2.5")
    shown = _frames(cut)
    with caplog.at_level("WARNING"):
        out = gpu_readable_source(cut, tmp_path)
    assert out != cut and "starts with 15 frames it does not show" in caplog.text
    assert video_io_gpu._unshown_lead(out) == 0 and _frames(out) == shown and _audio_codecs(out) == ["aac"]
    assert gpu_readable_source(tmp_path / "long.mp4", tmp_path) == tmp_path / "long.mp4"
    src = _clip(tmp_path / "in.mp4")
    monkeypatch.setattr(video_io_gpu, "_unshown_lead", lambda video: 1)
    assert gpu_readable_source(src, tmp_path) == src


def test_only_the_start_of_the_file_is_looked_at(tmp_path, monkeypatch):
    cut = _cut(tmp_path, "4.5", gop=150)
    monkeypatch.setattr(video_io_gpu, "LEAD_PACKETS", 20)
    assert video_io_gpu._unshown_lead(cut) == 20


def test_audio_only_source_stops_before_conversion(tmp_path):
    from kukkiri.errors import FFmpegError
    from kukkiri.video_io import probe

    src = tmp_path / "audio.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.1", str(src)], check=True)
    with pytest.raises(FFmpegError, match="no usable video"):
        probe(src)
    with pytest.raises(FFmpegError, match="no usable video"):
        gpu_readable_source(src, tmp_path)
    assert not (tmp_path / "source_readable.mp4").exists()


def test_conversion_stops_on_damaged_packets(tmp_path, monkeypatch):
    from kukkiri import device
    from kukkiri.errors import FFmpegError

    monkeypatch.setattr(device, "nv_video", lambda: False)
    src = tmp_path / "damaged.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=4", "-pix_fmt", "yuv444p",
                    "-c:v", "libx264", "-bf", "0", "-g", "25", str(src)], check=True)
    packets = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "packet=pos,size",
                                                 "-of", "json", str(src)]))["packets"]
    with src.open("r+b") as f:
        for packet in packets[50:66]:
            f.seek(int(packet["pos"]))
            f.write(bytes(int(packet["size"])))
    with pytest.raises(FFmpegError, match="could not make"):
        gpu_readable_source(src, tmp_path)
    assert not (tmp_path / "source_readable.mp4").exists()


def test_nvenc_failure_does_not_retry_on_cpu(tmp_path, monkeypatch):
    from kukkiri import device
    from kukkiri.errors import FFmpegError

    src = _clip(tmp_path / "in.mp4", "yuv444p")
    calls = []
    real_run = subprocess.run
    monkeypatch.setattr(device, "nv_video", lambda: True)

    def fail(cmd, **kwargs):
        if "-i" not in cmd or str(src) not in cmd:
            return real_run(cmd, **kwargs)
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, stderr="decode error")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(FFmpegError, match="decode error"):
        gpu_readable_source(src, tmp_path)
    assert len(calls) == 1 and "h264_nvenc" in calls[0]


def test_conversion_preserves_irregular_timestamps_and_both_frame_plans(tmp_path, monkeypatch):
    from kukkiri import device
    from kukkiri.remaster import RemasterConfig, frame_schedule
    from kukkiri.video_io import packet_times, probe

    monkeypatch.setattr(device, "nv_video", lambda: False)
    src = tmp_path / "vfr.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=60:d=1",
                    "-vf", "format=yuv444p,settb=1/1000,setpts='if(lt(N,30),40*N,1200+20*(N-30))+round(3*sin(N))'",
                    "-enc_time_base", "1/1000", "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0",
                    "-video_track_timescale", "1000", str(src)], check=True)
    out = gpu_readable_source(src, tmp_path)
    assert out != src and packet_times(out) == packet_times(src)
    for limit in (0, 30):
        cfg = RemasterConfig(max_fps=limit)
        assert frame_schedule(out, probe(out), cfg, src) == frame_schedule(src, probe(src), cfg)


def test_single_hidden_picture_is_excluded_from_the_schedule(tmp_path, monkeypatch):
    from kukkiri import device
    from kukkiri.remaster import RemasterConfig, frame_schedule
    from kukkiri.video_io import probe

    src, cut = tmp_path / "orig.mp4", tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=25:d=4",
                    "-c:v", "libx264", "-bf", "0", "-g", "25", str(src)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.04", "-i", str(src), "-t", "2", "-c", "copy", str(cut)], check=True)
    assert probe(cut)["nb_frames"] == 51
    timing, repeats, _ = frame_schedule(cut, probe(cut), RemasterConfig())
    assert timing["frames"] == _frames(cut) == 50 and repeats is None
    monkeypatch.setattr(device, "rocm", lambda: False)
    monkeypatch.setattr(device, "nv_video", lambda: True)
    assert gpu_readable_source(cut, tmp_path, only_check=True) is None


@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv444p"])
@pytest.mark.parametrize("container, source_rate", [("ts", 50), ("mkv", 60)])
def test_conversion_keeps_source_schedule(tmp_path, monkeypatch, pix_fmt, container, source_rate):
    from kukkiri import device
    from kukkiri.remaster import RemasterConfig, frame_schedule
    from kukkiri.video_io import packet_times, probe

    monkeypatch.setattr(device, "rocm", lambda: False)
    monkeypatch.setattr(device, "nv_video", lambda: False)
    src = tmp_path / f"irregular.{container}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=256x192:r=60:d=1",
                    "-vf", "settb=1/1000,setpts='if(lt(N,30),40*N,1200+20*(N-30))+round(3*sin(N))'",
                    "-enc_time_base", "1/1000", "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0",
                    "-pix_fmt", pix_fmt, str(src)], check=True)
    out = gpu_readable_source(src, tmp_path)
    assert out != src and len(packet_times(out)) == 60
    for cap in (0, 30):
        cfg = RemasterConfig(max_fps=cap)
        expected = frame_schedule(src, probe(src), cfg)
        if cap:
            assert expected[0]["fps"] == cap
        else:
            assert expected[1] is None and len(expected[2].durations) == 60
        assert frame_schedule(out, probe(out), cfg, src) == expected


def test_apple_direct_decode_keeps_high_chroma_and_edit_lists(tmp_path):
    for src in (_clip(tmp_path / "444.mp4", "yuv444p"), _cut(tmp_path, "1.2", gop=90)):
        assert gpu_readable_source(src, tmp_path, apple=True) == src
    assert not (tmp_path / "source_readable.mp4").exists()


def test_apple_audio_conversion_preserves_video_packets(tmp_path):
    src = tmp_path / "input.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=128x96:duration=1",
                    "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "libx264", "-pix_fmt", "yuv444p",
                    "-c:a", "flac", str(src)], check=True)
    out = gpu_readable_source(src, tmp_path, apple=True)

    def hashes(path):
        return subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "packet=data_hash", "-show_data_hash", "sha256", "-of", "csv=p=0", str(path)])

    assert _audio_codecs(out) == ["aac"]
    assert hashes(out) == hashes(src)
