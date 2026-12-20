import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from kukkiri.add_mosaic import add_mosaic
from kukkiri.errors import FFmpegError, SourceTruncated
from kukkiri.video_io import frame_rate_mode, probe, upright
from kukkiri.video_io_sw import FfmpegFrameStore

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


class Nothing:
    def detect_frames(self, frames, batch_size=0):
        return [[] for _ in frames]


def make(path, *video, audio=("-c:a", "aac"), size="320x240", seconds=2):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=25:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", "-pix_fmt", "yuv420p", *video, *audio, str(path)], check=True)
    return path


def seconds(path, stream="v"):
    return float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=duration", "-of", "csv=p=0",
                                 str(path)], capture_output=True, text=True).stdout.strip())


def test_a_turned_video_comes_out_upright(tmp_path):
    src = make(tmp_path / "a.mp4")
    turned = tmp_path / "turned.mp4"
    new = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-display_rotation", "90", "-i", str(src), "-c", "copy", str(turned)]).returncode
    if new:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-c", "copy", "-metadata:s:v", "rotate=90", str(turned)], check=True)
    assert upright(turned)[:2] == (240, 320)
    assert add_mosaic(turned, tmp_path / "o.mp4", Nothing()) == (0, 50)
    info = probe(tmp_path / "o.mp4")
    assert (info["width"], info["height"]) == (240, 320)


def test_odd_sizes_and_pcm_audio(tmp_path):
    src = make(tmp_path / "odd.mkv", "-vf", "format=yuv444p,crop=319:239", "-pix_fmt", "yuv444p", "-c:v", "libx264", audio=("-c:a", "pcm_s16le"))
    assert add_mosaic(src, tmp_path / "o.mp4", Nothing()) == (0, 50)
    info = probe(tmp_path / "o.mp4")
    assert (info["width"], info["height"], info["nb_frames"]) == (320, 240, 50)
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                            str(tmp_path / "o.mp4")], capture_output=True, text=True).stdout.strip()
    assert codec == "aac"


def test_shorter_audio_does_not_cut_the_video(tmp_path):
    a = make(tmp_path / "a.mp4")
    src = tmp_path / "short.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(a), "-f", "lavfi", "-i", "sine=duration=1", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", str(src)], check=True)
    add_mosaic(src, tmp_path / "o.mp4", Nothing())
    assert probe(tmp_path / "o.mp4")["nb_frames"] == 50


def test_variable_frame_rate_keeps_its_length(tmp_path):
    src = make(tmp_path / "vfr.mp4", "-vf", "select='not(between(mod(n,20),5,9))'", *frame_rate_mode("ffmpeg", "passthrough"), seconds=4)
    n = add_mosaic(src, tmp_path / "o.mp4", Nothing())[1]
    assert 0 <= seconds(tmp_path / "o.mp4") - seconds(src) < 3 / 18 and n == probe(tmp_path / "o.mp4")["nb_frames"]


def test_an_encoder_that_cannot_write_says_why(tmp_path):
    src = make(tmp_path / "a.mp4")
    with pytest.raises(FFmpegError, match="could not write"):
        add_mosaic(src, tmp_path / "no" / "such" / "o.mp4", Nothing())


def test_unreadable_and_cut_files_raise(tmp_path):
    src = make(tmp_path / "a.mp4", "-g", "10", seconds=6)
    d = bytearray(src.read_bytes())
    i = d.find(b"mdat")
    d[i + 2000:i + 2000 + (len(d) - i) // 2] = bytes((len(d) - i) // 2)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(d)
    got = 0
    try:
        got = sum(len(b) for b in FfmpegFrameStore(bad).iter_batches())
        assert got == probe(bad)["nb_frames"]
    except (SourceTruncated, FFmpegError):
        pass
    s = FfmpegFrameStore(src)
    s.ffmpeg = "false"
    with pytest.raises(FFmpegError):
        list(s.iter_batches())


def test_a_last_frame_the_container_cannot_deliver_is_not_a_damaged_source(tmp_path):
    src = make(tmp_path / "a.mp4", "-c:v", "libx264", "-g", "10", "-movflags", "+faststart", audio=("-an",))
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(src.read_bytes()[:-300])
    assert probe(cut)["nb_frames"] == 50
    assert sum(len(b) for b in FfmpegFrameStore(cut).iter_batches()) == 49


@pytest.mark.parametrize("short", [200, 700, 1200])
@pytest.mark.parametrize("seconds", [1, 2.4, 9, 14])
def test_a_video_cut_a_little_short_is_not_a_damaged_source(tmp_path, short, seconds):
    src = make(tmp_path / "a.mp4", "-c:v", "libx264", "-bf", "3", "-movflags", "+faststart", audio=("-an",), seconds=seconds)
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(src.read_bytes()[:-short])
    n = probe(cut)["nb_frames"]
    assert n == round(seconds * 25)
    assert n - 2 <= sum(len(b) for b in FfmpegFrameStore(cut).iter_batches()) < n


def test_a_clipped_tail_does_not_trigger_another_decode(tmp_path, monkeypatch):
    src = make(tmp_path / "a.mp4", "-c:v", "libx264", "-g", "10", "-movflags", "+faststart", audio=("-an",))
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(src.read_bytes()[:-300])
    run = subprocess.run

    def no_part(cmd, *args, **kw):
        assert "-read_intervals" not in cmd and not any(str(arg).startswith("frame=") for arg in cmd)
        return run(cmd, *args, **kw)

    monkeypatch.setattr(subprocess, "run", no_part)
    assert sum(len(b) for b in FfmpegFrameStore(cut).iter_batches()) == 49


@pytest.mark.parametrize("seconds, lost", [(1, (12, 13)), (2, (24, 25)), (2.4, (28, 29)), (1, (19, 21)), (2, (42, 43))])
def test_frames_lost_before_the_end_are_a_damaged_source(tmp_path, seconds, lost):
    src = make(tmp_path / "a.mp4", "-c:v", "libx264", "-g", "10", "-bf", "0", "-movflags", "+faststart", audio=("-an",),
               seconds=seconds)
    packets = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pos,size", "-of",
                              "json", str(src)], capture_output=True, text=True, check=True).stdout
    packets = [(int(p["pos"]), int(p["size"])) for p in json.loads(packets)["packets"]]
    n = round(seconds * 25)
    assert len(packets) == n
    d = bytearray(src.read_bytes())
    for i in lost:
        pos, size = packets[i]
        d[pos:pos + size] = b"\xff" * size
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(d)
    with pytest.raises(SourceTruncated) as e:
        list(FfmpegFrameStore(bad).iter_batches())
    # Stop at the first damaged packet instead of decoding past the gap.
    assert (e.value.decoded, e.value.expected) == (lost[0], n)


def run(env, *args):
    return subprocess.run([sys.executable, "-m", "kukkiri", *args], capture_output=True, text=True, env={**os.environ, **env})


def test_messages_instead_of_tracebacks(tmp_path):
    r = run({"KUKKIRI_DEVICE": "cuda:0"}, "check")
    assert r.returncode == 1 and "KUKKIRI_DEVICE" in r.stderr and "Traceback" not in r.stderr
    assert run({"KUKKIRI_DEVICE": "cuda:0"}, "--help").returncode == 0


def test_a_missing_ffmpeg_is_named(monkeypatch, capsys):
    from kukkiri import cli

    def gone(args):
        raise FileNotFoundError(2, "No such file or directory", "ffprobe")

    monkeypatch.setattr(cli, "_restore", gone)
    with pytest.raises(SystemExit) as e:
        cli.main(["restore", "x.mp4"])
    assert e.value.code == 1 and "ffprobe was not found" in capsys.readouterr().err


def test_the_muxer_says_why_it_ended(tmp_path):
    from kukkiri.mux import LiveMuxer

    m = LiveMuxer(tmp_path / "nothing.mp4", tmp_path / "o.mp4", 25.0, 1.0)
    assert m.failure() is None
    m.stdin.close()
    for _ in range(200):
        if m.failure():
            break
        time.sleep(0.1)
    assert "mux failed" in m.failure()


def test_gpu_and_memory_failures_are_explained_in_plain_words():
    import torch

    from kukkiri.cli import _explain

    assert "GPU ran out of memory" in _explain(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20 MiB"))
    worker = RuntimeError("the GPU failed (exit 1): ... kukkiri.streaming.StreamStalled: restore stalled: no frame ...")
    assert "stopped making progress" in _explain(worker)
    assert "0xC0000005" in _explain(RuntimeError("the GPU failed (exit 3221225477): rf-detr warnings"))
    assert _explain(ValueError("something else")) is None


def test_metal_interactivity_failure_has_its_own_explanation():
    from kukkiri.cli import _explain

    error = RuntimeError("[METAL] Command buffer execution failed: Impacting Interactivity "
                         "(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity).")
    message = _explain(error)
    assert "macOS interrupted GPU processing" in message
    assert "Try again after other GPU-intensive tasks have finished" in message
    assert _explain(RuntimeError("[METAL] Command buffer execution failed: Page Fault")) is None


def test_health_lines_are_never_read_as_progress(capsys):
    import pytest

    pytest.importorskip("PySide6")
    from kukkiri import health
    from kukkiri.gui import _PROGRESS_RE

    health.ltx_seconds[:] = [2.0, 4.0]
    health.report("frame 10 of 100, 3.0 fps since the last line")
    out = capsys.readouterr().err
    line = next(x for x in out.splitlines() if x.startswith("health:"))
    assert out.startswith("\n") and not _PROGRESS_RE.match(line) and line.isascii()
    assert "LTX clips 2, 3.0 s each, slowest 4.0 s" in line and not health.ltx_seconds


def test_whole_json_lines_from_many_threads(capsys):
    import json
    import threading

    from kukkiri import health

    ts = [threading.Thread(target=lambda k=k: [health.write_json({"part": k, "done": j}) for j in range(200)]) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1600 and all(isinstance(json.loads(x), dict) for x in lines)


def test_low_vram_kiyo_ltx_keeps_only_the_batch_1_engines(monkeypatch):
    from kukkiri.restorer import step_batches

    monkeypatch.delenv("KUKKIRI_PRIMARY_BATCH", raising=False)
    assert step_batches() == (1, 2, 4, 6, 8)
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "1")
    assert step_batches() == (1,)
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "4")
    assert step_batches() == (1, 2, 4)


def test_pinning_stops_at_the_budget(monkeypatch):
    import torch

    from kukkiri import health, ltx

    monkeypatch.setattr(ltx, "_PIN", [3 << 20])
    monkeypatch.setitem(health.pinned, "bytes", 0)
    monkeypatch.setitem(health.pinned, "refused", False)
    park = ltx._HostPark()
    a = park(torch.zeros(2 << 20, dtype=torch.uint8))
    b = park(torch.zeros(2 << 20, dtype=torch.uint8))
    assert not b.is_pinned() and health.pinned["refused"]
    if torch.cuda.is_available():
        assert a.is_pinned()


def test_each_run_keeps_a_log_file_and_old_ones_are_pruned(tmp_path, monkeypatch):
    import sys

    from kukkiri import health

    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(health, "KEEP_LOGS", 3)
    for i in range(5):
        (tmp_path / f"kukkiri-2000010{i}-000000-1.log").write_text("old")
    real = sys.stderr
    try:
        path = health.start_log_file("restore x.mp4")
        print("\rremaster:  1.0%", end="", file=sys.stderr)
        print("\nfailed: something", file=sys.stderr)
        sys.stderr.flush()
    finally:
        sys.stderr = real
        health.log_file[0] = None
    text = path.read_text()
    assert "log file:" in text and "remaster:  1.0%" in text and "failed: something" in text
    assert len(list(tmp_path.glob("kukkiri-*.log"))) == 3 and path.exists()


def test_the_heartbeat_says_when_nothing_moves(monkeypatch, capsys):
    import time

    from kukkiri import health

    monkeypatch.setenv("KUKKIRI_HEALTH_S", "0.2")
    monkeypatch.setattr(health, "_beat", [])
    monkeypatch.setattr(health, "_stop", __import__("threading").Event())
    health.set_progress("loading kiyo's GPU engines (the first run builds them)")
    health.start_heartbeat()
    time.sleep(0.7)
    health._stop.set()
    err = capsys.readouterr().err
    assert "health: loading kiyo's GPU engines" in err and "no visible progress for" in err


def test_the_setup_and_input_lines_describe_the_run(tmp_path):
    import shutil
    import subprocess

    import pytest

    from kukkiri.cli import _input_line, _package_versions

    assert _package_versions().startswith("packages ") and "numpy" in _package_versions()
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=2", str(v)], check=True)
    line = _input_line(v, tmp_path / "out.mp4")
    assert line.startswith("input: .mp4 file, 320x240, 25.000 fps") and "GB free on the output drive" in line


def test_the_log_file_hides_the_users_folders_and_video_names(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from kukkiri import health

    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(health, "_hide", [])
    real = sys.stderr
    try:
        path = health.start_log_file("restore")
        health.hide_names(["My Secret Film"])
        health.hide_names(["D:\\Torrents\\Private Stuff"], "folder")
        print(f"[1/1] D:\\Torrents\\Private Stuff\\My Secret Film.mp4 and {Path.home()}/x and D:/Torrents/Private Stuff",
              file=sys.stderr)
    finally:
        sys.stderr = real
        health.log_file[0] = None
    text = path.read_text()
    assert "Secret" not in text and "Private" not in text and str(Path.home()) not in text
    assert "<folder 1>\\<video 1>.mp4" in text and "~/x" in text


def test_repeated_lines_are_written_once_with_a_count(tmp_path, monkeypatch):
    import sys

    from kukkiri import health

    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(health, "_hide", [])
    real = sys.stderr
    try:
        path = health.start_log_file("restore")
        for _ in range(40):
            print("WARNING: The logger passed into createInferBuilder differs", file=sys.stderr, flush=True)
        print("next line", file=sys.stderr)
    finally:
        sys.stderr = real
        health.log_file[0] = None
    lines = path.read_text().splitlines()
    assert lines.count("WARNING: The logger passed into createInferBuilder differs") == 1
    assert "  x 40" in lines and lines[-1] == "next line"


def test_an_error_comes_with_the_progress_just_before_it(tmp_path, monkeypatch):
    import sys

    from kukkiri import health

    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(health, "_hide", [])
    real = sys.stderr
    try:
        path = health.start_log_file("restore")
        for pct in (1.0, 2.0, 3.0):
            print(f"\rremaster: {pct:5.1f}%", end="", file=sys.stderr, flush=True)
        print("\nfailed: something", file=sys.stderr, flush=True)
    finally:
        sys.stderr = real
        health.log_file[0] = None
    lines = path.read_text().splitlines()
    assert lines[-2:] == ["remaster:   3.0%", "failed: something"] and "remaster:   2.0%" not in lines


def test_low_ram_mode_is_what_limits_pinning(monkeypatch):
    from kukkiri import health, ltx

    monkeypatch.setattr(health, "ram_bytes", lambda: (20 << 30, 32 << 30))
    monkeypatch.delenv("KUKKIRI_PIN_GB", raising=False)
    monkeypatch.delenv("KUKKIRI_LOW_RAM", raising=False)
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() > 1 << 40
    monkeypatch.setenv("KUKKIRI_LOW_RAM", "1")
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() == 12 << 30


def test_what_the_log_still_holds_is_written_at_exit(tmp_path, monkeypatch):
    import sys

    from kukkiri import health

    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(health, "_hide", [])
    real = sys.stderr
    try:
        path = health.start_log_file("restore")
        for _ in range(5):
            print("same", file=sys.stderr, flush=True)
        for pct in (1.0, 9.0):
            print(f"\rremaster: {pct:5.1f}%", end="", file=sys.stderr, flush=True)
        health.end_log()
    finally:
        sys.stderr = real
        health.log_file[0] = None
    lines = path.read_text().splitlines()
    assert lines[-3:] == ["  x 5", "remaster:   1.0%", "remaster:   9.0%"] or lines[-2:] == ["  x 5", "remaster:   9.0%"]


def test_mkv_without_frame_count_stops_on_corrupt_packets(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kukkiri import video_io_sw

    src = make(tmp_path / "damaged.mkv", "-c:v", "libx264", "-bf", "0", "-g", "25", audio=("-an",), seconds=5)
    assert probe(src)["nb_frames"] == 0
    packets = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "packet=pos,size",
                                                 "-of", "json", str(src)]))["packets"]
    with src.open("r+b") as f:
        for packet in packets[50:55]:
            f.seek(int(packet["pos"]) + 12)
            f.write(bytes(int(packet["size"]) - 12))
    monkeypatch.setattr(video_io_sw, "sys", SimpleNamespace(platform="linux"))
    store = FfmpegFrameStore(src)
    assert len(store) == 125
    with pytest.raises((SourceTruncated, FFmpegError)):
        list(store.iter_batches())
    assert 0 < store.decoded < 125


@pytest.mark.parametrize("index", [190, 198, 199])
def test_a_complete_but_corrupt_packet_near_eof_is_not_a_short_file(tmp_path, monkeypatch, index):
    from types import SimpleNamespace
    from kukkiri import video_io_sw

    src = make(tmp_path / "end.mp4", "-c:v", "libx264", "-bf", "0", "-g", "25", "-movflags", "+faststart",
               audio=("-an",), seconds=8)
    packets = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "packet=pos,size", "-of", "json", str(src)]))["packets"]
    packet = packets[index]
    with src.open("r+b") as f:
        f.seek(int(packet["pos"]))
        f.write(b"\xff" * int(packet["size"]))
    monkeypatch.setattr(video_io_sw, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(SourceTruncated) as error:
        list(FfmpegFrameStore(src).iter_batches())
    assert (error.value.decoded, error.value.expected) == (index, 200)
