"""Regression tests across decoding, timing, publication and output ownership."""
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from kukkiri import device, patch, remaster, resume, video_io_sw
from kukkiri.errors import FFmpegError, SourceTruncated
from kukkiri.mux import LiveMuxer, partial_path
from kukkiri.split import JobBusy
from kukkiri.video_io import packet_times, probe, same_timeline
from kukkiri.video_io_gpu import gpu_readable_source


pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", *map(str, args)])


def video_timing(path):
    data = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,duration_time",
         "-of", "json", str(path)]))
    packets = sorted(data["packets"], key=lambda packet: float(packet["pts_time"]))
    return [float(packet["pts_time"]) for packet in packets], float(packets[-1]["duration_time"])


@pytest.mark.parametrize("checkpoint,cap", [(False, 0), (True, 0), (False, 30), (True, 30)])
def test_vfr_timing_when_restored_and_applied(tmp_path, restore, monkeypatch, checkpoint, cap):
    src, dst = tmp_path / "vfr.mp4", tmp_path / "out.mp4"
    patch_file, applied = tmp_path / "out.patch.mkv", tmp_path / "applied.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=60:d=6", "-f", "lavfi", "-i", "sine=d=8:r=48000",
           "-vf", "select='lt(n,120)+not(mod(n,3))',settb=1/90000,setpts=PTS+round(250*sin(N))",
           "-c:v", "libx264", "-bf", 0, "-enc_time_base", "1/90000", "-video_track_timescale", 90000,
           "-fps_mode", "passthrough", "-bsf:v", r"setts=duration=if(eq(N\,199)\,7103\,DURATION)", "-c:a", "aac", src)
    config = remaster.RemasterConfig(max_fps=cap)

    def run():
        remaster.remaster(src, dst, tmp_path, config=config, patch=patch_file)

    if checkpoint:
        monkeypatch.setattr(device, "pick", lambda: device.Device.MPS)
        write = resume.SegmentWriter.write_frame
        stop_after = 90

        def stop(writer, frame, times):
            write(writer, frame, times)
            if writer.frames == stop_after:
                raise RuntimeError("interrupted")

        with monkeypatch.context() as fault:
            fault.setattr(resume.SegmentWriter, "write_frame", stop)
            with pytest.raises(RuntimeError, match="interrupted"):
                run()
        saved = resume.Checkpoint(resume.resume_dir(dst))
        assert 0 < saved.start < stop_after
        if cap:
            assert saved.source_end > saved.start
    run()
    assert video_timing(src)[1] == pytest.approx(7103 / 90000, abs=2e-6)
    assert patch.apply(src, patch_file, applied) == len(packet_times(dst))
    expected, expected_tail = video_timing(src)
    if cap:
        expected = [i / cap for i in range(len(packet_times(dst)))]
        expected_tail = 1 / cap
    for output in (dst, applied):
        pts, tail = video_timing(output)
        assert pts == pytest.approx(expected, abs=2e-6)
        assert tail == pytest.approx(expected_tail, abs=2e-6)


def test_only_selected_pictures_reach_detection_and_patch(tmp_path, restore, monkeypatch):
    src, dst = tmp_path / "source.mp4", tmp_path / "out.mp4"
    layer, applied = tmp_path / "out.patch.mkv", tmp_path / "applied.mp4"
    # Encode the original 60 Hz tick as brightness, switching to 15 Hz at tick 12.
    ffmpeg("-f", "lavfi", "-i", "nullsrc=s=128x96:r=60:d=0.4",
           "-vf", "geq=lum='24+9*N':cb=128:cr=128,select='lt(n,12)+not(mod(n,4))'",
           "-fps_mode", "passthrough", "-c:v", "libx264", "-qp", 0, "-bf", 0, src)
    detector, _ = remaster._load_models()
    seen = []

    def detect(frames, **kwargs):
        seen.extend(round((float(f.float().mean()) * 219 / 255 - 8) / 9) for f in frames)
        return [[] for _ in frames]

    monkeypatch.setattr(detector, "detect_frames", detect)
    cfg = remaster.RemasterConfig(max_fps=30)
    result = remaster.remaster(src, dst, tmp_path, config=cfg, patch=layer)
    assert seen == [1, 3, 5, 7, 9, 11, 12, 16, 20]
    assert result.frames == len(seen)
    patch.apply(src, layer, applied)
    for video in (dst, applied):
        pixels = ffmpeg("-i", video, "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "-")
        ticks = [round((v * 219 / 255 - 8) / 9) for v in pixels]
        assert ticks == [1, 3, 5, 7, 9, 11, 12, 12, 16, 16, 20]


def test_duplicate_pts_are_kept_as_separate_pictures(tmp_path, restore):
    src, dst = tmp_path / "duplicate.mkv", tmp_path / "out.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=25:d=0.4", "-vf", "setpts='if(eq(N,2),1,N)'",
           "-c:v", "libx264", "-bf", 0, "-fps_mode", "passthrough", src)
    assert packet_times(src)[1:3] == (0.04, 0.04)
    restore(src, dst, 0)
    assert len(packet_times(dst)) == 10
    assert packet_times(dst)[:4] == pytest.approx([0, 0.04, 0.041, 0.12], abs=1e-6)


@pytest.fixture
def restore(monkeypatch, tmp_path):
    # Exercise real FFmpeg and the muxer with a detector that sees no regions.
    monkeypatch.setenv("KUKKIRI_DEVICE", "cpu")
    monkeypatch.setattr(remaster, "_USER_ENV", None)
    monkeypatch.setattr(device, "nv_video", lambda: False)
    monkeypatch.setattr(device, "rocm", lambda: False)
    monkeypatch.setattr(video_io_sw, "sys", SimpleNamespace(platform="linux"))
    detector = SimpleNamespace(trt=False, detect_frames=lambda frames, **kw: [[] for _ in frames])
    model = SimpleNamespace(warm=lambda *a: None)
    monkeypatch.setattr(remaster, "_load_models", lambda *a: (detector, model))

    def run(src, dst, cap):
        return remaster.remaster(src, dst, tmp_path, config=remaster.RemasterConfig(max_fps=cap))

    return run


@pytest.mark.parametrize("checkpoint", [False, True])
def test_concealed_mp4_error_stops_without_repair(tmp_path, restore, monkeypatch, checkpoint):
    if checkpoint:
        monkeypatch.setattr(device, "pick", lambda: device.Device.MPS)
    src, dst = tmp_path / "bad.mp4", tmp_path / "out.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=25:d=8", "-c:v", "libx264", "-bf", 0, "-g", 25, src)
    packets = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "packet=pos,size",
                                                 "-of", "json", str(src)]))["packets"]
    # Keep the NAL header so FFmpeg can conceal a damaged slice and return every frame.
    packet = packets[170]
    size = int(packet["size"])
    with src.open("r+b") as f:
        f.seek(int(packet["pos"]) + size // 10)
        f.write(b"\xa5" * (size - size // 10))
    calls = []
    popen = subprocess.Popen

    def watch(cmd, *a, **kw):
        if "-i" in cmd and str(src) in cmd:
            calls.append(cmd)
        return popen(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", watch)
    with pytest.raises(SourceTruncated) as error:
        restore(src, dst, 0)
    assert error.value.decoded == 170
    assert len(calls) == 1 and "-xerror" in calls[0] and not dst.exists()
    if checkpoint:
        cp = resume.Checkpoint(resume.resume_dir(dst))
        assert cp.start == 170 and len(cp.parts) == 4
    saved = tmp_path / "out.unfinished.mp4"
    assert len(packet_times(saved)) == 170
    ffmpeg("-xerror", "-i", saved, "-f", "null", "-")


@pytest.mark.parametrize("cap", [0, 30])
def test_decode_failure_at_95_percent_flushes_the_short_vfr_segment(tmp_path, restore, monkeypatch, cap):
    monkeypatch.setattr(device, "pick", lambda: device.Device.MPS)
    src, dst = tmp_path / "vfr.mp4", tmp_path / "out.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=60:d=10", "-f", "lavfi", "-i", "sine=d=10",
           "-vf", "select='lt(n,200)+gte(n,200)*not(mod(n,2))'", "-fps_mode", "passthrough",
           "-c:v", "libx264", "-bf", 0, "-g", 50, "-c:a", "aac", "-movflags", "+faststart", src)
    packets = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pos,size",
         "-of", "json", str(src)]))["packets"]
    assert len(packets) == 400
    packet = packets[380]
    with src.open("r+b") as f:
        f.seek(int(packet["pos"]))
        f.write(b"\xff" * int(packet["size"]))
    with pytest.raises(SourceTruncated) as error:
        restore(src, dst, cap)
    assert error.value.decoded == 380 and not dst.exists()
    saved_checkpoint = resume.Checkpoint(resume.resume_dir(dst))
    assert saved_checkpoint.source_end == 380
    assert saved_checkpoint.start == (280 if cap else 380)
    saved = tmp_path / "out.unfinished.mp4"
    # Uncapped VFR keeps each decoded picture once.
    assert len(packet_times(saved)) == (280 if cap else 380)
    if not cap:
        assert packet_times(saved) == packet_times(src)[:380]
    ffmpeg("-xerror", "-i", saved, "-f", "null", "-")


@pytest.mark.parametrize("cap", [0, 30])
@pytest.mark.parametrize("rocm", [False, True])
def test_ts_discontinuity_follows_corrected_audio_and_video(tmp_path, restore, cap, rocm, monkeypatch):
    monkeypatch.setattr(device, "rocm", lambda: rocm)
    src, dst = tmp_path / "jump.ts", tmp_path / "out.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=50:d=4", "-f", "lavfi", "-i", "sine=duration=4",
           "-vf", "setpts='PTS+if(gte(N,100),20/TB,0)'", "-af", "asetpts='PTS+if(gte(T,2),20/TB,0)'",
           "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", 0, "-g", 50, "-c:a", "aac", src)
    restore(src, dst, cap)
    fps = cap or 50
    assert probe(dst)["fps"] == fps
    assert probe(dst)["nb_frames"] == 4 * fps
    lengths = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=duration",
                                       "-of", "csv=p=0", str(dst)], text=True).split()
    assert len(lengths) == 2 and all(abs(float(length) - 4) < 0.06 for length in lengths)


@pytest.mark.parametrize("audio", [True, False])
@pytest.mark.parametrize("vfr", [True, False])
def test_ts_b_frames_preserve_presentation_order_and_duration(tmp_path, restore, audio, vfr):
    src = tmp_path / "reordered.ts"
    sound = ["-f", "lavfi", "-i", "sine=duration=3"] if audio else []
    timing = ["-vf", "settb=1/1000,setpts='if(lt(N,60),33*N,1980+17*(N-60))+round(3*sin(N))'",
              "-enc_time_base:v", "1/1000"] if vfr else []
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=60:d=2", *sound, *timing, "-fps_mode", "passthrough",
           "-c:v", "libx264", "-bf", 3, "-pix_fmt", "yuv420p", "-c:a", "aac", src)
    readable = gpu_readable_source(src, tmp_path)
    before, after = packet_times(src), packet_times(readable)
    assert len(before) == len(after) == 120
    assert [t - after[0] for t in after] == pytest.approx([t - before[0] for t in before], abs=2e-5)
    raw = ["-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    assert ffmpeg("-i", src, *raw) == ffmpeg("-i", readable, *raw)
    for cap in (0, 30):
        cfg = remaster.RemasterConfig(max_fps=cap)
        expected = remaster.frame_schedule(src, probe(src), cfg)
        assert remaster.frame_schedule(readable, probe(readable), cfg, src) == expected
        if audio and vfr:
            dst = tmp_path / f"out-{cap}.mp4"
            restore(src, dst, cap)
            pts = packet_times(dst)
            if cap:
                assert len(pts) == sum(expected[1])
                assert pts == pytest.approx([i / cap for i in range(len(pts))], abs=2e-5)
            else:
                assert pts == pytest.approx([t - before[0] for t in before], abs=2e-5)
            assert abs(probe(dst)["video_duration"] - probe(src)["video_duration"]) < 1 / (cap or 60)


def test_output_is_exclusive_until_publication_and_reusable_afterwards(tmp_path):
    src, dst = tmp_path / "red.mp4", tmp_path / "out.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=red:s=128x96:r=25:d=2", "-c:v", "libx264", "-bf", 0, src)
    a = LiveMuxer(src, dst, 25, 2)
    a.stdin.write(ffmpeg("-i", src, "-c", "copy", "-f", "h264", "-"))
    a.growing.close()
    saved = partial_path(dst).read_bytes()
    try:
        with pytest.raises(JobBusy):
            LiveMuxer(src, dst, 25, 2).kill()
        assert partial_path(dst).read_bytes() == saved
        assert not list(tmp_path.glob("*.unfinished*"))
        a.close()
    finally:
        if not dst.exists():
            a.kill()
    rgb = ffmpeg("-i", dst, "-vf", "scale=1:1", "-frames:v", 1, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    assert rgb[0] > 240 and rgb[2] < 10
    b = LiveMuxer(src, dst, 25, 2)
    b.kill()
    LiveMuxer(src, dst, 25, 2).kill()


def test_constructor_and_finalization_errors_release_the_output(tmp_path, monkeypatch):
    from kukkiri import mux

    src, dst = tmp_path / "src.mp4", tmp_path / "out.mp4"
    part = partial_path(dst)

    def fail(*args):
        raise OSError("injected failure")

    with monkeypatch.context() as setup:
        setup.setattr(mux, "GrowingMp4", fail)
        with pytest.raises(OSError, match="injected"):
            LiveMuxer(src, dst, 25, 1)
    monkeypatch.setattr(mux, "GrowingMp4", lambda *a: SimpleNamespace(stdin=None, close=lambda **kw: None))
    first = LiveMuxer(src, dst, 25, 1)
    part.write_bytes(b"first")
    monkeypatch.setattr(first, "_finish", fail)
    with pytest.raises(OSError, match="injected"):
        first.close()
    assert (tmp_path / "out.unfinished.mp4").read_bytes() == b"first"
    second = LiveMuxer(src, dst, 25, 1)
    part.write_bytes(b"second")
    first.kill(discard=True)
    first.close()
    assert part.read_bytes() == b"second"
    with pytest.raises(JobBusy):
        LiveMuxer(src, dst, 25, 1)
    second.kill()
    assert (tmp_path / "out.unfinished.2.mp4").read_bytes() == b"second"


def test_restore_locks_before_conversion_and_releases_after_setup_failure(restore, tmp_path, monkeypatch):
    from kukkiri import video_io_gpu
    from kukkiri.split import output_lock

    src, dst = tmp_path / "src.mp4", tmp_path / "out.mp4"

    def fail(*args, **kwargs):
        with pytest.raises(JobBusy):
            LiveMuxer(src, dst, 25, 1)
        raise FFmpegError("cannot convert")

    monkeypatch.setattr(video_io_gpu, "gpu_readable_source", fail)
    with output_lock(dst), pytest.raises(JobBusy):
        restore(src, dst, 0)
    with pytest.raises(FFmpegError, match="cannot convert"):
        restore(src, dst, 0)
    with output_lock(dst):
        assert not dst.exists()


def test_timeline_comparison_checks_interior_pts_and_allows_start_offset():
    pts = (1.0, 1.04, 1.09, 1.12)
    assert same_timeline(pts, (0.0, 0.04, 0.090001, 0.12))
    assert not same_timeline(pts, (0.0, 0.04, 0.06, 0.12))
    assert not same_timeline(pts, (0.0, 0.04, 0.12))
    assert not same_timeline((), ())


@pytest.mark.parametrize("suffix", ["mp4", "ts"])
def test_compatibility_preflight_only_runs_ffprobe(tmp_path, monkeypatch, suffix):
    src = tmp_path / f"in.{suffix}"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=25:d=2", "-c:v", "libx264", src)
    popen, calls = subprocess.Popen, []

    def track(cmd, *args, **kwargs):
        calls.append(cmd[0])
        return popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", track)
    gpu_readable_source(src, tmp_path, only_check=True)
    assert calls and all(str(tool).lower().endswith(("ffprobe", "ffprobe.exe")) for tool in calls)
    assert list(tmp_path.iterdir()) == [src]


@pytest.mark.parametrize("cap", [0, 30])
@pytest.mark.parametrize("video_delay,audio_delay", [(2, 0), (0, 1), (3, 1)])
def test_vfr_audio_copy_follows_first_picture(tmp_path, restore, monkeypatch, cap, video_delay, audio_delay):
    monkeypatch.setenv("KUKKIRI_KEEP_PART", "1")
    src, dst = tmp_path / "delayed.mp4", tmp_path / "out.mp4"
    ffmpeg("-itsoffset", video_delay, "-f", "lavfi", "-i", "testsrc2=s=128x96:r=60:d=4",
           "-itsoffset", audio_delay, "-f", "lavfi", "-i", "sine=d=7:r=48000",
           "-vf", "select='lt(n,120)+gte(n,120)*not(mod(n,2))'", "-fps_mode", "passthrough",
           "-c:v", "libx264", "-bf", 0, "-c:a", "aac", src)
    restore(src, dst, cap)

    def packets(path):
        data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                        "-show_entries", "packet=pts_time,data_hash", "-show_data_hash", "sha256",
                                        "-of", "json", str(path)])
        return [(float(p["pts_time"]), p["data_hash"]) for p in json.loads(data)["packets"]]

    expected = [(t - video_delay, h) for t, h in packets(src) if t >= video_delay]
    for path in (partial_path(dst), dst):
        actual = packets(path)
        assert actual[-1][0] == pytest.approx(4, abs=0.05)
        assert actual[0][0] == pytest.approx(expected[0][0], abs=0.002)
        assert [h for _, h in actual] == [h for _, h in expected[:len(actual)]]
    expected_pts = packet_times(src)
    if cap:
        assert probe(dst)["fps"] == cap
    else:
        assert packet_times(dst) == pytest.approx([t - expected_pts[0] for t in expected_pts], abs=2e-6)


@pytest.mark.parametrize("cap", [0, 30])
def test_converted_vfr_schedule_ignores_long_audio(tmp_path, restore, cap):
    outputs = []
    for length in (4, 20):
        src, dst = tmp_path / f"in-{length}.mkv", tmp_path / f"out-{length}.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=60:d=4", "-f", "lavfi", "-i", f"sine=d={length}:r=48000",
               "-vf", "select='lt(n,120)+gte(n,120)*not(mod(n,2))'", "-fps_mode", "passthrough",
               "-c:v", "libx264", "-bf", 0, "-c:a", "aac", src)
        restore(src, dst, cap)
        if cap:
            assert probe(dst)["fps"] == cap
        outputs.append(packet_times(dst))
    assert outputs[0] == outputs[1]
    assert len(outputs[0]) == (120 if cap else 180)


@pytest.mark.parametrize("vfr", [False, True])
def test_exact_section_inside_gop(tmp_path, restore, monkeypatch, vfr):
    monkeypatch.setenv("KUKKIRI_KEEP_PART", "1")
    monkeypatch.setattr(device, "pick", lambda: device.Device.MPS)
    src, dst = tmp_path / "source.mp4", tmp_path / "out.mp4"
    filters = "geq=lum='24+2*N':cb=128:cr=128"
    if vfr:
        filters += ",select='lt(n,40)+not(mod(n,2))'"
    delay = 0.4 if vfr else 0.0
    ffmpeg("-itsoffset", delay, "-f", "lavfi", "-i", "nullsrc=s=128x96:r=25:d=4", "-f", "lavfi", "-i", "sine=d=4:r=48000",
           "-vf", filters, "-fps_mode", "passthrough", "-c:v", "libx264", "-g", 100, "-sc_threshold", 0,
           "-bf", 3, "-crf", 10, "-c:a", "aac", src)
    detector, _ = remaster._load_models()
    seen = []

    def detect(frames, **kwargs):
        seen.extend(round((float(f.float().mean()) * 219 / 255 - 8) / 2) for f in frames)
        return [[] for _ in frames]

    monkeypatch.setattr(detector, "detect_frames", detect)
    clip = (1.01 + delay, 1.39)
    result = remaster.remaster(src, dst, tmp_path, config=remaster.RemasterConfig(max_fps=0), clip=clip, resume_section=clip)
    assert result.source_offset == pytest.approx(1.04 + delay)
    expected = [i for i in range(26, 60) if not vfr or i < 40 or i % 2 == 0]
    assert seen == expected

    def audio(path):
        data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                        "-show_entries", "packet=pts_time,data_hash", "-show_data_hash", "sha256",
                                        "-of", "json", str(path)])
        return [(float(p["pts_time"]), p["data_hash"]) for p in json.loads(data)["packets"]]

    original = [h for t, h in audio(src) if t >= 1.04 + delay]
    for path in (partial_path(dst), dst):
        assert packet_times(path) == pytest.approx([(i - 26) / 25 for i in expected], abs=2e-6)
        actual = audio(path)
        assert actual[-1][0] == pytest.approx(1.36, abs=0.05)
        assert [h for _, h in actual] == original[:len(actual)]


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("start,duration,expected", [
    ("1.01", "2.99", [2, 3]),
    ("1", "3", [1, 2, 3]),
    ("4.01", None, [5, 6, 7]),
    (None, "2", [0, 1]),
    ("1.01", "0.3", []),
])
def test_initial_check_only_sees_keyframes_in_requested_section(tmp_path, monkeypatch, exact, start, duration, expected):
    from kukkiri import cli, detector, gate, weights

    src, dst = tmp_path / "input.mp4", tmp_path / "output.mp4"
    ffmpeg("-f", "lavfi", "-i", "nullsrc=s=128x96:r=4:d=8", "-vf", "geq=lum='24+6*N':cb=128:cr=128",
           "-c:v", "libx264", "-g", 4, "-sc_threshold", 0, "-bf", 2, src)
    seen = []

    def detect(frames, **kwargs):
        seen.extend(round((float(frame.mean()) * 219 / 255 - 8) / 24) for frame in frames)
        return [[] for frame in frames]

    monkeypatch.setattr(detector, "CensorDetector", lambda *a, **kw: SimpleNamespace(detect_frames_fast=detect))
    monkeypatch.setattr(gate, "_free_gpu", lambda: None)
    monkeypatch.setattr(gate.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(weights, "detector_checkpoint", lambda path: path)
    monkeypatch.setattr(cli, "pick", lambda: device.Device.MPS)
    monkeypatch.setattr(gate, "GATE_MIN_KEYFRAMES", 1)
    monkeypatch.setattr(cli, "_run_remaster", lambda *a, **kw: 0)
    args = SimpleNamespace(start=start, duration=duration, exact_section=exact, weights=tmp_path,
                           model="kiyo-v4", skip_check=False, full_frame=False, ffmpeg="ffmpeg")
    # Too few keyframes to decide is not evidence of an uncensored clip.
    assert cli._restore_one(src, dst, args) == (2 if expected else 0)
    assert sorted(seen) == expected


@pytest.mark.parametrize("exact", [False, True])
def test_explicit_skip_bypasses_section_check(tmp_path, monkeypatch, exact):
    from kukkiri import cli, gate, video_io

    src, dst = tmp_path / "input.mp4", tmp_path / "output.mp4"
    monkeypatch.setattr(cli, "pick", lambda: device.Device.MPS)
    monkeypatch.setattr(gate, "scan_keyframes", lambda *a, **kw: pytest.fail("unexpected initial check"))
    monkeypatch.setattr(video_io, "cut_section", lambda *a, **kw: (tmp_path / "cut.mp4", 1.0))
    monkeypatch.setattr(cli, "_run_remaster", lambda *a, **kw: 0)
    args = SimpleNamespace(start="1.25", duration="2", exact_section=exact, weights=tmp_path,
                           model="kiyo-v4", skip_check=True, full_frame=False, ffmpeg="ffmpeg")
    assert cli._restore_one(src, dst, args) == 0


def test_section_with_no_frames_is_rejected(tmp_path):
    from kukkiri.video_io import ClipRange

    src = tmp_path / "short.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=25:d=1", "-c:v", "libx264", src)
    info = probe(src)
    for start, duration in [(1, None), (0.01, 0.01), (0.5, 0)]:
        with pytest.raises(FFmpegError, match="no video frames"):
            ClipRange.from_video(src, info, start, duration)
    assert ClipRange.from_video(src, info, 0.8, None) == (20, 25, 0.8)
