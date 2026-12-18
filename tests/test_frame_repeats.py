import subprocess
from pathlib import Path

from kukkiri import video_io
from kukkiri.video_io import frame_repeats, plausible_fps, probe


def _clip(path: Path, drop_every: int | None) -> Path:
    vf = f"select='not(eq(mod(n\\,{drop_every})\\,{drop_every - 1}))'" if drop_every else "null"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=20", "-vf", vf,
         "-fps_mode", "passthrough", "-c:v", "libx264", "-video_track_timescale", "30", str(path)],
        check=True,
    )
    return path


def _repeats(path: Path) -> list[int] | None:
    info = probe(path)
    return frame_repeats(path, info["fps"], info["nb_frames"], info["duration"])


def test_constant_rate_keeps_plain_stamping(tmp_path):
    assert _repeats(_clip(tmp_path / "cfr.mp4", None)) is None


def test_dropped_frames_are_filled(tmp_path):
    repeats = _repeats(_clip(tmp_path / "vfr.mp4", 30))
    assert repeats is not None and sum(repeats) == 600 - 1 and repeats.count(2) == 19


def test_a_declared_rate_far_above_the_real_one_falls_back_to_the_average():
    assert abs(plausible_fps(60000 / 1001, 184737, 6164.0) - 30000 / 1001) < 1e-9
    assert abs(plausible_fps(479.52, 138942, 4636.0) - 30000 / 1001) < 1e-9
    assert plausible_fps(30.0, 13980, 600.0) == 30.0
    assert plausible_fps(30.0, 18000, 600.0) == 30.0
    assert abs(plausible_fps(1000.0, 1300, 100.0) - 13.0) < 1e-9


def test_a_declared_rate_far_below_the_real_one_falls_back_to_the_average(monkeypatch):
    monkeypatch.setattr(video_io, "_cadence_fps", lambda v: 144.0)
    assert plausible_fps(96000 / 1001, 142727, 991.2, Path("x.mp4")) == 144.0
    assert plausible_fps(48000 / 1001, 142727, 991.2, Path("x.mp4")) == 144.0
    assert plausible_fps(96000 / 1001, 142727, 991.2) == 96000 / 1001


def test_a_low_declared_rate_stays_when_the_timestamps_keep_it(monkeypatch):
    monkeypatch.setattr(video_io, "_cadence_fps", lambda v: 30.0)
    assert plausible_fps(30.0, 300, 7.4833, Path("x.mp4")) == 30.0
    assert plausible_fps(30.0, 3, 0.066667, Path("x.mp4")) == 30.0
    monkeypatch.setattr(video_io, "_cadence_fps", lambda v: 30000 / 1001)
    assert plausible_fps(30000 / 1001, 572, 12.15, Path("x.mp4")) == 30000 / 1001
    monkeypatch.setattr(video_io, "_cadence_fps", lambda v: None)
    assert plausible_fps(96000 / 1001, 142727, 991.2, Path("x.mp4")) == 96000 / 1001


def test_audio_running_past_the_picture_keeps_the_declared_rate(tmp_path):
    src = tmp_path / "long_audio.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=10", "-f", "lavfi",
                    "-i", "sine=duration=40", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    info = probe(src)
    assert info["duration"] > 39 and abs(info["video_duration"] - 10) < 0.1
    assert plausible_fps(info["fps"], info["nb_frames"], info["video_duration"]) == 30.0


def test_the_timestamps_must_keep_one_rate_from_start_to_end(tmp_path):
    a, b, lst, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "l.txt", tmp_path / "vfr.mp4"
    for f, rate, n in ((a, 30, 150), (b, 60, 8850)):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=size=32x32:rate={rate}", "-frames:v", str(n),
                        "-c:v", "libx264", str(f)], check=True)
    lst.write_text(f"file '{a}'\nfile '{b}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-video_track_timescale", "600", str(out)], check=True)
    info = probe(out)
    assert info["nb_frames"] / info["video_duration"] > 1.1 * info["fps"]
    assert video_io._cadence_fps(out) is None
    assert plausible_fps(info["fps"], info["nb_frames"], info["video_duration"], out) == info["fps"]


def test_a_corrected_rate_comes_from_the_timestamps_not_the_duration(monkeypatch):
    monkeypatch.setattr(video_io, "_cadence_fps", lambda v: 144.0)
    assert plausible_fps(96000 / 1001, 144000, 1015.0, Path("x.mp4")) == 144.0
    monkeypatch.setattr(video_io, "_cadence_fps", lambda v: 143.5)
    assert plausible_fps(96000 / 1001, 144000, 1015.0, Path("x.mp4")) == 143.5


def _uneven(path: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=60:duration=15",
         "-vf", "select='lt(n\\,300)+not(mod(n\\,3))'", "-fps_mode", "passthrough", "-c:v", "libx264",
         "-video_track_timescale", "60", str(path)],
        check=True,
    )
    return path


def test_an_uneven_rate_is_placed_by_its_timestamps_not_stamped_at_the_average(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = _uneven(tmp_path / "uneven.mp4")
    info = probe(path)
    fps, stride = stream_rate(info, RemasterConfig(ltx=False), path.name, path)
    assert abs(fps - 60) < 0.5 and stride == 1
    repeats = frame_repeats(path, fps, info["nb_frames"], info["duration"])
    assert repeats is not None and abs(sum(repeats) - 15 * 60) <= 3


def test_an_uneven_rate_keeps_distinct_frames_in_slow_sections(tmp_path):
    from kukkiri.remaster import RemasterConfig, frame_schedule

    path = tmp_path / "variable.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=60:d=10",
                    "-vf", "select='lt(t,5)+not(mod(n,2))'", "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-bf", "0", str(path)], check=True)
    info = probe(path)
    timing, repeats = frame_schedule(path, info, RemasterConfig(ltx=True))
    assert timing["stride"] == 1 and timing["fps"] == 30
    assert sum(repeats[:300]) == 150
    assert repeats[300:] == [1] * 150
    timing, repeats = frame_schedule(path, info, RemasterConfig(ltx=True, max_fps=0))
    assert timing["fps"] == 60 and repeats[:300] == [1] * 300


def test_last_picture_keeps_its_long_duration(tmp_path):
    from kukkiri.remaster import RemasterConfig, frame_schedule

    src = tmp_path / "hold.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=30:d=2",
                    "-c:v", "libx264", "-bf", "0", "-bsf:v", r"setts=duration=if(eq(N\,59)\,31\,DURATION)",
                    "-video_track_timescale", "30000", str(src)], check=True)
    timing, repeats = frame_schedule(src, probe(src), RemasterConfig(ltx=True))
    assert timing["fps"] == 30 and sum(repeats) == 90 and repeats[-1] == 31


def test_missing_count_uses_packet_timing_with_wrong_header(tmp_path):
    from kukkiri.remaster import RemasterConfig, frame_schedule

    src = tmp_path / "fragmented.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=50:d=5",
                    "-c:v", "libx264", "-movflags", "empty_moov+frag_keyframe", str(src)], check=True)
    info = dict(probe(src), fps=60.0, nb_frames=0)
    timing, repeats = frame_schedule(src, info, RemasterConfig(ltx=True, max_fps=0))
    assert timing["fps"] == 50 and timing["frames"] == 250 and repeats is None


def test_an_uneven_rate_under_half_the_declared_one_is_placed_by_its_timestamps(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = tmp_path / "sparse.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=40:duration=120",
         "-vf", "select='lt(t\\,22)+not(mod(n\\,3))*gt(mod(n\\,30)\\,2)'", "-fps_mode", "passthrough", "-c:v", "libx264",
         "-video_track_timescale", "40", str(path)],
        check=True,
    )
    info = probe(path)
    assert info["fps"] == 40.0 and info["nb_frames"] / info["video_duration"] < 20
    times = video_io._packet_times(path)
    at_22 = sum(t < 22.0 for t in times)
    rate = 20.0
    for ltx in (True, False):
        fps, stride = stream_rate(info, RemasterConfig(ltx=ltx), path.name, path)
        assert (fps, stride) == (rate, 1)
        repeats = frame_repeats(path, fps, info["nb_frames"], info["duration"])
        assert repeats is not None and len(repeats) == info["nb_frames"] and abs(sum(repeats) - 120 * rate) <= 3
        assert repeats[:6] == [1, 0] * 3
        for i in (at_22, len(times) - 1):
            assert abs(sum(repeats[:i]) / rate - times[i]) < 1.01 / rate


def test_a_59_94_start_on_half_its_rate_keeps_every_other_frame(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = tmp_path / "sparse_5994.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=60000/1001:duration=45",
         "-vf", "select='lt(n\\,300)+not(mod(n\\,6))'", "-fps_mode", "passthrough", "-c:v", "libx264",
         "-video_track_timescale", "60000", str(path)],
        check=True,
    )
    info = probe(path)
    for ltx in (True, False):
        fps, stride = stream_rate(info, RemasterConfig(ltx=ltx), path.name, path)
        assert abs(fps - 30000 / 1001) < 1e-6 and stride == 1
        repeats = frame_repeats(path, fps, info["nb_frames"], info["duration"])
        assert repeats[:300] == [1, 0] * 150 and abs(sum(repeats) - 45 * fps) <= 3


def test_a_timeline_is_halved_down_to_30_and_no_further(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    for rate, fast, keep, want in ((90, 2, 12, 22.5), (120, 1, 5, 30.0)):
        path = tmp_path / f"sparse_{rate}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate={rate}:duration=60",
             "-vf", f"select='lt(t\\,{fast})+not(mod(n\\,{keep}))'", "-fps_mode", "passthrough", "-c:v", "libx264",
             "-video_track_timescale", str(rate), str(path)],
            check=True,
        )
        info = probe(path)
        assert info["fps"] == rate
        for ltx in (True, False):
            assert stream_rate(info, RemasterConfig(ltx=ltx), path.name, path) == (want, 1)
        repeats = frame_repeats(path, want, info["nb_frames"], info["duration"])
        assert repeats is not None and abs(sum(repeats) - 60 * want) <= 3


def _clock_rate(path: Path, select: str, seconds: int) -> dict:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=30:duration={seconds}",
         "-vf", f"select='{select}',settb=1/90000,setpts='PTS+random(0)*0.015/TB'", "-fps_mode", "passthrough",
         "-enc_time_base", "1:90000", "-c:v", "libx264", "-video_track_timescale", "90000", str(path)],
        check=True,
    )
    info = probe(path)
    assert info["fps"] == 90000.0
    return info


def test_an_uneven_rate_under_a_header_that_declares_the_clock_is_placed_by_its_timestamps(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = tmp_path / "clock_uneven.mp4"
    info = _clock_rate(path, "lt(t\\,30)+not(mod(n\\,3))*gt(mod(n\\,30)\\,2)", 120)
    times = video_io._packet_times(path)
    after_30 = sum(t < 30.0 for t in times)
    for ltx in (True, False):
        assert stream_rate(info, RemasterConfig(ltx=ltx), path.name, path) == (30.0, 1)
    repeats = frame_repeats(path, 30.0, info["nb_frames"], info["duration"])
    assert repeats is not None and len(repeats) == info["nb_frames"] and abs(sum(repeats) - 120 * 30) <= 3
    assert sum(r == 0 for r in repeats[:after_30]) <= 0.02 * after_30
    for i in (after_30, len(times) - 1):
        assert abs(sum(repeats[:i]) / 30 - times[i]) < 1.01 / 30


def test_a_steady_rate_under_a_header_that_declares_the_clock_keeps_its_own_rate(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = tmp_path / "clock_steady.mp4"
    info = _clock_rate(path, "1", 40)
    for ltx in (True, False):
        assert stream_rate(info, RemasterConfig(ltx=ltx), path.name, path) == (30.0, 1)
    assert frame_repeats(path, 30.0, info["nb_frames"], info["duration"]) is None


def test_a_constant_rate_is_left_as_it_is(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = tmp_path / "constant.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30000/1001:duration=10",
                    "-c:v", "libx264", str(path)], check=True)
    info = probe(path)
    for ltx in (True, False):
        assert stream_rate(info, RemasterConfig(ltx=ltx), path.name, path) == (info["fps"], 1)
        assert frame_repeats(path, info["fps"], info["nb_frames"], info["duration"]) is None


def _steady(path: Path, rate: int, declared: float) -> tuple[Path, dict]:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate={rate}:duration=10",
         "-c:v", "libx264", str(path)],
        check=True,
    )
    info = dict(probe(path))
    info["fps"] = declared
    return path, info


def test_a_steady_rate_under_a_wrong_header_keeps_its_own_rate(tmp_path):
    from kukkiri.remaster import RemasterConfig, stream_rate

    for rate, declared in ((30, 60.0), (144, 96.0)):
        path, info = _steady(tmp_path / f"c{rate}.mp4", rate, declared)
        fps, _stride = stream_rate(info, RemasterConfig(ltx=False), path.name, path)
        assert abs(fps - rate) < 0.5, (rate, fps)


def test_unreadable_timestamps_fall_back_to_the_usual_stamping(tmp_path, monkeypatch):
    from kukkiri.remaster import RemasterConfig, stream_rate

    path = _uneven(tmp_path / "uneven.mp4")
    info = probe(path)

    def broken(video):
        raise subprocess.CalledProcessError(1, "ffprobe")

    monkeypatch.setattr(video_io, "_packet_times", broken)
    fps, _ = stream_rate(info, RemasterConfig(ltx=False), path.name, path)
    assert fps < 59


def test_wrong_nominal_rate_respects_the_30_fps_cap(tmp_path):
    from kukkiri.remaster import RemasterConfig, output_rate, stream_rate

    path, info = _steady(tmp_path / "source.mp4", 50, 60.0)
    for cap, expected in ((0.0, 50.0), (30.0, 30.0)):
        cfg = RemasterConfig(max_fps=cap)
        source_fps, stride = stream_rate(info, cfg, path.name, path)
        assert source_fps == 50.0
        fps = output_rate(source_fps, stride, cfg)
        assert fps == expected
        repeats = frame_repeats(path, fps, info["nb_frames"], info["video_duration"], stride, source_fps)
        frames = sum(repeats) if repeats is not None else info["nb_frames"]
        assert abs(frames / fps - info["video_duration"]) <= 1 / fps


def test_variable_timing_is_preserved_even_when_average_matches_output(tmp_path, monkeypatch):
    path = tmp_path / "variable.mp4"
    # The first half uses half the output rate and the second half uses twice that rate.
    slots = [0, 2, 4, 6, 8, 9, 9.5, 10, 10.5, 11, 11.5, 11.75]
    monkeypatch.setattr(video_io, "_packet_times", lambda _: tuple(slot / 30 for slot in slots))
    for frame_count in (len(slots), 0):
        repeats = frame_repeats(path, 30, frame_count, len(slots) / 30)
        assert repeats[:4] == [2] * 4
        assert 0 in repeats[4:]
