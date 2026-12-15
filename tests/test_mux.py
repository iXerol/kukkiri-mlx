import shutil
import subprocess
import time

import pytest

from kukkiri.mux import LiveMuxer

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def test_the_video_reaches_the_disk_while_encoding_and_the_audio_lines_up(tmp_path):
    src, raw = tmp_path / "src.mp4", tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=60",
                    "-f", "lavfi", "-i", "sine=duration=60", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-t", "20", "-an", "-c:v", "libx264", "-bf", "0",
                    "-f", "h264", str(raw)], check=True)
    data = raw.read_bytes()
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 20.0)
    m.stdin.write(data[: len(data) // 2])
    m.stdin.flush()
    time.sleep(2)
    written = sum(p.stat().st_size for p in tmp_path.glob("o.mp4*"))
    m.stdin.write(data[len(data) // 2 :])
    m.close()
    assert written > 50_000
    assert sorted(p.name for p in tmp_path.glob("o.mp4*")) == ["o.mp4"]
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0", str(tmp_path / "o.mp4")],
                         capture_output=True, text=True, check=True).stdout.split()
    durations = dict(line.split(",") for line in out)
    assert abs(float(durations["video"]) - 20) < 0.1 and abs(float(durations["audio"]) - 20) < 0.1
    packets = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "packet=stream_index,pts_time", "-of", "csv=p=0",
                              str(tmp_path / "o.mp4")], capture_output=True, text=True, check=True).stdout.split()
    last, worst = {}, 0.0
    for line in packets:
        s, t = line.split(",")[:2]
        last[s] = float(t)
        if len(last) == 2:
            worst = max(worst, abs(last["0"] - last["1"]))
    assert worst < 2


@pytest.mark.parametrize("sar", ["4:3", "1:1"])
def test_the_source_display_shape_survives_the_mux(tmp_path, sar):
    from kukkiri.video_io import probe

    w, h, fps = 320, 180, 30
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}", "-f", "lavfi", "-i", "sine",
                    "-t", "5", "-vf", f"setsar={sar.replace(':', '/')}", "-c:v", "libx264", "-bf", "0", "-c:a", "aac", str(src)],
                   check=True)
    info = probe(src)
    assert info["sar"] == ((4, 3) if sar == "4:3" else None)
    enc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", "setsar=1", "-c:v", "libx264", "-bf", "0", "-f", "h264",
                          "pipe:1"], capture_output=True, check=True).stdout
    m = LiveMuxer(src, tmp_path / "out.mp4", fps, 5.0, sar=info["sar"], size=(w, h))
    m.stdin.write(enc)
    m.close()
    shape = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=sample_aspect_ratio,display_aspect_ratio", "-of", "csv=p=0", str(tmp_path / "out.mp4")],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert shape == ("4:3,64:27" if sar == "4:3" else "1:1,16:9")


def test_a_nearly_square_pixel_shape_counts_as_square(tmp_path):
    from kukkiri.video_io import _pixel_shape, probe

    assert _pixel_shape("1046390400:1046390401") is None and _pixel_shape("1000:1001") is None
    assert _pixel_shape("1:1") is None and _pixel_shape("0:1") is None and _pixel_shape("N/A") is None
    assert _pixel_shape("32:27") == (32, 27) and _pixel_shape("64:54") == (32, 27) and _pixel_shape("100:99") == (100, 99)
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=854x480:rate=24", "-t", "1", "-c:v", "libx264",
                    "-bsf:v", "h264_metadata=sample_aspect_ratio=1046390400/1046390401", str(src)], check=True)
    assert probe(src)["sar"] is None


def test_a_pixel_shape_too_large_for_16_bits_is_kept_in_the_nearest_terms_that_fit():
    from kukkiri.video_io import _pixel_shape

    for text in ("65536:49151", "49151:65536"):
        n, d = _pixel_shape(text)
        a, b = map(int, text.split(":"))
        assert max(n, d) <= 65535 and abs(n / d - a / b) < 1e-6 * a / b
    assert _pixel_shape("100000:1") == (65535, 1) and _pixel_shape("1:1000000") is None


def test_the_display_shape_is_given_in_lowest_terms(tmp_path, monkeypatch):
    import kukkiri.mux as mux

    monkeypatch.setattr(mux, "GrowingMp4", lambda *a, **k: type("G", (), {"stdin": None})())
    m = LiveMuxer(tmp_path / "src.mp4", tmp_path / "out.mp4", 24, 1.0, sar=(32, 27), size=(720, 480))
    assert m.final[-2:] == ["-aspect", "16:9"]


def test_a_phone_video_keeps_its_rotation(tmp_path):
    from kukkiri.video_io import probe

    plain, src = tmp_path / "plain.mp4", tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30", "-f", "lavfi", "-i", "sine",
                    "-t", "3", "-c:v", "libx264", "-bf", "0", "-c:a", "aac", str(plain)], check=True)
    if subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(plain), "-c", "copy", str(src)]).returncode:
        pytest.skip("this ffmpeg cannot tag a rotation")
    info = probe(src)
    assert info["rotation"] == 90
    enc = subprocess.run(["ffmpeg", "-v", "error", "-noautorotate", "-i", str(src), "-c:v", "libx264", "-bf", "0", "-f", "h264",
                          "pipe:1"], capture_output=True, check=True).stdout
    m = LiveMuxer(src, tmp_path / "out.mp4", 30, 3.0, rotation=info["rotation"])
    m.stdin.write(enc)
    m.close()
    assert probe(tmp_path / "out.mp4")["rotation"] == 90


def test_the_restore_plays_while_it_is_written(tmp_path):
    from kukkiri.mux import partial_path

    src, raw = tmp_path / "src.mp4", tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=30",
                    "-f", "lavfi", "-i", "sine=duration=30", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0",
                    "-f", "h264", str(raw)], check=True)
    data = raw.read_bytes()
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 30.0)
    m.stdin.write(data[: len(data) // 2])
    m.stdin.flush()
    time.sleep(3)
    part = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0",
                           str(partial_path(tmp_path / "o.mp4"))], capture_output=True, text=True).stdout.split()
    m.stdin.write(data[len(data) // 2 :])
    m.close()
    durations = dict(line.split(",") for line in part)
    assert 5 < float(durations["video"]) < 20 and 5 < float(durations["audio"]) < 21


def _source(path, seconds, audio):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=25:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", "-pix_fmt", "yuv420p", *audio, str(path)], check=True)
    return path


def _raw(src, path, codec="libx264"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", codec, "-bf", "0",
                    "-f", "hevc" if codec == "libx265" else "h264", str(path)], check=True)
    return path.read_bytes()


@pytest.mark.parametrize("audio", [["-c:a", "ac3"], ["-c:a", "eac3"]])
def test_dolby_audio_sources_mux(tmp_path, audio):
    src = _source(tmp_path / "src.mp4", 4, audio)
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 4.0)
    m.stdin.write(_raw(src, tmp_path / "v.h264"))
    m.close()
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(tmp_path / "o.mp4")],
                         capture_output=True, text=True, check=True).stdout.split()
    assert [c.strip(",") for c in out] == ["h264", audio[1]]


def test_a_failed_final_pass_keeps_the_restore(tmp_path):
    src = _source(tmp_path / "src.mp4", 3, ["-c:a", "aac"])
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 3.0, ffmpeg="false")
    m.stdin.write(_raw(src, tmp_path / "v.h264"))
    with pytest.raises(RuntimeError, match="unfinished"):
        m.close()
    kept = tmp_path / "o.unfinished.mp4"
    assert kept.exists() and not (tmp_path / "o.mp4.part").exists()
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(kept)],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["video", "audio"]


def test_an_hevc_restore_plays_while_written_and_is_tagged_for_apple(tmp_path):
    from kukkiri.mux import partial_path

    src = _source(tmp_path / "src.mp4", 20, ["-c:a", "aac"])
    data = _raw(src, tmp_path / "v.hevc", "libx265")
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 20.0, codec="hevc")
    m.stdin.write(data[: len(data) // 2])
    m.stdin.flush()
    time.sleep(3)
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_tag_string,duration", "-of", "csv=p=0"]
    mid = subprocess.run(probe + [str(partial_path(tmp_path / "o.mp4"))], capture_output=True, text=True).stdout.strip()
    m.stdin.write(data[len(data) // 2 :])
    m.close()
    final = subprocess.run(probe + [str(tmp_path / "o.mp4")], capture_output=True, text=True, check=True).stdout.strip()
    assert mid.startswith("hvc1,") and float(mid.split(",")[1]) > 3
    assert final.startswith("hvc1,") and abs(float(final.split(",")[1]) - 20) < 0.1


def test_every_frame_comes_through_written_in_encoder_sized_pieces(tmp_path):
    av = pytest.importorskip("av")
    import hashlib

    src, raw = tmp_path / "src.mp4", tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=12",
                    "-f", "lavfi", "-i", "sine=duration=12", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0", "-g", "300",
                    "-f", "h264", str(raw)], check=True)

    def frames(path, fmt=None):
        with av.open(str(path), format=fmt) as c:
            return [hashlib.md5(f.to_ndarray(format="gray").tobytes()).hexdigest() for f in c.decode(c.streams.video[0])]

    data, sizes, i = raw.read_bytes(), (300, 4096, 30000, 70000), 0
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 12.0)
    while i < len(data):
        n = sizes[i % len(sizes)]
        m.stdin.write(data[i : i + n])
        i += n
    m.close()
    assert frames(tmp_path / "o.mp4") == frames(raw, "h264")


def test_the_muxer_reads_its_pipe_as_never_seekable():
    import os

    from kukkiri.mux import _PipeReader

    r, w = os.pipe()
    reader = _PipeReader(r)
    os.write(w, b"abc")
    os.close(w)
    assert not reader.seekable() and reader.read(10) == b"abc" and reader.read(10) == b""
    reader.close()


def _streams_of(path, *more):
    out = subprocess.run(["ffprobe", "-v", "error", *more, "-show_entries", "packet=codec_type,pts_time", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True).stdout
    times = {}
    for line in out.split():
        kind, at = line.split(",")[:2]
        times.setdefault(kind, []).append(float(at))
    return times


def test_the_live_set_grows_while_the_video_comes_in(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=20",
                    "-f", "lavfi", "-i", "sine=duration=20", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    raw = tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0", "-g",
                    str(LiveMuxer.idr_period(25.0)), "-keyint_min", "100", "-sc_threshold", "0", "-f", "h264", str(raw)], check=True)
    live = tmp_path / "live"
    live.mkdir()
    for name in ("index.m3u8", "init.mp4", "seg_00042.m4s", "notes.txt"):
        (live / name).write_text("old")
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 20.0, live_dir=live)
    assert sorted(p.name for p in live.iterdir()) in (["notes.txt"], ["init.mp4", "notes.txt"])
    data = raw.read_bytes()
    half = len(data) // 2
    m.stdin.write(data[:half])
    m.stdin.flush()
    for _ in range(100):
        if len(list(live.glob("seg_*.m4s"))) >= 2:
            break
        time.sleep(0.1)
    early = sorted(p.name for p in live.glob("seg_*.m4s"))
    playlist = (live / "index.m3u8").read_text()
    assert early[:2] == ["seg_00000.m4s", "seg_00001.m4s"] and len(early) < 5
    assert "seg_00000.m4s" in playlist and "#EXT-X-ENDLIST" not in playlist and "EVENT" in playlist
    assert [p.name for p in m.new_files()][:2] == ["init.mp4", "seg_00000.m4s"]
    one = tmp_path / "one.mp4"
    one.write_bytes((live / "init.mp4").read_bytes() + (live / "seg_00001.m4s").read_bytes())
    times = _streams_of(one)
    assert abs(min(times["video"]) - 4.0) < 0.1 and abs(min(times["audio"]) - 4.0) < 0.1 and max(times["audio"]) > 7.8
    m.stdin.write(data[half:])
    m.close()
    playlist = (live / "index.m3u8").read_text()
    assert playlist.rstrip().endswith("#EXT-X-ENDLIST") and playlist.count("seg_") == 5 == len(list(live.glob("seg_*.m4s")))
    assert (live / "notes.txt").read_text() == "old" and not list(live.glob("*.tmp"))
    picky = ["-extension_picky", "0"] if "extension_picky" in subprocess.run(
        ["ffprobe", "-hide_banner", "-h", "demuxer=hls"], capture_output=True, text=True).stdout else []
    whole = _streams_of(live / "index.m3u8", "-allowed_extensions", "ALL", *picky)
    assert len(whole["video"]) == 500 and max(whole["audio"]) > 19.8
    final = _streams_of(tmp_path / "o.mp4")
    assert len(final["video"]) == 500 and max(final["audio"]) > 19.8 and sorted(p.name for p in tmp_path.glob("o.mp4*")) == ["o.mp4"]


@pytest.mark.parametrize("failure", ["unwritable", "removed", "not a folder"])
def test_a_live_set_that_fails_does_not_cost_the_restore(tmp_path, caplog, failure):
    import logging
    import os

    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=20",
                    "-f", "lavfi", "-i", "sine=duration=20", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    raw = tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0", "-g",
                    "100", "-keyint_min", "100", "-sc_threshold", "0", "-f", "h264", str(raw)], check=True)
    live = tmp_path / "live"
    if failure == "not a folder":
        live.write_text("a file")
    else:
        live.mkdir()
    if failure == "unwritable":
        if os.name == "nt" or os.geteuid() == 0:
            pytest.skip("the folder cannot be made unwritable here")
        live.chmod(0o500)
    data = raw.read_bytes()
    with caplog.at_level(logging.WARNING):
        m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 20.0, live_dir=live)
        m.stdin.write(data[: len(data) // 2])
        m.stdin.flush()
        if failure == "removed":
            for _ in range(100):
                if list(live.glob("seg_*.m4s")):
                    break
                time.sleep(0.1)
            live.rename(tmp_path / "removed-live")
        m.stdin.write(data[len(data) // 2 :])
        m.close()
        m.new_files()
    if failure == "unwritable":
        live.chmod(0o700)
    assert "the live stream stopped" in caplog.text and "the restore goes on" in caplog.text
    final = _streams_of(tmp_path / "o.mp4")
    assert len(final["video"]) == 500 and max(final["audio"]) > 19.8 and m.failure() is None


def test_mac_mux_worker_can_report_large_errors_before_reading_input(tmp_path, monkeypatch):
    from kukkiri import mux

    spawn = subprocess.Popen

    def noisy_worker(args, **kwargs):
        script = "import sys; sys.stderr.write('x' * 1048576 + 'failed'); sys.stderr.flush(); sys.exit(7)"
        return spawn([args[0], "-c", script], **kwargs)

    monkeypatch.setattr(mux.sys, "platform", "darwin")
    monkeypatch.setattr(mux.subprocess, "Popen", noisy_worker)
    worker = mux.GrowingMp4(tmp_path / "src", tmp_path / "dst", 24, 1)
    try:
        assert worker._proc.wait(timeout=10) == 7
        assert "code 7" in str(worker.error) and str(worker.error).endswith("failed")
        assert len(str(worker.error)) < 2100
    finally:
        worker.close(stopping=True)
