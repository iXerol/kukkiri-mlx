import os
import shutil
import subprocess
import time
from pathlib import Path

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


@pytest.mark.parametrize("existing", [False, True])
def test_a_final_pass_that_loses_the_video_keeps_the_restore(tmp_path, existing):
    src = _source(tmp_path / "src.mp4", 3, ["-c:a", "aac"])
    fake = tmp_path / "ffmpeg.sh"
    fake.write_text(f'#!/bin/sh\nfor out; do :; done\nexec ffmpeg -v error -y -i "{src}" -vn -c copy "$out"\n')
    fake.chmod(0o755)
    dst = tmp_path / "o.mp4"
    if existing:
        dst.write_bytes(b"existing output")
    m = LiveMuxer(src, dst, 25.0, 3.0, ffmpeg=str(fake))
    m.stdin.write(_raw(src, tmp_path / "v.h264"))
    with pytest.raises(RuntimeError, match="no video track.*unfinished"):
        m.close()
    assert (tmp_path / "o.unfinished.mp4").exists()
    assert dst.read_bytes() == b"existing output" if existing else not dst.exists()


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
    assert sorted(p.name for p in live.iterdir() if not p.name.startswith(".kukkiri-")) in (["notes.txt"], ["init.mp4", "notes.txt"])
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


@pytest.mark.parametrize("fps", ["25", "30000/1001"])
def test_direct_playback_with_default_keyframe_interval(tmp_path, fps):
    from fractions import Fraction

    from kukkiri.mux import partial_path
    from kukkiri.watch import playable

    rate = float(Fraction(fps))
    src, raw = tmp_path / "src.mp4", tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={fps}:duration=12",
                    "-f", "lavfi", "-i", "sine=duration=12", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0", "-f", "h264", str(raw)], check=True)
    m = LiveMuxer(src, tmp_path / "o.mp4", rate, 12.0)
    part = tmp_path / "part.mp4"
    m.stdin.write(raw.read_bytes())
    m.growing.close()
    shutil.copy(partial_path(tmp_path / "o.mp4"), part)
    m.close()
    assert playable(part)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(part), "-f", "null", "-"], check=True)


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_the_restored_video_says_what_it_was_restored_with_and_is_otherwise_the_same(tmp_path, ext):
    import json

    from kukkiri.mux import output_comment

    src, raw = tmp_path / "src.mp4", tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=3",
                    "-f", "lavfi", "-i", "sine=duration=3", "-pix_fmt", "yuv420p", "-c:a", "aac", "-metadata", "title=the source's",
                    "-metadata", "comment=the source's", str(src)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0",
                    "-f", "h264", str(raw)], check=True)
    text = output_comment({"kukkiri": "1.2.3", "model": "kiyo-ltx-v1.1", "ltx_strength": 1.0, "sensitivity": "normal",
                           "ltx_min_size": 0.09})
    assert text == "restored with kukkiri 1.2.3, kiyo-ltx-v1.1, strength 1, sensitivity normal, min area 9%"
    assert output_comment({"kukkiri": "1.2.3", "model": "kiyo-v4", "sensitivity": "high"}) == "restored with kukkiri 1.2.3, kiyo-v4, sensitivity high"

    def made(name, **kw):
        out = tmp_path / f"{name}.{ext}"
        m = LiveMuxer(src, out, 25.0, 3.0, **kw)
        m.stdin.write(raw.read_bytes())
        m.close()
        tags = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(out)],
                                         capture_output=True, text=True, check=True).stdout)["format"].get("tags", {})
        streams = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(out), "-map", "0", "-c", "copy", "-f",
                                  "streamhash", "-"], capture_output=True, text=True, check=True).stdout
        return {k.lower(): v for k, v in tags.items()}, streams, out.stat().st_size

    plain, tagged = made("plain"), made("tagged", comment=text)
    assert tagged[0]["comment"] == text and "comment" not in plain[0] and "title" not in tagged[0]
    assert tagged[1] == plain[1] and 0 < tagged[2] - plain[2] < 400


@pytest.mark.parametrize("cut", [0.1, 0.5])
def test_a_stopped_live_set_that_will_be_resumed_is_left_open(tmp_path, cut):
    src, raw, live = tmp_path / "src.mp4", tmp_path / "v.h264", tmp_path / "live"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=20",
                    "-f", "lavfi", "-i", "sine=duration=20", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0", "-g",
                    "100", "-keyint_min", "100", "-sc_threshold", "0", "-f", "h264", str(raw)], check=True)
    data = raw.read_bytes()

    def run(share: float, stop: bool) -> dict:
        m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 20.0, live_dir=live)
        m.stdin.write(data[: int(share * len(data))])
        m.kill(resumable=True) if stop else m.close()
        return {p.name: p.read_bytes() for p in live.glob("seg_*.m4s")}

    stopped = run(cut, stop=True)
    playlist = (live / "index.m3u8").read_text() if (live / "index.m3u8").exists() else ""
    assert "#EXT-X-ENDLIST" not in playlist and playlist.count("seg_") == len(stopped) == (0 if cut < 0.2 else 2)
    assert not list(live.glob("*.tmp"))
    whole = run(1.0, stop=False)
    assert len(whole) == 5 and all(whole[name] == seg for name, seg in stopped.items())


@pytest.mark.parametrize("held", [2, 1000])
def test_a_stopped_live_set_is_left_open_while_a_player_reads_its_playlist(tmp_path, monkeypatch, held):
    from kukkiri import mux

    playlist, tries, replace = tmp_path / "index.m3u8", [], Path.replace
    playlist.write_text("#EXTM3U\nseg_00000.m4s\n")
    for name in ("seg_00000.m4s", "seg_00001.m4s"):
        (tmp_path / name).write_text("x")

    def busy(self, target):
        tries.append(target)
        if len(tries) <= held:
            raise PermissionError(13, "in use")
        return replace(self, target)

    class Container:
        def close(self):
            playlist.write_text("#EXTM3U\nseg_00000.m4s\nseg_00001.m4s\n#EXT-X-ENDLIST\n")

    monkeypatch.setattr(Path, "replace", busy)
    monkeypatch.setattr(mux.time, "sleep", lambda s: None)
    mux._close_unfinished(Container(), tmp_path)
    assert playlist.read_text() == "#EXTM3U\nseg_00000.m4s\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.m3u8", "seg_00000.m4s"]


def test_interrupted_restore_preserves_playable_video_and_previous_attempts(tmp_path):
    src = _source(tmp_path / "src.mp4", 3, ["-c:a", "aac"])
    dst = tmp_path / "o.mp4"
    old = tmp_path / "o.mp4.part"
    old.write_bytes(b"previous attempt")
    m = LiveMuxer(src, dst, 25.0, 6.0)
    m.stdin.write(_raw(src, tmp_path / "v.h264"))
    m.kill()
    assert (tmp_path / "o.unfinished.mp4").read_bytes() == b"previous attempt"
    kept = tmp_path / "o.unfinished.2.mp4"
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                             "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(kept)],
                            capture_output=True, text=True, check=True)
    assert int(result.stdout.strip()) == 75
    assert not dst.exists()


def test_interrupt_during_final_mux_keeps_previous_output(tmp_path, monkeypatch):
    src = _source(tmp_path / "src.mp4", 3, ["-c:a", "aac"])
    dst = tmp_path / "out.mp4"
    dst.write_bytes(b"previous output")
    m = LiveMuxer(src, dst, 25.0, 3.0)
    m.stdin.write(_raw(src, tmp_path / "v.h264"))
    m.growing.close()

    def interrupt(staged):
        staged.write_bytes(b"incomplete mux")
        raise KeyboardInterrupt

    monkeypatch.setattr(m, "_finish", interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.close()
    assert dst.read_bytes() == b"previous output"
    assert (tmp_path / "out.unfinished.mp4").stat().st_size > 0
    assert not list(tmp_path.glob("*.kukkiri-job"))


def test_next_final_mux_reclaims_abandoned_stage(tmp_path):
    import sys
    from kukkiri.mux import final_stage
    from kukkiri.split import JobBusy

    dst = tmp_path / "movie.mp4"
    code = """
import os, sys
from pathlib import Path
from kukkiri.mux import final_stage
with final_stage(Path(sys.argv[1])) as staged:
    staged.write_bytes(b'partial mux')
    os._exit(7)
"""
    assert subprocess.run([sys.executable, "-c", code, str(dst)]).returncode == 7
    with final_stage(dst) as staged:
        assert not list(staged.parent.iterdir())
        staged.write_bytes(b"active")
        with pytest.raises(JobBusy):
            with final_stage(dst):
                pytest.fail("overlapping final mux")
        assert staged.read_bytes() == b"active"
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="requires inherited file descriptors")
def test_late_mac_worker_cannot_overwrite_a_reused_part_path(tmp_path, monkeypatch):
    from kukkiri import mux

    src = _source(tmp_path / "src.mp4", 2, ["-c:a", "aac"])
    raw = _raw(src, tmp_path / "raw.h264")
    part, kept = tmp_path / "out.mp4.part", tmp_path / "out.unfinished.mp4"
    monkeypatch.setattr(mux.sys, "platform", "darwin")
    worker = mux.GrowingMp4(src, part, 25, 2)
    try:
        # A replacement job takes over before the old encoder feeds any bytes.
        if part.exists():
            part.rename(kept)
        part.write_bytes(b"new attempt")
        worker.stdin.write(raw)
    finally:
        worker.close()
    assert worker.error is None
    assert part.read_bytes() == b"new attempt"
    assert len(_streams_of(kept)["video"]) == 50


@pytest.mark.skipif(os.name != "posix", reason="requires inherited file descriptors")
def test_late_mac_worker_cannot_publish_over_new_live_stream(tmp_path, monkeypatch):
    from kukkiri import mux

    monkeypatch.setattr(mux.sys, "platform", "darwin")
    src = _source(tmp_path / "src.mp4", 3, ["-c:a", "aac"])
    raw = _raw(src, tmp_path / "video.h264")
    dst, live = tmp_path / "out.mp4", tmp_path / "live"
    old = LiveMuxer(src, dst, 25, 3, live_dir=live)
    try:
        # Release the parent's locks and publisher while the worker is
        # still waiting for its first bytes, as after a parent crash.
        old._resources.close()
        new = LiveMuxer(src, dst, 25, 3, live_dir=live)
        new.stdin.write(raw)
        new.close()
        before = {p.name: p.read_bytes() for p in live.iterdir()}
        assert "seg_00000.m4s" in before and "index.m3u8" in before
        old.stdin.write(raw[:len(raw) // 2])
    finally:
        old.growing.close(stopping=True)
    assert {p.name: p.read_bytes() for p in live.iterdir()} == before


def test_another_output_cannot_clear_an_active_live_directory(tmp_path):
    src = _source(tmp_path / "src.mp4", 2, ["-c:a", "aac"])
    raw = _raw(src, tmp_path / "video.h264")
    live = tmp_path / "live"
    first = LiveMuxer(src, tmp_path / "first.mp4", 25, 2, live_dir=live)
    try:
        second = LiveMuxer(src, tmp_path / "second.mp4", 25, 2, live_dir=live)
        second.stdin.write(raw)
        second.close()
        assert (tmp_path / "second.mp4").exists()
        assert second.new_files() == [] and not (live / "index.m3u8").exists()
        first.stdin.write(raw)
        first.close()
        assert (live / "index.m3u8").exists()
    finally:
        first.kill()


def test_variable_timing_requires_pyav(tmp_path, monkeypatch):
    from kukkiri import mux

    monkeypatch.setattr(mux, "_has_av", lambda: False)
    dst = tmp_path / "out.mp4"
    dst.write_bytes(b"existing output")
    with pytest.raises(RuntimeError, match="PyAV is required"):
        mux.LiveMuxer(tmp_path / "src.mp4", dst, 25, 1, timeline=mux.FrameTimeline(1000, (40, 80)))
    assert dst.read_bytes() == b"existing output"


def test_an_audio_packet_repeating_the_previous_timestamp_does_not_stop_the_mux(tmp_path):
    import av

    clean = _source(tmp_path / "clean.mp4", 4, ["-c:a", "aac"])
    src = tmp_path / "src.mkv"
    with av.open(str(clean)) as i, av.open(str(src), "w") as o:
        vs, as_ = o.add_stream_from_template(i.streams.video[0]), o.add_stream_from_template(i.streams.audio[0])
        n = 0
        for pkt in i.demux():
            if pkt.size == 0:
                continue
            is_audio = pkt.stream.type == "audio"
            pkt.stream = as_ if is_audio else vs
            if is_audio and n == 2:
                o.mux(pkt)
                twin = av.Packet(bytes(pkt))
                twin.pts, twin.dts, twin.time_base, twin.stream = pkt.pts, pkt.dts, pkt.time_base, as_
                o.mux(twin)
            else:
                o.mux(pkt)
            n += is_audio
    data = _raw(clean, tmp_path / "v.h264")
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 4.0)
    m.stdin.write(data)
    m.close()
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0",
                          str(tmp_path / "o.mp4")], capture_output=True, text=True, check=True).stdout.split()
    durations = dict(line.split(",") for line in out)
    assert abs(float(durations["video"]) - 4) < 0.1 and abs(float(durations["audio"]) - 4) < 0.1


def test_a_source_tag_that_is_not_utf8_does_not_stop_the_mux(tmp_path):
    import av

    clean = _source(tmp_path / "clean.mp4", 2, ["-c:a", "aac"])
    src = tmp_path / "src.mkv"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(clean), "-c", "copy",
                    "-metadata:s:a:0", "title=QXQXQXQXQXQXQXQXQXQX", str(src)], check=True)
    raw = src.read_bytes()
    at = raw.index(b"QXQXQXQXQXQXQXQXQXQX") + 8
    src.write_bytes(raw[:at] + b"\x8f\x8e\x8d" + raw[at + 3:])
    if int(av.__version__.split(".")[0]) < 19:
        with pytest.raises(UnicodeDecodeError):
            av.open(str(src)).close()
    data = _raw(clean, tmp_path / "v.h264")
    m = LiveMuxer(src, tmp_path / "o.mp4", 25.0, 2.0)
    m.stdin.write(data)
    m.close()
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0",
                          str(tmp_path / "o.mp4")], capture_output=True, text=True, check=True).stdout.split()
    durations = dict(line.split(",") for line in out)
    assert abs(float(durations["video"]) - 2) < 0.1 and abs(float(durations["audio"]) - 2) < 0.1


def _wrap_audio_edit_list(path: Path, short: int = 0, count: int | None = None) -> int:
    import struct

    from kukkiri.mux import _boxes

    data = bytearray(path.read_bytes())
    for kind, a, b in _boxes(data):
        if kind != b"moov":
            continue
        for kind, ta, tb in _boxes(data, a, b):
            if kind != b"trak" or b"soun" not in bytes(data[ta:tb]):
                continue
            edts = next((x, y) for k, x, y in _boxes(data, ta, tb) if k == b"edts")
            ea, eb = next((x, y) for k, x, y in _boxes(data, *edts) if k == b"elst")
            assert data[ea] == 1 and struct.unpack_from(">I", data, ea + 4)[0] == 1
            duration, media_time = struct.unpack_from(">Qq", data, ea + 8)
            wrapped = (duration - short) % 2**32
            rate = struct.unpack_from(">hh", data, ea + 24)
            box = struct.pack(">I4sB3xIIihh", 28, b"elst", 0, 1 if count is None else count, wrapped, media_time, *rate)
            data[ea - 8 : eb] = box + struct.pack(">I4s", 8, b"free")
            path.write_bytes(bytes(data))
            return wrapped
    raise AssertionError("no audio edit list")


def _audio_seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def test_an_audio_edit_list_that_overflowed_does_not_cut_the_audio(tmp_path):
    from kukkiri.mux import audio_edit_list_wrapped

    src, raw = tmp_path / "src.mp4", tmp_path / "v.h264"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "color=size=64x64:rate=1:duration=600",
                    "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "600", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                    "-c:a", "aac", "-b:a", "8k", "-movie_timescale", "10000000", str(src)], check=True)
    assert audio_edit_list_wrapped(src) is None
    whole = _audio_seconds(src)
    assert whole > 599
    intact = tmp_path / "intact_src.mp4"
    shutil.copy(src, intact)
    wrapped = _wrap_audio_edit_list(src)
    assert abs(wrapped / 1e7 - (whole - 2**32 / 1e7)) < 1
    assert _audio_seconds(src) < 200 and audio_edit_list_wrapped(src) == -1024 / 8000
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "copy", "-f", "h264", str(raw)],
                   check=True)
    for source, out in ((src, tmp_path / "o.mp4"), (intact, tmp_path / "intact.mp4")):
        m = LiveMuxer(source, out, 1.0, 600.0)
        m.stdin.write(raw.read_bytes())
        m.close()
    probe = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=start_time,duration,nb_frames:packet=pts",
             "-read_intervals", "%+#3", "-of", "csv=p=0"]
    got, want = (subprocess.run(probe + [str(f)], capture_output=True, text=True, check=True).stdout
                 for f in (tmp_path / "o.mp4", tmp_path / "intact.mp4"))
    assert got == want and abs(_audio_seconds(tmp_path / "o.mp4") - 600) < 1


@pytest.mark.parametrize("edit", ["none", "cut"])
def test_ordinary_and_cut_audio_edit_lists_are_left_alone(tmp_path, edit):
    from kukkiri.mux import audio_edit_list_wrapped

    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=30",
                    "-f", "lavfi", "-i", "sine=duration=30", "-pix_fmt", "yuv420p", "-g", "250", "-c:a", "aac",
                    "-movie_timescale", "10000000", str(src)], check=True)
    if edit == "cut":
        cut = tmp_path / "cut.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-ss", "7.3", "-i", str(src), "-t", "12", "-c", "copy",
                        str(cut)], check=True)
        src = cut
    assert audio_edit_list_wrapped(src) is None
    assert audio_edit_list_wrapped(tmp_path / "missing.mp4") is None and audio_edit_list_wrapped(Path(__file__)) is None


def _wrap_video_mdhd(path: Path) -> None:
    import struct

    from kukkiri.mux import _boxes

    data = bytearray(path.read_bytes())
    moov = next((a, b) for k, a, b in _boxes(data) if k == b"moov")
    for kind, ta, tb in _boxes(data, *moov):
        if kind != b"trak" or b"vide" not in bytes(data[ta:tb]):
            continue
        mdia = next((x, y) for k, x, y in _boxes(data, ta, tb) if k == b"mdia")
        ma, mb = next((x, y) for k, x, y in _boxes(data, *mdia) if k == b"mdhd")
        assert data[ma] == 1 and mb - ma == 36
        created, modified, scale, duration = struct.unpack_from(">QQIQ", data, ma + 4)
        assert duration >= 2**32
        rest = bytes(data[ma + 32 : mb])
        box = struct.pack(">I4sB3xIIII", 32, b"mdhd", 0, created % 2**32, modified % 2**32, scale, duration % 2**32) + rest
        data[ma - 8 : mb] = box + struct.pack(">I4s", 12, b"free") + bytes(4)
        path.write_bytes(bytes(data))
        return
    raise AssertionError("no video track")


def _long_source(path: Path, tracks: int = 1, video_s: int = 600, video_scale: int | None = None) -> None:
    audio = [a for _ in range(tracks) for a in ("-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono")]
    maps = [m for i in range(tracks + 1) for m in ("-map", str(i))]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", f"color=size=64x64:rate=1:duration={video_s}",
                    *audio, *maps, "-t", "600", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-b:a", "8k",
                    *(["-video_track_timescale", str(video_scale)] if video_scale else []),
                    "-movie_timescale", "10000000", str(path)], check=True)


def test_the_preview_part_has_the_audio_where_the_intact_source_has_it(tmp_path, monkeypatch):
    src, intact, raw = tmp_path / "src.mp4", tmp_path / "intact.mp4", tmp_path / "v.h264"
    _long_source(src)
    shutil.copy(src, intact)
    _wrap_audio_edit_list(src)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", "-c:v", "copy", "-f", "h264", str(raw)],
                   check=True)
    monkeypatch.setenv("KUKKIRI_KEEP_PART", "1")
    parts = []
    for source in (src, intact):
        out = tmp_path / f"o_{source.stem}.mp4"
        m = LiveMuxer(source, out, 1.0, 600.0)
        m.stdin.write(raw.read_bytes())
        m.close()
        parts.append(out.with_name(out.name + ".part"))
    probe = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0"]
    got, want = (subprocess.run(probe + [str(p)], capture_output=True, text=True, check=True).stdout for p in parts)
    assert got == want and len(got.split()) > 4000


def test_with_several_audio_tracks_nothing_is_moved(tmp_path, caplog):
    from kukkiri.mux import audio_edit_list_wrapped

    src = tmp_path / "src.mp4"
    _long_source(src, tracks=2)
    _wrap_audio_edit_list(src)
    with caplog.at_level("WARNING", logger="kukkiri.mux"):
        assert audio_edit_list_wrapped(src) is None
    assert "several audio tracks" in caplog.text


@pytest.mark.parametrize("short", [5_000_000, -5_000_000, 3_000_000])
def test_an_edit_list_that_only_looks_wrapped_is_obeyed(tmp_path, short):
    from kukkiri.mux import audio_edit_list_wrapped

    src = tmp_path / "src.mp4"
    _long_source(src)
    _wrap_audio_edit_list(src, short=short)
    assert audio_edit_list_wrapped(src) is None


@pytest.mark.parametrize("damage", ["elst count", "stts count", "truncated"])
def test_a_damaged_index_is_read_as_before(tmp_path, damage):
    import struct

    from kukkiri.mux import _boxes, audio_edit_list_wrapped

    src = tmp_path / "src.mp4"
    _long_source(src)
    if damage == "elst count":
        _wrap_audio_edit_list(src, count=0xFFFFFFFF)
    else:
        _wrap_audio_edit_list(src)
        data = bytearray(src.read_bytes())
        if damage == "truncated":
            moov = next(a for k, a, b in _boxes(data) if k == b"moov")
            data = data[: moov + 400]
        else:
            at = bytes(data).rfind(b"stts")
            struct.pack_into(">I", data, at + 8, 0x7FFFFFFF)
        src.write_bytes(bytes(data))
    t = time.time()
    assert audio_edit_list_wrapped(src) is None
    assert time.time() - t < 1


def test_a_wrap_length_cut_of_audio_longer_than_the_video_is_obeyed(tmp_path):
    from kukkiri.mux import audio_edit_list_wrapped

    src = tmp_path / "src.mp4"
    _long_source(src, video_s=590)
    _wrap_audio_edit_list(src)
    assert audio_edit_list_wrapped(src) is None


def test_a_wrapped_video_length_does_not_stop_the_repair(tmp_path):
    import json

    from kukkiri.mux import audio_edit_list_wrapped

    src = tmp_path / "src.mp4"
    _long_source(src, video_scale=10_000_000)
    _wrap_video_mdhd(src)
    _wrap_audio_edit_list(src)
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base",
                                      "-of", "json", str(src)], capture_output=True, text=True, check=True).stdout)
    assert info["streams"][0]["time_base"] == "1/10000000"
    assert audio_edit_list_wrapped(src) == -1024 / 8000
