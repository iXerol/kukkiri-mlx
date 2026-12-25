import json
import logging
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from kukkiri import cli, video_io
from kukkiri.mux import LiveMuxer

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

SRT = "1\n00:00:00,500 --> 00:00:01,500\nfirst\n\n2\n00:00:02,500 --> 00:00:03,000\nsecond\n"


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-nostdin", *map(str, args)], check=True)


def _plain(path, seconds=4):
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate=25:duration={seconds}", "-f", "lavfi", "-i",
            f"sine=duration={seconds}", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "0", "-c:a", "aac", path)
    return path


def _raw(src, path):
    _ffmpeg("-i", src, "-an", "-c:v", "copy", "-f", "h264", path)
    return path.read_bytes()


def _image_track(path):
    out = b""
    for n, (seconds, state) in enumerate([(0.5, 0x80), (1.5, 0x00)]):
        composition = struct.pack(">HHBHBBBB", 160, 120, 0x10, n, state, 0, 0, 0)
        for kind, body in ((0x16, composition), (0x80, b"")):
            out += b"PG" + struct.pack(">IIBH", int(seconds * 90000), 0, kind, len(body)) + body
    path.write_bytes(out)
    return path


def _source(tmp_path, plain, name="source.mkv", image=True, font=False, flags="forced", srt=SRT):
    (tmp_path / "c.srt").write_text(srt)
    extra = ["-i", _image_track(tmp_path / "c.sup")] if image else []
    maps = ["-map", "2:s"] if image else []
    if font:
        (tmp_path / "f.ttf").write_bytes(b"\0" * 64)
        maps += ["-attach", tmp_path / "f.ttf", "-metadata:s:t", "mimetype=font/ttf"]
    _ffmpeg("-i", plain, "-i", tmp_path / "c.srt", *extra, "-map", "0", "-map", "1:s", "-map", "1:s", *maps, "-c", "copy",
            "-c:s:1", "ass", "-metadata:s:s:0", "language=eng", "-metadata:s:s:1", "language=kor",
            "-disposition:s:0", "0", "-disposition:s:1", flags, tmp_path / name)
    return tmp_path / name


def _streams(path, kind=None):
    got = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name:stream_tags=language:stream_disposition=default,forced", "-of", "json", str(path)],
        text=True))["streams"]
    return [s for s in got if kind is None or s["codec_type"] == kind]


def _cues(path, track=0):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:s:{track}", "-f", "srt",
                                    "-"], text=True)


def _mux(plain, dst, subtitles, tmp_path, **kw):
    mux = LiveMuxer(plain, dst, 25, 4, subtitles=subtitles, **kw)
    mux.stdin.write(_raw(plain, tmp_path / "v.h264"))
    mux.close()
    return dst


def _ttml_source(tmp_path, plain):
    (tmp_path / "c.srt").write_text(SRT)
    source = tmp_path / "ttml.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(plain), "-i", str(tmp_path / "c.srt"),
                           "-map", "0", "-map", "1:s", "-c", "copy", "-c:s", "ttml", str(source)])
    if made.returncode != 0:
        pytest.skip("this ffmpeg does not write ttml into mp4")
    return source


@pytest.mark.parametrize("live", [False, True])
def test_mp4_gets_the_text_tracks_as_mov_text_and_skips_image_ones(tmp_path, live):
    plain = _plain(tmp_path / "plain.mp4")
    source = _source(tmp_path, plain, flags="default+forced")
    out = _mux(plain, tmp_path / "o.mp4", source, tmp_path, live_dir=tmp_path / "live" if live else None)
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio", "subtitle", "subtitle"]
    subs = _streams(out, "subtitle")
    assert [s["codec_name"] for s in subs] == ["mov_text", "mov_text"]
    assert [s["tags"]["language"] for s in subs] == ["eng", "kor"]
    assert [s["disposition"]["default"] for s in subs] == [0, 1]
    assert [s["disposition"]["forced"] for s in subs] in ([0, 1], [0, 0])
    assert "first" in _cues(out) and "second" in _cues(out, 1)
    assert not list(tmp_path.glob("o.subtitles*"))


def test_subtitles_of_the_restored_file_itself(tmp_path):
    source = _source(tmp_path, _plain(tmp_path / "plain.mp4"), image=False)
    out = _mux(source, tmp_path / "o.mp4", source, tmp_path)
    assert [s["codec_name"] for s in _streams(out)] == ["h264", "aac", "mov_text", "mov_text"]


def test_mkv_keeps_every_track_as_it_is(tmp_path):
    plain = _plain(tmp_path / "plain.mp4")
    source = _source(tmp_path, plain, font=True)
    out = _mux(plain, tmp_path / "o.mkv", source, tmp_path)
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio", "subtitle", "subtitle", "subtitle", "attachment"]
    assert _streams(out, "subtitle") == _streams(source, "subtitle")
    assert [s["codec_name"] for s in _streams(out, "subtitle")] == ["subrip", "ass", "hdmv_pgs_subtitle"]


def test_mkv_takes_mp4_subtitles_as_srt(tmp_path):
    plain = _plain(tmp_path / "plain.mp4")
    (tmp_path / "c.srt").write_text(SRT)
    _ffmpeg("-i", plain, "-i", tmp_path / "c.srt", "-map", "0", "-map", "1:s", "-c", "copy", "-c:s", "mov_text",
            tmp_path / "source.mp4")
    out = _mux(plain, tmp_path / "o.mkv", tmp_path / "source.mp4", tmp_path)
    assert [s["codec_name"] for s in _streams(out, "subtitle")] == ["subrip"]


def test_a_format_outside_the_list_is_left_out_not_converted(tmp_path, capsys):
    plain = _plain(tmp_path / "plain.mp4")
    source = _ttml_source(tmp_path, plain)
    assert video_io.subtitle_codecs(source) == ["ttml"]
    assert cli._subtitle_source(source, tmp_path / "o.mp4") is None
    assert "1 of 1 subtitle tracks not kept" in capsys.readouterr().err
    out = _mux(plain, tmp_path / "o.mp4", source, tmp_path)
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio"]


def test_which_tracks_go_where():
    codecs = ["subrip", "hdmv_pgs_subtitle", "ass", "dvd_subtitle", "eia_608", "webvtt", "mov_text", "text", "ssa", "srt"]
    opts, left = video_io.subtitle_options(codecs, Path("o.mp4"), 2)
    assert left == 3
    assert opts == ["-map", "2:s:0", "-map", "2:s:2", "-map", "2:s:5", "-map", "2:s:6", "-map", "2:s:7", "-map", "2:s:8",
                    "-map", "2:s:9", "-c:s", "mov_text", "-disposition:s", "+0"]
    assert video_io.subtitle_options(["dvd_subtitle"], Path("o.mp4"), 1) == ([], 1)
    assert video_io.subtitle_options([], Path("o.mkv"), 1) == ([], 0)
    opts, left = video_io.subtitle_options(codecs, Path("o.MKV"), 1)
    assert left == 0 and opts == ["-map", "1:s", "-map", "1:t?", "-c:s", "copy", "-c:t", "copy", "-c:s:6", "srt",
                                 "-disposition:s", "+0"]


def test_one_line_says_how_many_tracks_are_not_kept(tmp_path, capsys):
    source = _source(tmp_path, _plain(tmp_path / "plain.mp4", 1))
    assert cli._subtitle_source(source, tmp_path / "o.mp4") == source
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and "1 of 3 subtitle tracks not kept" in lines[0] and ".mkv" in lines[0]
    assert cli._subtitle_source(source, tmp_path / "o.mkv") == source
    assert capsys.readouterr().err == ""
    assert cli._subtitle_source(tmp_path / "plain.mp4", tmp_path / "o.mp4") is None
    assert cli._subtitle_source(tmp_path / "missing.mp4", tmp_path / "o.mp4") is None
    assert capsys.readouterr().err == ""


def test_a_section_restore_leaves_subtitles_out_and_says_so(tmp_path, capsys):
    source = _source(tmp_path, _plain(tmp_path / "plain.mp4", 1))
    assert cli._subtitle_source(source, tmp_path / "o.mkv", section=True) is None
    assert capsys.readouterr().err.strip() == "subtitles are not kept when only a section is restored"


def test_a_mux_that_fails_on_the_subtitles_is_done_again_without_them(tmp_path, monkeypatch, caplog):
    plain = _plain(tmp_path / "plain.mp4")
    source = _source(tmp_path, plain, image=False)
    monkeypatch.setattr(video_io, "subtitle_options", lambda codecs, out, at: (["-map", f"{at}:s", "-c:s", "no_such"], 0))
    with caplog.at_level(logging.WARNING):
        out = _mux(plain, tmp_path / "o.mp4", source, tmp_path)
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio"]
    assert "could not keep the subtitles" in caplog.text
    assert sorted(p.name for p in tmp_path.glob("o*")) == ["o.mp4"]


def test_a_track_mkv_refuses_does_not_cost_the_restore(tmp_path, caplog):
    plain = _plain(tmp_path / "plain.mp4")
    source = _ttml_source(tmp_path, plain)
    with caplog.at_level(logging.WARNING):
        out = _mux(plain, tmp_path / "o.mkv", source, tmp_path)
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio"]
    assert "could not keep the subtitles" in caplog.text


def test_add_subtitles_keeps_the_video_when_the_copy_fails(tmp_path, monkeypatch, caplog):
    plain = _plain(tmp_path / "plain.mp4", 1)
    source = _source(tmp_path, plain, image=False)
    video = tmp_path / "v.mp4"
    shutil.copy(plain, video)
    monkeypatch.setattr(video_io, "subtitle_options", lambda codecs, out, at: (["-map", f"{at}:s", "-c:s", "no_such"], 0))
    with caplog.at_level(logging.WARNING):
        assert not video_io.add_subtitles(video, source)
    assert "could not keep the subtitles" in caplog.text
    assert video.read_bytes() == plain.read_bytes() and sorted(p.name for p in tmp_path.glob("v*")) == ["v.mp4"]


def test_add_subtitles_touches_no_other_file(tmp_path, monkeypatch):
    plain = _plain(tmp_path / "plain.mp4", 1)
    source = _source(tmp_path, plain, image=False, name="v.subtitles.mkv")
    other = tmp_path / "v.subtitles.mp4"
    other.write_bytes(b"another file")
    video = tmp_path / "v.mp4"
    shutil.copy(plain, video)
    mode = video.stat().st_mode
    assert video_io.add_subtitles(video, source)
    assert len(_streams(video, "subtitle")) == 2 and other.read_bytes() == b"another file"
    assert video.stat().st_mode == mode
    shutil.copy(plain, video)
    monkeypatch.setattr(video_io, "subtitle_options", lambda codecs, out, at: (["-map", f"{at}:s", "-c:s", "no_such"], 0))
    assert not video_io.add_subtitles(video, source)
    assert other.read_bytes() == b"another file"
    assert sorted(p.name for p in tmp_path.glob("v*")) == ["v.mp4", "v.subtitles.mkv", "v.subtitles.mp4"]


@pytest.mark.parametrize("failing", ["replace", "launch", "unlink", "diagnostics"])
def test_add_subtitles_keeps_the_video_whatever_fails(tmp_path, monkeypatch, caplog, failing):
    plain = _plain(tmp_path / "plain.mp4", 1)
    source = _source(tmp_path, plain, image=False)
    video = tmp_path / "v.mp4"
    shutil.copy(plain, video)
    ffmpeg = "ffmpeg"

    def refuse(*args, **kw):
        raise PermissionError("in use")

    if failing == "replace":
        monkeypatch.setattr(Path, "replace", refuse)
    elif failing == "launch":
        ffmpeg = str(tmp_path / "no_such_ffmpeg")
    elif failing == "unlink":
        monkeypatch.setattr(video_io, "subtitle_options", lambda codecs, out, at: (["-map", f"{at}:s", "-c:s", "no_such"], 0))
        monkeypatch.setattr(Path, "unlink", refuse)
    else:
        script = tmp_path / "ffmpeg.sh"
        script.write_text("#!/bin/sh\nprintf '\\377\\376 no' >&2\nexit 1\n")
        script.chmod(0o755)
        ffmpeg = str(script)
    with caplog.at_level(logging.WARNING):
        assert not video_io.add_subtitles(video, source, ffmpeg)
    monkeypatch.undo()
    assert "could not keep the subtitles" in caplog.text
    assert video.read_bytes() == plain.read_bytes()
    if failing != "unlink":
        assert sorted(p.name for p in tmp_path.glob("v*")) == ["v.mp4"]


def test_a_mux_that_cannot_start_with_the_subtitles_is_done_again_without_them(tmp_path, monkeypatch, caplog):
    plain = _plain(tmp_path / "plain.mp4")
    source = _source(tmp_path, plain, image=False)
    run = subprocess.run

    def no_subtitles(cmd, *args, **kw):
        if "-c:s" in cmd:
            raise OSError("cannot start")
        return run(cmd, *args, **kw)

    monkeypatch.setattr(subprocess, "run", no_subtitles)
    with caplog.at_level(logging.WARNING):
        out = _mux(plain, tmp_path / "o.mp4", source, tmp_path)
    monkeypatch.undo()
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio"]
    assert "could not keep the subtitles" in caplog.text
    assert sorted(p.name for p in tmp_path.glob("o*")) == ["o.mp4"]


LONG = "1\n00:00:00,500 --> 00:00:30,500\nlong\n\n2\n00:00:40,000 --> 00:00:41,000\nlate\n"


def _length(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                          str(path)], text=True))


def _ends(path):
    cues = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                                    "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)], text=True)
    return _length(path), max(sum(map(float, line.split(",")[:2])) for line in cues.split())


def _long_source(tmp_path, name):
    whole = _source(tmp_path, _plain(tmp_path / "whole.mp4", 60), image=False, srt=LONG)
    if name.endswith(".mp4"):
        _ffmpeg("-i", whole, "-map", "0", "-c", "copy", "-c:s", "mov_text", tmp_path / name)
        whole = tmp_path / name
    _ffmpeg("-t", 4, "-i", tmp_path / "whole.mp4", "-c", "copy", tmp_path / "plain.mp4")
    return whole, tmp_path / "plain.mp4"


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("source", ["source.mkv", "source.mp4"])
@pytest.mark.parametrize("out", ["o.mp4", "o.mkv"])
def test_cues_end_with_the_video(tmp_path, source, out, live):
    if not video_io._shortens_packets("ffmpeg"):
        pytest.skip("this ffmpeg cannot shorten a cue")
    whole, plain = _long_source(tmp_path, source)
    out = _mux(plain, tmp_path / out, whole, tmp_path, live_dir=tmp_path / "live" if live else None)
    length, last = _ends(out)
    assert len(_streams(out, "subtitle")) == 2 and "long" in _cues(out) and "late" not in _cues(out)
    assert length < 4.3 and last < 4.3


@pytest.mark.parametrize("out", ["o.mp4", "o.mkv"])
def test_add_mosaic_ends_cues_with_the_video(tmp_path, out):
    from kukkiri.add_mosaic import add_mosaic

    from tests.test_add_mosaic_video import OneBox

    if not video_io._shortens_packets("ffmpeg"):
        pytest.skip("this ffmpeg cannot shorten a cue")
    whole, _ = _long_source(tmp_path, "source.mkv")
    short = tmp_path / "short.mkv"
    _ffmpeg("-t", 2, "-i", tmp_path / "whole.mp4", "-i", whole, "-map", "0", "-map", "1:s", "-c", "copy", short)
    add_mosaic(short, tmp_path / out, OneBox())
    length, last = _ends(tmp_path / out)
    assert "long" in _cues(tmp_path / out) and length < 2.3 and last < 2.3


@pytest.mark.parametrize("live", [False, True])
def test_a_cue_that_cannot_be_ended_with_the_video_leaves_the_subtitles_out(tmp_path, monkeypatch, caplog, live):
    whole, plain = _long_source(tmp_path, "source.mkv")
    monkeypatch.setattr(video_io, "_shortens_packets", lambda ffmpeg: False)
    with caplog.at_level(logging.WARNING):
        out = _mux(plain, tmp_path / "o.mkv", whole, tmp_path, live_dir=tmp_path / "live" if live else None)
    assert [s["codec_type"] for s in _streams(out)] == ["video", "audio"] and _length(out) < 4.3
    assert "a subtitle runs past the end of the video" in caplog.text
    assert sorted(p.name for p in tmp_path.glob("o*")) == ["o.mkv"]


def test_a_split_restore_hands_the_subtitles_to_its_mux(tmp_path, monkeypatch):
    from kukkiri import split

    seen = {}

    def once(*args, **kw):
        seen.update(kw)
        return "done"

    monkeypatch.setattr(split, "_split_once", once)
    src = tmp_path / "in.mkv"
    assert split.remaster_split(tmp_path / "repaired.mp4", tmp_path / "o.mp4", tmp_path, config=None, gpus=[0],
                                subtitles=src) == "done"
    assert seen["subtitles"] == src


def _restore_args(**kw):
    from types import SimpleNamespace

    return SimpleNamespace(**{"model": "kiyo-v4", "max_1080p": False, "sensitivity": "normal", "keep_fps": False,
                              "full_frame": False, "codec": "h264", "threshold": None, "ffmpeg": "ffmpeg",
                              "previews": False, **kw})


@pytest.mark.parametrize("section", [None, (1.0, 2.0)])
def test_restore_hands_over_the_subtitles_of_the_file_as_given_but_not_for_a_section(tmp_path, monkeypatch, capsys, section):
    from types import SimpleNamespace

    plain = _plain(tmp_path / "plain.mp4", 1)
    source = _source(tmp_path, plain, image=False)
    seen = {}

    def remaster(src, dst, weights, **kw):
        seen.update(kw)
        return SimpleNamespace(fps=25.0, output=dst, frames_touched=1, frames=25, total_s=1.0)

    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)
    if section:
        assert cli._run_remaster(remaster, plain, tmp_path / "o.mp4", tmp_path, _restore_args(), original=source,
                                 section=section) == 0
        assert seen["subtitles"] is None and "subtitles are not kept when only a section" in capsys.readouterr().err
    else:
        assert cli._run_remaster(remaster, source, tmp_path / "o.mp4", tmp_path, _restore_args()) == 0
        assert seen["subtitles"] == source and "subtitle" not in capsys.readouterr().err


@pytest.mark.parametrize("name, codecs", [("out.mp4", ["h264", "aac", "mov_text", "mov_text"]),
                                          ("out.mkv", ["h264", "aac", "subrip", "ass", "hdmv_pgs_subtitle"])])
def test_add_mosaic_keeps_subtitles(tmp_path, name, codecs):
    from kukkiri.add_mosaic import add_mosaic

    from tests.test_add_mosaic_video import OneBox

    source = _source(tmp_path, _plain(tmp_path / "plain.mp4", 4))
    add_mosaic(source, tmp_path / name, OneBox())
    assert [s["codec_name"] for s in _streams(tmp_path / name)] == codecs
    assert "second" in _cues(tmp_path / name, 1)
    assert sorted(p.name for p in tmp_path.glob("out*")) == [name]


def test_add_mosaic_command_keeps_subtitles(tmp_path, monkeypatch, capsys):
    import sys

    from kukkiri import detector, health, limits, weights

    from tests.test_add_mosaic_video import OneBox

    source = _source(tmp_path, _plain(tmp_path / "plain.mp4", 1), name="input.mkv")
    monkeypatch.setattr(cli, "_gpu_problem", lambda: None)
    monkeypatch.setattr(cli, "_setup_line", lambda model, args: "")
    monkeypatch.setattr(cli.os, "_exit", sys.exit)
    monkeypatch.setattr(detector, "CensorDetector", lambda *args, **kwargs: OneBox())
    monkeypatch.setattr(health, "start_log_file", lambda command: None)
    monkeypatch.setattr(limits, "apply", lambda: None)
    monkeypatch.setattr(weights, "missing", lambda *args, **kwargs: [])
    monkeypatch.setattr(weights, "detector_checkpoint", lambda path: path)
    with pytest.raises(SystemExit) as done:
        cli.main(["add-mosaic", str(source), "--weights", str(tmp_path)])
    assert done.value.code == 0
    assert "1 of 3 subtitle tracks not kept" in capsys.readouterr().err
    assert [s["codec_name"] for s in _streams(tmp_path / "input.kukkiri-mosaic.mp4")] == ["h264", "aac", "mov_text", "mov_text"]


@pytest.mark.parametrize("out", ["o.mp4", "o.mkv"])
def test_cues_end_with_a_video_shorter_than_planned(tmp_path, out):
    if not video_io._shortens_packets("ffmpeg"):
        pytest.skip("this ffmpeg cannot shorten a cue")
    whole, plain = _long_source(tmp_path, "source.mkv")
    mux = LiveMuxer(plain, tmp_path / out, 25, 4.8, subtitles=whole)
    mux.stdin.write(_raw(plain, tmp_path / "v.h264"))
    mux.close()
    length, last = _ends(tmp_path / out)
    assert "long" in _cues(tmp_path / out) and length < 4.3 and last < 4.3


@pytest.mark.parametrize("answer", ["not json", "{}", '{"streams": []}', '{"streams": [{}]}'])
@pytest.mark.parametrize("live", [False, True])
def test_a_video_whose_length_cannot_be_read_is_written_without_subtitles(tmp_path, monkeypatch, caplog, live, answer):
    plain = _plain(tmp_path / "plain.mp4")
    source = _source(tmp_path, plain, image=False)
    run = subprocess.run

    def unreadable(cmd, *args, **kw):
        r = run(cmd, *args, **kw)
        if str(plain.parent / "o.mp4.part") == cmd[-1] and "-show_entries" in cmd:
            r.stdout = answer
        return r

    mux = LiveMuxer(plain, tmp_path / "o.mp4", 25, 4, subtitles=source, live_dir=tmp_path / "live" if live else None)
    mux.stdin.write(_raw(plain, tmp_path / "v.h264"))
    monkeypatch.setattr(subprocess, "run", unreadable)
    with caplog.at_level(logging.WARNING):
        mux.close()
    monkeypatch.undo()
    assert [s["codec_type"] for s in _streams(tmp_path / "o.mp4")] == ["video", "audio"]
    assert "could not keep the subtitles" in caplog.text
    assert sorted(p.name for p in tmp_path.glob("o*")) == ["o.mp4"]


def test_added_subtitles_end_with_the_picture_when_the_sound_runs_longer(tmp_path):
    if not video_io._shortens_packets("ffmpeg"):
        pytest.skip("this ffmpeg cannot shorten a cue")
    whole, _ = _long_source(tmp_path, "source.mkv")
    video = tmp_path / "v.mp4"
    _ffmpeg("-t", 4, "-i", tmp_path / "whole.mp4", "-t", 4.8, "-i", tmp_path / "whole.mp4", "-map", "0:v", "-map", "1:a",
            "-c", "copy", video)
    assert video_io.add_subtitles(video, whole)
    _, last = _ends(video)
    assert "long" in _cues(video) and last < 4.3


@pytest.mark.parametrize("source,codec", [("in.mp4", "mov_text"), ("in.mkv", "srt")])
@pytest.mark.parametrize("out", ["out.mp4", "out.mkv"])
def test_cues_are_clipped_to_the_rebased_video(tmp_path, source, codec, out):
    from kukkiri.video_io_gpu import gpu_readable_source

    src = tmp_path / source
    cues = tmp_path / "in.srt"
    cues.write_text("1\n00:00:00,500 --> 00:00:01,000\nearly\n\n2\n00:00:01,500 --> 00:00:02,500\nspans\n\n"
                    "3\n00:00:02,750 --> 00:00:03,000\nlater\n\n4\n00:00:05,500 --> 00:00:06,500\nend\n")
    _ffmpeg("-itsoffset", 2, "-f", "lavfi", "-i", "color=s=128x96:r=25:d=4", "-f", "lavfi", "-i", "sine=d=7",
            "-i", cues, "-map", "0:v", "-map", "1:a", "-map", "2:s", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-bf", 0, "-c:a", "aac", "-c:s", codec, src)
    readable = gpu_readable_source(src, tmp_path)
    result = _cues(_mux(readable, tmp_path / out, src, tmp_path))
    assert "early" not in result
    assert "00:00:00,000 --> 00:00:00,500\nspans" in result
    assert "00:00:00,750 --> 00:00:01,000\nlater" in result
    assert "00:00:03,500 --> 00:00:04,000\nend" in result
