from __future__ import annotations

import functools
import json
import logging
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

from kukkiri.errors import FFmpegError, NoVideoTrack, SourceDecodeError, SourceTruncated
from kukkiri.constants import DEFAULT_CRF, FRAME_EXT
from kukkiri.mux import FrameTimeline
from kukkiri.tools import tool

logger = logging.getLogger(__name__)


@functools.cache
def _ffmpeg_version(ffmpeg: str) -> tuple[int, int]:
    try:
        out = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, errors="replace", timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0, 0
    m = re.match(r"ffmpeg version n?(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


@functools.cache
def _has_fps_mode(ffmpeg: str) -> bool:
    try:
        r = subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=16x16:d=0.1", "-fps_mode", "cfr",
                            "-f", "null", "-"], capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return r.returncode == 0


def frame_rate_mode(ffmpeg: str, mode: str) -> list[str]:
    version = _ffmpeg_version(ffmpeg)
    if (0, 0) < version < (5, 1) or (version == (0, 0) and not _has_fps_mode(ffmpeg)):
        return ["-vsync", {"passthrough": "0"}.get(mode, mode)]
    return ["-fps_mode", mode]


ACCURATE = "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"
TO_BGR = f"scale=in_color_matrix=bt601:out_range=pc:{ACCURATE},format=bgr24"
def from_bgr(matrix: str = "bt601") -> str:
    return (f"scale=out_color_matrix={matrix}:out_range=tv:{ACCURATE},format=yuv420p,"
            "setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown")


FROM_BGR = from_bgr()

EVEN = "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3"}



ENCODE_MAX_SIDE = 4096
VBR_PEAK = 1.25


def encoder_args(codec: str, qp: int, max_bitrate: int | None) -> list[str]:
    hevc = codec == "hevc"
    if sys.platform == "darwin":
        vt = ["-c:v", "hevc_videotoolbox"] if hevc else ["-c:v", "h264_videotoolbox", "-profile:v", "high"]
        if not hevc:
            vt.extend(["-bsf:v", "h264_metadata=chroma_sample_loc_type=0"])
        return [*vt, *(["-b:v", str(max_bitrate)] if max_bitrate else ["-q:v", "80"])]
    lib = ["-c:v", "libx265" if hevc else "libx264", "-preset", "veryfast"]
    if max_bitrate:
        peak = str(int(max_bitrate * VBR_PEAK))
        return [*lib, "-b:v", str(int(max_bitrate)), "-maxrate", peak, "-bufsize", peak]
    return [*lib, "-crf", str(qp + 5 if hevc else qp)]


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"{' '.join(cmd)}\n{proc.stderr[-2000:]}")


def _pixel_shape(text: str) -> tuple[int, int] | None:
    sar = tuple(int(x) for x in text.split(":") if x.isdigit())
    if len(sar) != 2 or 0 in sar:
        return None
    r = Fraction(*sar)
    if abs(r - 1) <= 0.001:
        return None
    small = min(r, 1 / r).limit_denominator(65535)
    if not small:
        return None
    r = small if r < 1 else 1 / small
    return r.numerator, r.denominator


def probe(video: Path) -> dict:
    proc = subprocess.run(
        [
            tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream:format=duration,bit_rate,start_time",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe could not read {Path(video).name}: {proc.stderr.strip()[-300:]}")
    j = json.loads(proc.stdout, strict=False)
    if not j.get("streams"):
        raise NoVideoTrack(f"{Path(video).name} has no usable video track")
    if not all(j["streams"][0].get(k) for k in ("width", "height")):
        raise FFmpegError(f"ffprobe found no usable video stream in {Path(video).name}")
    s, f = j["streams"][0], j.get("format", {})

    def rate(key):
        try:
            return max(0.0, float(Fraction(s.get(key) or "0")))
        except (ValueError, ZeroDivisionError):
            return 0.0

    return {
        "pix_fmt": s.get("pix_fmt"),
        "width": int(s["width"]),
        "height": int(s["height"]),
        "time_base": s.get("time_base"),
        "video_offset": round(float(s.get("start_time", 0)) - float(f.get("start_time", 0)), 6)
                        if "start_time" in s else 0.0,
        "fps": rate("r_frame_rate"),
        "avg_fps": rate("avg_frame_rate"),
        "nb_frames": int(s.get("nb_frames") or 0),
        "duration": float(f.get("duration") or 0.0),
        "video_duration": float(s.get("duration") or f.get("duration") or 0.0),
        "stream_duration": float(s.get("duration") or 0.0),
        "bit_rate": int(s.get("bit_rate") or f.get("bit_rate") or 0),
        "codec": s.get("codec_name") or "",
        "sar": _pixel_shape(s.get("sample_aspect_ratio", "")),
        "rotation": next((float(d["rotation"]) for d in s.get("side_data_list", []) if "rotation" in d), 0.0),
    }


def mp4_timing_args(ffmpeg: str, time_base: str | None) -> list[str]:
    # Preserve both the encoder grid and the MP4 track clock. Changing the
    # latter can change ffprobe's VFR cadence estimate even with identical PTS.
    args = frame_rate_mode(ffmpeg, "passthrough")
    try:
        clock = Fraction(time_base or "0")
    except (ValueError, ZeroDivisionError):
        return args
    if clock > 0:
        args += ["-enc_time_base:v", str(clock), "-video_track_timescale", str(clock.denominator)]
    return args


STANDARD_FPS = (24000 / 1001, 24.0, 25.0, 30000 / 1001, 30.0, 48.0, 50.0, 60000 / 1001, 60.0, 72.0, 90.0, 100.0,
                120000 / 1001, 120.0, 144.0)


def _cadence_fps(video: Path) -> float | None:
    import numpy as np

    pts = np.unique(packet_times(video))
    if len(pts) < 2 or pts[-1] <= pts[0]:
        return None
    rate = (len(pts) - 1) / (pts[-1] - pts[0])
    off = np.abs((pts - pts[0]) - np.arange(len(pts)) / rate).max()
    return rate if off <= max(0.1, 2 / rate) else None


def _dense_fps(video: Path) -> float | None:
    import numpy as np

    try:
        pts = np.unique(packet_times(video))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None
    if len(pts) <= 10:
        return None
    rate = float(np.percentile(10 / (pts[10:] - pts[:-10]), 90))
    near = min(STANDARD_FPS, key=lambda r: abs(r - rate))
    return near if abs(near - rate) <= 0.03 * rate else next((r for r in STANDARD_FPS if r > rate), STANDARD_FPS[-1])


def plausible_fps(declared: float, n_frames: int, duration: float, video: Path | None = None) -> float:
    if not (declared and n_frames and duration):
        return declared
    avg = n_frames / duration
    if abs(declared - avg) <= 0.02 * avg:
        return declared
    cadence = _cadence_fps(video) if video is not None else None
    if cadence is not None:
        # A long final hold lowers the average even for a steady sequence of pictures.
        if abs(cadence - declared) <= 0.001 * declared:
            return declared
        if abs(cadence - avg) <= 0.02 * avg:
            near = min(STANDARD_FPS, key=lambda r: abs(r - cadence))
            return near if n_frames * abs(1 / near - 1 / cadence) <= 0.1 else cadence
    if declared <= 1.5 * avg:
        return declared
    near = min(STANDARD_FPS, key=lambda r: abs(r - avg))
    return near if abs(near - avg) <= 0.01 * avg else avg


class _PacketTiming(NamedTuple):
    pts: tuple[float, ...]
    discarded: int
    complete_packets: int
    ticks: tuple[int, ...]
    tail: int


@functools.lru_cache(maxsize=4)
def _read_times(video: Path, size: int, mtime_ns: int) -> _PacketTiming:
    # Include file state in the cache key when a source is replaced between runs.
    proc = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,pts_time,duration,flags", "-of", "csv=p=0",
         str(video)],
        capture_output=True, text=True, check=True,
    )
    samples = []
    discarded = packets = 0
    last_corrupt = False
    for line in proc.stdout.splitlines():
        fields = line.split(",")
        if len(fields) < 4:
            continue
        tick, t, duration, flags = fields[:4]
        if "D" in flags:
            discarded += 1
        elif tick:
            packets += 1
            last_corrupt = "C" in flags
            if tick != "N/A":
                samples.append((int(tick), float(t), int(duration) if duration not in ("N/A", "") else 0))
    # The demuxer marks a partially present final sample as corrupt. Count
    # packets in decode order before sorting by presentation time for B-frames.
    samples.sort(key=lambda sample: sample[0])
    return _PacketTiming(tuple(s[1] for s in samples), discarded, packets - int(last_corrupt),
                         tuple(s[0] for s in samples), samples[-1][2] if samples else 0)


def _packet_timing(video: Path) -> _PacketTiming:
    stat = video.stat()
    return _read_times(video, stat.st_size, stat.st_mtime_ns)


def visible_frames(video: Path, declared: int) -> int:
    # Edit lists can hide preroll. Never treat missing packets as intentional cuts.
    try:
        packets = _packet_timing(video)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return declared
    return max(0, declared - packets.discarded) if declared else packets.complete_packets


def short_tail(video: Path, decoded: int) -> bool:
    # Missing pictures alone cannot distinguish a clipped file from a fatal
    # decode error inside a fully present final packet.
    try:
        return _packet_timing(video).complete_packets == decoded
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def _packet_times(video: Path) -> tuple[float, ...]:
    return _packet_timing(video).pts


def packet_times(video: Path) -> tuple[float, ...]:
    try:
        return _packet_times(video)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return ()


def check_decode(video: Path, got: int, expected: int, declared: int, fps: float, rc: int, why: str) -> None:
    if not got:
        raise SourceDecodeError(f"no frames could be read from {video.name} ({rc}): {why}")
    lost = expected - got
    if (rc or why or declared) and lost > 0:
        if declared and lost <= 2 and short_tail(video, got):
            return
        raise SourceTruncated(got, expected, fps, why.strip())
    if rc:
        raise SourceDecodeError(f"ffmpeg decoder ended ({rc}): {why}")


def source_timeline(video: Path, info: dict, frames: int) -> FrameTimeline | None:
    import numpy as np

    try:
        clock = Fraction(info.get("time_base") or "0")
        packets = _packet_timing(video)
    except (OSError, subprocess.CalledProcessError, ValueError, ZeroDivisionError):
        return None
    if clock <= 0 or not packets.ticks:
        return None
    if frames != len(packets.ticks):
        logger.warning("%s: incomplete picture timestamps, using a constant-rate fallback", video.name)
        return None

    ticks = np.asarray(packets.ticks, dtype=np.int64)
    pts = (ticks - ticks[0]) * clock.numerator
    if np.any(np.diff(pts) == 0):
        logger.warning("%s: duplicate picture timestamps, spacing coincident pictures by one tick", video.name)
        index = np.arange(len(pts))
        pts = np.maximum.accumulate(pts - index) + index
    tail = packets.tail * clock.numerator
    if tail <= 0:
        tail = round(float(info.get("stream_duration") or 0) * clock.denominator) - int(pts[-1])
    if tail <= 0:
        tail = int(pts[-1] - pts[-2]) if len(pts) > 1 else round(clock.denominator / (info.get("avg_fps") or 30))
    return FrameTimeline(clock.denominator, tuple(np.diff(pts, append=int(pts[-1]) + max(1, tail)).tolist()))


class ClipRange(NamedTuple):
    first: int
    stop: int
    offset: float

    @classmethod
    def from_video(cls, video: Path, info: dict, start: float, duration: float | None) -> ClipRange:
        from bisect import bisect_left

        pts = packet_times(video)
        if not pts or len(pts) != visible_frames(video, info["nb_frames"]):
            raise FFmpegError("Cannot select a frame range without complete video timestamps.")
        # User times are relative to the container. Select [start, end) in
        # presentation order, even when packets arrive out of order.
        origin = pts[0] - info["video_offset"]
        first = bisect_left(pts, round(origin + start, 6))
        stop = len(pts) if duration is None else bisect_left(pts, round(origin + start + duration, 6))
        if first >= stop:
            raise FFmpegError("The selected time range contains no video frames.")
        return cls(first, stop, round(pts[first] - pts[0], 6))


def constant_rate(timeline: FrameTimeline, nominal: float) -> float | None:
    import numpy as np

    """Recognize a single grid within timestamp rounding error."""
    durations = timeline.durations
    if len(durations) < 2:
        return None
    end = sum(durations)
    measured = len(durations) * timeline.clock / end
    candidates = sorted((r for r in (*STANDARD_FPS, nominal) if r > 0), key=lambda r: abs(r - measured))
    pts = np.cumsum(durations)
    frames = np.arange(1, len(durations) + 1)
    tolerance = min(1, timeline.clock / 1000) + 1e-5
    for rate in (*candidates, measured):
        if (abs(rate - measured) <= 0.02 * measured
                and np.max(np.abs(pts - frames * timeline.clock / rate)) <= tolerance):
            return rate
    return None


def exceeds_cap(timeline: FrameTimeline, fps: float) -> bool:
    """Allow timestamp quantization without hiding sustained excess cadence."""
    rate = Fraction(fps).limit_denominator(1001)
    period = timeline.clock * rate.denominator
    # Two rounded endpoints can differ from their true interval by less
    # than one tick. Never allow more than a millisecond of uncertainty.
    tolerance = min(rate.numerator, (timeline.clock * rate.numerator + 999) // 1000)
    deficit = 0
    for ticks in timeline.durations[:-1]:
        deficit = max(0, deficit + period - ticks * rate.numerator)
        if deficit >= tolerance:
            return True
    return False


def capped_repeats(timeline: FrameTimeline, fps: float) -> list[int]:
    """Floor source PTS onto the output grid. The last picture in each slot wins."""
    from itertools import accumulate

    rate = Fraction(fps).limit_denominator(1001)
    scale = timeline.clock * rate.denominator
    bounds = [0, *(t * rate.numerator // scale for t in accumulate(timeline.durations))]
    # Include a slot for the last picture even when its remaining time is
    # shorter than one output frame.
    bounds[-1] = max(bounds[-1], bounds[-2] + 1)
    return [b - a for a, b in zip(bounds, bounds[1:])]


def same_timeline(original: tuple[float, ...], converted: tuple[float, ...]) -> bool:
    import numpy as np

    if not original or len(original) != len(converted):
        return False
    # Ignore a constant start offset and up to one millisecond of muxer rounding.
    return bool(np.all(np.abs((np.asarray(original) - original[0]) -
                              (np.asarray(converted) - converted[0])) <= 0.001001))


def uniform_spacing(video: Path, fps: float) -> bool:
    import numpy as np

    pts = packet_times(video)
    # Missing timestamps use the same nominal grid as frame_repeats.
    return len(pts) < 2 or bool(np.all(np.abs(np.diff(pts) * fps - 1) < 0.1))


def frame_repeats(video: Path, fps: float, n_frames: int, duration: float, stride: int = 1,
                  source_fps: float | None = None, *, use_pts: bool = True) -> list[int] | None:
    import numpy as np

    kept = -(-n_frames // stride)
    resample = source_fps is not None and abs(source_fps / stride - fps) > 1e-6
    if not fps:
        return None
    pts = np.asarray(packet_times(video) if use_pts else ())
    if len(pts) and (not n_frames or len(pts) == n_frames):
        pts = pts[::stride]
        kept = len(pts)
    elif resample and kept:
        pts = np.arange(kept) * (stride / source_fps)
    else:
        return None
    slots = np.floor((pts - pts[0]) * fps + 0.5 + 2e-6 * fps).astype(np.int64)
    if slots[-1] + 1 > 2 * kept and fps * stride > 1.05 * STANDARD_FPS[-1] and (
        not duration or abs(slots[-1] + 1 - duration * fps) > fps / 2
    ):
        return None
    # The last picture may be held beyond the last PTS. Only use video stream
    # duration here, since the container can include a longer audio track.
    end = math.floor((duration + 2e-6) * fps + 0.5) if duration else slots[-1] + 1
    if end < slots[-1] or end <= 0:
        end = slots[-1] + 1
    np.minimum(slots, end - 1, out=slots)
    repeats = np.diff(slots, append=end)
    return None if (repeats == 1).all() else repeats.tolist()


def extract_frames(video: Path, frames_dir: Path) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), *frame_rate_mode("ffmpeg", "passthrough"),
          str(frames_dir / f"%06d{FRAME_EXT}")])
    return sorted(frames_dir.glob(f"*{FRAME_EXT}"))


def extract_audio(video: Path, audio_out: Path, ffmpeg: str = "ffmpeg") -> Path | None:
    proc = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-vn", "-acodec", "copy", str(audio_out)],
        capture_output=True,
        text=True,
    )
    return audio_out if proc.returncode == 0 and audio_out.exists() and audio_out.stat().st_size > 0 else None


def encode_video(frames_dir: Path, fps: float, out: Path, audio: Path | None = None, crf: int = DEFAULT_CRF) -> Path:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.6f}", "-i", str(frames_dir / f"%06d{FRAME_EXT}")]
    if audio is not None:
        cmd += ["-i", str(audio), "-c:a", "copy", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), str(out)]
    _run(cmd)
    return out


def _keyframe_before(video: Path, t: float) -> float | None:

    def ask(*what: str) -> list[str]:
        return subprocess.run([tool("ffprobe"), "-v", "error", *what, "-of", "csv=p=0", str(video)],
                              capture_output=True, text=True).stdout.split()

    try:
        *names, t0 = ask("-show_entries", "format=format_name,start_time")[0].replace('"', "").split(",")
        if "mov" not in names:
            return None
        t0 = float(t0)
        pts, flags = ask("-select_streams", "v:0", "-read_intervals", f"{t0 + t:.6f}%+#1", "-show_entries",
                         "packet=pts_time,flags")[0].split(",")[:2]
        key = float(pts) - t0
    except (IndexError, ValueError):
        return None
    return key if "K" in flags and key < t + 0.1 else None


def _all_frames_read(video: Path, *, ignore_edits: bool = False) -> bool:
    opts = ["-ignore_editlist", "1"] if ignore_edits else []
    result = subprocess.run(
        [tool("ffprobe"), "-v", "error", *opts, "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=nb_frames,nb_read_packets", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise FFmpegError(f"ffprobe could not count packets in {video.name}: {result.stderr.strip()[-300:]}")
    counts = result.stdout.strip().split(",")
    return len(counts) == 2 and counts[0].isdigit() and counts[0] == counts[1]


def _run_progress(cmd: list[str], seconds: float, progress) -> None:
    proc = subprocess.Popen([cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    said = []
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            m = re.match(r"(\w+)=(.*)", line)
            if not m:
                said.append(line)
            elif m.group(1) == "out_time_us" and m.group(2).isdigit() and progress and seconds > 0:
                progress(min(1.0, int(m.group(2)) / 1e6 / seconds))
    except BaseException:
        proc.kill()
        raise
    if proc.wait() != 0:
        raise FFmpegError(f"{' '.join(cmd)}\n{''.join(said)[-2000:]}")


def cut_section(video: Path, out: Path, start: float, duration: float | None, ffmpeg: str = "ffmpeg",
                progress=None) -> tuple[Path, float]:
    info = probe(video)
    key = _keyframe_before(video, start)
    if key is not None:
        from kukkiri.video_io_gpu import gpu_readable_source

        length = duration + start - key if duration else max(info["duration"] - key, 0.0)
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-nostdin", "-xerror", "-ss", f"{key:.6f}", "-i", str(video)]
        cmd += ["-t", f"{length:.3f}"] if duration else []
        cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", str(out)]
        _run_progress(cmd, length, progress)
        # Only a successful copy with a known compatibility issue (such as
        # hidden preroll) can fall through to an exact-start conversion.
        readable = gpu_readable_source(out, out.parent, ffmpeg, only_check=True)
        complete = _all_frames_read(out)
        if not complete and not _all_frames_read(out, ignore_edits=True):
            raise FFmpegError(f"ffprobe could not verify all video packets in the section of {video.name}")
        if readable is not None and complete:
            return out, key
    big = max(int(info.get("width") or 0), int(info.get("height") or 0)) > ENCODE_MAX_SIDE
    vcodec = ["libx265", "-preset", "veryfast", "-crf", "17", "-tag:v", "hvc1"] if big else ["libx264", "-preset", "veryfast", "-crf", "14"]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-nostdin", "-xerror", "-ss", f"{start:.3f}", "-i", str(video)]
    cmd += ["-t", f"{duration:.3f}"] if duration else []
    cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-c:v", *vcodec, *mp4_timing_args(ffmpeg, info.get("time_base"))]
    cmd += ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
    _run_progress(cmd, duration or max(info["duration"] - start, 0.0), progress)
    return out, start


def start_decode(video: Path, ffmpeg: str = "ffmpeg") -> dict:
    import fcntl

    info = probe(video)
    proc = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    assert proc.stdout is not None
    try:
        fcntl.fcntl(proc.stdout.fileno(), 1031, 1 << 20)
    except OSError:
        pass
    handle = {"proc": proc, "info": info, "result": None, "error": None}
    th = threading.Thread(target=_drain_decode, args=(handle,), daemon=True)
    th.start()
    handle["thread"] = th
    return handle


def _drain_decode(handle: dict) -> None:
    import os

    import numpy as np

    try:
        proc, info = handle["proc"], handle["info"]
        w, h = int(info["width"]), int(info["height"])
        n = int(info.get("nb_frames") or 0)
        fsz = h * w * 3
        fd = proc.stdout.fileno()
        buf = np.empty((n + 1 if n else 1024, h, w, 3), np.uint8)
        mv = memoryview(buf).cast("B")
        off, total = 0, buf.nbytes
        while True:
            k = os.readv(fd, [mv[off : min(off + (64 << 20), total)]])
            if not k:
                break
            off += k
            if off == total:
                buf = np.concatenate([buf, np.empty_like(buf)])
                mv = memoryview(buf).cast("B")
                total = buf.nbytes
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise FFmpegError(err)
        handle["result"] = buf[: off // fsz]
    except BaseException as e:
        handle["error"] = e


def finish_decode(handle: dict) -> np.ndarray:
    handle["thread"].join()
    if handle["error"] is not None:
        raise handle["error"]
    return handle["result"]


def upright(video: Path) -> tuple[int, int, Fraction]:
    j = json.loads(subprocess.run(
        [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate:stream_tags=rotate:stream_side_data_list", "-of", "json", str(video)],
        capture_output=True, text=True).stdout, strict=False)["streams"][0]
    turn = [d["rotation"] for d in j.get("side_data_list", []) if "rotation" in d] + [j.get("tags", {}).get("rotate", 0)]
    w, h = int(j["width"]), int(j["height"])
    if round(float(turn[0])) % 180 == 90:
        w, h = h, w
    nominal, real = (Fraction(0) if j[k].endswith("/0") else Fraction(j[k]) for k in ("r_frame_rate", "avg_frame_rate"))
    rate = nominal if real == 0 or abs(nominal - real) < real * Fraction(1, 200) else real.limit_denominator(1001)
    return w, h, min(rate, Fraction(240))


def iter_frames(video: Path, ffmpeg: str = "ffmpeg", chunk: int = 16):
    import numpy as np

    w, h, rate = upright(video)
    fsz = h * w * 3
    errors = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf", TO_BGR,
         *frame_rate_mode(ffmpeg, "cfr"), "-r", str(rate), "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE,
        stderr=errors,
        bufsize=0,
    )
    assert proc.stdout is not None
    try:
        import fcntl

        fcntl.fcntl(proc.stdout.fileno(), 1031, 1 << 20)
    except (ImportError, OSError):
        pass
    try:
        while True:
            buf = np.empty((chunk, h, w, 3), np.uint8)
            mv = memoryview(buf).cast("B")
            off, total = 0, buf.nbytes
            while off < total:
                k = proc.stdout.readinto(mv[off:total])
                if not k:
                    break
                off += k
            n = off // fsz
            for i in range(n):
                yield buf[i]
            if n < chunk:
                break
        if proc.wait() != 0:
            errors.seek(0)
            raise FFmpegError(errors.read().decode(errors="replace")[-2000:])
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()
        errors.close()


class FrameStore:

    def __init__(self, video: Path, ffmpeg: str = "ffmpeg", prefetch: int = 720):
        info = probe(video)
        self.n = int(info.get("nb_frames") or 0)
        self.hw = (int(info["height"]), int(info["width"]))
        self._it = iter_frames(video, ffmpeg)
        self._buf: dict = {}
        self._next = 0
        self.decoded = 0
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._released = 0
        self._prefetch = prefetch
        self._eof = False
        self._th = threading.Thread(target=self._pump, daemon=True)
        self._th.start()

    def _pump(self) -> None:
        while True:
            with self._cv:
                while not self._eof and self._next - self._released >= self._prefetch:
                    self._cv.wait()
                if self._eof:
                    return
            try:
                f = next(self._it)
            except StopIteration:
                with self._cv:
                    self._eof = True
                    self.n = self._next
                    self._cv.notify_all()
                return
            with self._cv:
                self._buf[self._next] = f
                self._next += 1
                self.decoded = self._next
                self._cv.notify_all()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> np.ndarray:
        with self._cv:
            while i >= self._next:
                if self._eof:
                    raise IndexError(i)
                self._cv.wait()
            return self._buf[i]

    def release(self, i: int) -> None:
        with self._cv:
            self._buf.pop(i, None)
            if i >= self._released:
                self._released = i + 1
            self._cv.notify_all()


def decode_frames(video: Path, ffmpeg: str = "ffmpeg") -> np.ndarray:
    return finish_decode(start_decode(video, ffmpeg))


MP4_TEXT_SUBTITLES = frozenset({"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"})


def subtitle_codecs(video: Path) -> list[str]:
    proc = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "s", "-show_entries", "stream=codec_name",
                           "-of", "json", str(video)], capture_output=True, encoding="utf-8", errors="replace")
    try:
        return [s.get("codec_name") or "unknown" for s in json.loads(proc.stdout).get("streams", [])]
    except ValueError:
        return []


def subtitle_options(codecs: list[str], out: Path, at: int) -> tuple[list[str], int]:
    flags = ["-disposition:s", "+0"]
    if Path(out).suffix.lower() == ".mkv":
        if not codecs:
            return [], 0
        opts = ["-map", f"{at}:s", "-map", f"{at}:t?", "-c:s", "copy", "-c:t", "copy"]
        for i, codec in enumerate(codecs):
            if codec == "mov_text":
                opts += [f"-c:s:{i}", "srt"]
        return opts + flags, 0
    keep = [i for i, codec in enumerate(codecs) if codec in MP4_TEXT_SUBTITLES]
    opts = [o for i in keep for o in ("-map", f"{at}:s:{i}")]
    return opts + (["-c:s", "mov_text", *flags] if keep else []), len(codecs) - len(keep)


@functools.cache
def _shortens_packets(ffmpeg: str) -> bool:
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-h", "bsf=setts"], capture_output=True, encoding="utf-8",
                             errors="replace", timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "duration" in out


def subtitle_end(ffmpeg: str, end: float, *, trim_start: bool = False) -> list[str]:
    at = f"{math.ceil(end * 1000) / 1000:.3f}"
    clip = ["-bsf:s", f"setts=duration=max(0\\,min(DURATION\\,{at}/TB-PTS))"] if _shortens_packets(ffmpeg) else []
    if trim_start and clip:
        # Keep the visible portion of cues spanning the first picture.
        clip = ["-bsf:s", r"noise=drop=lte(pts+duration\,0),setts=ts=max(PTS\,0):"
                rf"duration=max(0\,min(PTS+DURATION\,{at}/TB)-max(PTS\,0))"]
    return [*clip, "-t", at]


SUBTITLE_SLACK_S = 0.25


def subtitles_outlast(video: Path, end: float) -> bool:
    try:
        proc = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "s", "-show_entries",
                               "packet=pts_time,duration_time", "-of", "csv=p=0", str(video)],
                              capture_output=True, encoding="utf-8", errors="replace")
    except OSError:
        return False
    last = 0.0
    for line in proc.stdout.split():
        try:
            last = max(last, sum(float(x) for x in line.split(",")[:2] if x != "N/A"))
        except ValueError:
            pass
    return last > end + SUBTITLE_SLACK_S


def add_subtitles(video: Path, source: Path, ffmpeg: str = "ffmpeg", duration: float | None = None) -> bool:
    video, tmp = Path(video), None
    try:
        opts, _ = subtitle_options(subtitle_codecs(source), video, 1)
        if not opts:
            return False
        fd, name = tempfile.mkstemp(prefix=f"{video.stem}.", suffix=video.suffix, dir=video.parent)
        os.close(fd)
        tmp = Path(name)
        os.chmod(tmp, video.stat().st_mode & 0o777)
        cut = ["-t", f"{duration:.3f}"] if duration else []
        end = probe(video)["video_duration"]
        opts += subtitle_end(ffmpeg, end) if end else []
        proc = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-nostdin", "-i", str(video), *cut, "-i", str(source),
                               "-map", "0", "-c", "copy", *opts, "-movflags", "+faststart", str(tmp)],
                              capture_output=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and not (end and subtitles_outlast(tmp, end)):
            tmp.replace(video)
            return True
        why = proc.stderr.strip()[-300:] if proc.returncode else "a subtitle runs past the end of the video"
    except (OSError, FFmpegError, ValueError, LookupError) as e:
        why = str(e)
    logger.warning(f"could not keep the subtitles; the video is written without them: {why}")
    try:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def encode_frames(
    frames,
    fps: float | Fraction,
    out: Path,
    audio: Path | None = None,
    duration: float | None = None,
    crf: int = DEFAULT_CRF,
    nvenc: bool = False,
    ffmpeg: str = "ffmpeg",
) -> Path:
    import numpy as np

    first = None
    it = iter(frames)
    first = next(it)
    h, w = first.shape[:2]
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(Fraction(fps).limit_denominator(1001)),
        "-i",
        "-",
    ]
    if audio is not None:
        codec = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of",
                                "csv=p=0", str(audio)], capture_output=True, text=True).stdout.strip()
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
        cmd += ["-c:a", "copy"] if codec in MP4_AUDIO else ["-c:a", "aac", "-b:a", "192k"]
    if duration:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-vf", EVEN + FROM_BGR]
    if nvenc:
        cmd += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-cq",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", str(crf), str(out)]
    errors = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
    assert proc.stdin is not None
    try:
        proc.stdin.write(np.ascontiguousarray(first).tobytes())
        for f in it:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
    except OSError:
        pass
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    rc = proc.wait()
    errors.seek(0)
    if rc != 0:
        raise FFmpegError(f"ffmpeg could not write {Path(out).name} ({rc}): {errors.read().decode(errors='replace')[-2000:]}")
    return out


def read_frame(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FFmpegError(f"unreadable frame {path}")
    return img


def write_frame(path: Path, frame: np.ndarray) -> None:
    import cv2

    cv2.imwrite(str(path), frame)
