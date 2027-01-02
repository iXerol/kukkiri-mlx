
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

SEGMENT_S = 4
HLS_TIME = 0.5
FRAGMENT_S = 2
logger = logging.getLogger(__name__)


class FrameTimeline(NamedTuple):
    clock: int
    durations: tuple[int, ...]

    @property
    def seconds(self) -> float:
        return sum(self.durations) / self.clock


def exact_frame_times(fps: float) -> tuple[str, list[str]]:
    r = Fraction(fps).limit_denominator(1001)
    setts = f"setts=ts=N*{r.denominator}/({r.numerator}*TB)"
    if sys.platform == "darwin":
        setts += f":duration={r.denominator}/({r.numerator}*TB)"
    return f"{r.numerator}/{r.denominator}", ["-bsf:v", setts]


def settings_text(meta: dict) -> str:
    parts = [str(meta.get("model") or "kukkiri")]
    if meta.get("lora"):
        parts[0] += f", own LoRA {meta['lora']}" + (f" ({meta['lora_hash']})" if meta.get("lora_hash") else "")
    if meta.get("detector"):
        parts[0] += ", own detector" if meta["detector"] == "own" else f", detector {meta['detector']}"
    if meta.get("detector_file"):
        parts[0] += f" {meta['detector_file']}" + (f" ({meta['detector_hash']})" if meta.get("detector_hash") else "")
    if meta.get("ltx_strength") is not None:
        parts.append(f"strength {meta['ltx_strength']:g}")
    if meta.get("sensitivity"):
        parts.append(f"sensitivity {meta['sensitivity']}")
    if meta.get("ltx_min_size") is not None:
        parts.append(f"min area {100 * meta['ltx_min_size']:g}%")
    return ", ".join(parts)


def output_comment(meta: dict) -> str:
    return f"restored with kukkiri {meta.get('kukkiri') or '?'}, {settings_text(meta)}"


MOOV_MAX_BYTES = 512 << 20


def _boxes(data: bytes, start: int = 0, end: int | None = None):
    import struct

    end = len(data) if end is None else end
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, start)
        head = 8
        if size == 1 and start + 16 <= end:
            size, head = struct.unpack_from(">Q", data, start + 8)[0], 16
        elif size == 0:
            size = end - start
        if size < head or start + size > end:
            return
        yield kind, start + head, start + size
        start += size


def _read_moov(path: Path) -> bytes | None:
    import struct

    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        total, at = f.tell(), 0
        while at + 8 <= total:
            f.seek(at)
            head = f.read(16)
            size, kind = struct.unpack_from(">I4s", head)
            skip = 8
            if size == 1 and len(head) == 16:
                size, skip = struct.unpack_from(">Q", head, 8)[0], 16
            elif size == 0:
                size = total - at
            if size < skip:
                return None
            if kind == b"moov":
                if size - skip > MOOV_MAX_BYTES:
                    return None
                f.seek(at + skip)
                return f.read(size - skip)
            at += size
    return None


def _wrapped_edit(moov: bytes, trak: tuple[int, int], movie_scale: int) -> tuple[float, float] | None:
    import struct

    def children(span):
        return {k: (x, y) for k, x, y in _boxes(moov, *span)}

    box = children(trak)
    mdia = children(box[b"mdia"])
    hdlr = mdia[b"hdlr"]
    if hdlr[1] - hdlr[0] < 12 or moov[hdlr[0] + 8 : hdlr[0] + 12] != b"soun" or b"edts" not in box:
        return None
    ea, eb = children(box[b"edts"])[b"elst"]
    count = struct.unpack_from(">I", moov, ea + 4)[0] if eb - ea >= 8 else 0
    if moov[ea] != 0 or count not in (1, 2) or 8 + 12 * count > eb - ea:
        return None
    edits = list(struct.iter_unpack(">Ii4x", moov[ea + 8 : ea + 8 + 12 * count]))
    delay = 0
    if count == 2:
        if edits[0][1] != -1:
            return None
        delay, edits = edits[0][0], edits[1:]
    stored, media_start = edits[0]
    ma, mb = mdia[b"mdhd"]
    at = ma + (20 if moov[ma] == 1 else 12)
    if media_start < 0 or at + 4 > mb:
        return None
    media_scale = struct.unpack_from(">I", moov, at)[0]
    samples, longest = _sample_ticks(moov, mdia)
    if not media_scale or not stored or not samples:
        return None
    true = (samples - media_start) * movie_scale / media_scale
    wraps = round((true - stored) / 2**32)
    if wraps < 1 or abs(stored + wraps * 2**32 - true) > 2 * longest * movie_scale / media_scale:
        return None
    return delay / movie_scale - media_start / media_scale, true / movie_scale


def _sample_ticks(moov: bytes, mdia: dict) -> tuple[int, int]:
    import struct

    stbl = {k: (x, y) for k, x, y in _boxes(moov, *{k: (x, y) for k, x, y in _boxes(moov, *mdia[b"minf"])}[b"stbl"])}
    ta, tb = stbl[b"stts"]
    n = struct.unpack_from(">I", moov, ta + 4)[0] if tb - ta >= 8 else 0
    if not n or 8 + 8 * n > tb - ta:
        return 0, 0
    total = longest = 0
    for c, d in struct.iter_unpack(">II", memoryview(moov)[ta + 8 : ta + 8 + 8 * n]):
        total += c * d
        longest = max(longest, d)
    return total, longest


def _media_seconds(moov: bytes, mdia: dict) -> float:
    import struct

    ma, mb = mdia[b"mdhd"]
    scale = struct.unpack_from(">I", moov, ma + (20 if moov[ma] == 1 else 12))[0]
    return _sample_ticks(moov, mdia)[0] / scale


def audio_edit_list_wrapped(path: Path) -> float | None:
    import struct

    try:
        moov = _read_moov(Path(path))
        if not moov:
            return None
        movie_scale, sound, video = None, [], []
        for kind, a, b in _boxes(moov):
            if kind == b"mvhd" and b - a >= 24:
                movie_scale = struct.unpack_from(">I", moov, a + (20 if moov[a] == 1 else 12))[0]
            elif kind == b"trak":
                span = {k: (x, y) for k, x, y in _boxes(moov, a, b)}.get(b"mdia")
                mdia = {k: (x, y) for k, x, y in _boxes(moov, *span)} if span else {}
                hdlr = mdia.get(b"hdlr")
                kind = moov[hdlr[0] + 8 : hdlr[0] + 12] if hdlr else b""
                if kind == b"soun":
                    sound.append((a, b))
                elif kind == b"vide":
                    video.append(_media_seconds(moov, mdia))
        if not movie_scale or not sound:
            return None
        wrapped = [_wrapped_edit(moov, t, movie_scale) for t in sound]
        if len(sound) > 1:
            if any(w is not None for w in wrapped):
                logger.warning(f"{Path(path).name}: an audio track's edit list is shorter than its audio (a 32-bit "
                               "overflow); with several audio tracks it is kept as it is")
            return None
        if wrapped[0] is None or not video or abs(wrapped[0][1] - video[0]) > 1:
            return None
        return wrapped[0][0]
    except Exception:
        return None


def partial_path(dst: Path) -> Path:
    return Path(dst).with_name(Path(dst).name + ".part")


def publication_id(path: Path) -> str:
    info = path.stat()
    return f"{info.st_dev}:{info.st_ino}"


def check_destination(dst: Path) -> None:
    if os.environ.get("KUKKIRI_PUBLICATION_RECEIPT") and os.path.lexists(dst):
        raise FileExistsError(f"Destination already exists: {dst}")


def _publish(staged: Path, dst: Path) -> None:
    receipt = os.environ.get("KUKKIRI_PUBLICATION_RECEIPT")
    if not receipt:
        staged.replace(dst)
        return

    # The output lock serializes Kukkiri jobs. An unrelated writer can still
    # create the destination during faststart, so publication must be exclusive.
    import ctypes

    identity = publication_id(staged)
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    if rename(os.fsencode(staged), os.fsencode(dst), 0x04):  # RENAME_EXCL
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), dst)
    Path(receipt).write_text(identity)


def watch_owner(part: Path) -> Path:
    if sys.platform != "darwin":
        return part.with_name(part.name + ".kukkiri-watch")
    folder = Path.home() / "Library/Application Support/Kukkiri MLX/Watch"
    key = hashlib.sha256(os.fsencode(part.parent.resolve() / part.name)).hexdigest()
    return folder / (key + ".kukkiri-watch")


def _unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning(f"could not remove {path.name}: {e}")


class _PipeReader(io.RawIOBase):

    def __init__(self, fd: int):
        self._f = os.fdopen(fd, "rb", buffering=0)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def readinto(self, b) -> int:
        return self._f.readinto(b)

    def close(self) -> None:
        self._f.close()
        super().close()


LIVE_FILES = ("index.m3u8", "init.mp4", "seg_*.m4s", "index.m3u8.tmp", "init.mp4.tmp", "seg_*.m4s.tmp", "upload/index.m3u8")


def clear_live(live_dir: Path) -> None:
    live_dir.mkdir(parents=True, exist_ok=True)
    for pattern in LIVE_FILES:
        for path in live_dir.glob(pattern):
            _unlink(path)


@contextmanager
def _live_stage(live: Path):
    # Only the parent holding the output lock may publish HLS files. A child
    # surviving a crash can still finish writes in its own private directory.
    for old in live.glob(".kukkiri-hls-*"):
        if re.fullmatch(r"\.kukkiri-hls-[0-9a-f]{32}", old.name) and old.is_dir() and not old.is_symlink():
            try:
                _unlink(old / ".publish.m3u8")
                clear_live(old)
                old.rmdir()
            except OSError:
                pass
    stage = live / f".kukkiri-hls-{uuid.uuid4().hex}"
    stage.mkdir(mode=0o700)
    stop = threading.Event()

    def publish():
        playlist = stage / "index.m3u8"
        previous = None
        count = 0
        try:
            while True:
                finished = stop.wait(0.1)
                if playlist.exists():
                    stat = playlist.stat()
                    version = stat.st_ino, stat.st_mtime_ns, stat.st_size
                    if version != previous:
                        data = playlist.read_bytes()
                        # FFmpeg replaces the playlist only after closing each
                        # listed segment. Keep its private copy for resumable stops.
                        if not previous:
                            (stage / "init.mp4").replace(live / "init.mp4")
                        total = data.count(b"#EXTINF:")
                        while count < total:
                            name = f"seg_{count:05d}.m4s"
                            (stage / name).replace(live / name)
                            count += 1
                        tmp = stage / ".publish.m3u8"
                        tmp.write_bytes(data)
                        tmp.replace(live / "index.m3u8")
                        previous = version
                if finished:
                    return
        except OSError as error:
            logger.warning(f"the live stream stopped: {error!r}; the restore goes on")

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        yield stage
    finally:
        stop.set()
        thread.join()
        if stage.exists():
            try:
                _unlink(stage / ".publish.m3u8")
                clear_live(stage)
                stage.rmdir()
            except OSError as error:
                logger.warning("Could not clean up %s: %s", stage, error)


def _close_unfinished(container, live_dir: Path) -> None:
    playlist = live_dir / "index.m3u8"
    before = playlist.read_text() if playlist.exists() else ""
    container.close()
    if before:
        tmp = playlist.with_name("index.m3u8.tmp")
        tmp.write_text(before)
        for _ in range(20):
            try:
                tmp.replace(playlist)
                break
            except PermissionError:
                time.sleep(0.1)
        else:
            playlist.write_text(before)
            _unlink(tmp)
    else:
        _unlink(playlist)
    listed = set(before.splitlines())
    for seg in live_dir.glob("seg_*.m4s"):
        if seg.name not in listed:
            _unlink(seg)


def _copy(pkt):
    import av

    c = av.Packet(bytes(pkt))
    c.pts, c.dts, c.duration, c.time_base, c.is_keyframe = pkt.pts, pkt.dts, pkt.duration, pkt.time_base, pkt.is_keyframe
    return c


class _PacketMuxer:
    def __init__(self, reader, live_dir=None, sar=None):
        self._read = reader
        self.live_dir, self.sar = live_dir, sar
        self.frames = 0
        self.error: BaseException | None = None
        self._stopping = self._resumable = False
        self.control = None
        self.video_offset = 0.0

    def _run(self, src: Path, output: Path | io.IOBase, fps: float, duration_s: float, codec: str,
             timeline: FrameTimeline | None = None, audio_offset: float = 0) -> None:
        files: list = []
        try:
            import av

            r = Fraction(fps).limit_denominator(1001)
            tb = Fraction(1, timeline.clock) if timeline else 1 / r
            vin = av.open(self._read, format=codec, options={"framerate": f"{r.numerator}/{r.denominator}"})
            files.append(vin)
            options = {"movflags": "delay_moov+default_base_moof+frag_keyframe", "frag_duration": str(FRAGMENT_S * 1000000)}
            if timeline:
                options["video_track_timescale"] = str(timeline.clock)
            out = av.open(str(output) if isinstance(output, Path) else output, "w", format="mp4", options=options)
            files.append(out)
            moved = audio_edit_list_wrapped(src)
            whole = {"options": {"ignore_editlist": "1"}} if moved is not None else {}
            try:
                ain = av.open(str(src), metadata_errors="replace", **whole)
            except TypeError:
                ain = av.open(str(src), **whole)
            files.append(ain)

            def streams(o) -> tuple:
                vs = o.add_stream_from_template(vin.streams.video[0])
                vs.time_base = tb
                if codec == "hevc":
                    vs.codec_tag = "hvc1"
                if self.sar and o is not out:
                    vs.sample_aspect_ratio = Fraction(*self.sar)
                return o, vs, {s.index: o.add_stream_from_template(s) for s in ain.streams.audio}

            live: list = []

            def live_stopped(e: BaseException) -> None:
                logger.warning(f"the live stream stopped: {e!r}; the restore goes on")
                try:
                    live.pop()[0].close()
                except Exception:
                    pass

            if self.live_dir:
                try:
                    live.append(streams(av.open((self.live_dir / "index.m3u8").as_posix(), "w", format="hls", options={
                        "hls_time": str(HLS_TIME), "hls_playlist_type": "event", "hls_list_size": "0",
                        "hls_segment_type": "fmp4", "hls_fmp4_init_filename": "init.mp4",
                        "hls_segment_filename": (self.live_dir / "seg_%05d.m4s").as_posix(),
                        "hls_flags": "temp_file+independent_segments"})))
                except Exception as e:
                    logger.warning(f"the live stream stopped: {e!r}; the restore goes on")
            _, vs, audio = streams(out)

            def mux(pkt, source: int | None = None) -> None:
                if live:
                    try:
                        one = _copy(pkt)
                        one.stream = live[0][1] if source is None else live[0][2][source]
                        live[0][0].mux(one)
                    except Exception as e:
                        live_stopped(e)
                pkt.stream = vs if source is None else audio[source]
                out.mux(pkt)

            # Encoded video starts at zero, even when audio precedes the first
            # picture. Use the same origin for live audio and the final copy.
            start = Fraction(ain.start_time or 0, 1_000_000)
            video = ain.streams.video[0]
            if moved is not None:
                start -= Fraction(str(moved))
            elif video.start_time is not None:
                origin = video.start_time * video.time_base
                self.video_offset = round(float(origin - start), 6)
                start = origin
            if audio_offset:
                start += Fraction(round(audio_offset * 1_000_000), 1_000_000)
                if audio:
                    ain.seek(int(start * 1_000_000), backward=True)
            packets = ain.demux(*ain.streams.audio) if audio else iter(())
            pending = next(packets, None)

            last_dts: dict[int, int] = {}

            def audio_until(t: float) -> None:
                nonlocal pending
                while pending is not None:
                    if pending.pts is None or pending.size == 0:
                        pending = next(packets, None)
                        continue
                    at = pending.pts * pending.time_base - start
                    if at >= min(t, duration_s):
                        return
                    if at < 0:
                        pending = next(packets, None)
                        continue
                    shift = round(start / pending.time_base)
                    pending.pts -= shift
                    if pending.dts is not None:
                        pending.dts -= shift
                        prev = last_dts.get(pending.stream.index)
                        if prev is not None and pending.dts <= prev:
                            step = prev + 1 - pending.dts
                            pending.dts += step
                            pending.pts += step
                        last_dts[pending.stream.index] = pending.dts
                    mux(pending, pending.stream.index)
                    pending = next(packets, None)

            at = 0
            for pkt in vin.demux(vin.streams.video[0]):
                if pkt.size == 0:
                    continue
                pkt.time_base = tb
                pkt.pts = pkt.dts = at
                pkt.duration = timeline.durations[self.frames] if timeline else 1
                at += pkt.duration
                mux(pkt)
                self.frames += 1
                audio_until(float(at * tb))
            if self.control is not None:
                # The parent sends the final playlist policy before closing stdin.
                policy = os.read(self.control, 1)
                self._stopping = policy != b"F"
                self._resumable = policy == b"R"
            if not self._stopping:
                audio_until(duration_s)
            if live:
                try:
                    if self._resumable:
                        _close_unfinished(live[0][0], self.live_dir)
                    else:
                        live[0][0].close()
                except Exception as e:
                    live_stopped(e)
            out.close()
            vin.close()
            ain.close()
        except BaseException as e:
            self.error = e
            for f in files:
                try:
                    f.close()
                except Exception:
                    pass
        finally:
            self._read.close()


class GrowingMp4:

    def __init__(self, src: Path, out: Path, fps: float, duration_s: float, codec: str = "h264",
                 live_dir: Path | None = None, sar: tuple[int, int] | None = None,
                 timeline: FrameTimeline | None = None, audio_offset: float = 0):
        self._error = None
        self._proc = None
        if sys.platform == "darwin":
            sar_num, sar_den = map(str, sar) if sar else ("", "")
            # PyAV and OpenCV bundle incompatible Objective-C FFmpeg classes.
            # Keep the PyAV muxer in its own process with the same input pipe.
            # The encoder may still be writing stdin when PyAV emits warnings.
            # A stderr pipe drained only on close can deadlock both processes.
            self._stderr = tempfile.TemporaryFile()
            control, self._control = os.pipe()
            try:
                # Bind the worker to this attempt's inode before releasing
                # the job lock, even if the parent dies during worker startup.
                with ExitStack() as files:
                    part = files.enter_context(out.open("xb"))
                    fd = part.fileno()
                    timing_fd = ""
                    inherited = (control, fd)
                    if timeline:
                        timing = files.enter_context(tempfile.TemporaryFile())
                        timing.write(json.dumps(timeline, separators=(",", ":")).encode())
                        timing.seek(0)
                        inherited += (timing.fileno(),)
                        timing_fd = str(timing.fileno())
                    self._proc = subprocess.Popen(
                        [sys.executable, "-m", "kukkiri.mux", str(src), str(fd), str(fps), str(duration_s), codec,
                         str(live_dir) if live_dir else "", sar_num, sar_den, str(control), timing_fd, str(audio_offset)],
                        pass_fds=inherited,
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
                    )
            except BaseException:
                os.close(self._control)
                self._stderr.close()
                raise
            finally:
                os.close(control)
            self.stdin = self._proc.stdin
            return
        rfd, wfd = os.pipe()
        self.stdin = os.fdopen(wfd, "wb")
        self._worker = _PacketMuxer(_PipeReader(rfd), live_dir, sar)
        self._thread = threading.Thread(target=self._worker._run, args=(Path(src), Path(out), fps, duration_s, codec, timeline, audio_offset),
                                        daemon=True)
        self._thread.start()

    def close(self, stopping: bool = False, resumable: bool = False) -> None:
        if self._proc is not None:
            if self._stderr.closed:
                return
            try:
                policy = b"R" if resumable else b"S"
                os.write(self._control, policy if stopping else b"F")
            except BrokenPipeError:
                pass
            finally:
                os.close(self._control)
            offset, _ = self._proc.communicate()
            with self._stderr as err:
                err.seek(max(0, err.seek(0, os.SEEK_END) - 8192))
                details = err.read().decode(errors="replace")
            if self._proc.returncode and not stopping:
                self._error = RuntimeError(f"PyAV exited with code {self._proc.returncode}: {details[-2000:]}")
            elif not stopping:
                self.video_offset = float(offset)
                if details.strip():
                    logger.warning("%s", details.rstrip())
            return
        self._worker._stopping, self._worker._resumable = stopping, resumable
        try:
            self.stdin.close()
        except OSError:
            pass
        self._thread.join()
        self.video_offset = self._worker.video_offset

    @property
    def error(self):
        if self._proc is None:
            return self._worker.error
        if self._error is None and self._proc.poll() not in (None, 0):
            self.close()
        return self._error


def keep_partial(part: Path) -> Path:
    dst = part.with_suffix("")
    index = 1
    while True:
        suffix = "" if index == 1 else f".{index}"
        kept = dst.with_name(f"{dst.stem}.unfinished{suffix}.mp4")
        try:
            kept.touch(exist_ok=False)
        except FileExistsError:
            index += 1
            continue
        try:
            part.replace(kept)
        except OSError:
            _unlink(kept)
            raise
        logger.warning("Partial video saved to %s", kept)
        return kept


@contextmanager
def final_stage(dst: Path):
    from kukkiri.split import _lock, _unlock, hide_work_path

    # Keep one recoverable staging location per destination. An interrupted
    # faststart may have left nearly a full movie here.
    folder = dst.with_name(dst.name + ".kukkiri-mux")
    held = _lock(folder)
    try:
        if folder.is_symlink():
            raise OSError(f"Cannot stage video in a symlink: {folder}")
        folder.mkdir(mode=0o700, exist_ok=True)
        hide_work_path(folder)
        # An orphaned FFmpeg process can still hold the previous file open.
        # Use a distinct path for the next remux even after unlinking it.
        for old in folder.iterdir():
            if old.suffix == dst.suffix and re.fullmatch(r"remux-[0-9a-f]{32}", old.stem):
                _unlink(old)
        staged = folder / f"remux-{uuid.uuid4().hex}{dst.suffix}"
        try:
            yield staged
        finally:
            _unlink(staged)
            try:
                folder.rmdir()
            except OSError:
                pass
    finally:
        _unlock(folder, held)


def clean_abandoned_mux(dst: Path) -> None:
    from kukkiri.split import JobBusy

    if dst.with_name(dst.name + ".kukkiri-mux").is_dir():
        try:
            with final_stage(dst):
                pass
        except (OSError, JobBusy) as error:
            logger.warning("Could not clean up the interrupted mux for %s: %s", dst, error)


class PipedMp4:

    def __init__(self, out: Path, fps: float, codec: str = "h264", ffmpeg: str = "ffmpeg", video_offset: float = 0):
        self.video_offset = video_offset
        rate, stamp = exact_frame_times(fps)
        self.error: BaseException | None = None
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", codec, "-r", rate, "-i", "-", "-c", "copy",
                                    *stamp, "-f", "mp4", str(out)], stdin=subprocess.PIPE, stderr=self._err)
        self.stdin = self._p.stdin

    def close(self, stopping: bool = False, resumable: bool = False) -> None:
        try:
            self.stdin.close()
        except OSError:
            pass
        if stopping:
            self._p.kill()
        if self._p.wait() != 0 and not stopping and self.error is None:
            self._err.seek(0)
            self.error = RuntimeError(self._err.read().decode(errors="replace")[-1000:].strip())


def _has_av() -> bool:
    try:
        import av
    except ImportError:
        return False
    return True


def _has_video(path: Path) -> bool | None:
    from kukkiri.errors import NoVideoTrack
    from kukkiri.video_io import probe

    try:
        return bool(probe(path))
    except NoVideoTrack:
        return False
    except Exception:
        return None


class LiveMuxer:
    def __init__(
        self,
        src: Path,
        dst: Path,
        fps: float,
        duration_s: float,
        live_dir: Path | None = None,
        ffmpeg: str = "ffmpeg",
        sar: tuple[int, int] | None = None,
        size: tuple[int, int] = (0, 0),
        rotation: float = 0,
        codec: str = "h264",
        subtitles: Path | None = None,
        comment: str | None = None,
        *,
        job_locked: bool = False,
        timeline: FrameTimeline | None = None,
        audio_offset: float = 0,
    ):
        self.src, self.dst, self.live_dir = Path(src), Path(dst), Path(live_dir) if live_dir else None
        self.subtitles = Path(subtitles) if subtitles else None
        self.ffmpeg, self.rotation = ffmpeg, rotation
        self._seen: set[Path] = set()
        self._playlist_dirty = False
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        if sar:
            n, d = sar
            dar = Fraction(size[0] * n, size[1] * d)
            aspect = f"{dar.numerator}:{dar.denominator}"
        self.audio_offset = audio_offset
        self.cut = ["-t", f"{timeline.seconds:.6f}" if timeline else f"{duration_s:.3f}"]
        self.final = ["-bsf:v", f"{codec}_metadata=sample_aspect_ratio={sar[0]}/{sar[1]}", "-aspect", aspect] if sar else []
        if codec == "hevc":
            self.final += ["-tag:v", "hvc1"]
        if comment:
            self.final += ["-metadata", f"comment={comment}"]
        if timeline and self.dst.suffix.lower() in (".mp4", ".mov"):
            self.final += ["-video_track_timescale", str(timeline.clock)]
        from kukkiri.split import JobBusy, output_lock

        # Restores already hold the job lock. Standalone muxers (including
        # patch application) need the same lock before touching the shared part.
        self.video_only = partial_path(self.dst)
        with ExitStack() as stack:
            if not job_locked:
                stack.enter_context(output_lock(self.dst))
            check_destination(self.dst)
            clean_abandoned_mux(self.dst)
            if self.video_only.exists():
                keep_partial(self.video_only)
            # Invalidate a previous GUI's cleanup permission even for a CLI
            # replacement. The GUI checks this token under the same output lock.
            owner = watch_owner(self.video_only)
            legacy = self.video_only.with_name(self.video_only.name + ".kukkiri-watch")
            if legacy != owner:
                legacy.unlink(missing_ok=True)
            owner.unlink(missing_ok=True)
            attempt = os.environ.get("KUKKIRI_WATCH_ID")
            if attempt:
                owner.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with owner.open("x") as marker:
                    marker.write(attempt)
            live = self.live_dir
            if live:
                try:
                    # Distinct output videos can also share a --live path.
                    stack.enter_context(output_lock(live / ".kukkiri-live"))
                    clear_live(live)
                    if sys.platform == "darwin":
                        live = stack.enter_context(_live_stage(live))
                except (JobBusy, OSError) as e:
                    logger.warning(f"the live stream stopped: {e!r}; the restore goes on")
                    self.live_dir = live = None
            if live or _has_av():
                self.growing = GrowingMp4(self.src, self.video_only, fps, timeline.seconds if timeline else duration_s,
                                         codec, live, sar, timeline, audio_offset)
            elif timeline:
                raise RuntimeError("PyAV is required to preserve variable frame timing")
            else:
                from kukkiri.video_io import probe

                self.growing = PipedMp4(self.video_only, fps, codec, ffmpeg, probe(self.src)["video_offset"])
            self.stdin = self.growing.stdin
            self._resources = stack.pop_all()

    @staticmethod
    def idr_period(fps: float) -> int:
        return max(1, round(SEGMENT_S * fps))

    @property
    def playlist(self) -> Path:
        assert self.live_dir is not None
        return self.live_dir / "index.m3u8"

    def new_files(self) -> list[Path]:
        if not self.live_dir:
            return []
        out: list[Path] = []
        init = self.live_dir / "init.mp4"
        segs = sorted(p for p in self.live_dir.glob("seg_*.m4s") if p not in self._seen)
        if init not in self._seen:
            if not (segs and init.exists() and init.stat().st_size > 0):
                return []
            self._seen.add(init)
            out.append(init)
        for p in segs:
            self._seen.add(p)
            out.append(p)
        if (segs or self._playlist_dirty) and self.playlist.exists():
            out.append(self._playlist_snapshot())
            self._playlist_dirty = False
        return out

    def _playlist_snapshot(self) -> Path:
        lines = self.playlist.read_text().splitlines()
        kept: list[str] = []
        for line in lines:
            if line.startswith("seg_") and self.live_dir / line not in self._seen:
                if kept and kept[-1].startswith("#EXTINF:"):
                    kept.pop()
                continue
            kept.append(line)
        snap = self.live_dir / "upload" / self.playlist.name
        snap.parent.mkdir(exist_ok=True)
        snap.write_text("\n".join(kept) + "\n")
        return snap

    def _save_partial(self) -> Path:
        try:
            if self.video_only.exists() and self.video_only.stat().st_size:
                return keep_partial(self.video_only)
        except OSError as error:
            logger.warning("Could not move %s: %s", self.video_only, error)
        return self.video_only

    def close(self) -> None:
        if self._resources is None:
            return
        with self._resources:
            self._resources = None
            try:
                self.growing.close()
                # Only publish a complete file, even if the worker is killed during faststart.
                with final_stage(self.dst) as staged:
                    self._finish(staged)
                    _publish(staged, self.dst)
                if os.environ.get("KUKKIRI_KEEP_PART") != "1":
                    _unlink(self.video_only)
            except BaseException:
                self._save_partial()
                raise
            self._playlist_dirty = True

    def _finish(self, staged: Path) -> None:
        if self.growing.error:
            raise RuntimeError(f"mux failed: {self.growing.error!r}") from self.growing.error
        cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-hide_banner", "-nostdin"]
        rotate = ["-display_rotation", f"{self.rotation:g}"] if self.rotation else []

        from kukkiri.errors import FFmpegError
        from kukkiri.video_io import subtitles_outlast

        moved = audio_edit_list_wrapped(self.src)
        # FFmpeg already subtracts the container start. Shift only the
        # remaining video offset and discard packets before the first frame.
        offset = self.growing.video_offset
        shift = ["-itsoffset", f"{-offset:.6f}"] if offset else []
        if self.audio_offset:
            shift = ["-ss", f"{self.audio_offset + offset:.6f}"]
        if moved is not None:
            logger.warning(f"{self.src.name}: copying audio with a wrapped edit list in full")
            shift = ["-ignore_editlist", "1"]
            if self.audio_offset:
                shift += ["-ss", f"{self.audio_offset - moved:.6f}"]
            elif moved:
                shift += ["-itsoffset", f"{moved:.6f}"]
        # An output seek would also drop subtitle cues spanning time zero.
        filters = [r"noise=drop=lt(pts\,0)"] if offset > 0 or self.audio_offset else []
        if moved is not None:
            # Ignoring the edit list exposes padding in the last AAC packet.
            filters.append(rf"setts=duration=max(1\,min(DURATION\,{self.cut[1]}/TB-PTS))")
        trim = ["-bsf:a", ",".join(filters)] if filters else []

        def mux(subtitles: tuple[list[str], list[str]]):
            rest = ["-i", str(self.video_only), *shift, *self.cut, "-i", str(self.src), *subtitles[0],
                    "-map", "0:v:0", "-map", "1:a?", "-c", "copy", *trim, *subtitles[1], *self.final,
                    "-movflags", "+faststart", str(staged)]
            r = subprocess.run(cmd + rotate + rest, capture_output=True)
            if r.returncode != 0 and b"display_rotation" in r.stderr:
                logger.warning(f"could not keep the video's {self.rotation:g} degree rotation: {r.stderr[-300:]!r}")
                r = subprocess.run(cmd + rest, capture_output=True)
            return r

        subtitles, r = ([], []), None
        try:
            subtitles = self._subtitle_args()
            r = mux(subtitles)
            why = repr(r.stderr[-300:])
            if r.returncode == 0 and subtitles[1] and subtitles_outlast(staged, self._length()):
                r, why = None, "a subtitle runs past the end of the video"
        except (OSError, FFmpegError, ValueError, LookupError) as e:
            if not self.subtitles:
                raise
            why = str(e)
        if r is None or (r.returncode != 0 and subtitles[1]):
            logger.warning(f"could not keep the subtitles; the video is written without them: {why}")
            r = mux(([], []))
        failed = f"ffmpeg mux failed ({r.returncode})" if r.returncode != 0 else None
        if failed is None and _has_video(staged) is False and _has_video(self.video_only):
            failed = f"{self.dst.name} has no video track"
        if failed:
            kept = self._save_partial()
            raise RuntimeError(f"{failed}; the restored video is kept as {kept}: "
                               f"{r.stderr.decode(errors='replace')[-2000:]}")

    def _length(self) -> float:
        from kukkiri.video_io import probe

        return probe(self.video_only)["video_duration"] or float(self.cut[1])

    def _subtitle_args(self) -> tuple[list[str], list[str]]:
        if not self.subtitles:
            return [], []
        from kukkiri.video_io import probe, subtitle_codecs, subtitle_end, subtitle_options

        codecs = subtitle_codecs(self.subtitles)
        own = self.subtitles.resolve() == self.src.resolve()
        opts = subtitle_options(codecs, self.dst, 1 if own else 2)[0]
        if not opts:
            return [], []
        offset = self.growing.video_offset if own else probe(self.subtitles)["video_offset"]
        shift = ["-itsoffset", f"{-offset:.6f}"] if offset else []
        inputs = [] if own else [*shift, *self.cut, "-i", str(self.subtitles)]
        return inputs, opts + subtitle_end(self.ffmpeg, self._length(), trim_start=offset > 0)

    def failure(self) -> str | None:
        return f"mux failed: {self.growing.error!r}" if self.growing.error else None

    def kill(self, resumable: bool = False, *, discard: bool = False) -> None:
        if self._resources is None:
            return
        with self._resources:
            self._resources = None
            try:
                self.growing.close(stopping=True, resumable=resumable)
            finally:
                if discard:
                    _unlink(self.video_only)
                else:
                    self._save_partial()


if __name__ == "__main__":
    src, fd, fps, duration, codec, live_dir, sar_num, sar_den, control, timing_fd, audio_offset = sys.argv[1:]
    timeline = None
    if timing_fd:
        with os.fdopen(int(timing_fd), "rb") as timing:
            clock, durations = json.load(timing)
        timeline = FrameTimeline(clock, tuple(durations))
    sar = (int(sar_num), int(sar_den)) if sar_num else None
    worker = _PacketMuxer(sys.stdin.buffer, Path(live_dir) if live_dir else None, sar)
    worker.control = int(control)
    with os.fdopen(int(fd), "wb", buffering=0) as output:
        worker._run(Path(src), output, float(fps), float(duration), codec, timeline, float(audio_offset))
    if worker.error:
        raise worker.error
    print(worker.video_offset)
