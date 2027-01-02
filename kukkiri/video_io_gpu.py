from __future__ import annotations

import json
import logging
import queue
import subprocess
import tempfile
import threading
import time
from itertools import pairwise
from pathlib import Path

import torch

from kukkiri.errors import FFmpegError
from kukkiri.timefmt import hms
from kukkiri.tools import tool
from kukkiri.video_io import VBR_PEAK

logger = logging.getLogger(__name__)

_NVC_LOCK = (
    threading.Lock()
)


GPU_READABLE_CONTAINERS = {"mp4", "mov"}
GPU_READABLE_PIX_FMTS = {"h264": {"yuv420p", "yuvj420p"}, "hevc": {"yuv420p", "yuvj420p", "yuv420p10le"}}
MUXABLE_AUDIO = {"aac", "mp3", "ac3", "eac3"}
NVENC_H264 = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "constqp", "-qp", "16"]
X264_H264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14"]
NVENC_HEVC = ["-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "constqp", "-qp", "18", "-tag:v", "hvc1"]
X265_HEVC = ["-c:v", "libx265", "-preset", "veryfast", "-crf", "17", "-tag:v", "hvc1"]


def _field_coded(video: Path) -> bool:
    try:
        run = subprocess.run(
            [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+2", "-count_packets",
             "-count_frames", "-show_entries", "stream=nb_read_packets,nb_read_frames", "-of", "json", str(video)],
            capture_output=True, text=True, timeout=30,
        )
        st = json.loads(run.stdout)["streams"][0]
        return int(st["nb_read_packets"]) > 1.5 * int(st["nb_read_frames"])
    except (subprocess.TimeoutExpired, ValueError, KeyError, IndexError, TypeError) as e:
        logger.warning(f"{Path(video).name}: field-coding probe failed, assuming frame-coded: {e!r}")
        return False


LEAD_PACKETS = 300


def _unshown_lead(video: Path) -> int:
    try:
        run = subprocess.run(
            [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", f"%+#{LEAD_PACKETS}",
             "-show_entries", "packet=flags", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return sum("D" in line for line in run.stdout.split())


def gpu_readable_source(video: Path, out_dir: Path, ffmpeg: str = "ffmpeg", only_check: bool = False,
                        *, apple: bool = False) -> Path | None:
    streams = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-show_entries",
         "format=format_name:stream=codec_type,codec_name,pix_fmt,width,height,time_base,field_order", "-of", "json", str(video)],
        capture_output=True, text=True,
    )
    if streams.returncode != 0:
        raise FFmpegError(f"ffprobe could not read {Path(video).name} ({streams.returncode}): {streams.stderr[-500:]}")
    j = json.loads(streams.stdout)
    first = next((st for st in j.get("streams", []) if st.get("codec_type") == "video"), None)
    if not first or not first.get("codec_name") or not first.get("width") or not first.get("height"):
        detail = streams.stderr.strip()
        raise FFmpegError(f"ffprobe found no usable video stream in {Path(video).name}" + (f": {detail[-500:]}" if detail else ""))
    if streams.stderr.strip():
        logger.warning("ffprobe reported errors for %s: %s", Path(video).name, streams.stderr.strip()[-500:])
    codecs = {}
    for st in j.get("streams", []):
        codecs.setdefault(st.get("codec_type"), st.get("codec_name"))
    formats = set(j.get("format", {}).get("format_name", "").split(","))
    container_ok = bool(GPU_READABLE_CONTAINERS & formats)
    pix_fmt = next((st.get("pix_fmt") for st in j.get("streams", []) if st.get("codec_type") == "video"), None)
    video_ok = pix_fmt in GPU_READABLE_PIX_FMTS.get(codecs.get("video"), ())
    # Hidden preroll counts as packets but not displayed frames. On a short
    # sample it can make a progressive edit look like two fields per frame.
    progressive = apple and first.get("field_order") == "progressive"
    field = codecs.get("video") == "h264" and not progressive and _field_coded(video)
    video_ok = video_ok and not field
    audio = [st.get("codec_name") for st in j.get("streams", []) if st.get("codec_type") == "audio"]
    audio_ok = all(a in MUXABLE_AUDIO for a in audio)
    from kukkiri import device

    # Even software decoding needs the normalized TS timeline and MP4
    # audio headers used by the growing output.
    if audio_ok and not field and "mpegts" not in formats and device.rocm():
        container_ok = video_ok = True
    # FFmpeg handles edit lists and codecs outside the NVDEC allowlist.
    # Keep TS timestamp repair and field-to-frame normalization separate.
    direct = apple and not field and "mpegts" not in formats
    if direct and audio_ok:
        return Path(video)
    if direct:
        # Preserve the original bitstream when only audio needs conversion.
        # Matroska can carry codecs such as VP8 that MP4 cannot.
        container_ok = False
        video_ok = True
    if container_ok and video_ok:
        lead = _unshown_lead(video) if "mov" in formats else 0
        # NVDEC can return hidden preroll pictures that FFmpeg discards.
        if lead and (lead > 1 or device.nv_video()):
            if only_check:
                return None
            logger.warning(f"{Path(video).name}: starts with {lead}{'+' if lead >= LEAD_PACKETS else ''} frames it does not show "
                           "(a cut made without re-encoding): converting first")
            video_ok = False
        elif audio_ok:
            return Path(video)
    if only_check:
        return None
    suffix = ".mkv" if direct and codecs["video"] not in GPU_READABLE_PIX_FMTS else ".mp4"
    out = Path(out_dir) / ("source_readable" + suffix)
    from kukkiri.video_io import ENCODE_MAX_SIDE, mp4_timing_args, packet_times

    vcodec = ["-c:v", "copy"]
    pts = packet_times(video) if video_ok else ()
    if any(a == b for a, b in pairwise(pts)):
        # An MP4 stream copy also needs strictly increasing DTS. Advance
        # overlapping decode times by one tick while retaining picture order.
        dts = r"if(isnan(PREV_OUTDTS)\,DTS\,max(DTS\,PREV_OUTDTS+1))"
        vcodec += ["-bsf:v", rf"setts=pts=max(PTS\,{dts}):dts={dts}:duration=max(DURATION\,1)"]
    elif video_ok and "mpegts" in formats:
        # Keep the last sample inside the edit list without replacing B-frame
        # presentation times with decode times (the default for setts).
        vcodec += ["-bsf:v", r"setts=pts=PTS:dts=DTS:duration=max(DURATION\,1)"]
    if not video_ok:
        big = max(first["width"], first["height"]) > ENCODE_MAX_SIDE
        gpu, cpu = (NVENC_HEVC, X265_HEVC) if big else (NVENC_H264, X264_H264)
        codec = gpu if device.nv_video() else cpu
        vcodec = [*codec, "-pix_fmt", "yuv420p", *mp4_timing_args(ffmpeg, first.get("time_base"))]
    acodec = ["-c:a", "copy"] if audio_ok else ["-c:a", "aac", "-b:a", "192k"]
    cmd = [ffmpeg, "-v", "error", "-xerror", "-y", "-i", str(video), "-map", "0:v:0", "-map", "0:a?"]
    t = time.time()
    # A split job can reuse this path on resume. Never expose a failed conversion.
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        staged = Path(folder) / out.name
        cmd += [*vcodec, *acodec, str(staged)]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            raise FFmpegError(f"could not make {Path(video).name} readable ({run.returncode}): {run.stderr[-500:]}")
        staged.replace(out)
    logger.info(
        f"{Path(video).name} ({j.get('format', {}).get('format_name')}, {codecs.get('video')} {pix_fmt}"
        f"/{codecs.get('audio')})"
        f" -> {'remux' if video_ok else 're-encode'} in {hms(time.time() - t)}"
    )
    return out


class _CAI:
    def __init__(self, d: dict):
        self.__cuda_array_interface__ = d


def _frame_to_tensor(fr, device: str) -> torch.Tensor:
    view = fr.cuda()[0]
    t = torch.as_tensor(_CAI(view.__cuda_array_interface__), device=device)
    return t.flip(-1).contiguous()


def _decoded_hw(video: Path, meta, gpu_id: int = 0) -> tuple[int, int]:
    import PyNvVideoCodec as nvc
    from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder

    hw = (int(meta.height), int(meta.width))
    try:
        with _NVC_LOCK:
            dec = SimpleDecoder(str(video), gpu_id, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.RGB)
            frames = dec.get_batch_frames(1)
            got = tuple(int(x) for x in frames[0].cuda()[0].__cuda_array_interface__["shape"][:2]) if frames else hw
            del frames, dec
        if got != hw:
            logger.warning(
                f"{Path(video).name}: NVDEC metadata says {hw[1]}x{hw[0]}, frames decode at {got[1]}x{got[0]}"
            )
        return got
    except Exception as e:
        logger.warning(f"{Path(video).name}: trial decode failed, using NVDEC's {hw[1]}x{hw[0]}: {e!r}")
        return hw


def _decode(store, n: int, keep=None) -> tuple[list[torch.Tensor], int]:
    out, got = [], 0
    while got < n:
        with _NVC_LOCK:
            fr = store.dec.get_batch_frames(1)
        if not fr:
            break
        if keep is None or keep(got):
            out += GpuFrameStore._convert(store, fr)
            torch.cuda.current_stream().synchronize()
        got += 1
    return out, got


class GpuFrameStore:

    def __init__(
        self,
        video: Path,
        device: str = "cuda",
        gpu_id: int = 0,
        batch: int = 32,
        scale_to: tuple[int, int] | None = None,
    ):
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder

        self.dec = SimpleDecoder(str(video), gpu_id, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.RGB)
        meta = self.dec.get_stream_metadata()
        self.n = int(meta.num_frames)
        self.hw = _decoded_hw(video, meta, gpu_id)
        self.scale_to = None if scale_to is None or tuple(scale_to) == self.hw else tuple(scale_to)
        if self.scale_to is not None:
            self.hw = self.scale_to
        self.fps = float(meta.average_fps)
        self.device, self.batch = device, batch
        self._buf: dict = {}
        self._next = 0
        self._lock = threading.Lock()
        self.decoded = 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        with self._lock:
            while i >= self._next:
                frames, _ = _decode(self, self.batch)
                if not frames:
                    self.n = self._next
                    raise IndexError(i)
                for t in frames:
                    self._buf[self._next] = t
                    self._next += 1
                torch.cuda.current_stream().synchronize()
                self.decoded = self._next
            return self._buf[i]

    def release(self, i: int) -> None:
        with self._lock:
            self._buf.pop(i, None)

    def iter_batches(self):
        while True:
            batch, _ = _decode(self, self.batch)
            if not batch:
                return
            torch.cuda.current_stream().synchronize()
            yield batch

    def _convert(self, frames) -> list[torch.Tensor]:
        if self.scale_to is None:
            out = [_frame_to_tensor(fr, self.device) for fr in frames]
            if out and tuple(out[0].shape[:2]) != tuple(self.hw):
                raise RuntimeError(f"decoded frames are {tuple(out[0].shape[:2])}, expected {tuple(self.hw)}")
            return out
        out = []
        for fr in frames:
            x = _frame_to_tensor(fr, self.device)[None].permute(0, 3, 1, 2).half()
            x = torch.nn.functional.interpolate(x, size=self.scale_to, mode="area")
            out.append(x.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous())
        return out


class HostPool:

    def __init__(self, n: int, hw: tuple[int, int], block: int = 8):
        self.n, self.hw = n, tuple(hw)
        self._free: list = []
        self._cv = threading.Condition()
        try:
            for _ in range(-(-n // block)):
                self._free.extend(torch.zeros((block, *self.hw, 3), dtype=torch.uint8).unbind(0))
        except BaseException:
            self._free.clear()
            raise
        del self._free[n:]

    def take(self, stopped=lambda: False) -> torch.Tensor | None:
        with self._cv:
            while not self._free:
                if stopped():
                    return None
                self._cv.wait(timeout=0.5)
            return self._free.pop()

    def give(self, t: torch.Tensor) -> None:
        with self._cv:
            self._free.append(t)
            self._cv.notify()

    def close(self) -> None:
        with self._cv:
            self._free.clear()


class SharedFrameStore:

    pool = None

    def __init__(
        self,
        video: Path,
        device: str = "cuda",
        gpu_id: int = 0,
        batch: int = 32,
        scale_to: tuple[int, int] | None = None,
        budget_bytes: int = 6 << 30,
        min_window: int = 256,
        stride: int = 1,
        start: int = 0,
        end: int | None = None,
        selection: list[int] | None = None,
        pool: HostPool | None = None,
    ):
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder

        self.dec = SimpleDecoder(str(video), gpu_id, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.RGB)
        meta = self.dec.get_stream_metadata()
        self.stride = stride
        total = int(meta.num_frames)
        self._end = end
        if start:
            with _NVC_LOCK:
                self.dec.seek_to_index(start)
        self._src = start
        self.n = len(range(-(-start // stride) * stride, total if end is None else end, stride))
        self._select(selection, start, end)
        self.hw = _decoded_hw(video, meta, gpu_id)
        self.fps = float(meta.average_fps) / stride
        self.device, self.batch = device, batch
        self.scale_to = None if scale_to is None or tuple(scale_to) == self.hw else tuple(scale_to)
        if self.scale_to is not None:
            self.hw = self.scale_to
        self.max_window = max(min_window, int(budget_bytes // (self.hw[0] * self.hw[1] * 3)))
        self.pool = pool
        self._buf: dict = {}
        self._cv = threading.Condition()
        self._head = 0
        self._low = 0
        self._done = False
        self._stopped = False
        self.decoded = 0

    def _select(self, selection, start, end):
        self.selection = selection
        if selection is not None:
            lo = -(-start // self.stride)
            hi = -(-end // self.stride) if end is not None else len(selection)
            self.n = hi - lo - selection[lo:hi].count(0)

    def _keep(self, index):
        slot, remainder = divmod(index, self.stride)
        return not remainder and (self.selection is None or slot >= len(self.selection) or self.selection[slot] > 0)

    @property
    def host(self) -> bool:
        return self.pool is not None

    def __len__(self) -> int:
        return self.n

    def iter_batches(self):
        try:
            while True:
                with self._cv:
                    while self._head - self._low > self.max_window and not self._stopped:
                        self._cv.wait(timeout=0.5)
                if self._stopped:
                    return
                want = self.batch if self._end is None else min(self.batch, self._end - self._src)
                if want <= 0:
                    return
                first = self._src
                batch, got = _decode(self, want, keep=lambda k: self._keep(first + k))
                if not got:
                    return
                self._src += got
                if not batch:
                    continue
                torch.cuda.current_stream().synchronize()
                held = [self._park(t) for t in batch] if self.host else batch
                if any(h is None for h in held):
                    for h in held:
                        if h is not None:
                            self.pool.give(h)
                    return
                with self._cv:
                    for t in held:
                        if self._head >= self._low:
                            self._buf[self._head] = t
                        elif self.host:
                            self.pool.give(t)
                        self._head += 1
                    self.decoded = self._head
                    self._cv.notify_all()
                yield batch
        finally:
            with self._cv:
                self._done = True
                self.n = self._head
                self._cv.notify_all()

    def __getitem__(self, i: int) -> torch.Tensor:
        with self._cv:
            while i >= self._head and not self._done:
                self._cv.wait(timeout=0.5)
            if i >= self._head:
                raise IndexError(i)
            return self._buf[i]

    def host_frames(self) -> int:
        return -(-(self.max_window + self.batch) // self.batch) * self.batch

    def _park(self, t: torch.Tensor) -> torch.Tensor | None:
        h = self.pool.take(lambda: self._stopped)
        if h is not None and h.shape != t.shape:
            self.pool.give(h)
            raise RuntimeError(f"decoded frame {tuple(t.shape)} does not fit the host buffers {tuple(h.shape)}")
        return None if h is None else h.copy_(t)

    def release(self, i: int) -> None:
        with self._cv:
            t = self._buf.pop(i, None)
            if self.host and t is not None:
                self.pool.give(t)
            self._low = max(self._low, i + 1)
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()


class GpuVideoWriter:

    def __init__(
        self,
        out: Path,
        width: int,
        height: int,
        fps: float,
        qp: int = 14,
        preset: str = "P4",
        ffmpeg: str = "ffmpeg",
        max_bitrate: int | None = None,
        multipass: bool = False,
        stream=None,
        idr_period: int | None = None,
        codec: str = "h264",
    ):
        import PyNvVideoCodec as nvc

        self.out, self.fps, self.ffmpeg = Path(out), fps, ffmpeg
        self.raw = self.out.with_suffix(f".{codec}")
        self._stream = stream
        if max_bitrate:
            avg = int(max_bitrate)
            rc = dict(rc="vbr", bitrate=avg, maxbitrate=int(avg * VBR_PEAK), vbvbufsize=int(avg * VBR_PEAK))
            if multipass:
                rc["multipass"] = "fullres"
        else:
            rc = dict(rc="constqp", constqp=qp)
        refs = {"numrefl0": 1} if torch.cuda.get_device_capability() < (8, 9) else {}
        self.enc = nvc.CreateEncoder(
            width,
            height,
            "ABGR",
            False,
            codec=codec,
            preset=preset,
            tuning_info="high_quality",
            fps=fps,
            bf=0,
            **({"idrperiod": int(idr_period)} if idr_period else {}),
            **refs,
            **rc,
        )
        self._f = stream if stream is not None else open(self.raw, "wb")
        self._alpha = torch.full((height, width, 1), 255, dtype=torch.uint8, device="cuda")
        self._nbuf = 8
        self._bufs = [torch.empty((height, width, 4), dtype=torch.uint8, device="cuda") for _ in range(self._nbuf)]
        self._q: queue.Queue = queue.Queue(maxsize=self._nbuf - 3)
        self._err: list = []
        self.n = 0
        self._th = threading.Thread(target=self._encode_loop, daemon=True)
        self._th.start()

    def _encode_loop(self) -> None:
        try:
            stream = torch.cuda.Stream()
            n = 0
            while True:
                item = self._q.get()
                if item is None:
                    return
                frame, ev = item
                x = self._bufs[n % self._nbuf]
                with torch.cuda.stream(stream):
                    stream.wait_event(ev)
                    frame.record_stream(stream)
                    x[..., :3] = frame.flip(-1)
                    x[..., 3] = self._alpha[..., 0]
                stream.synchronize()
                n += 1
                with _NVC_LOCK:
                    pkts = self.enc.Encode(x)
                for p in pkts:
                    self._f.write(p["data"])
        except BaseException as e:
            self._err.append(e)

    def write(self, frame_bgr: torch.Tensor) -> None:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._put((frame_bgr, ev))
        self.n += 1

    def _put(self, item) -> None:
        while True:
            if self._err:
                raise RuntimeError(f"encoder thread died: {self._err[0]!r}")
            try:
                self._q.put(item, timeout=1)
                return
            except queue.Full:
                continue

    def abort(self) -> None:
        try:
            self._q.put(None, timeout=5)
        except queue.Full:
            return
        self._th.join(timeout=10)

    def close(self) -> Path:
        self._put(None)
        self._th.join()
        if self._err:
            raise RuntimeError(f"encoder thread died: {self._err[0]!r}")
        with _NVC_LOCK:
            pkts = self.enc.EndEncode()
        for p in pkts:
            self._f.write(p["data"])
        if self._stream is not None:
            self._f.flush()
            return self.out
        self._f.close()
        from kukkiri.mux import exact_frame_times

        rate, stamp = exact_frame_times(self.fps)
        proc = subprocess.run(
            [
                self.ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-r",
                rate,
                "-i",
                str(self.raw),
                "-c",
                "copy",
                *stamp,
                str(self.out),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        self.raw.unlink(missing_ok=True)
        return self.out
