
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import sys
import queue
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Callable

from kukkiri import device, limits
from kukkiri.video_io import ENCODE_MAX_SIDE, ClipRange
from kukkiri.device import Device
from kukkiri.errors import Explained, FFmpegError, SourceDecodeError, SourceTruncated
from kukkiri.timefmt import hms

logger = logging.getLogger(__name__)

MOSAIC_LABEL = 0


@dataclass(frozen=True)
class RemasterConfig:
    detector_size: str = "seg_medium"
    batch: int = 8
    max_pixels: int | None = None
    threshold_scale: float = 1.0
    sensitivity: str | None = None
    gap: int = 6
    min_length: int = 2
    qp: int = 14
    bitrate_factor: float = 1.0
    min_bitrate: int = 2_000_000
    max_bitrate: int = 50_000_000
    preset: str = "P6"
    cut_tv: float = 0.3
    ltx: bool = False
    ltx_min_size: float = 0.09
    max_fps: float | None = None
    vr: str | None = None
    vr_lens: str = "equirect"
    full_frame: bool = False
    codec: str = "h264"
    codec_fitted: bool = False
    ltx_backend: str = "mlx"
    ltx_strength: float = 1.0
    custom_lora: str | None = None
    custom_detector: str | None = None
    bitrate: float | None = None
    version: str | None = None


VR_MAX_BITRATE = 80_000_000
HEVC_BITRATE_SHARE = 0.65
EFFICIENT_CODECS = ("hevc", "av1", "vp9")


def _encode_cap(cfg: RemasterConfig, src_bitrate: float, src_codec: str, pixels: int, bitrate_factor: float,
                min_bitrate: int, max_bitrate: int) -> int | None:
    floor = min_bitrate * pixels / (1920 * 1080)
    wanted = bitrate_factor * src_bitrate
    if src_codec in EFFICIENT_CODECS and cfg.codec == "h264":
        wanted /= HEVC_BITRATE_SHARE
    cap = int(min(max(wanted, floor), max_bitrate)) if src_bitrate else None
    if cap and cfg.codec == "hevc" and not cfg.codec_fitted:
        cap = int(cap * HEVC_BITRATE_SHARE)
    if cfg.bitrate:
        cap = int(cfg.bitrate * 1e6)
    return cap


@dataclass
class ProgressEvent:

    pct: float
    stage: str
    frames_done: int = 0
    frames_total: int = 0
    eta_s: float | None = None


ProgressCallback = Callable[[ProgressEvent], None]
LiveCallback = Callable[[Path], None]


@dataclass
class RemasterResult:
    output: str
    duration_s: float
    frames: int
    frames_touched: int
    n_tracks: int
    n_clips: int
    detect_s: float
    remaster_s: float
    total_s: float
    width: int = 0
    height: int = 0
    fps: float = 0.0
    source_bitrate: int = 0
    output_bitrate: int = 0
    output_bytes: int = 0
    tracks: list[tuple[int, int, float]] = field(default_factory=list)
    face_tracks: list[tuple[int, int]] = field(default_factory=list)
    patch: str = ""
    source_offset: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


LTX_FULL_BATCH_GB = 32
LTX_WHOLE_MODEL_GB = 31
LTX_MIN_VRAM_GB = 16


def _small_card(gb: float = 7.5) -> bool:
    if device.pick() is not Device.CUDA:
        return False
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < gb * 2**30


def _ltx_low_memory() -> bool:
    return _small_card() and not device.rocm()


FREE_MARGIN_GB = float(os.environ.get("KUKKIRI_FREE_MARGIN_GB", "0.25"))
CAP_ROOM_GB = 2.0


def _cap_to_free() -> float | None:
    import torch

    if not torch.cuda.is_available() or os.environ.get("KUKKIRI_LAST_PASS_CAP") == "0":
        return None
    prior = torch.cuda.get_per_process_memory_fraction()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    cap = torch.cuda.memory_reserved() + free - FREE_MARGIN_GB * 2**30
    if cap / total >= prior:
        return None
    if cap < torch.cuda.memory_allocated() + CAP_ROOM_GB * 2**30:
        logger.info(f"last pass: not capped ({free / 2**30:.1f} GB free on the card, too little for a cap)")
        return None
    torch.cuda.set_per_process_memory_fraction(cap / total)
    logger.info(f"last pass: PyTorch capped at {cap / 2**30:.1f} GB ({free / 2**30:.1f} GB free on the card)")
    return prior


def _uncap(prior: float | None) -> None:
    if prior is None:
        return
    try:
        import torch

        torch.cuda.set_per_process_memory_fraction(prior)
    except Exception as e:
        logger.warning(f"could not lift the last pass's memory cap: {e}")


def _decode_batch(hw: tuple[int, int]) -> int:
    import torch

    from kukkiri import limits

    if hw[0] * hw[1] <= 1920 * 1080 or not torch.cuda.is_available():
        return 32
    return 8 if limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30) < DECODE_SMALL_GB else 32


def _frame_budget() -> int:
    return int(float(os.environ.get("KUKKIRI_FRAME_BUDGET_GB", "6")) * 2**30)


STAGED_SPANS = {"detect": (0.0, 15.0), "ltx": (15.0, 85.0), "remaster": (85.0, 100.0)}
LTX_STAGED_GB = 11.25
LTX_STAGED_BIG_GB = 15
LTX_STAGED_MAPPED_GB, LTX_STAGED_MAPPED_BIG_GB = 15, 20
DECODE_SMALL_GB = 20
LTX_STAGED_RAM_GB = 24
LTX_MAP_RAM_GB = 36


def _ltx_map_blocks() -> bool:
    env = os.environ.get("KUKKIRI_LTX_MAP")
    if env in ("0", "1"):
        why = "KUKKIRI_LTX_MAP=1" if env == "1" else ""
    else:
        ram = _windows_ram_gb()
        why = f"{ram:.0f} GB RAM" if ram is not None and ram <= LTX_MAP_RAM_GB else ""
    if why:
        logger.info(f"kiyo-ltx: the streamed model blocks are read from the model file ({why})")
    return bool(why)


def _windows_ram_gb() -> float | None:
    if os.name != "nt":
        return None
    if device.rocm():
        from kukkiri import health

        total = health.ram_bytes()[1]
        return total / 2**30 if total else None
    import ctypes

    kb = ctypes.c_ulonglong()
    ok = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb))
    return kb.value / 2**20 if ok else None


def _ltx_staged(big: bool = False) -> bool:
    import torch

    env = os.environ.get("KUKKIRI_LTX_STAGED")
    if device.pick() is Device.MPS:
        staged = False
    elif env:
        staged = env == "1"
    else:
        from kukkiri import limits

        gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
        ram = limits.ram_gb(_windows_ram_gb())
        short = ram is not None and ram < LTX_STAGED_RAM_GB and gb < LTX_WHOLE_MODEL_GB
        win = _windows_ram_gb()
        mapped = os.environ.get("KUKKIRI_LTX_MAP") == "1" or (os.environ.get("KUKKIRI_LTX_MAP") != "0" and win is not None
                                                              and win <= LTX_MAP_RAM_GB)
        small, big_small = (LTX_STAGED_MAPPED_GB, LTX_STAGED_MAPPED_BIG_GB) if mapped else (LTX_STAGED_GB, LTX_STAGED_BIG_GB)
        staged = gb < small or short or (big and gb < big_small)
        if staged:
            why = f"{gb:.0f} GB GPU" + (f", {ram:.0f} GB RAM" if short else "") + (", above 1080p" if big else "")
            logger.info(f"kiyo-ltx staged mode ({why}): detection, LTX and kiyo run as separate passes (slower)")
    if staged:
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "1.5")
        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
    return staged


def _ltx_resident_blocks() -> int | None:
    import torch

    if device.pick() is Device.MPS:
        return None
    env = os.environ.get("KUKKIRI_LTX_RESIDENT_BLOCKS")
    if env:
        return int(env)
    from kukkiri import limits

    gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
    if gb >= LTX_FULL_BATCH_GB:
        return None
    os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "1" if gb < LTX_STAGED_MAPPED_GB else "2")
    os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
    if gb >= LTX_WHOLE_MODEL_GB:
        return None
    keep = max(0, min(48, int(3 * (gb - LTX_MIN_VRAM_GB))))
    logger.info(f"kiyo-ltx low-VRAM mode ({gb:.0f} GB GPU): {keep} of 48 transformer blocks stay on the GPU, the rest "
                "are streamed from system memory (slower)")
    return keep


LTX_STAGED_BASE_GB = 9
LTX_BLOCK_GB = 0.27


def _ltx_staged_resident_blocks(big: bool = False) -> int:
    env = os.environ.get("KUKKIRI_LTX_RESIDENT_BLOCKS")
    if env:
        return int(env)
    if big:
        return 0
    import torch

    from kukkiri import limits

    gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
    return _staged_blocks_for(gb)


def _staged_blocks_for(gb: float) -> int:
    return max(0, min(48, int((gb - LTX_STAGED_BASE_GB) / LTX_BLOCK_GB)))


WORK_FRAMES = 120
HOST_BATCH, HOST_QUEUE = 8, 2
HOST_WORK_FRAMES = (HOST_QUEUE + 2) * HOST_BATCH + 16
VR_HOST_GB = 30


def _vr_host_frames(cfg: RemasterConfig, hw: tuple[int, int]) -> bool:
    import torch

    return bool(cfg.vr and max(hw) > ENCODE_MAX_SIDE and torch.cuda.is_available()
                and limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30) < VR_HOST_GB)


def _host_pool(frames, cfg: RemasterConfig):
    from kukkiri.video_io_gpu import HostPool

    n = frames.host_frames()
    need = n * frames.hw[0] * frames.hw[1] * 3 / 2**30
    what = f"{frames.hw[1]}x{frames.hw[0]} VR on this GPU needs about {need:.0f} GB of free system memory for its frames"
    other = ", or restore it with kiyo-v4" if cfg.ltx else ""
    cap = limits.ram_gb(None)
    if cap is not None and need > cap:
        raise Explained(f"{what}, more than the {cap:.0f} GB RAM limit (Resource use: RAM): raise the limit")
    try:
        pool = HostPool(n, frames.hw, HOST_BATCH)
    except (RuntimeError, MemoryError):
        raise Explained(f"{what}, and this PC could not give it: close other programs{other}") from None
    logger.info(f"decoded frames held in system memory: {need:.1f} GB")
    return pool


def _check_frame_room(hw: tuple[int, int], window: int, host: bool = False) -> None:
    import torch

    if max(hw) <= ENCODE_MAX_SIDE:
        return
    need = (HOST_WORK_FRAMES if host else window + WORK_FRAMES) * hw[0] * hw[1] * 3
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    cap = limits.gpu_memory_cap()
    room = min(free, limits.torch_share(cap) * 2**30 - torch.cuda.memory_reserved()) if cap > 0 else free
    logger.info(f"GPU memory for {hw[1]}x{hw[0]}: needs ~{need / 2**30:.1f} GB, {room / 2**30:.1f} GB left")
    if need > room:
        raise Explained(f"{hw[1]}x{hw[0]} video needs about {need / 2**30:.0f} GB of GPU memory to restore, and "
                        f"{max(room, 0) / 2**30:.0f} GB is left" + (" within the GPU memory limit. Raise the limit (Resource "
                        "use: GPU memory) or use a GPU with more memory." if cap > 0 else ". It needs a GPU with more memory."))


def made_with(cfg: RemasterConfig, weights_dir: Path | None = None) -> dict:
    from kukkiri import __version__
    from kukkiri.weights import detector_name, file_id, own_restore_detector
    from kukkiri.custom import detector_digest

    det = None if cfg.vr else detector_name(cfg.version)
    if det and weights_dir is not None and own_restore_detector(weights_dir, cfg.version) is not None:
        det = "own"
    meta = {"kukkiri": __version__, "model": f"kiyo-{cfg.version}" if cfg.version else None,
            "detector": det, "sensitivity": cfg.sensitivity,
            "ltx_strength": cfg.ltx_strength if cfg.ltx else None, "ltx_min_size": cfg.ltx_min_size if cfg.ltx else None}
    if cfg.custom_detector and not cfg.vr:
        meta.update(detector="own", detector_file=Path(cfg.custom_detector).name, detector_hash=detector_digest(cfg.custom_detector)[:8])
    if cfg.custom_lora:
        meta.update(lora=Path(cfg.custom_lora).name, lora_hash=file_id(cfg.custom_lora))
    return meta


def _ltx_strength(weights_dir: Path, cfg: RemasterConfig) -> dict:
    from kukkiri.weights import adapter_extra, lora_path

    kw = {"strength": cfg.ltx_strength, "version": cfg.version}
    if adapter_extra(cfg.version, cfg.ltx_strength):
        kw["adapter"] = Path(cfg.custom_lora) if cfg.custom_lora else lora_path(weights_dir, cfg.version)
    return kw


FULL_FRAME_GB_PER_MP = 11.1
FULL_FRAME_MARGIN_GB = 2.5


def _full_frame_low_memory(info: dict, cfg: RemasterConfig, blocks: int | None) -> bool:
    import torch

    from kukkiri import full_frame, limits

    gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
    h, w = int(info.get("height") or 0), int(info.get("width") or 0)
    h, w = (-(-x // full_frame.SIDE) * full_frame.SIDE for x in _output_size(h, w, cfg.max_pixels) or (h, w))
    need = h * w / 1e6 * FULL_FRAME_GB_PER_MP + (48 if blocks is None else blocks) * LTX_BLOCK_GB + FULL_FRAME_MARGIN_GB
    return gb < need and not device.rocm()


def _load_full_frame(weights_dir: Path, cfg: RemasterConfig, info: dict):
    if device.pick() is Device.MPS:
        from kukkiri.ltx_mlx import MlxRestorer

        return MlxRestorer(weights_dir, **_ltx_strength(weights_dir, cfg))
    from kukkiri.ltx import LtxRestorer

    blocks = _ltx_resident_blocks()
    return LtxRestorer(weights_dir, compile=False, resident_blocks=blocks, low_memory=_full_frame_low_memory(info, cfg, blocks),
                       **_ltx_strength(weights_dir, cfg))


_MODEL_CACHE: dict = {}


def _above_1080p(info: dict, cfg: RemasterConfig) -> bool:
    h, w = int(info.get("height") or 0), int(info.get("width") or 0)
    size = None if cfg.vr else _output_size(h, w, cfg.max_pixels)
    h, w = size if size else (h, w)
    return h * w > 1920 * 1088


AUTO_ENV = ("KUKKIRI_PRIMARY_BATCH", "KUKKIRI_FRAME_BUDGET_GB")
_USER_ENV: dict | None = None


def _reset_auto_env() -> None:
    global _USER_ENV
    if os.environ.get("KUKKIRI_KEEP_MODELS") == "1":
        return
    if _USER_ENV is None:
        _USER_ENV = {k: os.environ.get(k) for k in AUTO_ENV}
    for k, v in _USER_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


KIYO_SMALL_GPU_GB = 20


def _kiyo_small_gpu(cfg: RemasterConfig) -> None:
    if cfg.ltx or device.pick() is not Device.CUDA or _small_card(10.5):
        return
    import torch

    from kukkiri import limits

    if not torch.cuda.is_available():
        return
    gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
    if gb < KIYO_SMALL_GPU_GB:
        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "2")
        logger.info(f"kiyo on a {gb:.0f} GB GPU: batch 1, 2 GB of frames on the GPU")


def face_note(face_tracks, fps: float, start_s: float = 0.0) -> str | None:
    if not face_tracks:
        return None

    def clock(f: float) -> str:
        return hms(start_s + (f / fps if fps else 0))

    n = len(face_tracks)
    spans = ", ".join(f"{clock(a)}-{clock(b)}" for a, b in face_tracks[:20]) + (", ..." if n > 20 else "")
    what = "1 face mosaic was left as it is" if n == 1 else f"{n} face mosaics were left as they are"
    return f"{what} on purpose (kukkiri does not restore faces): {spans}"


def spans_on_timeline(tracks, faces, timeline, fps):
    # Preview and face reports use positions in units of 1 / fps.
    if not timeline or not (tracks or faces):
        return tracks, faces
    pts = list(accumulate(timeline.durations, initial=0))

    def position(i: int) -> float:
        return pts[min(i, len(pts) - 1)] * fps / timeline.clock

    return ([(position(s), position(e), area) for s, e, area in tracks],
            [(position(s), position(e)) for s, e in faces])


def _compile_cache_dir(weights_dir: Path) -> Path:
    cache = weights_dir / "inductor"
    if sys.platform == "win32" and not str(cache.absolute()).isascii():
        cache = Path(os.environ.get("PROGRAMDATA") or r"C:\ProgramData") / "kukkiri" / "inductor"
    return cache


def _free_previous_models() -> None:
    import gc

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch._C._host_emptyCache()


def _load_models(weights_dir: Path, cfg: RemasterConfig, threshold: float, batch: int, big: bool = False):
    _ONE_PASS[0] = bool(cfg.ltx and not cfg.full_frame and torch_cuda() and not _ltx_staged(big))
    # MLX residency depends on the current video's frame window.
    if os.environ.get("KUKKIRI_KEEP_MODELS") != "1" or (cfg.ltx and (device.pick() is Device.MPS or _ltx_staged(big))):
        return _build_models(weights_dir, cfg, threshold, batch, big)
    key = (str(weights_dir), cfg.version, cfg.detector_size, cfg.vr, cfg.ltx, cfg.ltx_min_size, cfg.ltx_strength, cfg.ltx_backend, cfg.custom_lora, cfg.custom_detector, threshold, batch)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = _build_models(weights_dir, cfg, threshold, batch)
    return _MODEL_CACHE[key]


def _build_models(weights_dir: Path, cfg: RemasterConfig, threshold: float, batch: int, big: bool = False):
    from kukkiri.detector import CensorDetector, RFDETRSize
    from kukkiri.restorer import VideoRestorer
    from kukkiri.weights import detector_checkpoint, detector_name, own_restore_detector, restore_detector_dir, restorer_weights

    compile_ok = device.pick() is Device.CUDA and cfg.ltx and importlib.util.find_spec("triton") is not None and os.environ.get("KUKKIRI_LTX_COMPILE", "1") != "0"
    if compile_ok:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir

        cur = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        if cur is None or os.path.abspath(cur) == os.path.abspath(default_cache_dir()):
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(_compile_cache_dir(Path(weights_dir)))
    det_dir = Path(weights_dir) / "vr" if cfg.vr else restore_detector_dir(weights_dir, cfg.version)
    custom = bool(cfg.custom_detector and not cfg.vr)
    if custom:
        from kukkiri.custom import detector_dir

        det_dir = detector_dir(cfg.custom_detector, Path(weights_dir), cfg.version)
    elif not cfg.vr and own_restore_detector(weights_dir, cfg.version) is not None:
        logger.info(f"restoring with your own restore detector in {det_dir}, not detector {detector_name(cfg.version)}")
    if not ((det_dir / "detector.pth").is_file() or (det_dir / "detector.safetensors").is_file()):
        raise RuntimeError(f"the restore detector is missing from {det_dir}: run kukkiri download-weights "
                           f"--model kiyo-{cfg.version} to complete the weights")
    if not (det_dir / "detector.pth").is_file() and not (det_dir / "detector.json").is_file():
        raise RuntimeError(f"{det_dir / 'detector.safetensors'} has no detector.json next to it: add the settings it "
                           "was trained with, or remove it to use the published detector")
    detector = CensorDetector(detector_checkpoint(det_dir), size=RFDETRSize(cfg.detector_size), threshold=threshold,
                              device=device.pick().value)
    detector.fast = True
    detector.trt = device.nvidia()
    if custom and detector.trt and sys.platform == "win32":
        detector.trt = False
        logger.warning("the custom detector runs without TensorRT on Windows (finding mosaics is a little slower)")
    small = _small_card(10.5)
    if small:
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "1")
    full = device.half_broken()
    if full or small:
        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
        batch = min(batch, max(1, int(os.environ["KUKKIRI_PRIMARY_BATCH"])))
    if full:
        logger.info("kiyo in full precision on this GPU (half precision gives black areas on it; slower)")
    restorer = VideoRestorer(restorer_weights(weights_dir), device=device.pick().value, fp16=not full, trt_steps=not full and device.nvidia(),
                             cuda_graph=not full and device.nvidia(), engine_dir=weights_dir)
    restorer.graph_batch = batch
    if cfg.ltx and device.pick() is Device.MPS and cfg.ltx_backend == "mlx":
        from kukkiri.ltx_mlx import MlxRestorer

        restorer.ltx = MlxRestorer(weights_dir, **_ltx_strength(weights_dir, cfg))
        restorer.ltx_min_size = cfg.ltx_min_size
    elif cfg.ltx:
        from kukkiri.ltx import LtxRestorer

        if _ltx_staged(big):
            if not device.nv_video() and not device.rocm():
                raise Explained("kiyo-ltx on this GPU runs in passes, which need NVIDIA's video decoder, and its "
                                "libraries (nvcuvid, nvidia-encode) are not available here. In Docker, the container needs the "
                                "driver's video capability (NVIDIA_DRIVER_CAPABILITIES with video, and a host that provides it)")
            restorer.ltx = None
            restorer.make_ltx = lambda: LtxRestorer(weights_dir, compile=compile_ok, resident_blocks=_ltx_staged_resident_blocks(big),
                                                    map_blocks=_ltx_map_blocks(), low_memory=_ltx_low_memory(),
                                                    **_ltx_strength(weights_dir, cfg))
        else:
            restorer.ltx = LtxRestorer(weights_dir, device.pick().value, compile=compile_ok, resident_blocks=_ltx_resident_blocks(),
                                       **_ltx_strength(weights_dir, cfg))
        restorer.ltx_min_size = cfg.ltx_min_size
    os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", str(batch))
    return detector, restorer



def _output_size(height: int, width: int, max_pixels: int | None) -> tuple[int, int] | None:
    f = (1920 * 1080 / (height * width)) ** 0.5 if max_pixels and height * width > max_pixels else 1.0
    f = min(f, ENCODE_MAX_SIDE / max(height, width, 1))
    if f >= 1.0:
        return None
    return int(height * f / 2) * 2, int(width * f / 2) * 2


@contextlib.contextmanager
def _one_opencv_thread(on: bool):
    if not on:
        yield
        return
    import cv2

    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(before)


CUT_FLOAT_MB = 256


def _cut_flags(batch, prev, cut_tv: float):
    import torch
    import torch.nn.functional as F

    n = max(1, int(CUT_FLOAT_MB * 2**20 // (batch[0].shape[0] * batch[0].shape[1] * 12)))
    x = torch.cat([F.interpolate(torch.stack(batch[i : i + n]).permute(0, 3, 1, 2).float(), size=(36, 64), mode="area")
                   for i in range(0, len(batch), n)])
    q = (x / 32).long().clamp(0, 7)
    idx = (q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]).view(len(batch), -1)
    h = torch.zeros(len(batch), 512, device=x.device).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
    h = h / idx.shape[1]
    prevs = torch.cat([h[:1] if prev is None else prev[None], h[:-1]])
    tv = 0.5 * (h - prevs).abs().sum(1)
    return (tv > cut_tv).tolist(), h[-1]


def _produce_jobs(detector, frames, source, gap: int, min_length: int, stats: dict, cut_tv: float, vr=None,
                  fisheye: bool = False) -> None:
    from kukkiri.tracker import GappedTracker
    from kukkiri.streaming import SpanEmitter

    bq: queue.Queue = queue.Queue(maxsize=HOST_QUEUE if getattr(frames, "host", False) else 6)

    def feed():
        try:
            for batch in frames.iter_batches():
                bq.put(batch)
        except BaseException as e:
            stats.setdefault("error", e)
        finally:
            bq.put(None)

    th = threading.Thread(target=feed, daemon=True)
    th.start()
    try:
        with device.cuda_stream():
            tk = GappedTracker(max_gap=gap, min_length=min_length)
            _detect_loop(detector, bq, tk, SpanEmitter(min_length=min_length), source, stats, cut_tv, vr, fisheye)
    except BaseException as e:
        stats.setdefault("error", e)
        frames.stop()
    finally:
        while th.is_alive():
            try:
                bq.get(timeout=0.5)
            except queue.Empty:
                pass
        th.join()
        if getattr(source, "checkpoint", None) and "error" in stats:
            source.close(source.frontier)
        else:
            source.close(stats["n_frames"])


def _track_span(tr) -> tuple[int, int, float]:
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in tr.boxes.values()) / max(len(tr.boxes), 1)
    return tr.start, tr.end, float(area)


def _detect_loop(detector, bq, tk, em, source, stats, cut_tv: float, vr=None, fisheye: bool = False) -> None:
    from kukkiri.geometry import SEAM, looks_mosaic
    from kukkiri.tracker import FACE_LABEL, is_face_track

    fi, prev_hist = 0, None
    stats.setdefault("n_cuts", 0)

    def place(tr):
        if not vr:
            return
        from kukkiri.vr import eye_bounds, eye_size, fisheye_share

        w = source_w[0]
        if not hasattr(tr, "bounds"):
            tr.bounds = eye_bounds(tr.boxes[min(tr.boxes)], w)
        tr.fisheye = eye_size(w) if fisheye and fisheye_share(tr) > 0.5 else None

    source_w = [0]
    is_face: dict[int, bool] = {}

    def face(tr) -> bool:
        if tr.track_id not in is_face:
            is_face[tr.track_id] = is_face_track(tr)
        return is_face[tr.track_id]

    begun: set[int] = set()
    recent: dict = {}
    tk.mosaic_at = (lambda f, cells: False) if vr else (lambda f, cells: looks_mosaic(recent.get(f), cells))

    def begin(tr) -> None:
        if tr.track_id in begun:
            return
        begun.add(tr.track_id)
        p = tr.split_from
        if p is not None and not face(tr) and not is_face.get(p.track_id, is_face_track(p)):
            tk.hand_in(tr, SEAM)
        tr.split_from = None

    def close(tracks):
        for tr in tracks:
            place(tr)
            begin(tr)
            begun.discard(tr.track_id)
            verdict = face(tr)
            ab = tr.absorbed_by
            if ab is not None and not verdict and not is_face.get(ab.track_id, is_face_track(ab)):
                tk.hand_over(tr, SEAM)
            tr.absorbed_by = None
            is_face.pop(tr.track_id, None)
            if verdict:
                stats["n_face_tracks"] = stats.get("n_face_tracks", 0) + 1
                stats.setdefault("face_tracks", []).append((tr.start, tr.end))
                continue
            stats["n_tracks"] += 1
            stats["tracks"].append(_track_span(tr))
            for job in em.close(tr):
                source.put(job)

    try:
        while True:
            batch = bq.get()
            if batch is None or fi >= len(source.pending):
                break
            cuts, prev_hist = _cut_flags(batch, prev_hist, cut_tv)
            if vr:
                source_w[0] = batch[0].shape[1]

            def detect(images):
                token = limits.begin()
                try:
                    with device.gpu_lock():
                        if vr:
                            from kukkiri.vr import detect_eyes

                            return detect_eyes(detector, images, batch_size=32, fisheye=fisheye)
                        return detector.detect_frames(images, batch_size=32)
                finally:
                    limits.end(token)

            checkpoint = getattr(source, "checkpoint", None)
            if checkpoint:
                cuts, per_frame = checkpoint.detect(fi, batch, cuts, detect)
            else:
                per_frame = detect(batch)
            for frame, cut, dets in zip(batch, cuts, per_frame):
                dets = [d for d in dets if d.label in (MOSAIC_LABEL, FACE_LABEL)]
                if fi >= len(source.pending):
                    break
                if cut and fi > 0:
                    stats["n_cuts"] += 1
                    close(tk.finish())
                stats["n_detections"] += len(dets)
                if not vr:
                    recent[fi] = frame
                    recent.pop(fi - 2, None)
                close(tk.push(fi, dets))
                for tr in tk.active:
                    place(tr)
                    for job in em.poll(tr, tk.confirmed[tr.track_id]):
                        begin(tr)
                        if not face(tr):
                            source.put(job)
                source.advance(min([em.next_start(tr) for tr in tk.active] + [fi + 1]))
                fi += 1
        # A failed read is not EOF. Closing active tracks would commit a
        # truncated clip whose overlap cannot be replayed on a longer read.
        if not (getattr(source, "checkpoint", None) and "error" in stats):
            close(tk.finish())
    finally:
        stats["n_frames"] = fi


class _RawPart:

    def __init__(self, dst: Path):
        self.dst = Path(dst)
        self.stdin = open(self.dst, "wb")

    def new_files(self) -> list[Path]:
        return []

    def failure(self) -> str | None:
        return None

    def kill(self) -> None:
        self.stdin.close()
        try:
            self.dst.unlink(missing_ok=True)
        except OSError:
            pass

    def close(self) -> None:
        self.stdin.close()


def stream_rate(info: dict, cfg: RemasterConfig, name: str = "", video: Path | None = None) -> tuple[float, int]:
    from kukkiri.video_io import _cadence_fps, packet_times, plausible_fps, uniform_spacing

    nominal = float(info.get("fps") or 0.0)
    average = float(info.get("avg_fps") or 0.0)
    fps = nominal or average
    n_frames = int(info.get("nb_frames") or 0)
    # Container duration can include audio well past the final picture.
    duration = float(info.get("stream_duration", info.get("video_duration")) or 0)
    if not duration and video is not None:
        pts = packet_times(video)
        if len(pts) > 1 and pts[-1] > pts[0]:
            duration = (pts[-1] - pts[0]) * len(pts) / (len(pts) - 1)
    if not n_frames and video is not None:
        n_frames = len(packet_times(video))
        if not n_frames and average:
            fps = average
    if not duration and video is not None:
        fps = _cadence_fps(video) or average or fps
    fps = fps or (n_frames / duration if n_frames and duration else 30.0)
    real = plausible_fps(fps, n_frames, duration, video)
    if real != fps:
        logger.warning(f"{name}: declares {fps:.3f} fps but holds {n_frames} frames over {hms(duration)}: "
                       f"stamping at {real:.3f}")
        fps = real
    limit = output_rate(fps, 1, cfg)
    ratio = fps / limit
    nearest = max(1, round(ratio))
    stride = nearest if abs(ratio - nearest) <= 0.002 * nearest else max(1, int(ratio))
    # A global stride would discard distinct frames in slower sections of VFR video.
    if stride > 1 and video is not None and not uniform_spacing(video, fps):
        stride = 1
    return fps, stride


def output_rate(source_fps: float, stride: int, cfg: RemasterConfig) -> float:
    limit = cfg.max_fps if cfg.max_fps is not None else (30.0 if cfg.ltx else 0.0)
    sampled = source_fps / stride
    return min(sampled, limit) if limit else sampled


def frame_schedule(video: Path, info: dict, cfg: RemasterConfig, original: Path | None = None,
                   *, clip: ClipRange | None = None):
    from kukkiri.video_io import capped_repeats, constant_rate, frame_repeats, packet_times, probe, same_timeline
    from kukkiri.video_io import exceeds_cap, source_timeline, visible_frames

    count = visible_frames(video, int(info.get("nb_frames") or 0)) or len(packet_times(video))
    # Remuxing can change r_frame_rate, but it can also repair TS timestamp
    # jumps. Do not reintroduce gaps removed from both audio and video.
    if original is not None and original.resolve() != video.resolve():
        pts = packet_times(original)
        if count and len(pts) == count and same_timeline(pts, packet_times(video)):
            video = original
            source = probe(original)
            info = dict(source, stream_duration=source["stream_duration"] or info.get("stream_duration"))
    info = dict(info, nb_frames=count)

    timeline = source_timeline(video, info, count)
    if clip is not None:
        if timeline is None:
            raise Explained("Cannot select a frame range without reliable video timing.")
        timeline = timeline._replace(durations=timeline.durations[clip.first:clip.stop])
        count = clip.stop - clip.first
    if timeline is None:
        source_fps, stride = stream_rate(info, cfg, video.name, video)
        fps = output_rate(source_fps, stride, cfg)
        # A missing PTS has no reliable presentation order, so use a complete
        # nominal grid when packet timing cannot describe every picture.
        repeats = frame_repeats(video, fps, count, 0, stride, source_fps, use_pts=False)
    else:
        stride, repeats = 1, None
        cfr = constant_rate(timeline, info.get("fps") or 0)
        source_fps = cfr or count / timeline.seconds
        fps = source_fps
        limit = cfg.max_fps if cfg.max_fps is not None else (30.0 if cfg.ltx else 0.0)
        # The final picture duration does not indicate a faster cadence.
        if limit and (cfr > limit if cfr else exceeds_cap(timeline, limit)):
            fps = limit
            repeats = capped_repeats(timeline, fps)
            timeline = None
        elif cfr:
            timeline = None

    # Reject checkpoint replay if the picture selection or timing changed.
    schedule = timeline or repeats
    digest = hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest() if schedule else None
    timing = dict(source_fps=source_fps, fps=fps, stride=stride, frames=count, repeats=digest)
    if repeats and 0 in repeats:
        timing["selected"] = len(repeats) - repeats.count(0)
    return timing, repeats, timeline


def _eta_s(done: int, n_frames: int, since_first_s: float) -> float | None:
    if done <= 32:
        return None
    return max(0.0, n_frames - done) / ((done - 1) / max(since_first_s, 1e-3)) * 1.05


_ONE_PASS = [False]


def torch_cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def _one_pass_out_of_memory(e: BaseException) -> bool:
    import torch

    oom = isinstance(e, torch.OutOfMemoryError) or "CUDA out of memory" in str(e)
    return oom and _ONE_PASS[0] and os.environ.get("KUKKIRI_LTX_STAGED") is None


def _passes_after_oom(restore):
    try:
        return restore()
    except BaseException as e:
        if not _one_pass_out_of_memory(e):
            raise
        logger.warning(f"kiyo-ltx ran out of GPU memory in one pass ({e}): restoring it again in passes")
    from kukkiri import health

    health.set_progress("GPU memory ran out: restoring in passes instead")
    os.environ["KUKKIRI_LTX_STAGED"] = "1"
    os.environ.setdefault("KUKKIRI_LTX_RESIDENT_BLOCKS", "0")
    _ONE_PASS[0] = False
    _MODEL_CACHE.clear()
    _free_previous_models()
    import gc

    import torch

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return restore()


def remaster(src: str | Path, dst: str | Path, weights_dir: str | Path, **kwargs) -> RemasterResult:
    kwargs.setdefault("config", RemasterConfig())
    return _passes_after_oom(lambda: _remaster_once(src, dst, weights_dir, **kwargs))


def _patch_refusal(src: Path, cfg: RemasterConfig, copy: bool, section: bool, ffmpeg: str = "ffmpeg") -> str | None:
    from kukkiri.patch import size_problem, starts_unshown
    from kukkiri.video_io import probe
    from kukkiri.video_io_gpu import gpu_readable_source

    if copy:
        return "a patch file cannot be written for a video that is cut or converted before it is restored"
    if section or cfg.vr or cfg.full_frame:
        return "a patch file cannot be written for a split restore, VR or --full-frame yet"
    info = probe(src)
    why = size_problem(int(info.get("width") or 0), int(info.get("height") or 0))
    if why:
        return why
    if device.nv_video() and starts_unshown(src):
        return "it starts with frames it does not show (a cut made without re-encoding)"
    if gpu_readable_source(src, src.parent, ffmpeg=ffmpeg, only_check=True) is None:
        return "its format is converted before it is restored"
    return None


def _no_patch(path: str | Path, why: str) -> None:
    logger.warning(f"no patch file for this video: {why}")
    _drop_stale_patch(path)


def _drop_stale_patch(path: str | Path) -> None:
    path = Path(path)
    try:
        if path.exists():
            path.unlink()
            logger.warning(f"removed the earlier patch file {path.name}: it is not of this restore")
    except OSError as e:
        logger.warning(f"could not remove the earlier patch file {path.name}, which is not of this restore: delete it "
                       f"by hand ({e})")


def _finish_patch(patcher, failed: list[str], total: int, stride: int, selected: int | None = None) -> str:
    from kukkiri.patch import fits

    if not failed and selected is not None and patcher.frames != selected:
        patcher.abort()
        failed.append("the restore did not cover the selected source pictures")
    if not failed and selected is None and total and not fits(patcher.frames, stride, total):
        patcher.abort()
        failed.append(f"the restore read {patcher.frames * stride} of the video's {total} frames, so it would not apply")
    if not failed:
        try:
            # Patch metadata counts source slots, including skipped pictures.
            if selected is None:
                patcher.close()
            else:
                patcher.close(source_slots=-(-total // stride))
        except (OSError, FFmpegError) as e:
            failed.append(str(e))
    if not failed:
        return str(patcher.path)
    logger.warning(f"the patch file could not be written; the restored video is complete: {failed[0]}")
    _drop_stale_patch(patcher.path)
    return ""


STALE_WORK_H = 48
IN_USE = "in-use.lock"
_HELD: dict = {}


def _make_work(scratch) -> Path:
    from kukkiri.split import hide_work_path, lock_file

    work = Path(tempfile.mkdtemp(prefix="kukkiri_", dir=str(scratch) if scratch else None))
    if scratch:
        hide_work_path(work)
    f = open(work / IN_USE, "w")
    try:
        lock_file(f)
        _HELD[work] = f
    except OSError:
        f.close()
        (work / IN_USE).unlink(missing_ok=True)
    return work


def _remove_work(work: Path) -> None:
    f = _HELD.pop(work, None)
    if f:
        f.close()
    shutil.rmtree(work, ignore_errors=True)


def _abandoned(d: Path) -> bool:
    from kukkiri.split import lock_file

    age = time.time() - d.stat().st_mtime
    if not (d / IN_USE).exists():
        return age > STALE_WORK_H * 3600
    if age < 5:
        return False
    with open(d / IN_USE, "r+") as f:
        try:
            lock_file(f)
        except OSError:
            return False
    return True


def sweep_stale_work(root: Path | None = None) -> None:
    for d in Path(root or tempfile.gettempdir()).glob("kukkiri_*"):
        try:
            if d.is_dir() and _abandoned(d):
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def _remaster_once(*args, **kwargs) -> RemasterResult:
    cfg = kwargs.get("config")
    restart = kwargs.pop("restart", False)
    resume_source = kwargs.pop("resume_source", None)
    section = kwargs.pop("resume_section", None)
    src, dst, weights = args
    job_locked = kwargs.pop("job_locked", False)
    with contextlib.ExitStack() as cleanup:
        if not kwargs.get("part") and not job_locked:
            from kukkiri.mux import check_destination

            if cfg and device.pick() is Device.MPS and not kwargs.get("original"):
                from kukkiri.resume import session

                kwargs["checkpoint"] = cleanup.enter_context(session(
                    Path(dst), Path(resume_source or src), cfg, kwargs.get("threshold"), Path(weights),
                    kwargs.get("patch"), section, restart))
            else:
                from kukkiri.split import output_lock

                cleanup.enter_context(output_lock(Path(dst)))
            check_destination(Path(dst))
        work = _make_work(kwargs.pop("scratch", None))
        cleanup.callback(_remove_work, work)
        return _restore_once(*args, **kwargs, work=work, cleanup=cleanup)


def _restore_once(
    src: str | Path,
    dst: str | Path,
    weights_dir: str | Path,
    *,
    config: RemasterConfig = RemasterConfig(),
    threshold: float | None = None,
    ffmpeg: str = "ffmpeg",
    progress: ProgressCallback | None = None,
    work: Path,
    cleanup: contextlib.ExitStack,
    live_dir: str | Path | None = None,
    on_live_file: LiveCallback | None = None,
    original: str | Path | None = None,
    frame_range: tuple[int, int] | None = None,
    part: bool = False,
    subtitles: str | Path | None = None,
    patch: str | Path | None = None,
    checkpoint=None,
    expected_timing=None,
    clip: tuple[float, float | None] | None = None,
) -> RemasterResult:
    _reset_auto_env()
    from kukkiri.mux import FRAGMENT_S, LiveMuxer, output_comment
    from kukkiri.geometry import CLIP
    from kukkiri.streaming import (
        CANVAS_SIZE,
        JobSource,
        restore_stream,
    )
    from kukkiri.video_io import probe
    from kukkiri.video_io_gpu import (
        GpuVideoWriter,
        SharedFrameStore,
        gpu_readable_source,
    )
    from kukkiri.video_io_sw import FfmpegFrameStore, FfmpegVideoWriter

    t0 = time.time()
    cfg = config
    batch, gap, min_length, qp = cfg.batch, cfg.gap, cfg.min_length, cfg.qp
    bitrate_factor, min_bitrate, max_bitrate = cfg.bitrate_factor, cfg.min_bitrate, cfg.max_bitrate
    src, dst, weights_dir = Path(src), Path(dst), Path(weights_dir)
    if patch:
        why = _patch_refusal(src, cfg, bool(original), bool(part or frame_range), ffmpeg)
        if why and (original or part or frame_range or cfg.vr or cfg.full_frame):
            raise Explained(why)
        if why:
            patch = _no_patch(patch, why)
    readable = gpu_readable_source(src, work, ffmpeg=ffmpeg, apple=device.pick() is Device.MPS)
    info = probe(readable)
    given = info if readable == src and not original else probe(original or src)
    input_bitrate, input_codec = given.get("bit_rate"), given.get("codec", "")
    timeline = Path(original) if part and original else src
    src = readable
    selected = ClipRange.from_video(src, info, *clip) if clip else None
    timing, repeats, output_timeline = frame_schedule(src, info, cfg, timeline, clip=selected)
    if selected:
        timing["clip"] = [selected.first, selected.stop, selected.offset]
    if checkpoint:
        checkpoint.check_timing(timing)
    if expected_timing is not None and expected_timing != timing:
        raise Explained("The worker read different video timing. Check the source before resuming.")
    source_fps, fps, stride = timing["source_fps"], timing["fps"], timing["stride"]
    n_frames = timing["frames"]
    height = int(info.get("height") or 0)
    window = max(CLIP, min_length - 1) + gap + 32
    if cfg.ltx and device.pick() is Device.MPS and cfg.ltx_backend == "mlx":
        width = int(info.get("width") or 0)
        hw = (height, width)
        if not cfg.vr:
            hw = _output_size(*hw, cfg.max_pixels) or hw
        # The software decoder must retain at least one tracking window
        # plus a batch in flight, even if it exceeds the frame cache target.
        frame_bytes = hw[0] * hw[1] * 3
        reserve = max(_frame_budget(), window * frame_bytes) + 16 * frame_bytes
        if n_frames:
            reserve = min(reserve, (n_frames + 8) * frame_bytes)
        try:
            limits.configure_apple(True, reserve)
        except ValueError as e:
            raise Explained(str(e)) from e
    if threshold is None and cfg.vr:
        from kukkiri.vr import THRESHOLD

        threshold = round(THRESHOLD * cfg.threshold_scale, 3)
    if threshold is None:
        threshold = round((0.2 if 0 < height < 720 else 0.35) * cfg.threshold_scale, 3)
    if cfg.vr:
        max_bitrate = max(max_bitrate, VR_MAX_BITRATE)
    if progress:
        progress(ProgressEvent(0.0, "preparing", 0, n_frames))
    _free_previous_models()
    if cfg.full_frame:
        detector, restorer, ltx = None, None, _load_full_frame(weights_dir, cfg, info)
    else:
        from kukkiri import health

        health.start_heartbeat()
        health.set_progress("loading models")
        _kiyo_small_gpu(cfg)
        detector, restorer = _load_models(weights_dir, cfg, threshold, batch, _above_1080p(info, cfg))
    logger.info(
        f"remaster {src.name}: {n_frames} frames @ {source_fps:.3f} fps, {height}p, thr {threshold}, batch {batch}"
    )
    width = int(info.get("width") or 0)
    if not cfg.vr and not cfg.full_frame and height >= 960 and width == 2 * height:
        logger.warning(f"{src.name} looks like a side-by-side VR video: restore it with --vr sbs for VR's small "
                       "mosaics, adding --vr-lens fisheye for studios that pixelate the fisheye image (in the app: "
                       "Advanced, VR video)")

    t2 = time.time()
    scale_to = None if cfg.vr else _output_size(height, int(info.get("width") or 0), cfg.max_pixels)
    if patch and scale_to:
        patch = _no_patch(patch, "it is restored at a smaller size than its own")
    n_frames = -(-n_frames // stride)
    rng = {"start": frame_range[0], "end": frame_range[1]} if frame_range else {}
    if selected:
        rng["clip"] = selected
    # Readers select by absolute source index. Tracking and inference use
    # dense indices, while patch replay needs the original zero-copy slots.
    source_repeats = repeats
    if "selected" in timing:
        rng["selection"] = source_repeats
        n_frames = timing["selected"]
        if checkpoint:
            checkpoint.source_ends = [(i * stride + 1) for i, copies in enumerate(repeats) if copies]
        logger.info("Selected %d of %d pictures for restoration", n_frames, timing["frames"])
    capped = pool = None
    host = _vr_host_frames(cfg, scale_to or (height, int(info.get("width") or 0)))
    try:
        if device.nv_video():
            _check_frame_room(scale_to or (height, int(info.get("width") or 0)), window, host)
            frames = SharedFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=_frame_budget(),
                                      min_window=window, **rng,
                                      batch=HOST_BATCH if host else _decode_batch(scale_to or (height, int(info.get("width") or 0)))
                                      if getattr(restorer, "make_ltx", None) is not None else 32)
            if host:
                pool = frames.pool = _host_pool(frames, cfg)
        else:
            if frame_range:
                raise RuntimeError("a part of a split restore needs NVIDIA's video decoder")
            os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "2")
            frames = FfmpegFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=_frame_budget(),
                                      min_window=window, ffmpeg=ffmpeg, **rng)
    except Exception as e:
        if not device.nv_video():
            raise
        import PyNvVideoCodec as nvc

        if not isinstance(e, nvc.PyNvVCException):
            raise
        logger.warning(f"{src.name}: GPU decoder cannot open the source: {' | '.join(str(e).strip().splitlines()[:3])}")
        raise SourceTruncated(0, n_frames, fps) from e
    n_frames = len(frames) if frame_range else n_frames or len(frames)
    if repeats and frame_range:
        repeats = repeats[-(-frame_range[0] // stride) : -(-frame_range[1] // stride)]
    if "selected" in timing:
        repeats = [copies for copies in repeats if copies]
    n_out = sum(repeats) if repeats else n_frames
    if repeats:
        logger.info(f"variable frame rate: {n_frames} frames over {hms(info.get('duration') or 0)} -> {n_out} at {fps:.3f} fps")
    if scale_to:
        logger.info(f"source {height}p served at {scale_to[0]}p ({scale_to[1]}x{scale_to[0]})")
    src_bitrate = input_bitrate
    if src_bitrate and scale_to:
        src_bitrate = src_bitrate * (scale_to[0] * scale_to[1]) / (height * int(info.get("width") or 1))
    pixels = frames.hw[0] * frames.hw[1]
    cap = _encode_cap(cfg, src_bitrate, input_codec, pixels, bitrate_factor, min_bitrate, max_bitrate)
    logger.info(f"encode: source {input_codec or 'video'} {(input_bitrate or 0) / 1e6:.2f} Mbps -> cap "
                f"{cap / 1e6 if cap else None} Mbps")
    dst.parent.mkdir(parents=True, exist_ok=True)
    mux = _RawPart(dst) if part else LiveMuxer(
        src, dst, fps, n_out / fps, job_locked=True, live_dir=Path(live_dir) if live_dir else None, ffmpeg=ffmpeg,
        sar=info.get("sar"), size=(frames.hw[1], frames.hw[0]), rotation=info.get("rotation", 0), codec=cfg.codec,
        subtitles=subtitles, comment=output_comment(made_with(cfg, weights_dir)), timeline=output_timeline,
        audio_offset=selected.offset if selected else 0,
    )
    if not part:
        cleanup.callback(mux.kill)
    idr_period = LiveMuxer.idr_period(fps) if live_dir or part else None
    writer = None
    if device.nv_video():
        try:
            writer = GpuVideoWriter(
                work / "video.mp4", frames.hw[1], frames.hw[0], fps, qp=qp, ffmpeg=ffmpeg, max_bitrate=cap,
                preset=cfg.preset, stream=mux.stdin, idr_period=idr_period, codec=cfg.codec,
            )
        except Exception as e:
            logger.warning(f"the GPU video encoder did not open, encoding with ffmpeg on the CPU (slower): {e}")
    if writer is None and not checkpoint:
        writer = FfmpegVideoWriter(frames.hw[1], frames.hw[0], fps, qp, mux.stdin, max_bitrate=cap, idr_period=idr_period,
                                   ffmpeg=ffmpeg, codec=cfg.codec)
    patcher = patch_options = None
    patch_failed: list[str] = []
    if patch:
        from kukkiri.patch import FFMPEG_READER, GPU_READER, PatchWriter, identity, nvdec_matrix, pack_repeats, pack_timeline

        gpu = not isinstance(frames, FfmpegFrameStore)
        matrix = nvdec_matrix(src) if gpu else "bt601"
        patch_options = dict(path=Path(patch), width=frames.hw[1], height=frames.hw[0], fps=fps, meta={
            **made_with(cfg, weights_dir), "source": identity(src), "fps": fps, "stride": stride, "repeats": pack_repeats(source_repeats),
            "reader": FFMPEG_READER if isinstance(frames, FfmpegFrameStore) else GPU_READER,
            **pack_timeline(output_timeline), "matrix": matrix}, ffmpeg=ffmpeg, matrix=matrix)
        if not checkpoint:
            patcher = PatchWriter(**patch_options)
    resumed = checkpoint.start if checkpoint else 0
    if checkpoint:
        from kukkiri.resume import SegmentWriter

        video = dict(width=frames.hw[1], height=frames.hw[0], fps=fps, qp=qp, max_bitrate=cap, ffmpeg=ffmpeg, codec=cfg.codec)
        writer = SegmentWriter(checkpoint, mux.stdin, max(1, round(FRAGMENT_S * fps)), video, patch_options, patch_failed)
        if patch_options:
            patcher = writer
    done = resumed
    span = [0.0, 100.0]
    last = [0.0]
    first = [0.0]

    def publish_live():
        if on_live_file:
            for path in mux.new_files():
                on_live_file(path)

    def output_copies(fi):
        if repeats and fi < len(repeats):
            return repeats[fi]
        if fps < source_fps / stride:
            ratio = fps * stride / source_fps
            return int((fi + 1) * ratio + 0.5) - int(fi * ratio + 0.5)
        return 1

    def sink(fi, f):
        nonlocal done
        times = output_copies(fi)
        if checkpoint:
            writer.write_frame(f, times)
        else:
            for _ in range(times):
                writer.write(f)
        done += 1
        now = time.time()
        if done == resumed + 1:
            first[0] = now
        if now - last[0] > 2:
            last[0] = now
            publish_live()
            if progress and n_frames:
                eta = _eta_s(done - resumed, n_frames - resumed, now - first[0])
                pct = span[0] + (span[1] - span[0]) * done / n_frames
                progress(ProgressEvent(pct, "remaster", done, n_frames, eta))

    def layer_sink(fi, layer):
        if patch_failed:
            return
        if checkpoint:
            writer.begin()
        try:
            write = patcher.write_layer if checkpoint else patcher.write
            write(layer, output_copies(fi))
        except (OSError, FFmpegError) as e:
            patch_failed.append(str(e))
            if checkpoint:
                patcher.abort_layer()
            else:
                patcher.abort()

    source = producer = None
    try:
        if checkpoint:
            writer.replay()
            if progress and resumed and n_frames:
                progress(ProgressEvent(100 * resumed / n_frames, "remaster", resumed, n_frames))
        if detector and detector.trt and not hasattr(detector, "_trt_ctx"):
            detector._trt_init()
        pstats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
        fisheye = cfg.vr == "sbs" and cfg.vr_lens == "fisheye"
        if cfg.full_frame:
            from kukkiri import full_frame

            pstats["n_frames"] = full_frame.restore(frames, ltx, sink, checkpoint=checkpoint)
            touched, source, producer = range(pstats["n_frames"]), None, None
        elif getattr(restorer, "make_ltx", None) is not None:
            from kukkiri import staged

            span[:] = STAGED_SPANS["remaster"]
            t_pass, last_event, first_done, clip_frames = [time.time()], [0.0], [None], [0, 0]
            detect_s = [0.0]
            d_lo, d_hi = STAGED_SPANS["detect"]

            from kukkiri import health

            def pass_progress(stage, k, n):
                health.set_progress(f"{stage} pass", k, n)
                now = time.time()
                if stage == "ltx" and k == 1:
                    first_done[0] = (now, clip_frames[0])
                if not progress or not n or (k < n and now - last_event[0] < 2):
                    return
                last_event[0] = now
                lo, hi = STAGED_SPANS[stage]
                eta = None
                if stage == "ltx" and k >= 2 and first_done[0] and clip_frames[0] > first_done[0][1]:
                    t1, f1 = first_done[0]
                    eta = (clip_frames[1] - clip_frames[0]) * (now - t1) / (clip_frames[0] - f1)
                    eta += detect_s[0] * (span[1] - span[0]) / (d_hi - d_lo)
                elif stage == "detect" and k > 32:
                    eta = (n - k) * (now - t_pass[0]) / k
                    eta += n * (now - t_pass[0]) / k * (100.0 - hi) / (hi - lo)
                progress(ProgressEvent(lo + (hi - lo) * k / n, stage, k, n, eta))

            pass_progress("detect", 0, n_frames)
            def pass_frames(min_window: int, batch: int = 32):
                if device.nv_video():
                    store = SharedFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=0, min_window=min_window,
                                             batch=HOST_BATCH if host else batch, pool=pool, **rng)
                    return store
                return FfmpegFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=0, min_window=min_window,
                                        ffmpeg=ffmpeg, **rng)

            plan_frames = pass_frames(64)
            events = staged.plan(lambda rec: _produce_jobs(detector, plan_frames, rec, gap, min_length, pstats,
                                                           cfg.cut_tv, cfg.vr, fisheye), plan_frames, len(frames),
                                lambda k, n: pass_progress("detect", k, n))
            if "error" in pstats:
                raise pstats["error"]
            detect_s[0] = time.time() - t_pass[0]
            detector = plan_frames = None
            staged.release_gpu()
            if progress:
                progress(ProgressEvent(STAGED_SPANS["ltx"][0], "preparing", 0, n_frames))
            health.set_progress("loading LTX")
            ltx = restorer.make_ltx()
            if getattr(ltx, "compiled", False):
                health.set_progress("warming LTX up (the first run compiles)")
            ltx.warm(CLIP)
            t_pass[0] = time.time()

            def ltx_progress(k, n, fk=0, fn=0):
                clip_frames[:] = [fk, fn]
                pass_progress("ltx", k, n)

            low = _ltx_low_memory()
            results = staged.ltx_pass(events, pass_frames(CLIP + 64, 8 if low else 32), ltx,
                                      restorer.ltx_min_size, work / "ltx", ltx_progress, release_early=low)
            ltx = None
            health.pinned["bytes"] = 0
            staged.release_gpu()
            restorer.ltx = staged.ReplayLtx(results)
            if progress:
                progress(ProgressEvent(STAGED_SPANS["remaster"][0], "preparing", 0, n_frames))
            health.set_progress("loading kiyo's GPU engines (the first run builds them)")
            restorer.warm(CANVAS_SIZE)
            capped = _cap_to_free()
            source = JobSource(len(frames), maxsize=256)

            def replay():
                try:
                    staged.replay(events, frames, source)
                except BaseException as e:
                    pstats["error"] = e
                    source.close(len(frames))

            producer = threading.Thread(target=replay, daemon=True)
        else:
            health.set_progress("loading kiyo's GPU engines (the first run builds them)")
            restorer.warm(CANVAS_SIZE)
            if getattr(restorer, "ltx", None) is not None:
                if getattr(restorer.ltx, "compiled", False):
                    health.set_progress("warming LTX up (the first run compiles)")
                restorer.ltx.warm(CLIP)
            source = JobSource(len(frames), maxsize=256)
            source.checkpoint = checkpoint
            producer = threading.Thread(
                target=_produce_jobs, args=(detector, frames, source, gap, min_length, pstats, cfg.cut_tv, cfg.vr,
                                            fisheye), daemon=True
            )
        if producer:
            producer.start()
            with _one_opencv_thread(getattr(frames, "device", None) is not None):
                touched = restore_stream(source, frames, restorer, sink, min_ahead=window,
                                         layer_sink=layer_sink if patcher else None)
            producer.join()
        if "error" in pstats:
            raise pstats["error"]
        if n_frames and pstats["n_frames"] < n_frames - max(2, round(fps)):
            raise SourceTruncated(pstats["n_frames"], n_frames, fps)
        if checkpoint:
            if done != pstats["n_frames"]:
                raise Explained("Frame count changed during recovery. Start over with --restart.")
            writer.commit()
        else:
            writer.close()
        _uncap(capped)
        if pool is not None:
            pool.close()
    except BaseException as e:
        logger.error(
            f"remaster failed after {done} frames written ({getattr(frames, 'decoded', '?')} decoded, "
            f"{n_frames} expected)"
        )
        if "out of memory" in str(e).lower():
            print("\nerror: ran out of memory (details follow)", file=sys.stderr, flush=True)
        _uncap(capped)
        frames.stop()
        if source is not None:
            source.abort()
        if producer is not None:
            producer.join(timeout=30)
        if isinstance(e, SourceDecodeError):
            # The decoder has stopped, but the encoder can still finish the
            # pictures already accepted, including a short recovery segment.
            try:
                if checkpoint:
                    writer.commit()
                else:
                    writer.close()
            except Exception as error:
                logger.warning("Could not flush the partial video: %s", error)
                writer.abort()
        else:
            writer.abort()
        if patcher and not patch_failed and not checkpoint:
            patcher.abort()
        why = mux.failure()
        mux.kill()
        if pool is not None:
            pool.close()
        if why and isinstance(e, (RuntimeError, OSError, FFmpegError)) and not isinstance(e, SourceDecodeError):
            raise RuntimeError(why) from e
        raise
    remaster_s = time.time() - t2
    n_frames = pstats["n_frames"]
    tracks = pstats["tracks"]
    faces = pstats.get("face_tracks") or []
    if repeats:
        off = list(accumulate(repeats, initial=0))
        tracks = [(off[min(s, len(repeats))], off[min(e, len(repeats))], a) for s, e, a in tracks]
        faces = [(off[min(s, len(repeats))], off[min(e, len(repeats))]) for s, e in faces]
    if not part:
        tracks, faces = spans_on_timeline(tracks, faces, output_timeline, round(fps, 3))
    d = {
        **{k: v for k, v in pstats.items() if k not in ("tracks", "face_tracks")},
        "n_windows": source.n_jobs if source else 0,
        "n_frames_touched": len(touched),
    }
    logger.info(f"remaster (detect + restore + encode): {hms(remaster_s)}, {json.dumps(d)}")

    if progress:
        progress(ProgressEvent(99.0, "remux", n_frames, n_frames, 5.0))
    try:
        mux.close()
    except BaseException:
        if patcher and not patch_failed and not checkpoint:
            patcher.abort()
        raise
    patch_written = _finish_patch(patcher, patch_failed, timing["frames"], stride, timing.get("selected")) if patcher else ""
    publish_live()
    if progress:
        progress(ProgressEvent(100.0, "remux", n_frames, n_frames, 0.0))
    if output_timeline and not part:
        duration_s = sum(output_timeline.durations[:done]) / output_timeline.clock
    else:
        duration_s = (sum(repeats[:done]) if repeats else done) / fps
    return RemasterResult(
        output=str(dst),
        duration_s=duration_s,
        frames=n_frames,
        frames_touched=int(d.get("n_frames_touched", 0)),
        n_tracks=int(d.get("n_tracks", 0)),
        n_clips=int(d.get("n_windows", 0)),
        detect_s=0.0,
        remaster_s=round(remaster_s, 1),
        total_s=round(time.time() - t0, 1),
        width=frames.hw[1],
        height=frames.hw[0],
        fps=round(fps, 3),
        source_bitrate=int(input_bitrate or 0),
        output_bitrate=0 if part else int(probe(dst).get("bit_rate") or 0),
        output_bytes=dst.stat().st_size,
        tracks=tracks,
        face_tracks=faces,
        patch=patch_written,
        source_offset=info["video_offset"] + selected.offset if selected else 0.0,
    )
