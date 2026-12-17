#!/usr/bin/env python3
"""Repeatable end-to-end kukkiri restore benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    return {
        "width": stream["width"], "height": stream["height"],
        "frames": int(stream.get("nb_read_frames") or 0),
        "fps": numerator / denominator if denominator else 0,
        "duration_s": float(data.get("format", {}).get("duration") or 0),
        "codec": stream.get("codec_name"),
    }


def system() -> dict:
    result = {"platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]}
    try:
        import psutil

        result["memory_total_bytes"] = psutil.virtual_memory().total
        result["cpu"] = platform.processor() or platform.machine()
    except ImportError:
        pass
    try:
        import torch

        result["torch"] = torch.__version__
        if torch.backends.mps.is_available():
            result["backend"] = "mps"
            result["gpu_memory_bytes"] = torch.mps.recommended_max_memory()
        elif torch.cuda.is_available():
            result["backend"] = "cuda"
            result["gpu"] = torch.cuda.get_device_name()
            result["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        else:
            result["backend"] = "cpu"
    except (ImportError, RuntimeError):
        result["backend"] = "unknown"
    try:
        import mlx.core as mx

        result["mlx"] = mx.__version__
    except (ImportError, AttributeError):
        pass
    return result


def _raw_decode(path: Path):
    """Decode a video to raw RGB24 (byte stream, no container metadata)."""
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _content_digest(path: Path, width: int, height: int, frames: int) -> str:
    """SHA-256 over decoded pixels, so identical content matches across runs
    even though the container (timestamps, muxer metadata) differs."""
    proc = _raw_decode(path)
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = proc.stdout.read(1 << 20)
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed to decode {path}")
    expected = frames * width * height * 3
    if total != expected:
        raise RuntimeError(f"{path}: decoded {total} bytes, expected {expected} ({frames} frames)")
    return digest.hexdigest()


def _compare(reference: Path, candidate: Path, width: int, height: int, frames: int) -> tuple[int, float]:
    """Per-pixel comparison over decoded RGB. Returns (max_abs_diff, psnr)."""
    import numpy as np

    ref = _raw_decode(reference)
    cand = _raw_decode(candidate)
    frame_bytes = width * height * 3
    max_diff = 0
    mse_sum = 0.0
    for _ in range(frames):
        fa = _read_exact(ref.stdout, frame_bytes)
        fb = _read_exact(cand.stdout, frame_bytes)
        if len(fa) != frame_bytes or len(fb) != frame_bytes:
            raise RuntimeError("short frame while comparing outputs")
        diff = np.abs(np.frombuffer(fa, dtype=np.uint8).astype(np.int16)
                      - np.frombuffer(fb, dtype=np.uint8).astype(np.int16))
        max_diff = max(max_diff, int(diff.max()))
        mse_sum += float((diff.astype(np.float64) ** 2).sum())
    ref.stdout.close()
    cand.stdout.close()
    ref.wait()
    cand.wait()
    mse = mse_sum / (frames * frame_bytes)
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
    return max_diff, psnr


_LTX_RE = re.compile(r"LTX clips (\d+), ([\d.]+) s each, slowest ([\d.]+) s")


def _ltx_timing(stderr: str) -> dict | None:
    """Aggregate the per-clip LTX timings kukkiri prints to stderr. Kukkiri
    reports and clears its accumulator at each checkpoint, so sum the batches."""
    clips = 0
    total = 0.0
    slowest = 0.0
    found = False
    for n, avg, slow in _LTX_RE.findall(stderr):
        clips += int(n)
        total += int(n) * float(avg)
        slowest = max(slowest, float(slow))
        found = True
    if not found:
        return None
    return {
        "clips": clips,
        "seconds_each": round(total / clips, 3) if clips else 0.0,
        "slowest_seconds": round(slowest, 3),
    }


def _check_output(video: dict, output: dict, index: int) -> None:
    """Fail if the restore is missing frames. Kukkiri can change the output frame
    rate (for example an interlaced source read at its field rate), so when the
    rate changes compare the covered duration instead of the frame count."""
    if not output["frames"]:
        raise RuntimeError(f"run {index}: output has no frames")
    in_fps = video["frames"] / video["duration_s"] if video["duration_s"] else 0
    out_fps = output["fps"]
    if in_fps and out_fps and abs(out_fps - in_fps) <= 0.01 * max(out_fps, in_fps):
        if output["frames"] != video["frames"]:
            raise RuntimeError(f"run {index}: output has {output['frames']} frames, input has {video['frames']}")
        return
    span = output["frames"] / out_fps if out_fps else 0
    tolerance = max(0.1, 2 / out_fps) if out_fps else 0.1
    if abs(span - video["duration_s"]) > tolerance:
        raise RuntimeError(f"run {index}: output covers {span:.3f}s ({output['frames']} frames at {out_fps:.3f} fps), "
                           f"input lasts {video['duration_s']:.3f}s")


def _revision() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", default="kiyo-v4")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    parser.add_argument("--gpu-memory", type=float)
    parser.add_argument("--ram", type=float)
    parser.add_argument("--sensitivity", choices=("low", "normal", "high"), default="normal")
    parser.add_argument("--reference", type=Path, metavar="VIDEO",
                        help="baseline output (same input and options) to compare each measured run against")
    parser.add_argument("--max-diff", type=int, default=0, metavar="N",
                        help="with --reference: largest allowed per-pixel difference (0 = bit-identical output)")
    parser.add_argument("--save-reference", type=Path, metavar="VIDEO",
                        help="copy the first measured run's output here to reuse as a later --reference")
    parser.add_argument("--extra", nargs=argparse.REMAINDER,
                        help="additional kukkiri restore options; must be the LAST argument")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be at least one")
    if args.max_diff < 0:
        parser.error("--max-diff must be nonnegative")
    if args.extra:
        if args.extra[0] == "--":
            args.extra = args.extra[1:]
        stolen = next((a for a in args.extra
                       if a in ("-o", "--output", "--reference", "--save-reference", "--max-diff")
                       or a.startswith(("--output=", "--reference=", "--max-diff="))), None)
        if stolen is not None:
            parser.error(f"benchmark option {stolen} must come before --extra "
                         "(everything after --extra is forwarded to kukkiri)")

    source = args.input.expanduser().resolve()
    if not source.is_file():
        parser.error(f"input video does not exist: {source}")
    video = probe(source)
    if not video["frames"]:
        parser.error("ffprobe could not count input frames")

    ref_info = None
    if args.reference is not None:
        args.reference = args.reference.expanduser().resolve()
        if not args.reference.is_file():
            parser.error(f"reference video does not exist: {args.reference}")
        ref_info = probe(args.reference)
        if not ref_info["frames"]:
            parser.error("ffprobe could not count reference frames")

    command = [sys.executable, "-m", "kukkiri", "restore", str(source), "--model", args.model,
               "--sensitivity", args.sensitivity, "--skip-check"]
    if args.gpu_memory is not None:
        command += ["--gpu-memory", str(args.gpu_memory)]
    if args.ram is not None:
        command += ["--ram", str(args.ram)]
    command += args.extra or []

    runs = []
    first_measured = None
    with tempfile.TemporaryDirectory(prefix="kukkiri-benchmark-") as folder:
        for index in range(args.warmup + args.repeat):
            target = Path(folder) / f"run-{index}.mp4"
            start = time.perf_counter()
            proc = subprocess.run(command + ["-o", str(target)], capture_output=True, text=True)
            seconds = time.perf_counter() - start
            # Surface kukkiri's own health lines (memory + LTX per-clip time) compactly.
            for line in proc.stderr.splitlines():
                if "health:" in line:
                    print(line, file=sys.stderr, flush=True)
            if proc.returncode != 0:
                print(proc.stderr, file=sys.stderr, flush=True)
                raise RuntimeError(f"run {index}: restore failed (exit code {proc.returncode})")
            output = probe(target)
            _check_output(video, output, index)
            if index >= args.warmup:
                if first_measured is None:
                    first_measured = target
                run = {
                    "seconds": round(seconds, 3),
                    "frames": output["frames"],
                    "frames_per_second": round(output["frames"] / seconds, 3),
                    "content_sha256": _content_digest(target, output["width"], output["height"], output["frames"]),
                }
                if args.reference is not None:
                    key = ("width", "height", "frames")
                    if tuple(ref_info[k] for k in key) != tuple(output[k] for k in key):
                        raise RuntimeError(
                            f"run {index}: output {output['width']}x{output['height']}x{output['frames']} does not "
                            f"match reference {ref_info['width']}x{ref_info['height']}x{ref_info['frames']}")
                    max_diff, psnr = _compare(args.reference, target,
                                              output["width"], output["height"], output["frames"])
                    run["identical"] = max_diff == 0
                    run["max_abs_diff"] = max_diff
                    run["psnr"] = None if max_diff == 0 else round(psnr, 3)
                    if max_diff > args.max_diff:
                        raise RuntimeError(
                            f"run {index}: output differs from reference (max abs diff {max_diff} > {args.max_diff})")
                ltx = _ltx_timing(proc.stderr)
                if ltx is not None:
                    run["ltx"] = ltx
                runs.append(run)

        if args.save_reference is not None:
            dest = args.save_reference.expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(first_measured, dest)

    elapsed = [r["seconds"] for r in runs]
    summary = {
        "median_seconds": round(statistics.median(elapsed), 3),
        "median_frames_per_second": round(statistics.median(r["frames_per_second"] for r in runs), 3),
        "warmup_runs": args.warmup,
        "measured_runs": args.repeat,
    }
    if args.reference is not None:
        summary["max_abs_diff"] = max(r["max_abs_diff"] for r in runs)
        summary["identical"] = summary["max_abs_diff"] == 0

    result = {
        "schema": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "revision": _revision(),
        "system": system(),
        "model": args.model,
        "settings": {"sensitivity": args.sensitivity, "gpu_memory_gb": args.gpu_memory, "ram_gb": args.ram},
        "input": {"path": str(source), **video},
        "reference": None if args.reference is None else {"path": str(args.reference), **ref_info},
        "max_diff_threshold": args.max_diff,
        "runs": runs,
        "summary": summary,
        "command": command,
    }
    rendered = json.dumps(result, indent=2)
    if args.output:
        out = args.output.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
