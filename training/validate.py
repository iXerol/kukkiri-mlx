"""Score a LoRA on validation pairs, as kukkiri restores with it (a model folder's train.py runs this as it trains).

    python validate.py MODEL_FOLDER PAIRS_FOLDER OUT_FOLDER --model-type ltx2 [--step N] [--history scores.csv]

MODEL_FOLDER: a custom model folder (the model folder's export_lora.py writes one). Every pair's input clip is restored
by kukkiri with that LoRA, as <model-type>/restorer.py loads it, and compared with the pair's target: PSNR and SSIM
(higher is closer to the target), next to the same two numbers for the unrestored input. OUT_FOLDER gets a side-by-side
video per pair (input | restored | target) and scores.json; --history adds one line for this checkpoint to a csv file.
Run it with the Python kukkiri is installed in.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from pairs import file_hash, read_pairs

METRICS = ("psnr", "ssim", "input_psnr", "input_ssim")
HISTORY = ("step", "lora", "pairs", *METRICS, "pairs_id")


def read_clip(path: Path, n: int, canvas: int) -> np.ndarray:
    cap, frames = cv2.VideoCapture(str(path)), []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) < n or frames[0].shape != (canvas, canvas, 3):
        raise ValueError(f"{path}: a clip has to have at least {n} frames of {canvas} x {canvas}")
    return np.stack(frames)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 100.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2, total = (0.01 * 255) ** 2, (0.03 * 255) ** 2, 0.0
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    for fa, fb in zip(a, b):
        x, y = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in (fa, fb))
        mx, my = blur(x), blur(y)
        vx, vy, cov = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
        total += float((((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))).mean())
    return total / len(a)


def side_by_side(out: Path, panels: list[tuple[str, np.ndarray]], ffmpeg: str) -> None:
    n, (h, w) = len(panels[0][1]), panels[0][1].shape[1:3]
    proc = subprocess.Popen([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w * len(panels)}x{h}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "18", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for i in range(n):
        row = np.concatenate([clip[i] for _, clip in panels], axis=1)
        for k, (label, _) in enumerate(panels):
            text = f"{label}  frame {i}" if k == 0 else label
            for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(row, text, (k * w + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick, cv2.LINE_AA)
        proc.stdin.write(row.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg could not write {out}")


def pairs_id(pairs: list[tuple[Path, Path]]) -> str:
    h = hashlib.sha256()
    for pair in pairs:
        for p in pair:
            h.update(f"{p.name} {p.stat().st_size} {file_hash(p)}\n".encode())
    return h.hexdigest()[:12]


def add_history(path: Path, row: dict) -> list[dict]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8"))) if path.is_file() else []
    if rows and any(r.get("pairs_id") != row["pairs_id"] for r in rows):
        name, n = f"{path.stem}-{rows[-1].get('pairs_id') or 'before'}", 1
        old = path.with_name(name + path.suffix)
        while old.exists():
            old, n = path.with_name(f"{name}-{n}{path.suffix}"), n + 1
        path.replace(old)
        print(f"the validation pairs are not the ones scored so far: those scores are in {old}, a new history starts", flush=True)
        rows = []
    rows = [r for r in rows if str(r["step"]) != str(row["step"])] + [{k: str(v) for k, v in row.items()}]
    rows.sort(key=lambda r: int(r["step"]))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, HISTORY)
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model", help="custom model folder holding the LoRA")
    p.add_argument("pairs", help="folder of validation pairs")
    p.add_argument("out", help="folder for the side-by-side videos and scores.json")
    p.add_argument("--model-type", required=True, help="the model folder of training/ the LoRA was trained in, e.g. ltx2")
    p.add_argument("--step", type=int, default=0, help="the checkpoint's step, for the labels and the history")
    p.add_argument("--history", help="csv file to add this checkpoint's mean scores to")
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    args = p.parse_args(argv)

    try:
        pairs = read_pairs(args.pairs)
        if not pairs:
            raise ValueError(f"no pairs in {args.pairs}")
        model = importlib.import_module(f"{args.model_type}.restorer")
        restore, lora = model.load(args.model)
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    score(pairs, restore, out, args.step, lora, args.ffmpeg, model.FRAMES, model.CANVAS,
          Path(args.history) if args.history else None)
    return 0


def score(pairs, restore, out: Path, step: int, lora: str, ffmpeg: str, frames: int, canvas: int,
          history: Path | None = None) -> dict:
    import torch

    t0, rows = time.time(), []
    for i, (target, source) in enumerate(pairs):
        name = f"{i:03d}_{target.stem}"
        clean, mosaic = read_clip(target, frames, canvas), read_clip(source, frames, canvas)
        restored = restore(mosaic)
        rows.append({"pair": name, "psnr": psnr(restored, clean), "ssim": ssim(restored, clean),
                     "input_psnr": psnr(mosaic, clean), "input_ssim": ssim(mosaic, clean)})
        side_by_side(out / f"{name}.mp4", [("input", mosaic), (f"step {step}", restored), ("target", clean)], ffmpeg)
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in METRICS}
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    (out / "scores.json").write_text(json.dumps({"step": step, "lora": lora, "mean": mean, "pairs": rows,
                                                 "seconds": round(time.time() - t0, 1), "peak_gb": round(peak, 2)}, indent=1), encoding="utf-8")
    print(f"validation, step {step}: PSNR {mean['psnr']:.2f} dB, SSIM {mean['ssim']:.4f} over {len(rows)} pairs "
          f"(the unrestored input: {mean['input_psnr']:.2f} dB, {mean['input_ssim']:.4f}); videos in {out}", flush=True)
    if history:
        lines = add_history(history, {"step": step, "lora": lora, "pairs": len(rows), **mean, "pairs_id": pairs_id(pairs)})
        print("\n".join(f"  step {r['step']:>6}: PSNR {float(r['psnr']):.2f} dB, SSIM {float(r['ssim']):.4f}" for r in lines), flush=True)
    return mean


if __name__ == "__main__":
    sys.exit(main())
