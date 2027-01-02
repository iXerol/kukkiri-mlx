"""A training checkpoint -> a custom model folder for `kukkiri restore --model FOLDER`.

    python export_lora.py RUN/checkpoints/step_01500              writes RUN/loras/<run>-step_1500/<run>-step_1500.safetensors
    python export_lora.py RUN/checkpoints/step_01500 my-model/    writes my-model/<run>-step_1500.safetensors

Checks that the checkpoint holds LoRA pairs for the video model in the layout kiyo-ltx reads
(diffusion_model.<layer>.lora_A.weight / .lora_B.weight), stores them as bf16, folds alpha / rank into the weights when
the two differ, and has kukkiri check the result. The file is named after the run and the step.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

A, B = ".lora_A.weight", ".lora_B.weight"
AUDIO = ("audio", "a2v", "v2a")
LICENSE = "LTX-2.x Community License Agreement; a Derivative of LTX-2.x by Lightricks"


def export(state: dict, alpha: float | None = None) -> dict:
    out = {}
    for key, a in state.items():
        if not key.endswith(A):
            continue
        if not key.startswith("diffusion_model."):
            raise ValueError(f"not a transformer LoRA key: {key}")
        if any(part in key for part in AUDIO):
            raise ValueError(f"{key} is a layer of the sound model, which kiyo-ltx does not have")
        b = state.get(key.removesuffix(A) + B)
        if b is None or a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]:
            raise ValueError(f"{key} has no matching lora_B")
        rank = a.shape[0]
        scale = (alpha if alpha is not None else rank) / rank
        out[key] = a.to(torch.bfloat16)
        out[key.removesuffix(A) + B] = (b.float() * scale).to(torch.bfloat16)
    if not out:
        raise ValueError("the checkpoint holds no LoRA pairs (lora_A / lora_B)")
    return out


def default_name(checkpoint: Path) -> str:
    folder = checkpoint if checkpoint.is_dir() else checkpoint.parent
    step = re.fullmatch(r"step_0*(\d+)", folder.name)
    if step and folder.parent.name == "checkpoints":
        return f"{folder.parent.parent.name}-step_{step.group(1)}"
    return checkpoint.stem


def export_folder(checkpoint: str | Path, folder: str | Path | None = None, name: str | None = None,
                  alpha: float | None = None, check: bool = True) -> Path:
    checkpoint = Path(checkpoint).resolve()
    name = name or default_name(checkpoint)
    if folder is None:
        if checkpoint.parent.name != "checkpoints" and checkpoint.parent.parent.name != "checkpoints":
            raise ValueError("give the folder to write to: the checkpoint is not in a run's checkpoints folder")
        run = (checkpoint if checkpoint.is_dir() else checkpoint.parent).parent.parent
        folder = run / "loras" / name
    folder, src = Path(folder), checkpoint / "weights.safetensors" if checkpoint.is_dir() else checkpoint
    out = folder / f"{name}.safetensors"
    others = [p.name for p in folder.glob("*.safetensors") if p.name not in (out.name, "detector.safetensors")] if folder.is_dir() else []
    if others:
        raise ValueError(f"{folder} holds another LoRA already ({', '.join(others)}): a custom model has exactly one")
    pairs = export(load_file(str(src)), alpha)
    rank = next(v.shape[0] for k, v in pairs.items() if k.endswith(A))
    created = not folder.is_dir()
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(".part", f".{out.name}.", folder)
    os.close(fd)
    tmp = Path(tmp)
    try:
        save_file(pairs, str(tmp), metadata={"format": "pt", "rank": str(rank), "prompt": "restore", "license": LICENSE})
        if check:
            from kukkiri import custom
            from kukkiri.weights import default_dir, version_of

            version = version_of(custom.lora_model())
            try:
                custom.check_lora(tmp, default_dir(version), version)
            except custom.Unfit as e:
                raise ValueError(str(e).replace(tmp.name, out.name)) from None
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        if created and not any(folder.iterdir()):
            folder.rmdir()
        raise
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint", help="a checkpoint folder of the run (step_XXXXX) or its weights.safetensors")
    p.add_argument("folder", nargs="?", help="the custom model folder to write into (default: <run>/loras/<name>/)")
    p.add_argument("--name", help="the LoRA file's name without .safetensors (default: <run>-step_N)")
    p.add_argument("--alpha", type=float, default=None, help="lora alpha of the training config when it is not the rank")
    args = p.parse_args(argv)
    try:
        out = export_folder(args.checkpoint, args.folder, args.name, args.alpha)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{out}\nrestore with it: kukkiri restore input.mp4 --model {out.parent}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
