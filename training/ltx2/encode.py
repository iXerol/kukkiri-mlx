"""Your pairs -> the latents training reads, once (train.py runs this itself when the dataset has none yet).

    python encode.py /path/to/pairs /path/to/ltx-2.5-video-vae-bf16.safetensors

Encodes the pairs with the video VAE into <pairs>/.precomputed/: latents/ (the targets) and reference_latents/ (the
inputs), one file per pair, and a placeholder per pair in conditions/ (the prompt's embedding is
prompt/restore.safetensors). Encoded pairs are skipped, so the command can be run again after adding pairs. A pair whose
video files changed is encoded again (all of them with another VAE file). Nothing is deleted: latents in the folder that
are of no current pair, or that this script did not make, stop it with a message.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from make_config import CANVAS, FRAMES, PARTS, PRECOMPUTED, latents_root
from pairs import read_pairs


def is_encoded(dataset: str | Path) -> bool:
    return all((latents_root(dataset) / part).is_dir() for part in PARTS)


def load_clip(path: Path) -> tuple[torch.Tensor, float]:
    from ltx_trainer.media_utils import read_video

    video, fps = read_video(path, max_frames=FRAMES)
    if tuple(video.shape) != (FRAMES, 3, CANVAS, CANVAS):
        raise ValueError(f"{path}: {video.shape[0]} frames of {video.shape[3]} x {video.shape[2]}; a clip has to have "
                         f"at least {FRAMES} frames of {CANVAS} x {CANVAS}")
    return (video.clamp(0, 1) * 2 - 1).permute(1, 0, 2, 3).contiguous(), fps


SOURCES = "sources.json"


def signature(pair: tuple[Path, Path]) -> list[int]:
    return [n for p in pair for n in (p.stat().st_size, p.stat().st_mtime_ns)]


def vae_signature(vae: str | Path) -> list:
    path = Path(vae).resolve()
    return [str(path), path.stat().st_size, path.stat().st_mtime_ns]


def _write_sources(record: Path, vae: list, sources: dict) -> None:
    record.parent.mkdir(parents=True, exist_ok=True)
    tmp = record.with_name(record.name + ".part")
    tmp.write_text(json.dumps({"vae": vae, "pairs": sources}), encoding="utf-8")
    tmp.replace(record)


def _save(data: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    torch.save(data, tmp)
    tmp.replace(out)


def encode(dataset: str | Path, vae: str | Path, device: str = "cuda", log=print) -> int:
    from ltx_trainer.model_loader import load_video_vae_encoder

    dataset = Path(dataset)
    pairs = read_pairs(dataset)
    if not pairs:
        raise ValueError(f"no pairs in {dataset}: a train.jsonl, or <name>_clean / <name>_mosaic videos")
    if any((dataset / part).is_dir() for part in PARTS):
        raise ValueError(f"{dataset} holds pairs and also latents ({', '.join(PARTS)}): training reads the latents, so "
                         "keep one or the other in the folder")
    names = [target.with_suffix(".pt").name for target, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError(f"two target clips of {dataset} have the same file name: every clip's name has to be its own")
    root, record = dataset / PRECOMPUTED, dataset / PRECOMPUTED / SOURCES
    try:
        saved = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    saved, vae_id = saved if isinstance(saved, dict) else {}, vae_signature(vae)
    made = saved.get("pairs") if isinstance(saved.get("pairs"), dict) else {}
    if saved.get("vae") != vae_id:
        if made:
            log("the VAE is not the one the latents were made with: all pairs are encoded again")
        made = dict.fromkeys(made)
    found = {p.relative_to(root / part).as_posix() for part in PARTS for p in (root / part).rglob("*.pt")}
    other = sorted(found - (set(names) & set(made)))
    if other:
        raise ValueError(f"{root} holds latents that are not of the current pairs or were not made by encode.py "
                         f"({', '.join(other[:5])}{' ...' if len(other) > 5 else ''}): move them away, or delete the "
                         f"folder to have every pair encoded again")
    made = {name: made[name] for name in names if name in made}
    todo = [(pair, name) for pair, name in zip(pairs, names)
            if made.get(name) != signature(pair) or not all((root / part / name).is_file() for part in PARTS)]
    made.update({name: None for _, name in todo})
    _write_sources(record, vae_id, made)
    if todo:
        encoder = load_video_vae_encoder(vae, device=device, dtype=torch.bfloat16).eval()
        for n, ((target, source), name) in enumerate(todo, 1):
            for part, path in (("latents", target), ("reference_latents", source)):
                video, fps = load_clip(path)
                with torch.inference_mode():
                    latents = encoder(video[None].to(device, torch.bfloat16))[0].cpu().contiguous()
                _save({"latents": latents, "num_frames": latents.shape[1], "height": latents.shape[2],
                       "width": latents.shape[3], "fps": fps}, root / part / name)
            _save({"prompt_attention_mask": torch.ones(1, dtype=torch.int64)}, root / "conditions" / name)
            made[name] = signature((target, source))
            if n % 50 == 0 or n == len(todo):
                _write_sources(record, vae_id, made)
                log(f"encoded {n} of {len(todo)} pairs")
        del encoder
        if device == "cuda":
            torch.cuda.empty_cache()
    return len(pairs)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    try:
        n = encode(argv[0], argv[1], log=lambda s: print(s, file=sys.stderr))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{n} pairs in {Path(argv[0]) / PRECOMPUTED}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
