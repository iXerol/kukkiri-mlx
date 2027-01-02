"""The pairs of a folder (the README's "The training data"), shared by the scripts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CLEAN, MOSAIC = "_clean", "_mosaic"
VIDEO = (".mp4", ".mkv", ".mov")


def read_pairs(folder: str | Path) -> list[tuple[Path, Path]]:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    pairs = []
    for listing in sorted(folder.glob("*.jsonl")):
        for n, line in enumerate(listing.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "video" not in row or "reference_video" not in row:
                raise ValueError(f"{listing.name} line {n}: needs \"video\" and \"reference_video\"")
            pairs.append((folder / row["video"], folder / row["reference_video"]))
    if not pairs:
        for clean in sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO and p.stem.endswith(CLEAN)):
            mosaic = clean.with_name(clean.stem.removesuffix(CLEAN) + MOSAIC + clean.suffix)
            if mosaic.is_file():
                pairs.append((clean, mosaic))
    pairs = list(dict.fromkeys(pairs))
    missing = [str(p) for pair in pairs for p in pair if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips listed in {folder} do not exist: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
    return pairs


def has_pair_files(folder: str | Path) -> bool:
    folder = Path(folder).expanduser()
    return any(folder.glob("*.jsonl")) or any(
        p.suffix.lower() in VIDEO and p.stem.endswith((CLEAN, MOSAIC)) and not any(part.startswith(".") for part in p.relative_to(folder).parts)
        for p in folder.rglob("*"))


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def shared(training: list[tuple[Path, Path]], validation: list[tuple[Path, Path]]) -> list[Path]:
    val = [p for pair in validation for p in pair]
    sizes = {p.stat().st_size for p in val}
    seen = {file_hash(p) for pair in training for p in pair if p.stat().st_size in sizes}
    return [p for p in val if file_hash(p) in seen]
