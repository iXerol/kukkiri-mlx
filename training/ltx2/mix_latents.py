"""Several encoded datasets -> one folder to train on, each weighted by how often its clips are listed.

    python mix_latents.py MIX SET_A SET_B:2

links every file of the sets' latents/, reference_latents/ and conditions/ folders into MIX (the trainer takes every
.pt file it finds there as one training clip): once for SET_A, twice for SET_B, the repeats under names ending in
_r1, _r2, ... The files are linked in place. Set `dataset:` to MIX in your config.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PARTS = ("latents", "reference_latents", "conditions")


def mix(out: Path, sets: list[tuple[Path, int]]) -> int:
    n = 0
    for src, repeats in sets:
        clips = sorted(p.relative_to(src / PARTS[0]) for p in (src / PARTS[0]).rglob("*.pt"))
        for rel in clips:
            if not all((src / part / rel).is_file() for part in PARTS):
                raise FileNotFoundError(f"{rel} is not in every folder of {src}")
            for r in range(repeats):
                name = rel if r == 0 else rel.with_name(f"{rel.stem}_r{r}.pt")
                for part in PARTS:
                    link = out / part / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if link.is_symlink() or link.exists():
                        raise FileExistsError(f"{link} exists already (two sets hold a clip of that name, or {out} is "
                                              f"left from an earlier run): delete {out} and run again")
                    os.symlink((src / part / rel).resolve(), link)
                n += 1
    return n


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 1
    sets = []
    for arg in argv[1:]:
        path, _, repeats = arg.partition(":")
        if repeats and not (repeats.isdigit() and int(repeats) > 0):
            print(f"error: {arg}: what follows the colon is how often the set counts, a whole number from 1 (SET:2)", file=sys.stderr)
            return 1
        sets.append((Path(path), int(repeats or 1)))
    try:
        n = mix(Path(argv[0]), sets)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{n} clips in {argv[0]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
