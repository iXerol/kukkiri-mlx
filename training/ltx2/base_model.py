"""The files training uses unless the config names others: the 8-bit base model, downloaded once, and kukkiri's VAE."""
from __future__ import annotations

import sys
from pathlib import Path

NAME = "ltx-2.5-22b-dev-video-int8.safetensors"
SIZE = 13134681056
SHA256 = "122e018c491cf7a1e95567aa04b41072cc13171693cc8b37253873ccefdba5ca"
FOLDER = "training"


def _version() -> str:
    from kukkiri import custom
    from kukkiri.weights import version_of

    return version_of(custom.lora_model())


def cache_path() -> Path:
    from kukkiri.weights import default_dir

    version = _version()
    d = default_dir(version)
    return (d.parent if d.name == version else d) / FOLDER / NAME


def url() -> str:
    from kukkiri.constants import HF_REPO, hf_hub

    return f"{hf_hub()}/{HF_REPO}/resolve/main/{FOLDER}/{NAME}"


def fetch(log=print) -> Path:
    from kukkiri.weights import _fetch

    dest = cache_path()
    stamp = dest.with_name(f"{NAME}.verified")
    if dest.is_file() and dest.stat().st_size == SIZE:
        if _stamp(dest) == _read(stamp):
            return dest
        log(f"checking the base model in {dest}")
        from pairs import file_hash

        if file_hash(dest) != SHA256:
            raise RuntimeError(f"{dest} is not the published file: delete it to have it downloaded again")
        stamp.write_text(_stamp(dest), encoding="utf-8")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{NAME}.part")
    log(f"downloading the base model for training ({SIZE / 1e9:.1f} GB, once) to {dest}")
    h, got = _fetch(url(), part, SIZE, log)
    print(file=sys.stderr)
    if got != SIZE or h.hexdigest() != SHA256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{NAME}: the download does not match the published file")
    part.replace(dest)
    stamp.write_text(_stamp(dest), encoding="utf-8")
    return dest


def _stamp(path: Path) -> str:
    return f"{path.stat().st_size} {path.stat().st_mtime_ns}"


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def default_vae() -> Path:
    from kukkiri.weights import default_dir, ltx_paths

    version = _version()
    return ltx_paths(default_dir(version), version)[1]
