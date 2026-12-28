"""Produce a relocatable runtime and pin its digest in the launcher before signing."""
import hashlib
import os
from pathlib import Path
import plistlib
import re
import subprocess
import tempfile
import tomllib

ARCHIVE_PREFIX = "Kukkiri-Runtime-macOS-arm64"
PROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def release_version() -> str:
    tag = os.getenv("RELEASE_TAG")
    if tag:
        release = re.fullmatch(r"v?([0-9]+\.[0-9]+\.[0-9]+)(?:-(?:alpha|beta)\.[1-9][0-9]*)?", tag)
        if release is None:
            raise ValueError("Expected a release tag like v1.2.3, v1.2.3-alpha.1 or v1.2.3-beta.1")
        return release.group(1)
    return tomllib.loads(PROJECT.read_text())["project"]["version"]


def archive_name(version: str) -> str:
    return f"{ARCHIVE_PREFIX}-{version}.zip"


def split_runtime(app: Path, version: str | None = None, *, portable: bool = False) -> None:
    version = version or release_version()
    archive = archive_name(version)
    resources = app / "Contents/Resources"
    destination = app.parent / archive
    with tempfile.TemporaryDirectory(dir=app.parent) as temp:
        root = Path(temp)
        for name in ("bin", "lib"):
            (resources / name).rename(root / name)
        try:
            if portable:
                # Keep Unix modes and symlinks when the Mac unpacks with ditto.
                subprocess.run(["zip", "-qry", destination.resolve(), "bin", "lib"], cwd=root, check=True)
            else:
                subprocess.run(["ditto", "-c", "-k", "--norsrc", root, destination], check=True)
            with destination.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            info = {"digest": digest, "size": destination.stat().st_size, "archive": archive}
            tag = os.getenv("RELEASE_TAG")
            if tag:
                info["url"] = f"https://github.com/iXerol/kukkiri-mlx/releases/download/{tag}/{archive}"
            (resources / "Runtime.plist").write_bytes(plistlib.dumps(info))
        except BaseException:
            for name in ("bin", "lib"):
                (root / name).rename(resources / name)
            raise
