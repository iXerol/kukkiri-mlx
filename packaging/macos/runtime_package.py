"""Produce a relocatable runtime and pin its digest in the launcher before signing."""
import hashlib
import os
from pathlib import Path
import plistlib
import subprocess
import tempfile

ARCHIVE = "Kukkiri-Runtime-macOS-arm64.zip"


def split_runtime(app: Path) -> None:
    resources = app / "Contents/Resources"
    destination = app.parent / ARCHIVE
    with tempfile.TemporaryDirectory(dir=app.parent) as temp:
        root = Path(temp)
        for name in ("bin", "lib"):
            (resources / name).rename(root / name)
        try:
            subprocess.run(["ditto", "-c", "-k", "--norsrc", root, destination], check=True)
            with destination.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            info = {"digest": digest, "size": destination.stat().st_size, "archive": ARCHIVE}
            tag = os.getenv("RELEASE_TAG")
            if tag:
                info["url"] = f"https://github.com/iXerol/kukkiri-mlx/releases/download/{tag}/{ARCHIVE}"
            (resources / "Runtime.plist").write_bytes(plistlib.dumps(info))
        except BaseException:
            for name in ("bin", "lib"):
                (root / name).rename(resources / name)
            raise
