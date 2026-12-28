#!/bin/bash
set -euo pipefail
export KUKKIRI_LAUNCHER="$PWD/launcher/Kukkiri"
chmod +x "$KUKKIRI_LAUNCHER"
: "${RUNNER_TEMP:?}"
tools="$RUNNER_TEMP/cross"
mkdir "$tools"
gh api repos/ShintoKosei/macos-cross-action/tarball/a4c4c3e84a9d6df1bd506a610ba6386792dfc956 > "$RUNNER_TEMP/cross.tar.gz"
tar -xzf "$RUNNER_TEMP/cross.tar.gz" -C "$tools" --strip-components=1
PYTHONPATH="$tools" python - <<'PY'
import os
from pathlib import Path
from src import brew_deps

# GHCR maps versioned formulas such as openssl@4 to the openssl/4 repository.
token_for = brew_deps.fetch_ghcr_anonymous_token
brew_deps.fetch_ghcr_anonymous_token = lambda name: token_for(name.replace("@", "/"))
brew_deps.stage_brew_deps("ffmpeg", Path(os.environ["RUNNER_TEMP"]) / "brew", arches=("arm64",))
PY
export BREW_SYSROOT_ARM64="$RUNNER_TEMP/brew/arm64"

# Never execute target Python or import target extensions on the Linux host.
uv python install --install-dir "$RUNNER_TEMP/python" --no-bin cpython-3.13-macos-aarch64-none
export KUKKIRI_TARGET_PYTHON="$RUNNER_TEMP/python/cpython-3.13-macos-aarch64-none"
site="$KUKKIRI_TARGET_PYTHON/lib/python3.13/site-packages"
test -x "$KUKKIRI_TARGET_PYTHON/bin/python3"
# MLX 0.33 has no macOS 14 wheel. Select its oldest compatible ARM64 build.
export MACOSX_DEPLOYMENT_TARGET=15.0
target=(--target "$site" --python-version 3.13 --python-platform aarch64-apple-darwin --only-binary :all:)
uv pip install "${target[@]}" -r pyproject.toml --extra mlx --extra ltx psutil certifi cloudpickle
uv pip install "${target[@]}" --no-deps torchaudio==2.11.0
bash packaging/macos/prepare.sh "$site"
python packaging/macos/build.py
