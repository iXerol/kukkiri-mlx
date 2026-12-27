#!/bin/bash
# Install the same pinned LTX sources into either the target tree or the CI venv.
set -euo pipefail
target=$1
gh api repos/xocialize/ltx-2-mlx/tarball/c952c8f601e4fc5371d91b609ef5e0d85ba23751 > "$RUNNER_TEMP/core.tar.gz"
mkdir "$RUNNER_TEMP/core"
tar -xzf "$RUNNER_TEMP/core.tar.gz" -C "$RUNNER_TEMP/core" --strip-components=1
cp -R "$RUNNER_TEMP/core/packages/ltx-core-mlx/src/ltx_core_mlx" "$target/"
cp "$RUNNER_TEMP/core/LICENSE" "$target/ltx_core_mlx/LICENSE"
