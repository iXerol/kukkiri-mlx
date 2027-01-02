set -euo pipefail
app="${KUKKIRI_DIST:-$PWD/dist}/Kukkiri MLX.app"
test "$(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist")" = "com.ixerol.kukkiri-mlx"
export PYTHONHOME="$app/Contents/Resources"
export PYTHONPATH="$PYTHONHOME/worker"
runtime_test=$(mktemp -d)
trap 'rm -rf "$runtime_test"' EXIT
export KUKKIRI_SMOKE_ROOT="$runtime_test"
"$app/Contents/MacOS/Kukkiri MLX" --smoke-test
if [[ -f "$PYTHONHOME/Runtime.plist" ]]; then
    digest=$(plutil -extract digest raw "$PYTHONHOME/Runtime.plist")
    export PYTHONHOME="$runtime_test/$digest"
fi
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$PYTHONHOME/bin:/usr/bin:/bin"
cd "${RUNNER_TEMP:-/tmp}"
if [[ "${1:-}" == "--signed" ]]; then
    for executable in "$app" "$PYTHONHOME/bin/python3"; do
        if ! codesign -d --xml --entitlements - "$executable" |
            plutil -extract 'com\.apple\.security\.cs\.allow-jit' raw -expect bool -o - - |
            grep -qx true; then
            printf 'Missing JIT entitlement on %s\n' "$executable" >&2
            exit 1
        fi
    done
fi
ffmpeg -version >/dev/null
ffprobe -version >/dev/null
python3 -m kukkiri restore --help >/dev/null
# Exercise oneDNN's executable memory allocation with the bundled interpreter.
python3 - 2>"$runtime_test/ltx.log" <<'PY' || { cat "$runtime_test/ltx.log" >&2; exit 1; }
import torch
from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder

if torch.backends.mkldnn.is_available():
    input_tensor = torch.ones(1, 64, 128, 128).to_mkldnn()
    weight = torch.ones(64, 64, 3, 3)
    result = torch.nn.functional.conv2d(input_tensor, weight).to_dense()
    torch.testing.assert_close(result, torch.full((1, 64, 126, 126), 576.0))
PY
cat "$runtime_test/ltx.log" >&2
if grep -q '^nanobind: leaked' "$runtime_test/ltx.log"; then
    exit 1
fi
test ! -d "$PYTHONHOME"/lib/python*/site-packages/PySide6
test -f "$PYTHONHOME"/lib/python*/site-packages/mlx/lib/mlx.metallib
test -d "$PYTHONHOME"/lib/python*/site-packages/ltx_core_mlx
