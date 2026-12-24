set -euo pipefail
app="${KUKKIRI_DIST:-$PWD/dist}/Kukkiri MLX.app"
export PYTHONHOME="$app/Contents/Resources"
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
python3 - <<'PY'
import torch

if torch.backends.mkldnn.is_available():
    input_tensor = torch.ones(1, 64, 128, 128).to_mkldnn()
    weight = torch.ones(64, 64, 3, 3)
    result = torch.nn.functional.conv2d(input_tensor, weight).to_dense()
    torch.testing.assert_close(result, torch.full((1, 64, 126, 126), 576.0))
PY
# Hosted runners need not expose Metal.
QT_QPA_PLATFORM=offscreen python3 -c '
from kukkiri.gui import QApplication, MainWindow
app = QApplication([])
window = MainWindow()
for version in ("v1", "v1.1", "v1.2"):
    assert window.model.findData(f"kiyo-ltx-{version}") >= 0
window.advanced_btn.setChecked(True)
assert window.vr.findData("sbs-fisheye") >= 0
assert window.gpu_memory.count() >= 1
assert window.gpu_memory.itemData(0) == ""
assert all(box.parent() is not None and not box.isHidden()
           for box in (window.vr, window.gpu_memory, window.ram_limit, window.gpu_time))
'
test -f "$PYTHONHOME"/lib/python*/site-packages/mlx/lib/mlx.metallib
test -d "$PYTHONHOME"/lib/python*/site-packages/ltx_core_mlx
