set -euo pipefail
export PYTHONHOME="$PWD/dist/Kukkiri MLX.app/Contents/Resources"
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$PYTHONHOME/bin:/usr/bin:/bin"
cd "${RUNNER_TEMP:-/tmp}"
ffmpeg -version >/dev/null
ffprobe -version >/dev/null
python3 -m kukkiri restore --help >/dev/null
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
