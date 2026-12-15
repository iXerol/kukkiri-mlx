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
assert window.model.findData("kiyo-ltx-v1.1") >= 0
'
test -f "$PYTHONHOME"/lib/python*/site-packages/mlx/lib/mlx.metallib
test -d "$PYTHONHOME"/lib/python*/site-packages/ltx_core_mlx
