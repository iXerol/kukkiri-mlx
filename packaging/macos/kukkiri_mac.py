"""Set up the bundled interpreter for Qt workers, muxing and FFmpeg."""
import os
import sys
from pathlib import Path

import certifi

root = Path(os.environ["PYTHONHOME"])
sys.executable = str(root / "bin" / "python3")
os.environ["KUKKIRI_WORKER_PYTHON"] = sys.executable
os.environ["PATH"] = os.pathsep.join([str(root / "bin"), os.environ.get("PATH", os.defpath)])
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from kukkiri.gui import main

main()
