"""Sign native code from the inside out, including extension modules in Resources."""
from pathlib import Path
import subprocess
import sys
from runtime_package import split_runtime

app = Path("dist/Kukkiri MLX.app")
worker = app / "Contents/Resources/bin/python3"
entitlements = Path(__file__).with_name("jit.entitlements")
identity = sys.argv[1]
flags = ["codesign", "--force", "--sign", identity]
if identity != "-":
    flags.extend(["--options", "runtime", "--timestamp"])


def sign(path):
    command = flags.copy()
    if identity != "-" and path in (app, worker):
        command.extend(["--entitlements", entitlements])
    subprocess.run([*command, path], check=True)


for path in app.rglob("*"):
    if path.is_symlink() or not path.is_file():
        continue
    with path.open("rb") as f:
        magic = f.read(4)
    if magic in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        if "Mach-O" in subprocess.check_output(["file", "-b", path], text=True):
            sign(path)

for bundle in sorted(app.rglob("*.framework"), reverse=True):
    if not bundle.is_symlink():
        sign(bundle / "Versions/A")
split_runtime(app)
sign(app)
subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
