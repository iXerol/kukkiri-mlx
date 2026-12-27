"""Package the Qt app from a Homebrew venv or a staged macOS ARM64 runtime."""
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib.util import find_spec

from PIL import Image

here = Path(__file__).resolve().parent
repo = here.parents[1]
app = repo / "dist" / "Kukkiri MLX.app"
cross = "KUKKIRI_TARGET_PYTHON" in os.environ
if cross:
    base = Path(os.environ["KUKKIRI_TARGET_PYTHON"])
    brew = Path(os.environ["BREW_SYSROOT_ARM64"])
    source_lib = base / "lib/python3.13"
    packages = source_lib / "site-packages"
else:
    base = Path(sys.base_prefix)
    brew = Path("/opt/homebrew")
    source_lib = Path(sysconfig.get_path("stdlib"))
    packages = Path(sysconfig.get_path("purelib"))
    if sys.prefix == sys.base_prefix or not (base / "Python").exists() or os.uname().machine != "arm64":
        sys.exit("Use a Homebrew framework Python virtual environment on Apple Silicon.")
for name in ("PySide6", "mlx", "torch", "ltx_core_mlx", "rfdetr", "certifi"):
    available = (packages / name).is_dir() if cross else find_spec(name) is not None
    if not available:
        sys.exit(f"Install {name} before building.")
app.parent.mkdir(exist_ok=True)
contents = app / "Contents"
mac = contents / "MacOS"
resources = contents / "Resources"
lib = resources / "lib"
bin_dir = resources / "bin"
stdlib = lib / source_lib.name
site = stdlib / "site-packages"


def run(*args):
    subprocess.run(args, check=True)


def macho_tool(name):
    if sys.platform != "linux":
        return name
    binary = "llvm-" + name.replace("_", "-")
    tool = shutil.which(binary)
    if tool:
        return tool
    for path in sorted(Path("/usr/bin").glob(binary + "-[0-9]*"), reverse=True):
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"Missing LLVM tool for {name}")


def relocate(path):
    # Homebrew uses absolute install names. Copy each dependency once.
    output = subprocess.check_output([macho_tool("otool"), "-L", path], text=True)
    edits = []
    for line in output.splitlines()[1:]:
        dep = line.strip().split(" (compatibility version")[0]
        if not cross and not dep.startswith("/opt/homebrew/"):
            continue
        if dep.startswith(("/usr/lib/", "/System/Library/", "@loader_path/", "@rpath/", "@executable_path/")):
            continue
        source = dep.replace("@@HOMEBREW_PREFIX@@", str(brew)).replace("@@HOMEBREW_CELLAR@@", str(brew / "Cellar"))
        source = source.replace("@@HOMEBREW_OPT@@", str(brew / "opt")).replace("/opt/homebrew/", f"{brew}/")
        if not source.startswith(f"{brew}/"):
            raise ValueError(f"Unresolved dependency {dep} in {path}")
        target = lib / Path(dep).name
        relative = "@loader_path/" + os.path.relpath(target, path.parent)
        if target == path:
            edits.extend(["-id", relative])
        else:
            if not target.exists():
                shutil.copyfile(source, target)
                relocate(target)
            edits.extend(["-change", dep, relative])
    if edits:
        path.chmod(0o755)
        if not cross:
            run("codesign", "--remove-signature", path)
        run(macho_tool("install_name_tool"), *edits, path)
        if not cross:
            run("codesign", "--force", "--sign", "-", path)


def build():
    tag = os.getenv("RELEASE_TAG") or "v0.1.0"
    release = re.fullmatch(r"v?([0-9]+\.[0-9]+\.[0-9]+)(?:-beta\.[1-9][0-9]*)?", tag)
    if release is None:
        sys.exit("Expected a release tag like v1.2.3 or v1.2.3-beta.1")
    version = release.group(1)
    mac.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    ignore = shutil.ignore_patterns("*.app", "config-*-darwin", "__pycache__", "*.pyc", "site-packages", "__editable__*",
                                   "kukkiri", "kukkiri-*.dist-info", "direct_url.json")
    shutil.copytree(source_lib, stdlib, ignore=ignore, symlinks=True)
    qt_modules = {"QtCore", "QtGui", "QtWidgets", "QtNetwork", "QtSvg", "QtDBus"}
    plugins = {"platforms", "styles", "imageformats", "tls", "networkinformation", "iconengines"}

    def runtime_only(directory, names):
        skipped = ignore(directory, names)
        folder = Path(directory).relative_to(packages).as_posix()
        if folder == ".":
            skipped.update({"pip", "pytest", "_pytest"})
        elif folder in ("torch", "mlx"):
            skipped.update({"include", "share"})
        elif folder == "PySide6":
            skipped.update({"include", "typesystems", "scripts", "glue"})
            skipped.update(n for n in names if n.startswith("libpyside6qml") or
                           (n.startswith("Qt") and n.endswith(".so") and n.split(".")[0] not in qt_modules))
        elif folder == "PySide6/Qt":
            skipped.update(set(names) - {"lib", "plugins", "translations"})
        elif folder == "PySide6/Qt/lib":
            skipped.update(n for n in names if n.endswith(".framework") and n.split(".")[0] not in qt_modules)
        elif folder == "PySide6/Qt/plugins":
            skipped.update(set(names) - plugins)
        elif folder == "PySide6/Qt/plugins/imageformats":
            skipped.add("libqpdf.dylib")
        return skipped

    shutil.copytree(packages, site, ignore=runtime_only, symlinks=True)
    for binary in (site / "PySide6").rglob("*"):
        if binary.is_symlink() or not binary.is_file():
            continue
        if binary.suffix not in (".so", ".dylib") and binary.name not in qt_modules:
            continue
        if "x86_64" in subprocess.check_output([macho_tool("lipo"), "-archs", binary], text=True):
            run(macho_tool("lipo"), binary, "-thin", "arm64", "-output", binary)
            if not cross:
                run("codesign", "--force", "--sign", "-", binary)
    shutil.copytree(repo / "kukkiri", site / "kukkiri", ignore=ignore)
    shutil.copyfile(here / "kukkiri_mac.py", site / "kukkiri_mac.py")
    core = site / "ltx_core_mlx"
    if not core.exists():
        shutil.copytree(Path(find_spec("ltx_core_mlx").origin).parent, core, ignore=ignore)
    for notice in ("LICENSE", "LICENSE-EXCEPTION.md", "NOTICE.md"):
        shutil.copy(repo / notice, resources)
    shutil.copytree(repo / "licenses", resources / "licenses")
    launcher = mac / "Kukkiri MLX"
    if cross:
        for dylib in (base / "lib").glob("*.dylib"):
            shutil.copy(dylib, lib)
        shutil.copy(base / "bin/python3", bin_dir / "python3")
        for tool in ("ffmpeg", "ffprobe"):
            shutil.copy(brew / "opt/ffmpeg/bin" / tool, bin_dir / tool)
            relocate(bin_dir / tool)
        python = lib / "libpython3.13.dylib"
        run(macho_tool("install_name_tool"), "-id", "@executable_path/../Resources/lib/" + python.name, python)
        run(sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-macos.14.0", "-Os",
            here / "main.c", python, "-o", launcher)
        if not (site / "mlx/lib/mlx.metallib").is_file():
            raise ValueError("Missing Metal runtime")
    else:
        for module in (stdlib / "lib-dynload").glob("*.so"):
            relocate(module)
        for tool in ("ffmpeg", "ffprobe", "python3"):
            src = base / "Resources/Python.app/Contents/MacOS/Python" if tool == "python3" else shutil.which(tool)
            shutil.copy(src, bin_dir / tool)
            relocate(bin_dir / tool)
        run("clang", here / "main.c", base / "Python", "-o", launcher)
        relocate(launcher)
    Image.open(repo / "kukkiri/icon.png").save(resources / "Kukkiri.icns")
    info = dict(CFBundleExecutable=launcher.name, CFBundleName=launcher.name,
                CFBundleIdentifier="com.ixerol.kukkiri-mlx", CFBundlePackageType="APPL",
                CFBundleIconFile="Kukkiri.icns", NSHighResolutionCapable=True,
                CFBundleVersion=os.getenv("GITHUB_RUN_NUMBER", "1"), CFBundleShortVersionString=version)
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    if not cross:
        run("codesign", "--force", "--sign", "-", app)
        run("codesign", "--verify", "--strict", app)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=app.parent) as temp:
        if app.exists():
            sys.exit(f"Move the previous build out of {app} first.")
        app.mkdir()
        try:
            build()
        except BaseException:
            app.rename(Path(temp) / app.name)
            raise
    print(app)
