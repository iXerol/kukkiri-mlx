"""Assemble the Apple Silicon bundle from a native venv or a staged macOS tree."""
import os
import json
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from importlib.util import find_spec

from PIL import Image
from runtime_package import release_version, split_runtime

here = Path(__file__).resolve().parent
repo = here.parents[1]
app = Path(os.getenv("KUKKIRI_DIST", repo / "dist")) / "Kukkiri MLX.app"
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
for name in ("mlx", "torch", "ltx_core_mlx", "ltx_core", "ltx_pipelines", "torchaudio", "rfdetr", "certifi"):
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
    try:
        version = release_version()
    except ValueError as error:
        sys.exit(str(error))
    mac.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    ignore = shutil.ignore_patterns("*.app", "config-*-darwin", "__pycache__", "*.pyc", "site-packages", "__editable__*",
                                   "kukkiri", "kukkiri-*.dist-info", "direct_url.json")
    shutil.copytree(source_lib, stdlib, ignore=ignore, symlinks=True)

    def runtime_only(directory, names):
        skipped = ignore(directory, names)
        folder = Path(directory).relative_to(packages).as_posix()
        if folder == ".":
            skipped.update({"pip", "pytest", "_pytest"})
            skipped.update(n for n in names if n.lower().startswith(("pyside6", "shiboken6")))
        elif folder in ("torch", "mlx"):
            skipped.update({"include", "share"})
        return skipped

    shutil.copytree(packages, site, ignore=runtime_only, symlinks=True)
    worker = resources / "worker"
    shutil.copytree(repo / "kukkiri", worker / "kukkiri", ignore=ignore)
    shutil.copyfile(here / "kukkiri_mac.py", worker / "kukkiri_mac.py")
    shutil.copyfile(here / "bootstrap_runtime.py", worker / "bootstrap_runtime.py")
    project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]
    requirements = project["dependencies"] + project["optional-dependencies"]["mlx"] + ["certifi"]
    requirements += project["optional-dependencies"]["ltx"] + ["cloudpickle"]
    (worker / "requirements-macos.json").write_text(json.dumps(requirements))
    for module in ("ltx_core_mlx", "ltx_core", "ltx_pipelines"):
        origin = packages / module if cross else Path(find_spec(module).origin).parent
        shutil.copytree(origin, worker / module, ignore=ignore)
    catalog = subprocess.check_output(
        [sys.executable, "-c", "from kukkiri.weights import MODELS; from kukkiri.cli import VIDEO_EXTS; "
         "import json; print(json.dumps(dict(models=MODELS, extensions=sorted(VIDEO_EXTS))))"], cwd=repo)
    (resources / "Catalog.json").write_bytes(catalog)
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
        shutil.copy(os.environ["KUKKIRI_LAUNCHER"], launcher)
        for tool in ("ffmpeg", "ffprobe"):
            shutil.copy(brew / "opt/ffmpeg/bin" / tool, bin_dir / tool)
            relocate(bin_dir / tool)
        if not (site / "mlx/lib/mlx.metallib").is_file():
            raise ValueError("Missing Metal runtime")
    else:
        for module in (stdlib / "lib-dynload").glob("*.so"):
            relocate(module)
        for tool in ("ffmpeg", "ffprobe", "python3"):
            src = base / "Resources/Python.app/Contents/MacOS/Python" if tool == "python3" else shutil.which(tool)
            shutil.copy(src, bin_dir / tool)
            relocate(bin_dir / tool)
        run("xcrun", "swiftc", "-swift-version", "6", "-target", "arm64-apple-macosx14.0", "-O",
            *sorted((here / "Native").rglob("*.swift")), "-o", launcher)
    for localization in (here / "Native/Resources").glob("*.lproj"):
        shutil.copytree(localization, resources / localization.name)
    Image.open(repo / "kukkiri/icon.png").save(resources / "Kukkiri.icns")
    info = dict(CFBundleExecutable=launcher.name, CFBundleName=launcher.name,
                CFBundleIdentifier="com.ixerol.kukkiri-mlx", CFBundlePackageType="APPL",
                CFBundleDevelopmentRegion="en",
                CFBundleIconFile="Kukkiri.icns", NSHighResolutionCapable=True, LSMinimumSystemVersion="14.0",
                CFBundleVersion=os.getenv("GITHUB_RUN_NUMBER", "1"), CFBundleShortVersionString=version)
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    if cross:
        return  # A separate job signs and splits the staged bundle.
    # Developer ID builds split after signing the nested executables.
    if not os.getenv("RELEASE_TAG") and not os.getenv("KUKKIRI_OFFLINE"):
        split_runtime(app, version)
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
