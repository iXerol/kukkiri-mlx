"""Prepare app-managed dependencies for a user-selected Python interpreter."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

child = None


def stop(_signum, _frame):
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    raise SystemExit(130)


def run(args, **kwargs):
    global child
    child = subprocess.Popen(args, **kwargs)
    try:
        code = child.wait()
    finally:
        child = None
    if code:
        raise RuntimeError(f"Command failed with exit code {code}: {args[0]}")


def requirements(path):
    # The manifest comes from the app bundle and uses the same dependencies as CI.
    return json.loads(Path(path).read_text())


def missing(requirements_list):
    from pip._vendor.packaging.requirements import Requirement

    missing_list = []
    pending = [(spec, ()) for spec in requirements_list]
    seen = set()
    while pending:
        spec, parent_extras = pending.pop()
        if (spec, parent_extras) in seen:
            continue
        seen.add((spec, parent_extras))
        req = Requirement(spec)
        if req.marker and not any(
            req.marker.evaluate({"extra": extra}) for extra in ("", *parent_extras)
        ):
            continue
        try:
            version = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            missing_list.append(spec)
            continue
        if req.specifier and not req.specifier.contains(version, prereleases=True):
            missing_list.append(spec)
            continue
        extras = tuple(sorted(req.extras))
        pending.extend((dependency, extras) for dependency in importlib.metadata.requires(req.name) or ())
    return missing_list


def bootstrap(selected, root, manifest, worker):
    info = subprocess.check_output([
        selected, "-I", "-c",
        "import json,platform,sys,sysconfig; print(json.dumps(dict(version=list(sys.version_info[:3]),"
        "machine=platform.machine(),sites=sorted(set(sysconfig.get_paths()[k] for k in ('purelib','platlib'))))))",
    ], text=True)
    data = json.loads(info)
    if data["version"] < [3, 11]:
        raise RuntimeError("Python 3.11 or later is required for MLX.")
    if data["machine"] != "arm64":
        raise RuntimeError("An Apple Silicon (arm64) Python interpreter is required.")

    fingerprint = hashlib.sha256((str(Path(selected).absolute()) + info + Path(manifest).read_text()).encode()).hexdigest()
    env = Path(root) / fingerprint
    python = env / "bin/python3"
    if not python.exists():
        env.mkdir(parents=True, exist_ok=True)
        print("Creating an application-managed Python environment.", flush=True)
        run([selected, "-I", "-m", "venv", str(env)])
    site = subprocess.check_output([str(python), "-I", "-c",
        "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    # The selected environment is read-only from our perspective. The app's own
    # environment precedes it on sys.path, so pip installs only into the app copy.
    Path(site, "kukkiri-selected-environment.pth").write_text(
        "".join(p + "\n" for p in data["sites"] if Path(p).is_dir()))
    run([str(python), "-u", str(Path(__file__).resolve()), "install", manifest, worker])
    print(json.dumps({"python": str(python)}), flush=True)


def install(manifest, worker):
    wanted = requirements(manifest)
    absent = missing(wanted)
    if (Path(worker) / "ltx_core").is_dir():
        if importlib.util.find_spec("torchaudio") is None:
            run([sys.executable, "-m", "pip", "install", "--no-deps", "torchaudio==2.11.0"])
    probe = [sys.executable, "-c",
             "import sys; sys.path.insert(0, sys.argv[1]); "
             "import certifi, torch, torchvision, cv2, av, rfdetr, mlx, ltx_core_mlx", worker]
    if (Path(worker) / "ltx_core").is_dir():
        probe[2] += "; from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder"
    verified = False
    if not absent:
        try:
            run(probe)
            verified = True
        except RuntimeError:
            # Metadata alone cannot detect a broken native extension. Install
            # private copies without changing the selected environment.
            print("Reinstalling dependencies after an import failed.", flush=True)
            run([sys.executable, "-m", "pip", "install", "--ignore-installed", *wanted])
    if absent:
        print("Installing missing or incompatible Python dependencies.", flush=True)
        run([sys.executable, "-m", "pip", "install", *wanted])
    absent = missing(wanted)
    if absent:
        raise RuntimeError("Python dependencies are still missing or incompatible: " + ", ".join(absent))
    # The application supplies its pinned ltx_core_mlx source and worker.
    if not verified:
        run(probe)
    print("Python dependencies are ready.", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        if sys.argv[1] == "bootstrap":
            bootstrap(*sys.argv[2:])
        else:
            install(*sys.argv[2:])
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, ImportError) as error:
        print(f"Python environment setup failed: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
