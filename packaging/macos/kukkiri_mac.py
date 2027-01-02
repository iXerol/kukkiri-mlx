"""Line-delimited events for the native Mac app. Each invocation owns one CLI process."""
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tempfile
import shutil
import importlib.util
import time
import uuid

import certifi

from kukkiri.cli import VIDEO_EXTS, collect_videos
from kukkiri.mux import clean_abandoned_mux, keep_partial, partial_path, publication_id, watch_owner
from kukkiri.split import BUSY_EXIT, JobBusy, output_lock
from kukkiri.watch import playable
from kukkiri.weights import MODELS, default_dir, download_size, missing, pending_bytes, version_of

PROGRESS = re.compile(r"^(\w+):\s+([\d.]+)%(?:, (\d+:\d{2}:\d{2}) left)?(?:, (\d+) fps)?(?:, elapsed \d+:\d{2}:\d{2})?")
STAGES = dict(remaster="Restoring", remux="Finishing", preparing="Preparing", download="Downloading weights",
              detect="Detecting", ltx="Restoring with LTX", cut="Cutting section")


def emit(**event):
    print(json.dumps(event), flush=True)


def report(line):
    line = line.strip()
    match = PROGRESS.match(line)
    if match:
        stage, percent, eta, fps = match.groups()
        emit(stage=STAGES.get(stage, stage), percent=float(percent), eta=eta, fps=fps)
        line = line[match.end():].strip()
    if line.startswith("{"):
        try:
            row = json.loads(line)
            item = row["item"].format(**row["item_args"])
            line = f'[{row["status"]}] {item}: ' + row["detail"].format(**row["args"])
        except (KeyError, ValueError, TypeError):
            pass
    if line:
        emit(log=line)


def weights_folder(root, version):
    if not root:
        return default_dir(version)
    folder = Path(root).expanduser()
    if folder.name in {version_of(m) for m in MODELS}:
        folder = folder.parent
    elif folder.is_dir() and any(p.suffix in (".safetensors", ".pth", ".onnx", ".part") for p in folder.iterdir()):
        return folder
    return folder / version


def owns(part, token):
    try:
        return watch_owner(part).read_bytes() == token.encode()
    except OSError:
        return False


def finish_watch(output, token, done):
    clean_abandoned_mux(output)
    part = partial_path(output)
    try:
        with output_lock(output):
            if not owns(part, token):
                return
            watch_owner(part).unlink()
            if done:
                part.unlink(missing_ok=True)
            elif part.exists() and part.stat().st_size:
                emit(log=f"Partial video saved to {keep_partial(part)}")
    except JobBusy:
        pass
    except OSError as error:
        emit(log=str(error))


def supervise(process, output, token, temp):
    # A separate process group includes FFmpeg and the mux worker. EOF means the app quit.
    pending = b""
    streams = [sys.stdin, process.stdout]
    deadline = None
    watch = None
    next_probe = 0

    def send(sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    while process.stdout in streams or process.poll() is None:
        ready, _, _ = select.select(streams, [], [], 0.25)
        if sys.stdin in ready:
            commands = os.read(sys.stdin.fileno(), 128)
            if not commands:
                streams.remove(sys.stdin)
                commands = b"x"
            for command in commands:
                if deadline is not None:
                    break
                if command == ord("x"):
                    send(signal.SIGCONT)
                    send(signal.SIGTERM)
                    deadline = time.monotonic() + 5
                elif command in b"pr":
                    send(signal.SIGSTOP if command == ord("p") else signal.SIGCONT)
        if process.stdout in ready:
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                streams.remove(process.stdout)
            lines = re.split(rb"[\r\n]", pending + chunk)
            pending = lines.pop()
            for line in lines:
                report(line.decode(errors="replace"))
        now = time.monotonic()
        if deadline and now >= deadline:
            send(signal.SIGKILL)
            deadline = float("inf")
        if output and now >= next_probe:
            next_probe = now + 1
            part = partial_path(output)
            if owns(part, token) and playable(part):
                if not watch:
                    watch = Path(temp) / "Preview.mp4"
                    watch.symlink_to(part)
                    emit(watch=str(watch))
            elif watch:
                watch.unlink(missing_ok=True)
                watch = None
                emit(watch="")
    report(pending.decode(errors="replace"))
    return process.wait()


def main(command, model, root, *args):
    from kukkiri import custom

    folder = custom.find(model) if Path(model).is_absolute() else None
    if folder:
        model = custom.lora_model() if folder.lora else MODELS[0]
        if command == "restore" and ("--ltx-backend" in args) != bool(folder.lora):
            raise ValueError("The custom model type changed. Select its folder again.")
    version = version_of(model)
    weights = weights_folder(root, version)
    if folder:
        custom.check(folder, weights, version)
        if command == "restore":
            model = str(folder.folder)
    output = None
    token = uuid.uuid4().hex
    if command == "restore":
        output = Path(args[2])
        if not Path(args[0]).is_file() or os.path.lexists(output):
            raise ValueError("Source missing or destination already exists.")
        backend = args[args.index("--ltx-backend") + 1] if "--ltx-backend" in args else "mlx"
        if backend == "mps":
            from kukkiri.cli import MAC_LTX_MIN_GB, _ram_gb

            installed = _ram_gb()
            if installed is not None and 0 < installed < MAC_LTX_MIN_GB:
                raise ValueError(f"MPS requires {MAC_LTX_MIN_GB} GB of memory. Select MLX on this Mac.")
        if missing(weights, version, ltx_backend=backend) and pending_bytes(version, weights, ltx_backend=backend):
            emit(download={"model": model, "size": download_size(version, weights, ltx_backend=backend), "directory": str(weights)})
            while True:
                response = os.read(sys.stdin.fileno(), 1)
                if response == b"y":
                    break
                if response in (b"", b"x"):
                    return 1
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    cmd = [sys.executable, "-u", "-m", "kukkiri", command, *args, "--model", model, "--weights", str(weights)]
    with tempfile.TemporaryDirectory(prefix="kukkiri-watch-") as temp:
        receipt = Path(temp) / "published"
        published = False
        env = os.environ.copy()
        if output:
            env.update(KUKKIRI_KEEP_PART="1", KUKKIRI_WATCH_ID=token, KUKKIRI_PUBLICATION_RECEIPT=str(receipt))
        with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, start_new_session=True) as process:
            try:
                code = supervise(process, output, token, temp)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                if output and process.returncode != BUSY_EXIT:
                    try:
                        published = receipt.read_text() == publication_id(output)
                    except OSError:
                        published = False
                    finish_watch(output, token, published)
        if output and code != BUSY_EXIT:
            if published:
                return 0
            if code == 0:
                emit(log="The worker exited without publishing the output.")
                return 1
    return code


def validate_runtime():
    for module in ("torch", "cv2", "av", "rfdetr", "mlx", "ltx_core_mlx"):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(f"Missing {module} in {sys.executable}")
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise RuntimeError(f"Cannot find {name}. Check the FFmpeg folder in Settings.")
        subprocess.run([name, "-version"], check=True, stdout=subprocess.DEVNULL, timeout=10)
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, timeout=10)
    for encoder in ("h264_videotoolbox", "hevc_videotoolbox", "aac"):
        if encoder not in encoders.split():
            raise RuntimeError(f"FFmpeg is missing the {encoder} encoder.")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        for path in collect_videos(sys.argv[2:]):
            if path.suffix.lower() in VIDEO_EXTS and path.is_file():
                emit(source=str(path))
    elif sys.argv[1] == "models":
        validate_runtime()
        emit(models=MODELS)
    else:
        sys.exit(main(*sys.argv[1:]))
