"""Exercise app-managed dependency installation without a network connection."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Mac app runtime")


def test_custom_python_installs_missing_dependencies_in_managed_venv(tmp_path):
    bootstrap = Path(__file__).parents[1] / "packaging/macos/bootstrap_runtime.py"
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    wheel = wheelhouse / "kukkiri_bootstrap_test-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as package:
        package.writestr("kukkiri_bootstrap_test.py", "value = 1\n")
        package.writestr("kukkiri_bootstrap_test-1.0.dist-info/METADATA",
                         "Metadata-Version: 2.1\nName: kukkiri-bootstrap-test\nVersion: 1.0\n"
                         "Requires-Dist: kukkiri-bootstrap-dependency==1.0\n")
        package.writestr("kukkiri_bootstrap_test-1.0.dist-info/WHEEL",
                         "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        package.writestr("kukkiri_bootstrap_test-1.0.dist-info/RECORD", "")
    wheel = wheelhouse / "kukkiri_bootstrap_dependency-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as package:
        package.writestr("kukkiri_bootstrap_dependency.py", "value = 1\n")
        package.writestr("kukkiri_bootstrap_dependency-1.0.dist-info/METADATA",
                         "Metadata-Version: 2.1\nName: kukkiri-bootstrap-dependency\nVersion: 1.0\n")
        package.writestr("kukkiri_bootstrap_dependency-1.0.dist-info/WHEEL",
                         "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        package.writestr("kukkiri_bootstrap_dependency-1.0.dist-info/RECORD", "")
    manifest = tmp_path / "requirements.json"
    manifest.write_text(json.dumps(["kukkiri-bootstrap-test==1.0"]))
    worker = tmp_path / "worker"
    worker.mkdir()
    for name in ("certifi", "torch", "torchvision", "cv2", "av", "rfdetr", "mlx", "ltx_core_mlx"):
        (worker / f"{name}.py").write_text("")
    env = dict(os.environ, PIP_NO_INDEX="1", PIP_FIND_LINKS=str(wheelhouse))
    env.pop("PYTHONHOME", None)
    command = [sys.executable, "-I", str(bootstrap), "bootstrap", sys.executable,
               str(tmp_path / "managed"), str(manifest), str(worker)]
    bridge_source = tmp_path / "Bridge.swift"
    bridge_source.write_text("""
import Foundation
@main struct Bridge {
  @MainActor static func main() async throws {
    let args = CommandLine.arguments
    let result = try await PythonEnvironment.prepare(
      interpreter: URL(filePath: args[1]), bootstrap: URL(filePath: args[2]),
      manifest: URL(filePath: args[3]), worker: URL(filePath: args[4]),
      directory: URL(filePath: args[5]), log: { print($0) })
    print("RESULT=" + result.path)
  }
}
""")
    bridge = tmp_path / "bridge"
    runtime = Path(__file__).parents[1] / "packaging/macos/Native/Services/Runtime.swift"
    subprocess.run(["xcrun", "swiftc", "-swift-version", "6", str(runtime),
                    str(bridge_source), "-o", str(bridge)], check=True)
    first = subprocess.run([str(bridge), sys.executable, str(bootstrap), str(manifest),
                            str(worker), str(tmp_path / "managed")],
                           env=env, text=True, capture_output=True, check=True)
    managed_python = Path(first.stdout.split("RESULT=")[-1].strip())
    assert managed_python.exists()
    assert "Installing missing or incompatible" in first.stdout
    assert subprocess.run([str(managed_python), "-c", "import kukkiri_bootstrap_test"], check=False).returncode == 0
    assert subprocess.run([sys.executable, "-c", "import kukkiri_bootstrap_test"],
                          capture_output=True).returncode != 0
    second = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
    assert "Installing missing or incompatible" not in second.stdout
    assert json.loads(second.stdout.splitlines()[-1])["python"] == str(managed_python)
    site = next(managed_python.parent.parent.glob("lib/python*/site-packages"))
    shutil.rmtree(site / "kukkiri_bootstrap_dependency-1.0.dist-info")
    (site / "kukkiri_bootstrap_dependency.py").unlink()
    repaired = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
    assert "Installing missing or incompatible" in repaired.stdout
    assert (site / "kukkiri_bootstrap_dependency-1.0.dist-info").exists()


def test_incompatible_python_is_rejected_before_creating_environment(tmp_path):
    bootstrap = Path(__file__).parents[1] / "packaging/macos/bootstrap_runtime.py"
    selected = tmp_path / "python3"
    selected.write_text('#!/bin/sh\nprintf \'%s\\n\' \'{"version":[3,10,0],"machine":"arm64","sites":[]}\'\n')
    selected.chmod(0o755)
    manifest = tmp_path / "requirements.json"
    manifest.write_text("[]")
    result = subprocess.run([sys.executable, "-I", str(bootstrap), "bootstrap", str(selected),
                             str(tmp_path / "managed"), str(manifest), str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Python 3.11 or later" in result.stderr
    assert not (tmp_path / "managed").exists()


def test_downloaded_runtime_archive_is_removed_after_install_and_bad_digest(tmp_path):
    import functools
    import hashlib
    import http.server
    import threading

    archive_root = tmp_path / "archive"
    (archive_root / "bin").mkdir(parents=True)
    python = archive_root / "bin/python3"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    archive = tmp_path / "test-runtime.zip"
    subprocess.run(["ditto", "-c", "-k", str(archive_root), str(archive)], check=True)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        source = tmp_path / "RuntimeInstall.swift"
        source.write_text("""
import Foundation
@main struct RuntimeInstall {
  static func main() async {
    let args = CommandLine.arguments
    let package = RuntimePackage(digest: args[1], size: 0, archive: args[2], url: args[3])
    do { _ = try await package.install() } catch { exit(1) }
  }
}
""")
        executable = tmp_path / "runtime-install"
        runtime = Path(__file__).parents[1] / "packaging/macos/Native/Services/Runtime.swift"
        subprocess.run(["xcrun", "swiftc", "-swift-version", "6", str(runtime),
                        str(source), "-o", str(executable)], check=True)
        url = f"http://127.0.0.1:{server.server_port}/{archive.name}"
        # The app searches its bundle's parent. Use a different archive name
        # so this test exercises the download rather than the local copy.
        command = [str(executable), digest, "not-adjacent.zip", url, "--smoke-test"]
        root = tmp_path / "installed"
        env = dict(os.environ, KUKKIRI_SMOKE_ROOT=str(root))
        subprocess.run(command, env=env, check=True, capture_output=True)
        assert (root / digest / "bin/python3").is_file()
        assert sorted(p.name for p in root.iterdir()) == [digest]
        assert not list(root.rglob("*.zip"))

        # A partial cache must survive a failed repair and be replaced only
        # after a complete, verified download.
        cached = root / digest
        (cached / "bin/python3").unlink()
        (cached / "stale").touch()
        original = archive.read_bytes()
        archive.write_bytes(b"corrupt")
        assert subprocess.run(command, env=env, capture_output=True).returncode != 0
        assert (cached / "stale").exists()
        assert list(root.iterdir()) == [cached]
        archive.write_bytes(original)
        subprocess.run(command, env=env, check=True, capture_output=True)
        assert os.access(cached / "bin/python3", os.X_OK)
        assert not (cached / "stale").exists()
        assert list(root.iterdir()) == [cached]

        bad_root = tmp_path / "bad-install"
        env["KUKKIRI_SMOKE_ROOT"] = str(bad_root)
        command[1] = "0" * 64
        assert subprocess.run(command, env=env, capture_output=True).returncode != 0
        assert not list(bad_root.iterdir())
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_cancelling_swift_setup_stops_bootstrap(tmp_path):
    bootstrap = tmp_path / "sleep.py"
    bootstrap.write_text(
        "import pathlib,signal,sys,time\n"
        "root=pathlib.Path(sys.argv[3]); root.mkdir(exist_ok=True)\n"
        "(root/'started').touch()\n"
        "def stop(*args):\n"
        " (root/'stopped').touch()\n"
        " sys.exit(130)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        "while True: time.sleep(.1)\n"
    )
    source = tmp_path / "Cancel.swift"
    source.write_text("""
import Foundation
@main struct Cancel {
  @MainActor static func main() async throws {
    let args = CommandLine.arguments
    let task = Task {
      try await PythonEnvironment.prepare(
        interpreter: URL(filePath: args[1]), bootstrap: URL(filePath: args[2]),
        manifest: URL(filePath: args[3]), worker: URL(filePath: args[3]),
        directory: URL(filePath: args[3]), log: { _ in })
    }
    for _ in 0..<100 {
      if FileManager.default.fileExists(atPath: args[3] + "/started") { break }
      try await Task.sleep(for: .milliseconds(20))
    }
    task.cancel()
    do { _ = try await task.value; exit(2) } catch { print("cancelled") }
  }
}
""")
    executable = tmp_path / "cancel"
    runtime = Path(__file__).parents[1] / "packaging/macos/Native/Services/Runtime.swift"
    subprocess.run(["xcrun", "swiftc", "-swift-version", "6", str(runtime),
                    str(source), "-o", str(executable)], check=True)
    root = tmp_path / "signals"
    result = subprocess.run([str(executable), sys.executable, str(bootstrap), str(root)],
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert (root / "started").exists()
    assert (root / "stopped").exists()
