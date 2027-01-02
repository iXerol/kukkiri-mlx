import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Mac app worker")


@pytest.fixture
def worker():
    path = Path(__file__).parents[1] / "packaging/macos/kukkiri_mac.py"
    spec = importlib.util.spec_from_file_location("mac_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_progress_and_check_events(worker, capsys):
    worker.report("ltx: 23.4%, 0:00:20 left, 5 fps, elapsed 0:00:10done: movie")
    worker.report('{"item":"Model {name}","item_args":{"name":"A"},"status":"ok","detail":"{n} GB","args":{"n":2}}')
    events = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert events == [
        dict(stage="Restoring with LTX", percent=23.4, eta="0:00:20", fps="5"),
        dict(log="done: movie"), dict(log="[ok] Model A: 2 GB"),
    ]


def test_watch_cleanup_only_owns_current_attempt(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    output = tmp_path / "movie.mp4"
    part = worker.partial_path(output)
    part.write_bytes(b"partial")
    marker = worker.watch_owner(part)
    assert marker.parent == tmp_path / "Library/Application Support/Kukkiri MLX/Watch"
    assert marker == worker.watch_owner(part.parent / "." / part.name)
    assert marker != worker.watch_owner(part.parent / "other" / part.name)
    marker.parent.mkdir(parents=True)
    marker.write_text("mine")
    worker.finish_watch(output, "other", True)
    assert part.exists()
    worker.finish_watch(output, "mine", False)
    assert not worker.watch_owner(part).exists()
    assert (tmp_path / "movie.unfinished.mp4").read_bytes() == b"partial"
    assert not output.exists()


def test_finder_hides_work_files_but_not_the_preview(tmp_path, monkeypatch):
    import stat

    from kukkiri import mux, remaster, resume, split

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KUKKIRI_WATCH_ID", "current")
    output = tmp_path / "out.mp4"
    part = mux.partial_path(output)
    legacy = part.with_name(part.name + ".kukkiri-watch")
    legacy.write_text("old")
    with resume.session(output, Path(__file__), remaster.RemasterConfig(),
                        None, tmp_path, None, None, False):
        assert resume.resume_dir(output).stat().st_flags & stat.UF_HIDDEN
        assert split.lock_path(split.job_dir(output)).stat().st_flags & stat.UF_HIDDEN
        with mux.final_stage(output) as staged:
            assert staged.parent.stat().st_flags & stat.UF_HIDDEN
        monkeypatch.setattr(mux, "GrowingMp4", lambda *args: type("Preview", (), {"stdin": None})())
        mux.LiveMuxer(Path(__file__), output, 25, 1, job_locked=True)
        part.touch()
        assert not part.stat().st_flags & stat.UF_HIDDEN
        assert not legacy.exists()
        assert mux.watch_owner(part).read_text() == "current"


def test_existing_output_rejected_before_download(worker, tmp_path):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    src.touch()
    dst.write_bytes(b"keep")
    with pytest.raises(ValueError):
        worker.main("restore", "kiyo-v4", "", str(src), "-o", str(dst))
    assert dst.read_bytes() == b"keep"


@pytest.mark.parametrize("result", [0, 1])
def test_foreign_file_cannot_report_success(worker, tmp_path, monkeypatch, result):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    src.touch()
    monkeypatch.setattr(worker, "missing", lambda *_, **kwargs: [])

    def unrelated_output(process, output, token, temp):
        process.wait()
        output.write_bytes(b"foreign")
        return result

    monkeypatch.setattr(worker, "supervise", unrelated_output)
    subprocess_popen = subprocess.Popen
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: subprocess_popen(["/usr/bin/true"], **kw))
    assert worker.main("restore", "kiyo-v4", "", str(src), "-o", str(dst)) == 1
    assert dst.read_bytes() == b"foreign"


@pytest.mark.parametrize("replaced", [False, True])
def test_worker_recognizes_only_its_own_published_video(worker, tmp_path, monkeypatch, replaced):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    src.touch()
    monkeypatch.setattr(worker, "missing", lambda *_, **kwargs: [])
    launch = subprocess.Popen
    script = """
from kukkiri.mux import _publish
from pathlib import Path
import sys
dst = Path(sys.argv[1])
staged = dst.with_suffix(".staged")
staged.write_bytes(b"restored")
_publish(staged, dst)
if sys.argv[2] == "True":
    staged.write_bytes(b"replacement")
    staged.replace(dst)
sys.exit(1)
"""
    monkeypatch.setattr(worker.subprocess, "Popen",
                        lambda *a, **kw: launch([sys.executable, "-c", script, str(dst), str(replaced)], **kw))
    read, write = os.pipe()
    try:
        with os.fdopen(read, "rb") as input_pipe:
            monkeypatch.setattr(worker.sys, "stdin", input_pipe)
            assert worker.main("restore", "kiyo-v4", "", str(src), "-o", str(dst)) == int(replaced)
    finally:
        os.close(write)
    assert dst.read_bytes() == (b"replacement" if replaced else b"restored")


def test_publication_refuses_a_file_created_during_mux(tmp_path, monkeypatch):
    from kukkiri import mux
    from types import SimpleNamespace

    output = tmp_path / "out.mp4"
    receipt = tmp_path / "published"
    monkeypatch.setenv("KUKKIRI_PUBLICATION_RECEIPT", str(receipt))
    monkeypatch.setattr(mux, "GrowingMp4", lambda *args: SimpleNamespace(stdin=None, close=lambda: None))
    writer = mux.LiveMuxer(tmp_path / "src.mp4", output, 25, 1)
    writer.video_only.write_bytes(b"partial")

    def finish(staged):
        staged.write_bytes(b"restored")
        output.write_bytes(b"another writer")

    monkeypatch.setattr(writer, "_finish", finish)
    with pytest.raises(FileExistsError):
        writer.close()
    assert output.read_bytes() == b"another writer"
    assert not receipt.exists()
    assert (tmp_path / "out.unfinished.mp4").read_bytes() == b"partial"
    with pytest.raises(FileExistsError):
        mux.LiveMuxer(tmp_path / "src.mp4", output, 25, 1)


def test_output_created_after_preflight_stops_before_decoding(tmp_path, monkeypatch):
    from kukkiri import device, remaster

    output = tmp_path / "out.mp4"
    output.write_bytes(b"another writer")
    monkeypatch.setenv("KUKKIRI_PUBLICATION_RECEIPT", str(tmp_path / "published"))
    monkeypatch.setattr(device, "pick", lambda: device.Device.MPS)
    monkeypatch.setattr(remaster, "_restore_once", lambda *a, **kw: pytest.fail("unexpected decode"))
    with pytest.raises(FileExistsError):
        remaster.remaster(Path(__file__), output, tmp_path)
    assert output.read_bytes() == b"another writer"


def test_control_pipe_stops_paused_worker(worker, tmp_path, monkeypatch):
    reader, writer = os.pipe()
    os.write(writer, b"px")
    os.close(writer)
    with os.fdopen(reader, "rb") as control, subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True, stdout=subprocess.PIPE
    ) as child:
        monkeypatch.setattr(worker.sys, "stdin", control)
        assert worker.supervise(child, None, "", tmp_path) < 0


def test_weights_version_directory(worker, tmp_path):
    assert worker.weights_folder(str(tmp_path / "v4"), "v3") == tmp_path / "v3"
    (tmp_path / "model.safetensors").touch()
    assert worker.weights_folder(str(tmp_path), "v4") == tmp_path


def test_cancel_weight_download_before_launch(worker, tmp_path, monkeypatch, capsys):
    source = tmp_path / "clip.mov"
    source.touch()
    reader, writer = os.pipe()
    os.write(writer, b"x")
    os.close(writer)
    monkeypatch.setattr(worker, "missing", lambda *_, **kwargs: ["weights"])
    monkeypatch.setattr(worker, "pending_bytes", lambda *_, **kwargs: 10)
    monkeypatch.setattr(worker, "download_size", lambda *_, **kwargs: "10 B")
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    with os.fdopen(reader, "rb") as control:
        monkeypatch.setattr(worker.sys, "stdin", control)
        assert worker.main("restore", "kiyo-v4", str(tmp_path), str(source), "-o", str(tmp_path / "out.mp4")) == 1
    assert json.loads(capsys.readouterr().out)["download"]["size"] == "10 B"


@pytest.mark.parametrize("command", ["check", "restore"])
@pytest.mark.parametrize("lora", [False, True])
def test_custom_model_uses_base_weights_and_restores_with_folder(worker, tmp_path, monkeypatch, command, lora):
    from kukkiri import custom

    folder = tmp_path / "My model"
    folder.mkdir()
    (folder / ("adapter.safetensors" if lora else "detector.pth")).touch()
    base = "kiyo-ltx-v1.2" if lora else "kiyo-v4"
    version = worker.version_of(base)
    root = tmp_path / "weights"
    source = tmp_path / "movie.mp4"
    source.touch()
    args = [str(source), "-o", str(tmp_path / "out.mp4")] if command == "restore" else []
    if lora and args:
        args += ["--ltx-backend", "mlx"]
    checked = []
    monkeypatch.setattr(custom, "check", lambda *values: checked.append(values))
    monkeypatch.setattr(worker, "missing", lambda *a, **kw: [])

    class Launched(Exception):
        pass

    def launch(cmd, **kwargs):
        assert cmd[-4:] == ["--model", str(folder.resolve()) if command == "restore" else base,
                            "--weights", str(root / version)]
        raise Launched

    monkeypatch.setattr(worker.subprocess, "Popen", launch)
    with pytest.raises(Launched):
        worker.main(command, str(folder), str(root), *args)
    assert checked == [(custom.find(folder), root / version, version)]


def test_changed_custom_model_fails_before_download(worker, tmp_path):
    (tmp_path / "adapter.safetensors").touch()
    with pytest.raises(ValueError, match="type changed"):
        worker.main("restore", str(tmp_path), "")
    with pytest.raises(ValueError, match="damaged"):
        worker.main("check", str(tmp_path), "")
