import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from kukkiri import gui
from kukkiri.mux import partial_path


def test_open_with_and_show_in_folder_commands(tmp_path):
    part = tmp_path / "a b.mp4.part"
    assert gui.show_in_folder_command(part, "win32") is None
    assert gui.show_in_folder_command(part, "darwin") == ["open", "-R", str(part)]
    assert gui.show_in_folder_command(part, "linux") == ["xdg-open", str(tmp_path)]


def test_the_windows_open_with_dialog_does_not_hold_the_app_up(tmp_path, monkeypatch):
    import ctypes
    import threading
    import types

    closed, shown, calls = threading.Event(), threading.Event(), []

    def dialog(window, info):
        calls.append((window, info._obj.pcszFile, info._obj.oaifInFlags))
        shown.set()
        closed.wait(10)
        return 0

    shell32 = types.SimpleNamespace(SHOpenWithDialog=dialog)
    ole32 = types.SimpleNamespace(CoInitializeEx=lambda *_a: calls.append("com"), CoUninitialize=lambda: calls.append("done"))
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(shell32=shell32, ole32=ole32), raising=False)
    monkeypatch.setattr(gui.sys, "platform", "win32")
    part = tmp_path / "a b.mp4.part"
    gui._open_with(part, 7)
    assert shown.wait(5) and calls == ["com", (7, str(part), 0x24)]
    closed.set()
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and thread.daemon:
            thread.join(5)
    assert calls[-1] == "done"


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    monkeypatch.setenv("HOME", str(tmp_path))
    ini = str(tmp_path / "kukkiri.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    w.jobs = [gui.Job(tmp_path / "in.mp4", "", "", output=tmp_path / "out.mp4")]
    w.part = partial_path(w.jobs[0].output)
    w._watch_id = "initial"
    marker = gui.watch_owner(w.part)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(w._watch_id)
    monkeypatch.setattr(w, "_watchable", lambda row: w.part if row == 0 else None)
    w.opened = []
    monkeypatch.setattr(gui, "_open_with", lambda path, _window=0: w.opened.append(("open", path)))
    monkeypatch.setattr(gui.QDesktopServices, "openUrl", lambda url: False)
    yield w
    w.jobs = []
    w.close()
    del app


def test_watch_uses_default_mp4_player_with_a_link_to_the_growing_file(window, monkeypatch):
    from pathlib import Path

    launched = []
    monkeypatch.setattr(gui.QDesktopServices, "openUrl", lambda url: launched.append(Path(url.toLocalFile())) or True)
    window.part.write_bytes(b"video")
    window._watch(0)
    link, = launched
    assert link.suffix == ".mp4" and link.is_symlink()
    assert link.resolve() == window.part and link.read_bytes() == b"video"
    assert not window.jobs[0].output.exists()
    assert not window.opened


def test_watch_falls_back_to_player_picker_when_symlinks_fail(window, monkeypatch):
    from pathlib import Path

    def denied(*_args):
        raise PermissionError("cannot create symlinks")

    monkeypatch.setattr(Path, "symlink_to", denied)
    monkeypatch.setattr(gui, "_mac_mp4_handler", lambda: None)
    window._watch(0)
    assert window.opened == [("open", window.part)]


def test_mac_watch_uses_registered_player_when_the_default_launch_fails(window, monkeypatch):
    launched = []
    monkeypatch.setattr(gui, "MAC", True)
    monkeypatch.setattr(gui, "_mac_mp4_handler", lambda: "example.player")

    def launch(program, args):
        launched.append((program, args))
        return True, 42

    monkeypatch.setattr(gui.QProcess, "startDetached", launch)
    window._watch(0)
    (program, args), = launched
    assert program == "open" and args[:2] == ["-b", "example.player"]
    assert args[2].endswith(".mp4")
    assert not window.opened


def test_linux_watch_passes_the_file_to_the_selected_player(tmp_path, monkeypatch):
    import subprocess

    part = tmp_path / "a b.mp4.part"
    launched = []
    monkeypatch.setattr(gui.sys, "platform", "linux")
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *_: ("/usr/bin/mpv", ""))
    monkeypatch.setattr(subprocess, "Popen", launched.append)
    gui._open_with(part)
    assert launched == [["/usr/bin/mpv", str(part)]]


def test_the_menu_shows_the_file_in_its_folder(window, monkeypatch):
    monkeypatch.setattr(gui, "_show_in_folder", lambda path: window.opened.append(("folder", path)))
    window.current = 0
    window.watch_btn.menu().actions()[1].trigger()
    window._watch(None)
    assert window.opened == [("folder", window.part)]


@pytest.mark.parametrize("published", [False, True])
def test_stop_distinguishes_partial_and_published_video(window, monkeypatch, published):
    import time

    window.current = 0
    window.cancelled = True
    window._done = False
    window._began, window._paused_at = time.monotonic(), None

    def set_status(row, status, *args, **kwargs):
        window.jobs[row].status = status

    monkeypatch.setattr(window, "_set", set_status)
    monkeypatch.setattr(window, "_next", lambda: None)
    window.part.write_bytes(b"restored frames")
    staging = window.part.with_name("out.mp4.kukkiri-mux")
    staging.mkdir()
    (staging / ("remux-" + "a" * 32 + ".mp4")).write_bytes(b"interrupted faststart")
    if published:
        window.jobs[0].output.write_bytes(b"published")
    window._finished(15, None)
    assert not staging.exists()
    window._clean_leftovers()
    if published:
        assert window.jobs[0].status == "Done"
        assert window.jobs[0].output.read_bytes() == b"published"
        assert not window.part.exists()
    else:
        assert window.jobs[0].status == "Stopped"
        assert window.part.with_name("out.unfinished.mp4").read_bytes() == b"restored frames"


@pytest.mark.parametrize("done", [True, False])
def test_watch_cleanup_respects_another_restore(window, done):
    from kukkiri.split import output_lock

    window.part.write_bytes(b"other job")
    with output_lock(window.jobs[0].output):
        window._end_watch(0, done)
    window._clean_leftovers()
    assert window.part.read_bytes() == b"other job"


@pytest.mark.parametrize("watched", [False, True])
def test_success_cleans_watch_files_immediately(window, watched):
    window.part.write_bytes(b"watched")
    if watched:
        window._watch(0)
    window._end_watch(0, True)
    assert not window.part.exists()
    assert not list(window.part.parent.glob("*.m3u8*"))
    assert not gui.watch_owner(window.part).exists()


def test_delayed_watch_cleanup_never_unlinks_a_replacement(window, monkeypatch):
    from pathlib import Path

    window.part.write_bytes(b"watched")
    unlink = Path.unlink

    def busy(path, *args, **kwargs):
        if path == window.part:
            raise PermissionError("player holds file")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", busy)
        window._end_watch(0, True)
    assert window.part.exists()
    other = window.part.with_name("new.part")
    other.write_bytes(b"new job")
    other.replace(window.part)
    window._clean_leftovers()
    assert window.part.read_bytes() == b"new job"


def test_cleanup_retries_when_a_player_releases_the_file(window, monkeypatch):
    from pathlib import Path

    window.part.write_bytes(b"watched")
    unlink = Path.unlink

    def busy(path, *args, **kwargs):
        if path == window.part:
            raise PermissionError("player holds file")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", busy)
        window._end_watch(0, True)
    assert window.part.exists()
    window._update_watch()
    assert not window.part.exists()


@pytest.mark.parametrize("done", [False, True])
@pytest.mark.parametrize("replacement", ["cli", "gui"])
def test_replacement_before_exit_callback_keeps_its_part(window, monkeypatch, done, replacement):
    from kukkiri import mux

    class InterruptedWorker:
        stdin = None

        def close(self, **kwargs):
            pass

    monkeypatch.setattr(mux, "GrowingMp4", lambda *args: InterruptedWorker())
    monkeypatch.delenv("KUKKIRI_WATCH_ID", raising=False)
    if replacement == "gui":
        monkeypatch.setenv("KUKKIRI_WATCH_ID", "next")
    dst = window.jobs[0].output
    with gui.output_lock(dst):
        mux.LiveMuxer(window.jobs[0].src, dst, 25, 1, job_locked=True)
        window.part.write_bytes(b"new job")
    window._end_watch(0, done)
    window._clean_leftovers()
    assert window.part.read_bytes() == b"new job"

def test_watch_requires_ownership_and_a_complete_fragment(window):
    from struct import pack

    window.current = 0
    window.proc = gui.QProcess(window)
    try:
        check = gui.MainWindow._watchable
        header = pack(">I4sI4sI4s", 8, b"moov", 8, b"moof", 12, b"mdat")
        window.part.write_bytes(header + b"ab")
        assert check(window, 0) is None
        window.part.write_bytes(header + b"abcd")
        assert check(window, 0) == window.part
        assert not list(window.part.parent.glob("*.m3u8*"))
        gui.watch_owner(window.part).write_text("another job")
        assert check(window, 0) is None
    finally:
        window.proc = window.current = None
