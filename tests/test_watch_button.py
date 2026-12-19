import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from kukkiri import gui
from kukkiri.mux import partial_path
from kukkiri.watch import playlist_path


def test_open_with_and_show_in_folder_commands(tmp_path):
    part = tmp_path / "a b.mp4.part"
    assert gui.open_with_command(part, "win32") is None
    assert gui.open_with_command(part, "linux") == ["xdg-open", str(part)]
    assert gui.open_with_command(part, "darwin")[-1] == str(part)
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
    monkeypatch.setattr(gui, "open_with_command", lambda _path: None)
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

    ini = str(tmp_path / "kukkiri.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    w.jobs = [gui.Job(tmp_path / "in.mp4", "", "", output=tmp_path / "out.mp4")]
    w.part = partial_path(w.jobs[0].output)
    w._watch_id = "initial"
    gui.watch_owner(w.part).write_text(w._watch_id)
    monkeypatch.setattr(w, "_watchable", lambda row: playlist_path(w.part) if row == 0 else None)
    w.opened = []
    monkeypatch.setattr(gui, "_open_with", lambda path, _window=0: w.opened.append(("open", path)))
    monkeypatch.setattr(gui.QProcess, "startDetached", lambda exe, args: w.opened.append((exe, *args)))
    yield w
    w.jobs = []
    w.close()
    del app


def test_watch_plays_the_live_playlist_in_vlc(window, monkeypatch):
    monkeypatch.setattr(gui, "find_player", lambda: ["vlc"])
    window._watch(0)
    assert window.opened == [("vlc", str(playlist_path(window.part)))]
    assert id(window.jobs[0]) in window._watched


def test_without_vlc_watch_asks_which_player_opens_the_growing_file(window, monkeypatch):
    monkeypatch.setattr(gui, "find_player", lambda: None)
    window._watch(0)
    assert window.opened == [("open", window.part)]
    assert id(window.jobs[0]) in window._watched


def test_the_menu_opens_with_another_player_or_shows_the_file(window, monkeypatch):
    monkeypatch.setattr(gui, "find_player", lambda: ["vlc"])
    monkeypatch.setattr(gui, "_show_in_folder", lambda path: window.opened.append(("folder", path)))
    open_with, folder = window.watch_btn.menu().actions()
    window.current = 0
    folder.trigger()
    assert id(window.jobs[0]) not in window._watched
    window.opened.clear()
    open_with.trigger()
    folder.trigger()
    assert window.opened == [("open", window.part), ("folder", window.part)]
    assert window.watch_btn.menu().toolTipsVisible() and "VLC" in open_with.toolTip()
    window._watch(None, "open")
    assert len(window.opened) == 2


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


def test_delayed_watch_cleanup_never_unlinks_a_replacement(window):
    from types import SimpleNamespace

    window.part.write_bytes(b"watched")
    window._watch_index = SimpleNamespace(part=window.part, write=lambda *a, **kw: None)
    window._watched.add(id(window.jobs[0]))
    window._end_watch(0, True)
    assert window.part.exists()
    other = window.part.with_name("new.part")
    other.write_bytes(b"new job")
    other.replace(window.part)
    window._clean_leftovers()
    assert window.part.read_bytes() == b"new job"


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
