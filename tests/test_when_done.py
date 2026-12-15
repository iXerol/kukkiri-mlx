import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from kukkiri import gui


def test_power_commands():
    assert gui.power_command("shutdown", "win32") == ["shutdown", "/s", "/t", "0"]
    assert gui.power_command("sleep", "win32") is None
    assert gui.power_command("shutdown", "linux") == ["systemctl", "poweroff"]
    assert gui.power_command("sleep", "linux") == ["systemctl", "suspend"]
    assert gui.power_command("sleep", "darwin") == ["pmset", "sleepnow"]


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    ini = str(tmp_path / "kukkiri.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    calls = []
    monkeypatch.setattr(w, "_when_done", lambda action: calls.append(action))
    w.calls = calls
    yield w
    w.close()
    del app


def test_it_starts_at_do_nothing_and_is_not_stored(window):
    assert window._when == "" and "Do nothing" in window.when_done.toolTip()
    action, label = ("sleep", "Sleep") if gui.MAC else ("shutdown", "Shut down")
    window._when_actions[action].trigger()
    assert window._when == action and label in window.when_done.toolTip()
    assert window.when_done.property("armed") == "true"
    assert window.settings.value("when_done", None) is None


def test_only_a_queue_that_finished_by_itself_acts(window):
    action = "sleep" if gui.MAC else "shutdown"
    window._set_when(action)
    window.cancelled, window._ran = False, False
    window._next()
    window.cancelled, window._ran = True, True
    window._next()
    assert window.calls == []
    window.cancelled, window._ran = False, True
    window._next()
    assert window.calls == [action]


def test_no_shut_down_on_a_mac():
    assert ("Shut down", "shutdown") in gui.WHEN_DONE or gui.MAC
    assert not (gui.MAC and any(v == "shutdown" for _, v in gui.WHEN_DONE))
