import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from kukkiri import gui


@pytest.fixture
def mac_settings(monkeypatch):
    monkeypatch.setattr(gui, "MAC", True)
    monkeypatch.setattr("kukkiri.health.ram_bytes", lambda: (16 << 30, 32 << 30))


@pytest.mark.parametrize("lens", ["sbs", "sbs-fisheye"])
def test_mac_restore_options(mac_settings, window, tmp_path, monkeypatch, lens):
    window.advanced_btn.setChecked(True)
    for box, value in ((window.vr, lens), (window.gpu_memory, "12"), (window.ram_limit, "24"), (window.gpu_time, "75")):
        assert box.parent() is not None and not box.isHidden()
        box.setCurrentIndex(box.findData(value))
        assert box.currentData() == value
    assert all(value in window.limits_label.text() for value in ("12 GB", "24 GB", "75%"))
    video = tmp_path / "input.mp4"
    video.touch()
    window.add_files([str(video)])
    window.patch.setChecked(True)
    args = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, exe, argv: args.extend(argv))
    try:
        window._next()
    finally:
        window.proc = None
        window.current = None
    for flag, value in (("--vr", "sbs"), ("--gpu-memory", "12"), ("--ram", "24"), ("--gpu-time", "75")):
        assert args[args.index(flag) + 1] == value
    assert ("--vr-lens" in args) == (lens == "sbs-fisheye")
    assert "--patch" not in args and "--gpu" not in args


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    ini = str(tmp_path / "kukkiri.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    yield w
    w.close()
    del app


def test_every_profile_key_has_a_widget(window):
    assert set(window._profile_widgets()) == set(gui.PROFILE_KEYS)


def test_a_saved_profile_brings_its_settings_back(window, monkeypatch):
    window.sensitivity.setCurrentIndex(window.sensitivity.findData("high"))
    window.codec.setCurrentIndex(window.codec.findData("hevc"))
    window.keep_fps.setChecked(True)
    window.ltx_min_size.setValue(5)
    monkeypatch.setattr(gui.QInputDialog, "getText", lambda *a, **k: ("anime", True))
    window._save_profile()
    assert window.profile.currentData() == "anime"
    stored = json.loads(window.settings.value("profiles"))["anime"]
    assert stored["sensitivity"] == "high" and stored["codec"] == "hevc" and stored["keep_fps"] is True

    window.sensitivity.setCurrentIndex(window.sensitivity.findData("normal"))
    window.codec.setCurrentIndex(window.codec.findData("h264"))
    window.keep_fps.setChecked(False)
    window.ltx_min_size.setValue(9)
    window._apply_profile("anime")
    assert window.sensitivity.currentData() == "high" and window.codec.currentData() == "hevc"
    assert window.keep_fps.isChecked() and window.ltx_min_size.value() == 5
    assert window.settings.value("codec") == "hevc"


def test_a_broken_or_unknown_value_keeps_the_current_setting(window):
    window.settings.setValue("profiles", json.dumps({"old": {"codec": "av1", "ltx_strength": "x"}}))
    window.codec.setCurrentIndex(window.codec.findData("h264"))
    window._apply_profile("old")
    assert window.codec.currentData() == "h264"
    window.settings.setValue("profiles", "not json")
    assert window._profiles() == {}


def test_none_follows_the_language(window):
    from kukkiri.i18n import set_language

    set_language("zh_CN")
    for setter, key in window._texts:
        setter(gui.tr(key))
    assert window.profile.itemText(0) == gui.tr("(none)") != "(none)"
    set_language("en")


def test_a_patch_file_is_left_out_with_the_options_the_restore_refuses_it_with():
    from types import SimpleNamespace

    from kukkiri.cli import _patch_problem

    assert gui._patch_fits(["restore", "a.mp4", "--model", "kiyo-v4", "--gpu", "1"])
    assert not gui._patch_fits(["restore", "a.mp4", "--max-1080p"])
    refused = _patch_problem(SimpleNamespace(patch=True, start="1", duration="2", vr="sbs", full_frame=False, gpus="all",
                                             max_1080p=True))
    assert all(flag in refused for flag in gui.PATCH_REFUSES)
    assert not gui._NOISE_RE.search("kukkiri.remaster: no patch file for this video: its format is converted before it is restored")


@pytest.mark.parametrize("version", ["ltx-v1", "ltx-v1.1", "ltx-v1.2"])
def test_ltx_model_selection(window, version):
    window.advanced_btn.setChecked(True)
    window.model.setCurrentIndex(window.model.findData(f"kiyo-{version}"))
    assert window._version() == version
    assert window.ltx_strength.isEnabled() and not window.ltx_strength.isHidden()
    assert window.ltx_min_size.isEnabled() and not window.ltx_min_size.isHidden()


def test_help_and_warning_icons_open_details(window, monkeypatch):
    from PySide6.QtTest import QTest

    shown = []
    monkeypatch.setattr(gui.QMessageBox, "information", lambda _parent, title, detail: shown.append((title, detail)))
    window.advanced_btn.setChecked(True)
    window.show()
    button = next(b for b in window.findChildren(gui.QToolButton) if b.accessibleName() == "kiyo-ltx strength")
    QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
    assert shown.pop() == ("kiyo-ltx strength", gui.LTX_STRENGTH_HELP)

    class Result:
        def readAllStandardOutput(self):
            return b'{"status":"warn","item":"Test warning","detail":"Warning details"}'

        def readAllStandardError(self):
            return b""

    monkeypatch.setattr(gui.CheckDialog, "run", lambda self: None)
    dialog = gui.CheckDialog(window, [])
    dialog.proc = Result()
    dialog._done(0, None)
    dialog.show()
    warning = dialog.grid.itemAtPosition(0, 0).widget()
    QTest.mouseClick(warning, QtCore.Qt.MouseButton.LeftButton)
    assert shown == [("Test warning", "Warning details")]


def test_mac_settings_open_advanced_from_the_keyboard(window, monkeypatch):
    from PySide6.QtTest import QTest

    monkeypatch.setattr(gui, "MAC", True)
    if not window.menuBar().actions():
        window._setup_mac_menus()
    settings = next(action for action in window.findChildren(gui.QAction)
                    if action.menuRole() == gui.QAction.MenuRole.PreferencesRole)
    assert settings.shortcut() == gui.QKeySequence("Ctrl+,")
    window.advanced_btn.setChecked(False)
    window.show()
    window.activateWindow()
    gui.QApplication.processEvents()
    QTest.keySequence(window, settings.shortcut())
    assert window.advanced_btn.isChecked()
    QTest.keySequence(window, settings.shortcut())
    assert window.advanced_btn.isChecked()
