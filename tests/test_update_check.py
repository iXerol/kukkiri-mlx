import pytest

gui = pytest.importorskip("kukkiri.gui")


def test_a_warning_run_on_after_progress_is_its_own_line():
    line = "preparing:   0.0%   [2026-11-24 14:33:04] [WARNING] rf-detr - Using patch size 12 instead of 14"
    assert gui.split_progress(line) == ["preparing:   0.0%", "[2026-11-24 14:33:04] [WARNING] rf-detr - Using patch size 12 instead of 14"]
    assert gui.split_progress("ltx:  27.2%, 0:03:30 left") == ["ltx:  27.2%, 0:03:30 left"]
    m = gui._PROGRESS_RE.match("remaster:  40.0%, 0:12:00 left, 18 fps, elapsed 0:01:02")
    assert (m.group(1), m.group(3), m.group(4)) == ("remaster", "0:12:00", "18")
    m = gui._PROGRESS_RE.match("remaster:  99.0%, 14 fps")
    assert (m.group(3), m.group(4)) == (None, "14") and gui.split_progress("remaster:  99.0%, 14 fps") == ["remaster:  99.0%, 14 fps"]
    assert gui.split_progress("done: out.mp4 (543 of 899 frames restored, 0:08:19)") == ["done: out.mp4 (543 of 899 frames restored, 0:08:19)"]


def test_known_library_noise_is_left_out():
    for line in ("nanobind: leaked 2 instances!", "- leaked function \"repr\"", "[WARN ][14:01:46] INVALID INDEX 900",
                 "[2026-11-24 14:33:04] [WARNING] rf-detr - Checkpoint has 3 classes but model is configured for 90.",
                 "[11/24/2026-14:40:00] [TRT] [W] Functionality provided through tensorrt.plugin module is experimental.",
                 "W1124 14:35:06.889000 87876 utils.py:1806] [1/0] Not enough SMs to use max_autotune_gemm mode"):
        assert gui._LOG_NOISE_RE.search(line), line
    for line in ("done: out.mp4 (543 of 899 frames restored, 0:08:19)", "cutting 1:30 + 00:30", "error: out of memory"):
        assert not gui._LOG_NOISE_RE.search(line), line
