import json

import numpy as np
import pytest

import pairs
import validate


def make(folder, names, listed=True):
    (folder / "media").mkdir(parents=True)
    rows = []
    for i, name in enumerate(names):
        for kind in ("clean", "mosaic"):
            (folder / "media" / f"{name}_{kind}.mp4").write_bytes(f"{name}-{kind}".encode())
        rows.append({"video": f"media/{name}_clean.mp4", "reference_video": f"media/{name}_mosaic.mp4", "caption": "restore"})
    if listed:
        (folder / "train.jsonl").write_text("\n".join(map(json.dumps, rows + rows[:1])))


@pytest.mark.parametrize("listed", [True, False])
def test_pairs_come_from_the_list_or_from_the_file_names(tmp_path, listed):
    make(tmp_path, ["a", "b"], listed)
    found = pairs.read_pairs(tmp_path)
    assert [(t.name, s.name) for t, s in found] == [("a_clean.mp4", "a_mosaic.mp4"), ("b_clean.mp4", "b_mosaic.mp4")]


def test_a_listed_clip_that_is_missing_is_an_error(tmp_path):
    make(tmp_path, ["a"])
    (tmp_path / "media" / "a_mosaic.mp4").unlink()
    with pytest.raises(FileNotFoundError):
        pairs.read_pairs(tmp_path)


def test_validation_files_that_are_trained_on_are_found_by_content(tmp_path):
    make(tmp_path / "train", ["a", "b"])
    make(tmp_path / "val", ["x"])
    (tmp_path / "val" / "media" / "x_clean.mp4").write_bytes(b"b-clean")
    both = pairs.shared(pairs.read_pairs(tmp_path / "train"), pairs.read_pairs(tmp_path / "val"))
    assert [p.name for p in both] == ["x_clean.mp4"]


def test_scores():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    noisy = np.clip(a.astype(np.int16) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
    assert validate.psnr(a, a) == 100.0 and validate.ssim(a, a) == pytest.approx(1.0)
    assert 20 < validate.psnr(a, noisy) < 30 and validate.ssim(a, noisy) < 0.99
    assert validate.psnr(a, np.clip(a.astype(np.int16) + 1, 0, 255).astype(np.uint8)) > validate.psnr(a, noisy)


def test_the_history_has_one_line_per_step_in_order(tmp_path):
    row = {"lora": "x", "pairs": 2, "psnr": 30.0, "ssim": 0.9, "input_psnr": 25.0, "input_ssim": 0.8, "pairs_id": "a"}
    path = tmp_path / "scores.csv"
    validate.add_history(path, {"step": 500, **row})
    validate.add_history(path, {"step": 250, **row})
    rows = validate.add_history(path, {"step": 500, **row, "psnr": 31.0})
    assert [(r["step"], r["psnr"]) for r in rows] == [("250", "30.0"), ("500", "31.0")]


def test_other_validation_pairs_start_a_new_history(tmp_path, capsys):
    make(tmp_path / "v", ["a", "b"])
    first = validate.pairs_id(pairs.read_pairs(tmp_path / "v"))
    (tmp_path / "v" / "media" / "b_clean.mp4").write_bytes(b"another target")
    second = validate.pairs_id(pairs.read_pairs(tmp_path / "v"))
    assert first != second
    row = {"lora": "x", "pairs": 2, "psnr": 30.0, "ssim": 0.9, "input_psnr": 25.0, "input_ssim": 0.8}
    path = tmp_path / "scores.csv"
    validate.add_history(path, {"step": 250, **row, "pairs_id": first})
    rows = validate.add_history(path, {"step": 500, **row, "pairs_id": second})
    assert [r["step"] for r in rows] == ["500"] and "a new history starts" in capsys.readouterr().out
    kept = tmp_path / f"scores-{first}.csv"
    assert [r["step"] for r in validate.csv.DictReader(kept.open())] == ["250"]
    validate.add_history(path, {"step": 750, **row, "pairs_id": first})
    validate.add_history(path, {"step": 1000, **row, "pairs_id": second})
    assert (tmp_path / f"scores-{first}-1.csv").is_file() and kept.is_file()


def test_scoring_writes_the_videos_scores_and_history(tmp_path, monkeypatch, capsys):
    ffmpeg = pytest.importorskip("shutil").which("ffmpeg") or pytest.skip("no ffmpeg")
    make(tmp_path / "v", ["a", "b"])
    rng = np.random.default_rng(0)
    clips = {}
    monkeypatch.setattr(validate, "read_clip", lambda p, n, canvas: clips.setdefault(p, rng.integers(0, 255, (3, 32, 32, 3), dtype=np.uint8)))
    found = pairs.read_pairs(tmp_path / "v")
    out, history = tmp_path / "out", tmp_path / "scores.csv"
    out.mkdir()
    mean = validate.score(found, lambda clip: clip, out, 250, "x.safetensors (id)", ffmpeg, 3, 32, history)
    assert set(mean) == set(validate.METRICS) and mean["psnr"] == mean["input_psnr"]
    assert sorted(p.name for p in out.iterdir()) == ["000_a_clean.mp4", "001_b_clean.mp4", "scores.json"]
    assert json.loads((out / "scores.json").read_text())["mean"] == mean
    (row,) = validate.csv.DictReader(history.open())
    assert row["step"] == "250" and row["pairs"] == "2" and row["pairs_id"] == validate.pairs_id(found)
    assert f"validation, step 250: PSNR {mean['psnr']:.2f} dB" in capsys.readouterr().out



def test_the_model_folder_s_restorer_is_used(tmp_path, monkeypatch, capsys):
    ffmpeg = pytest.importorskip("shutil").which("ffmpeg") or pytest.skip("no ffmpeg")
    make(tmp_path / "v", ["a"])
    (tmp_path / "kind").mkdir()
    (tmp_path / "kind" / "restorer.py").write_text("FRAMES, CANVAS = 3, 32\n\ndef load(model):\n    return (lambda clip: clip), 'x (id)'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    asked = []
    monkeypatch.setattr(validate, "read_clip", lambda p, n, canvas: asked.append((n, canvas)) or np.zeros((n, canvas, canvas, 3), np.uint8))
    assert validate.main(["model", str(tmp_path / "v"), str(tmp_path / "out"), "--model-type", "kind", "--ffmpeg", ffmpeg]) == 0
    assert asked == [(3, 32), (3, 32)] and (tmp_path / "out" / "000_a_clean.mp4").is_file()
    assert validate.main(["model", str(tmp_path / "v"), str(tmp_path / "out"), "--model-type", "nothing"]) == 1
