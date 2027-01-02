import json
import os
from pathlib import Path

import pytest
import yaml

import make_config

BASE = {"base_model": "/m/base.safetensors", "vae": "/m/vae.safetensors", "dataset": "/d/pairs", "output": "/r/my-lora"}


def user(tmp_path, **settings):
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump({**BASE, **settings}))
    return make_config.load_user(path)


def test_the_defaults_are_the_24_gb_recipe_from_scratch(tmp_path):
    cfg = make_config.trainer_config(user(tmp_path))
    s = cfg["training_strategy"]
    assert (s["quantization"], s["optimizer"]["optimizer_type"]) == ("int8-quanto", "adamw8bit")
    assert s["lora"]["rank"] == s["lora"]["alpha"] == 128 and len(s["lora"]["target_modules"]) == 10
    assert s["data"]["resolution_buckets"] == [[512, 512, 49]] and s["model"]["text_encoder_path"] is None
    assert cfg["optimization"]["steps"] == 1500 and cfg["checkpoints"]["load_checkpoint"] is None
    assert cfg["checkpoints"]["interval"] == 250 and cfg["output_dir"] == "/r/my-lora"


def test_low_vram_off_is_the_full_precision_recipe(tmp_path):
    s = make_config.trainer_config(user(tmp_path, low_vram=False, rank=32, start_lora="~/x.safetensors"))
    assert s["training_strategy"]["quantization"] is None and s["training_strategy"]["optimizer"]["optimizer_type"] == "adamw"
    assert s["training_strategy"]["lora"]["rank"] == 32
    assert s["checkpoints"]["load_checkpoint"] == str(Path("~/x.safetensors").expanduser())


def test_the_trainer_takes_the_config(tmp_path):
    trainer = pytest.importorskip("ltx_trainer.config")
    for name in ("base.safetensors", "vae.safetensors"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "pairs" / ".precomputed").mkdir(parents=True)
    u = user(tmp_path, base_model=str(tmp_path / "base.safetensors"), vae=str(tmp_path / "vae.safetensors"),
             dataset=str(tmp_path / "pairs"), output=str(tmp_path / "run"))
    cfg = trainer.LtxTrainerConfig.from_dict(make_config.trainer_config(u))
    assert cfg.optimization.steps == 1500


def test_training_reads_the_latents_where_they_are(tmp_path):
    assert make_config.latents_root(tmp_path) == tmp_path / ".precomputed"
    for part in make_config.PARTS:
        (tmp_path / part).mkdir()
    assert make_config.latents_root(tmp_path) == tmp_path


@pytest.mark.parametrize("validation, every", [
    ({}, 250), ({"pairs": "/v", "pairs_every": 100}, 100), ({"pairs": "/v", "clips": ["/c.mp4"]}, 250),
    ({"clips": ["/c.mp4"], "clips_every": 400}, 400), ({"pairs": "/v", "pairs_every": 300, "clips": ["/c.mp4"], "clips_every": 500}, 100),
])
def test_every_step_a_validation_is_due_at_has_a_checkpoint(tmp_path, validation, every):
    assert make_config.checkpoint_every(user(tmp_path, validation=validation)) == every


@pytest.mark.parametrize("settings", [{"rnak": 64}, {"rank": 0}, {"steps": "many"}, {"low_vram": "yes"},
                                      {"validation": {"pair": "/v"}}, {"dataset": None}, {"validation": True},
                                      {"output": 5}, {"start_lora": ["/a"]}, {"validation": {"pairs": 3}},
                                      {"validation": {4: "/v"}}])
def test_a_config_that_cannot_be_is_refused(tmp_path, settings):
    with pytest.raises(ValueError):
        user(tmp_path, **settings)


def test_an_existing_trainer_config_is_kept(tmp_path):
    u = user(tmp_path, output=str(tmp_path / "run"))
    path, new = make_config.write(u)
    assert new and yaml.safe_load(path.read_text())["optimization"]["steps"] == 1500
    path.write_text("edited: true\n")
    assert make_config.write(u) == (path, False) and path.read_text() == "edited: true\n"


def test_the_example_config_loads():
    u = make_config.load_user(Path(make_config.__file__).parent / "example-config.yaml")
    assert u["rank"] == 128 and u["validation"]["pairs_every"] == 250 and u["validation"]["clips"] == []


def test_without_model_files_the_published_base_and_kukkiri_s_vae_are_used(tmp_path, monkeypatch):
    pytest.importorskip("kukkiri")
    import base_model

    monkeypatch.setenv("KUKKIRI_WEIGHTS_ROOT", str(tmp_path / "weights"))
    monkeypatch.delenv("KUKKIRI_WEIGHTS", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump({"dataset": "/d/pairs", "output": "/r/my-lora"}))
    u = make_config.load_user(path)
    assert Path(u["base_model"]) == base_model.cache_path() and Path(u["base_model"]).name == base_model.NAME
    assert Path(u["base_model"]).parent.name == "training" and Path(u["vae"]).name == "ltx-vae.safetensors"
    assert Path(u["base_model"]).parents[1] == tmp_path / "weights" and Path(u["vae"]).is_relative_to(tmp_path / "weights")


def test_the_base_model_is_downloaded_once_and_checked(tmp_path, monkeypatch):
    weights = pytest.importorskip("kukkiri.weights")
    import hashlib

    import base_model

    data = b"base model"
    monkeypatch.setenv("KUKKIRI_WEIGHTS", str(tmp_path / "w"))
    monkeypatch.setenv("HF_ENDPOINT", "mirror.example")
    monkeypatch.setattr(base_model, "SIZE", len(data))
    asked = []

    def fetch(url, part, size, log):
        asked.append(url)
        part.write_bytes(data)
        return hashlib.sha256(data), len(data)

    monkeypatch.setattr(weights, "_fetch", fetch)
    with pytest.raises(RuntimeError, match="does not match"):
        base_model.fetch(log=lambda s: None)
    assert not list((tmp_path / "w" / "training").iterdir())
    monkeypatch.setattr(base_model, "SHA256", hashlib.sha256(data).hexdigest())
    dest = base_model.fetch(log=lambda s: None)
    assert dest == tmp_path / "w" / "training" / base_model.NAME and dest.read_bytes() == data
    assert base_model.fetch(log=lambda s: None) == dest and len(asked) == 2
    dest.write_bytes(b"other data")
    os.utime(dest, ns=(1, 1))
    with pytest.raises(RuntimeError, match="not the published file"):
        base_model.fetch(log=lambda s: None)
    assert len(asked) == 2 and dest.is_file()
    dest.write_bytes(data)
    os.utime(dest, ns=(2, 2))
    said = []
    assert base_model.fetch(log=said.append) == dest and said and len(asked) == 2
    assert base_model.fetch(log=said.append) == dest and len(said) == 1
    from kukkiri.constants import HF_REPO

    assert asked[0] == f"https://mirror.example/{HF_REPO}/resolve/main/training/{base_model.NAME}"


def test_one_validation_clip_may_be_given_as_it_is(tmp_path):
    assert user(tmp_path, validation={"clips": "/c.mp4"})["validation"]["clips"] == ["/c.mp4"]
    with pytest.raises(ValueError, match="clips"):
        user(tmp_path, validation={"clips": 3})


def test_full_precision_training_needs_its_base_model_named(tmp_path):
    path = tmp_path / "user.yaml"
    path.write_text(yaml.safe_dump({"dataset": "/d/pairs", "output": "/r/my-lora", "low_vram": False}))
    with pytest.raises(ValueError, match="needs base_model"):
        make_config.load_user(path)


def test_a_kept_trainer_config_has_to_agree_with_the_short_one(tmp_path):
    u = user(tmp_path, output=str(tmp_path / "run"), start_lora="/l/start.safetensors")
    assert make_config.kept(u) is None
    path, _ = make_config.write(u)
    cfg = make_config.kept(u)
    cfg["training_strategy"]["optimizer"]["learning_rate"] = 5e-5
    cfg["optimization"]["gradient_accumulation_steps"] = 1
    cfg["checkpoints"]["interval"] = 50
    path.write_text(yaml.safe_dump(cfg))
    assert make_config.kept(u)["optimization"]["gradient_accumulation_steps"] == 1
    for change in ({"rank": 64}, {"steps": 3000}, {"start_lora": "/l/other.safetensors"}, {"vae": "/m/other.safetensors"},
                   {"dataset": "/d/other"}, {"validation": {"pairs": "/v", "pairs_every": 75}}):
        with pytest.raises(ValueError, match="differs from your config"):
            make_config.kept(user(tmp_path, output=str(tmp_path / "run"), **{"start_lora": "/l/start.safetensors", **change}))
    cfg["checkpoints"]["load_checkpoint"] = str(tmp_path / "run" / "checkpoints" / "step_00250")
    path.write_text(yaml.safe_dump(cfg))
    assert make_config.kept(u)


def test_without_validation_the_checkpoint_steps_can_be_edited(tmp_path):
    u = user(tmp_path, output=str(tmp_path / "run"))
    path, _ = make_config.write(u)
    cfg = make_config.kept(u)
    for interval in (333, None):
        cfg["checkpoints"]["interval"] = interval
        path.write_text(yaml.safe_dump(cfg))
        assert make_config.kept(u)["checkpoints"]["interval"] == interval
    with pytest.raises(ValueError, match="validation steps"):
        make_config.kept(user(tmp_path, output=str(tmp_path / "run"), validation={"pairs": "/v"}))
    path.write_text("a: [broken")
    with pytest.raises(ValueError, match="not a trainer config"):
        make_config.kept(u)


def test_a_file_that_is_not_yaml_is_refused_with_a_message(tmp_path, capsys):
    path = tmp_path / "user.yaml"
    path.write_text("dataset: [unclosed\n")
    with pytest.raises(ValueError, match="not valid YAML"):
        make_config.load_user(path)
    path.write_text(yaml.safe_dump({**BASE, 123: "x"}))
    with pytest.raises(ValueError, match="123 is not the name"):
        make_config.load_user(path)
    path.write_text(yaml.safe_dump({**BASE, "validation": True}))
    assert make_config.main([str(path)]) == 1 and "validation must be" in capsys.readouterr().err


def run_checkpoint(run, step, **fingerprint):
    folder = run / "checkpoints" / f"step_{step:05d}"
    folder.mkdir(parents=True)
    for name in ("weights.safetensors", "state.pt"):
        (folder / name).write_bytes(b"x")
    saved = {"optimizer_type": "adamw8bit", "scheduler_type": "linear", "training_mode": "lora", "lora_rank": 128, **fingerprint}
    (folder / "metadata.json").write_text(json.dumps({"global_step": step, "resume_fingerprint": saved}))
    return folder


def test_a_run_is_continued_only_from_a_checkpoint_the_trainer_continues_from(tmp_path):
    run = tmp_path / "run"
    u = user(tmp_path, output=str(run))
    cfg = make_config.trainer_config(u)
    assert make_config.resume_step(u, cfg) is None
    ckpt = run_checkpoint(run, 250)
    with pytest.raises(ValueError, match="earlier run"):
        make_config.resume_step(u, cfg)
    cfg["checkpoints"]["load_checkpoint"] = str(ckpt)
    assert make_config.resume_step(u, cfg) == 250
    cfg["checkpoints"]["load_checkpoint"] = str(ckpt / "weights.safetensors")
    with pytest.raises(ValueError, match="earlier run.*step_00250"):
        make_config.resume_step(u, cfg)
    for start in (run, run / "checkpoints"):
        cfg["checkpoints"]["load_checkpoint"] = str(start)
        assert make_config.resume_step(u, cfg) == 250
    cfg["checkpoints"]["load_checkpoint"] = str(ckpt)
    for changed, match in (({"scheduler_type": "cosine"}, "scheduler_type"), ({"lora_rank": 64}, "lora_rank"),
                           ({"steps": 250}, "set steps higher"), ({"no_resume": True}, "no_resume")):
        other = json.loads(json.dumps(cfg))
        other["training_strategy"]["optimizer"].update({k: v for k, v in changed.items() if k == "scheduler_type"})
        other["training_strategy"]["lora"].update({"rank": changed["lora_rank"]} if "lora_rank" in changed else {})
        other["optimization"].update({k: v for k, v in changed.items() if k == "steps"})
        other["checkpoints"].update({k: v for k, v in changed.items() if k == "no_resume"})
        with pytest.raises(ValueError, match=match):
            make_config.resume_step(u, other)
    later = run_checkpoint(run, 500)
    with pytest.raises(ValueError, match="later checkpoints"):
        make_config.resume_step(u, cfg)
    copy = run_checkpoint(tmp_path / "copy", 250)
    meta = (copy / "metadata.json").read_text()
    (later / "metadata.json").write_text(meta)
    cfg["checkpoints"]["load_checkpoint"] = str(later)
    with pytest.raises(ValueError, match="holds step 250"):
        make_config.resume_step(u, cfg)
    (later / "state.pt").unlink()
    cfg["checkpoints"]["load_checkpoint"] = str(later)
    with pytest.raises(ValueError, match="no state.pt"):
        make_config.resume_step(u, cfg)


def test_a_lora_in_the_run_folder_starts_a_new_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "seed.safetensors").write_bytes(b"x")
    u = user(tmp_path, output=str(run), start_lora=str(run / "seed.safetensors"))
    assert make_config.resume_step(u, make_config.trainer_config(u)) is None
    path, _ = make_config.write(u)
    assert make_config.kept(u)
    other = user(tmp_path, output=str(run), start_lora=str(tmp_path / "other.safetensors"))
    with pytest.raises(ValueError, match="differs from your config"):
        make_config.kept(other)
