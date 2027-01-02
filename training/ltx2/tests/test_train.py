from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("ltx_trainer")
import train


def lora(path, rank=128):
    layer = "diffusion_model.transformer_blocks.0.attn1.to_k"
    save_file({f"{layer}.lora_A.weight": torch.zeros(rank, 8), f"{layer}.lora_B.weight": torch.zeros(8, rank)}, str(path))
    return str(path)


def settings(tmp_path, **changed):
    for name in ("base", "vae"):
        (tmp_path / name).write_bytes(b"")
    user = {"base_model": str(tmp_path / "base"), "vae": str(tmp_path / "vae"), "start_lora": None, "output": str(tmp_path / "run"),
            "dataset": str(tmp_path), "validation": {"pairs": None, "clips": []}, **changed}
    trainer = {"checkpoints": {"load_checkpoint": user["start_lora"]},
               "training_strategy": {"lora": {"rank": 128}, "model": {"model_path": user["base_model"], "video_vae_path": user["vae"]}}}
    return user, trainer


def test_a_start_lora_that_is_missing_or_of_another_rank_stops_the_run(tmp_path):
    train.check(*settings(tmp_path, start_lora=lora(tmp_path / "start.safetensors")))
    with pytest.raises(ValueError, match="does not exist"):
        train.check(*settings(tmp_path, start_lora=str(tmp_path / "nowhere.safetensors")))
    with pytest.raises(ValueError, match="rank 32"):
        train.check(*settings(tmp_path, start_lora=lora(tmp_path / "small.safetensors", 32)))


def test_an_output_with_checkpoints_is_not_trained_over(tmp_path):
    import json

    user, trainer = settings(tmp_path)
    ckpt = tmp_path / "run" / "checkpoints" / "step_00250"
    ckpt.mkdir(parents=True)
    with pytest.raises(ValueError, match="earlier run"):
        train.check(user, trainer)
    seed = tmp_path / "run" / "seed.safetensors"
    lora(seed)
    trainer["checkpoints"]["load_checkpoint"] = str(seed)
    with pytest.raises(ValueError, match="earlier run"):
        train.check(user, trainer)
    trainer["checkpoints"]["load_checkpoint"] = str(ckpt)
    with pytest.raises(ValueError, match="no weights.safetensors, state.pt, metadata.json"):
        train.check(user, trainer)
    for name in ("weights.safetensors", "state.pt"):
        (ckpt / name).write_bytes(b"x")
    (ckpt / "metadata.json").write_text(json.dumps({"global_step": 250, "resume_fingerprint": {"lora_rank": 128}}))
    assert train.check(user, trainer) == 250
    user["start_lora"] = str(tmp_path / "gone.safetensors")
    assert train.check(user, trainer) == 250


def test_a_checkpoint_the_trainer_cannot_restore_stops_the_run(monkeypatch):
    import types

    for got in ((0, False), (250, True)):
        trainer = types.SimpleNamespace(_restore_for_resume=lambda got=got: got)
        train.continue_exactly(trainer, 250)
        if got[1]:
            assert trainer._restore_for_resume() == got
        else:
            with pytest.raises(train.ResumeFailed, match="could not continue from step 250"):
                trainer._restore_for_resume()


def test_the_stored_prompt_takes_the_place_of_the_connectors(monkeypatch):
    import ltx_trainer.training_strategies.flexible.strategy as strategy

    for name in ("load_transformer", "embedding_weight_paths", "load_embeddings_processor"):
        monkeypatch.setattr(strategy, name, getattr(strategy, name))
    monkeypatch.setattr(strategy.FlexibleStrategy, "_apply_context_connectors", strategy.FlexibleStrategy._apply_context_connectors)
    train.wrap_trainer()
    conditions = {"prompt_attention_mask": torch.ones(2, 1, dtype=torch.int64)}
    strategy.FlexibleStrategy._apply_context_connectors(None, conditions, None)
    assert conditions["video_prompt_embeds"].shape == (2, 1024, 4096) and conditions["video_prompt_embeds"].dtype == torch.bfloat16
    assert conditions["prompt_attention_mask"].shape == (2, 1024)
    assert strategy.load_transformer is train.load_video_only and strategy.load_embeddings_processor() is not None


def test_validation_is_due_at_its_steps_and_at_the_end(tmp_path):
    val = train.Validation({"output": str(tmp_path / "my-lora"), "validation": {"pairs": "/v", "pairs_every": 100, "clips": ["/c.mp4"], "clips_every": 200}})
    assert [val.due(s, 250) for s in (50, 100, 200, 250)] == [(False, False), (True, False), (True, True), (True, True)]
    none = train.Validation({"output": str(tmp_path / "x"), "validation": {"pairs": None, "pairs_every": 100, "clips": [], "clips_every": 200}})
    assert none.due(100, 250) == (False, False) and val.name == "my-lora"


def test_an_8_bit_base_file_is_known_by_its_format_and_needs_low_vram(tmp_path):
    user, trainer = settings(tmp_path)
    assert not train.is_int8_base(user["base_model"])
    save_file({"x": torch.zeros(1)}, user["base_model"], metadata={"format": train.INT8_FORMAT})
    assert train.is_int8_base(user["base_model"])
    trainer["training_strategy"]["quantization"] = None
    with pytest.raises(ValueError, match="low_vram"):
        train.check(user, trainer)
    trainer["training_strategy"]["quantization"] = "int8-quanto"
    train.check(user, trainer)


def test_the_start_lora_is_scored_as_step_0(tmp_path, monkeypatch):
    start = lora(tmp_path / "start.safetensors")
    val = train.Validation({"output": str(tmp_path / "run"), "start_lora": start, "validation": {"pairs": "/v", "pairs_every": 100, "clips": [], "clips_every": 200}})
    ran = []
    monkeypatch.setattr(val, "_run", lambda cmd, what, output=None: ran.append(cmd))
    val.baseline()
    folder = tmp_path / "run" / "loras" / f"start-{train.file_hash(Path(start))[:8]}"
    assert [p.name for p in folder.iterdir()] == ["start.safetensors"] and (folder / "start.safetensors").read_bytes()
    assert ran[0][1:4] == [str(train.HERE.parent / "validate.py"), "--model-type", "ltx2"] and ran[0][4:7] == [str(folder), "/v", str(tmp_path / "run" / "validation" / "step_0")] and ran[0][7:9] == ["--step", "0"]
    val.user["start_lora"] = None
    val.baseline()
    assert len(ran) == 1


def test_every_trained_clip_s_loss_is_kept_for_the_log(monkeypatch):
    import types

    import ltx_trainer.training_strategies.flexible.strategy as strategy

    for name in ("load_transformer", "embedding_weight_paths", "load_embeddings_processor"):
        monkeypatch.setattr(strategy, name, getattr(strategy, name))
    monkeypatch.setattr(strategy.FlexibleStrategy, "_apply_context_connectors", strategy.FlexibleStrategy._apply_context_connectors)
    monkeypatch.setattr(strategy.FlexibleStrategy, "train_step", lambda self, batch, ctx: types.SimpleNamespace(metrics={"train/loss": types.SimpleNamespace(value=0.25)}))
    monkeypatch.setattr(train, "LOSSES", [])
    train.wrap_trainer()
    strategy.FlexibleStrategy.train_step(None, None, None)
    assert train.LOSSES == [0.25]


def test_a_checkpoint_to_continue_from_has_to_exist(tmp_path):
    user, trainer = settings(tmp_path)
    trainer["checkpoints"]["load_checkpoint"] = str(tmp_path / "run" / "checkpoints" / "step_00250")
    with pytest.raises(ValueError, match="load_checkpoint.*does not exist"):
        train.check(user, trainer)


def test_validation_needs_a_python_with_kukkiri(tmp_path, monkeypatch):
    import sys

    monkeypatch.delenv("KUKKIRI_PYTHON", raising=False)
    with pytest.raises(ValueError, match="needs KUKKIRI_PYTHON"):
        train.check_kukkiri()
    monkeypatch.setenv("KUKKIRI_PYTHON", str(tmp_path / "no-python"))
    with pytest.raises(ValueError, match="cannot be run"):
        train.check_kukkiri()
    monkeypatch.setenv("KUKKIRI_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="cannot import kukkiri"):
        train.check_kukkiri()


def test_another_start_lora_gets_its_own_folder_and_nothing_is_deleted(tmp_path, monkeypatch):
    first, second = lora(tmp_path / "start.safetensors"), lora(tmp_path / "other.safetensors", 32)
    val = train.Validation({"output": str(tmp_path / "run"), "start_lora": first, "validation": {"pairs": "/v", "pairs_every": 100, "clips": [], "clips_every": 200}})
    ran = []
    monkeypatch.setattr(val, "_run", lambda cmd, what, output=None: ran.append(cmd[4]))
    (tmp_path / "run" / "loras" / "mine").mkdir(parents=True)
    (tmp_path / "run" / "loras" / "mine" / "x.safetensors").write_bytes(b"x")
    for start in (first, second, first):
        val.user["start_lora"] = start
        val.baseline()
    loras = tmp_path / "run" / "loras"
    assert ran[0] == ran[2] != ran[1] and sorted(p.name for p in loras.iterdir())[0] == "mine"
    assert sorted(len(list(p.iterdir())) for p in loras.iterdir()) == [1, 1, 1]


def test_an_export_that_fails_does_not_stop_the_training(tmp_path, monkeypatch, capsys):
    import types

    val = train.Validation({"output": str(tmp_path / "run"), "start_lora": None, "validation": {"pairs": "/v", "pairs_every": 10, "clips": [], "clips_every": 200}}, alpha=64)
    asked = {}

    def export(checkpoint, name, alpha):
        asked.update(alpha=alpha)
        raise OSError("disk full")

    monkeypatch.setattr(train, "export_folder", export)
    trainer = types.SimpleNamespace(_last_checkpoint_step=10, _checkpoints=types.SimpleNamespace(step_dir=lambda step: tmp_path / "step"))
    val(trainer, 10, 100)
    assert asked == {"alpha": 64} and "could not be exported (disk full)" in capsys.readouterr().out
    trainer._last_checkpoint_step = 100
    val(trainer, 100, 100)
    assert val.final is None
    monkeypatch.setattr(train, "export_folder", lambda checkpoint, name, alpha: tmp_path / "loras" / name / f"{name}.safetensors")
    val.user["validation"]["pairs"] = None
    val(trainer, 100, 100)
    assert val.final == tmp_path / "loras" / "run-step_100" / "run-step_100.safetensors"


def test_latents_follow_the_pairs_and_nothing_is_deleted(tmp_path, monkeypatch):
    import json
    import os

    import encode
    import ltx_trainer.model_loader as loader

    (tmp_path / "media").mkdir()
    for name in ("a", "b"):
        for kind in ("clean", "mosaic"):
            (tmp_path / "media" / f"{name}_{kind}.mp4").write_bytes(b"x")
    encoded = []
    monkeypatch.setattr(loader, "load_video_vae_encoder", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(encode, "load_clip", lambda path: (encoded.append(path.name) or torch.zeros(3, 1, 2, 2), 30.0))
    said, vae = [], tmp_path / "vae"
    vae.write_bytes(b"vae")
    assert encode.encode(tmp_path, vae, device="cpu", log=said.append) == 2 and len(encoded) == 4
    assert encode.encode(tmp_path, vae, device="cpu", log=said.append) == 2 and len(encoded) == 4
    clip = tmp_path / "media" / "a_mosaic.mp4"
    clip.write_bytes(b"another clip under the same name")
    os.utime(clip, ns=(1, 1))
    encode.encode(tmp_path, vae, device="cpu", log=said.append)
    assert encoded[4:] == ["a_clean.mp4", "a_mosaic.mp4"]
    os.utime(vae, ns=(2, 2))
    encode.encode(tmp_path, vae, device="cpu", log=said.append)
    assert len(encoded) == 10 and any("encoded again" in s for s in said)
    root = tmp_path / ".precomputed"
    assert set(json.loads((root / encode.SOURCES).read_text())["pairs"]) == {"a_clean.pt", "b_clean.pt"}
    for kind in ("clean", "mosaic"):
        (tmp_path / "media" / f"b_{kind}.mp4").unlink()
    with pytest.raises(ValueError, match=r"not of the current pairs.*b_clean.pt.*move them away"):
        encode.encode(tmp_path, vae, device="cpu", log=said.append)
    assert all((root / part / "b_clean.pt").is_file() for part in encode.PARTS)


def test_latents_encode_py_did_not_make_are_not_replaced(tmp_path, monkeypatch):
    import encode
    import ltx_trainer.model_loader as loader

    (tmp_path / "media").mkdir()
    for kind in ("clean", "mosaic"):
        (tmp_path / "media" / f"a_{kind}.mp4").write_bytes(b"x")
    (tmp_path / "vae").write_bytes(b"vae")
    for part in encode.PARTS:
        (tmp_path / ".precomputed" / part).mkdir(parents=True)
        (tmp_path / ".precomputed" / part / "a_clean.pt").write_bytes(b"theirs")
    monkeypatch.setattr(loader, "load_video_vae_encoder", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(encode, "load_clip", lambda path: (torch.zeros(3, 1, 2, 2), 30.0))
    (tmp_path / ".precomputed" / encode.SOURCES).write_text('{"vae": null, "pairs": {"../../outside.pt": [1]}}')
    with pytest.raises(ValueError, match="were not made by encode.py.*a_clean.pt"):
        encode.encode(tmp_path, tmp_path / "vae", device="cpu", log=lambda s: None)
    assert all((tmp_path / ".precomputed" / part / "a_clean.pt").read_bytes() == b"theirs" for part in encode.PARTS)


def test_validation_clips_of_the_same_name_get_their_own_outputs(tmp_path, monkeypatch, capsys):
    import types

    clips = [str(tmp_path / d / "clip.mp4") for d in ("a", "b")]
    val = train.Validation({"output": str(tmp_path / "run"), "start_lora": None, "validation": {"pairs": None, "pairs_every": 10, "clips": clips, "clips_every": 10}})
    monkeypatch.setattr(train, "export_folder", lambda checkpoint, name, alpha: tmp_path / "loras" / name / f"{name}.safetensors")
    monkeypatch.setattr(train, "gpu_freed", lambda trainer: train.contextlib.nullcontext())
    ran = []

    def run(cmd, what, output=None):
        ran.append((cmd[cmd.index("-o") + 1], str(output)))
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x")
        return len(ran) == 1

    monkeypatch.setattr(val, "_run", run)
    trainer = types.SimpleNamespace(_last_checkpoint_step=10, _checkpoints=types.SimpleNamespace(step_dir=lambda step: tmp_path / "step"))
    val(trainer, 10, 100)
    folder = tmp_path / "run" / "validation" / "step_10" / "clips"
    assert ran == [(str(folder / "000_clip.mp4"), str(folder / "000_clip.log")), (str(folder / "001_clip.mp4"), str(folder / "001_clip.log"))]
    out = capsys.readouterr().out
    assert f"restored {folder / '000_clip.mp4'}" in out and "001_clip.mp4" not in out


def test_listed_clips_that_are_gone_stop_the_run_instead_of_training_on_their_latents(tmp_path):
    import json

    import encode

    (tmp_path / "media").mkdir()
    (tmp_path / "train.jsonl").write_text(json.dumps({"video": "media/a_clean.mp4", "reference_video": "media/a_mosaic.mp4"}))
    for part in encode.PARTS:
        (tmp_path / ".precomputed" / part).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="2 clips listed.*a_clean.mp4"):
        train.training_pairs(str(tmp_path))
    (tmp_path / "train.jsonl").unlink()
    (tmp_path / ".precomputed" / encode.SOURCES).write_text("{}")
    with pytest.raises(ValueError, match="no pairs any more"):
        train.prepare_dataset({"dataset": str(tmp_path), "vae": "vae"})
    (tmp_path / ".precomputed" / encode.SOURCES).unlink()
    assert train.training_pairs(str(tmp_path)) == []
    train.prepare_dataset({"dataset": str(tmp_path), "vae": "vae"})


def test_the_allocator_setting_is_there_unless_the_user_made_one():
    import os

    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF")


def test_a_dataset_with_pairs_and_latents_of_its_own_is_refused(tmp_path):
    import encode

    (tmp_path / "media").mkdir()
    for kind in ("clean", "mosaic"):
        (tmp_path / "media" / f"a_{kind}.mp4").write_bytes(b"x")
    (tmp_path / "vae").write_bytes(b"vae")
    (tmp_path / "latents").mkdir()
    with pytest.raises(ValueError, match="pairs and also latents.*one or the other"):
        train.prepare_dataset({"dataset": str(tmp_path), "vae": str(tmp_path / "vae")})
