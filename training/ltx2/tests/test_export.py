import pytest
import torch
from safetensors.torch import load_file, save_file

import export_lora
import mix_latents

LAYER = "diffusion_model.transformer_blocks.0.attn1.to_k"


def checkpoint(tmp_path, layer=LAYER, rank=4, step=250, run="my-lora"):
    folder = tmp_path / run / "checkpoints" / f"step_{step:05d}"
    folder.mkdir(parents=True)
    save_file({f"{layer}.lora_A.weight": torch.randn(rank, 16), f"{layer}.lora_B.weight": torch.randn(8, rank)}, str(folder / "weights.safetensors"))
    return folder


def test_a_checkpoint_becomes_a_custom_model_folder_named_after_run_and_step(tmp_path):
    ckpt = checkpoint(tmp_path)
    out = export_lora.export_folder(ckpt, check=False)
    assert out == tmp_path / "my-lora" / "loras" / "my-lora-step_250" / "my-lora-step_250.safetensors"
    pairs = load_file(str(out))
    assert set(pairs) == {f"{LAYER}.lora_A.weight", f"{LAYER}.lora_B.weight"} and all(v.dtype == torch.bfloat16 for v in pairs.values())
    assert export_lora.export_folder(ckpt, check=False) == out


def test_kukkiri_takes_the_exported_folder(tmp_path, monkeypatch):
    custom = pytest.importorskip("kukkiri.custom")
    monkeypatch.setenv("KUKKIRI_WEIGHTS", str(tmp_path / "no-weights-here"))
    out = export_lora.export_folder(checkpoint(tmp_path), tmp_path / "model")
    assert custom.find(tmp_path / "model").lora == out.resolve()


def test_alpha_is_folded_into_the_pairs(tmp_path):
    ckpt = checkpoint(tmp_path)
    src = load_file(str(ckpt / "weights.safetensors"))
    out = load_file(str(export_lora.export_folder(ckpt, tmp_path / "m", alpha=8, check=False)))
    assert torch.allclose(out[f"{LAYER}.lora_B.weight"].float(), (src[f"{LAYER}.lora_B.weight"] * 2).to(torch.bfloat16).float())


def test_export_refuses_sound_layers_other_files_and_a_second_lora(tmp_path):
    with pytest.raises(ValueError, match="sound"):
        export_lora.export_folder(checkpoint(tmp_path, layer="diffusion_model.transformer_blocks.0.audio_attn1.to_k"), check=False)
    with pytest.raises(ValueError, match="not a transformer"):
        export_lora.export_folder(checkpoint(tmp_path, layer="text_encoder.x", run="b"), check=False)
    model = tmp_path / "model"
    export_lora.export_folder(checkpoint(tmp_path, run="c"), model, check=False)
    with pytest.raises(ValueError, match="another LoRA"):
        export_lora.export_folder(checkpoint(tmp_path, run="d"), model, check=False)


def test_mixed_sets_are_linked_as_often_as_asked(tmp_path):
    for name in ("a", "b"):
        for part in mix_latents.PARTS:
            (tmp_path / name / part / "media").mkdir(parents=True)
            (tmp_path / name / part / "media" / f"{name}_clean.pt").write_bytes(b"x")
    assert mix_latents.mix(tmp_path / "mix", [(tmp_path / "a", 1), (tmp_path / "b", 2)]) == 3
    assert sorted(p.name for p in (tmp_path / "mix" / "latents" / "media").iterdir()) == ["a_clean.pt", "b_clean.pt", "b_clean_r1.pt"]


def test_a_failed_export_keeps_the_lora_that_was_there(tmp_path, monkeypatch):
    custom = pytest.importorskip("kukkiri.custom")
    model = tmp_path / "model"
    model.mkdir()
    (model / "mine.safetensors.part").write_bytes(b"another export's file")
    good = export_lora.export_folder(checkpoint(tmp_path), model, name="mine", check=False)
    before = good.read_bytes()

    def refuse(lora, weights, version):
        raise custom.Unfit("{file} does not fit", file=lora.name)

    monkeypatch.setattr(custom, "check_lora", refuse)
    with pytest.raises(ValueError, match="mine.safetensors does not fit"):
        export_lora.export_folder(checkpoint(tmp_path, run="b"), model, name="mine")
    assert good.read_bytes() == before and sorted(p.name for p in model.iterdir()) == ["mine.safetensors", "mine.safetensors.part"]
    with pytest.raises(ValueError):
        export_lora.export_folder(checkpoint(tmp_path, run="c"), tmp_path / "new")
    assert not (tmp_path / "new").exists()
