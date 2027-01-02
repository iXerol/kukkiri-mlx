"""kiyo-ltx's restorer for validate.py: kukkiri restores a pair's input on the 512 canvas with a custom model's LoRA."""
from __future__ import annotations

FRAMES, CANVAS = 49, 512


def load(model: str):
    from kukkiri import custom
    from kukkiri.ltx import LtxRestorer
    from kukkiri.weights import default_dir, file_id, version_of

    found, version = custom.find(model), version_of(custom.lora_model())
    if found.lora is None:
        raise ValueError(f"no LoRA in {model}")
    weights = default_dir(version)
    custom.check_lora(found.lora, weights, version)
    restorer = LtxRestorer(weights, compile=False, version=version, adapter=found.lora)
    return restorer.restore_canvas, f"{found.lora.name} ({file_id(found.lora)})"
