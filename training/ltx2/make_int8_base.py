"""The LTX-2.5 dev transformer -> the file `low_vram` training reads without quantizing: video model only, 8-bit.

    python make_int8_base.py ltx-2.5-22b-dev-transformer-bf16.safetensors ltx-2.5-22b-dev-video-int8.safetensors

Loads the video half, quantizes it with ltx-trainer's int8-quanto step on the GPU and saves the result (about 13 GB),
which `base_model:` can name. The file is a Derivative of LTX-2.5 under the LTX-2.x Community License.
"""
from __future__ import annotations

import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from train import INT8_FORMAT, load_video_only

CHANGES = ("A Derivative of LTX-2.5 by Lightricks Ltd., distributed exclusively under the LTX-2.x Community License Agreement. "
           "Changed from ltx-2.5-22b-dev-transformer-bf16.safetensors: the sound model's layers and the prompt connectors "
           "removed, the remaining linear layers' weights quantized to 8-bit integers (optimum-quanto qint8), keys renamed.")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    from ltx_trainer.quantization import quantize_model
    from optimum import quanto

    src, out = argv
    with safe_open(src, "pt") as f:
        source = f.metadata() or {}
    config = json.loads(source["config"])
    model = quantize_model(load_video_only(src).to(dtype=torch.bfloat16), precision="int8-quanto")
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    extra = {name for name, _ in model.named_buffers()} - set(state)
    if extra:
        raise SystemExit(f"error: some of the model's buffers are not in its state dict ({sorted(extra)[:3]})")
    save_file(state, out, metadata={**source, "format": INT8_FORMAT, "changes": CHANGES,
                                    "quantization_map": json.dumps(quanto.quantization_map(model))})
    print(f"{out}: {len(state)} tensors, {sum(v.numel() * v.element_size() for v in state.values()) / 2**30:.2f} GB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
