"""Makes prompt/restore.safetensors, the embedding of the prompt `restore` as the transformer takes it, which training
reads.

    python make_prompt_embedding.py BASE_MODEL TEXT_ENCODER CONDITIONS.pt prompt/restore.safetensors

CONDITIONS.pt: a conditions file ltx-trainer's preprocess wrote for the caption `restore` (the text encoder's output).
This runs it through the base model's prompt connectors, the step the trainer otherwise repeats for every clip.
"""
from __future__ import annotations

import sys

import torch
from safetensors.torch import save_file


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 1
    from ltx_core.text_encoders.gemma import convert_to_additive_mask
    from ltx_trainer.model_loader import embedding_weight_paths, load_embeddings_processor

    model, text_encoder, conditions, out = argv
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_embeddings_processor(embedding_weight_paths(model, text_encoder), gemma_model_path=text_encoder,
                                          device=device, dtype=torch.bfloat16)
    cond = torch.load(conditions, map_location=device, weights_only=True)
    features = cond["video_prompt_embeds"][None]
    mask = convert_to_additive_mask(cond["prompt_attention_mask"][None], features.dtype)
    with torch.inference_mode():
        video, _, mask = processor.create_embeddings(features, cond["audio_prompt_embeds"][None], mask)
    save_file({"video_prompt_embeds": video[0].cpu().contiguous(), "prompt_attention_mask": mask[0].cpu().contiguous()}, out,
              metadata={"prompt": "restore", "license": "LTX-2.x Community License Agreement; a Derivative of LTX-2.x by Lightricks"})
    print(f"{out}: {tuple(video[0].shape)} {video.dtype}, mask {tuple(mask[0].shape)} {mask.dtype}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
