# Training a kiyo-ltx LoRA (LTX-2)

kiyo-ltx restores with Lightricks' LTX-2.5 video model plus a restoration LoRA. The scripts in this folder train a
LoRA of your own on clip pairs you made, usually starting from kiyo-ltx's, and `kukkiri restore --model <folder>`
restores with it. They run on their own, from this folder, next to your kukkiri install. The pair format and the
validation, shared by every model folder, are in [../README.md](../README.md).

```
your pairs ─ python train.py my-lora.yaml ─> checkpoints, validation scores and videos, my-lora-step_N/ ─> kukkiri restore --model
```

The training itself is done by Lightricks'
[ltx-trainer](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-trainer): `train.py` writes its config from a
short one, encodes your pairs, starts it, scores the checkpoints on validation pairs while it runs, and exports what
kukkiri loads. You bring the pairs: [The training data](../README.md#the-training-data) says what they have to look like.

## What it needs

- Linux and an NVIDIA GPU with 24 GB (`low_vram: true`, the default), or about 60 GB with `low_vram: false`.
- **Two Python environments**, because ltx-trainer and kukkiri pin different packages (below).
- The base model: an 8-bit copy of the LTX-2.5 22B dev model's video half, 13 GB, downloaded on first use from
  kukkiri's weights repository into `training/` next to kukkiri's weights (`HF_ENDPOINT` is honoured). The prompt is
  always `restore`, and its embedding is `prompt/restore.safetensors`. The VAE is kiyo-ltx's.

### The trainer's environment

Python 3.10 or 3.11, made with [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`
installs it), from LTX-2 at the commit kukkiri uses and the pinned `requirements-trainer.txt` of this folder:

```bash
git clone https://github.com/Lightricks/LTX-2 && cd LTX-2
git checkout f0f2f8607189c78a72420b2b63cb1975b5eca179
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r /path/to/kukkiri/training/ltx2/requirements-trainer.txt
uv pip install --python .venv/bin/python --no-deps -e packages/ltx-core -e packages/ltx-pipelines -e packages/ltx-trainer
```

This environment runs `train.py`, as `/path/to/LTX-2/.venv/bin/python train.py`. It imports kukkiri straight from
its source folder: `export PYTHONPATH=/path/to/kukkiri`.

### kukkiri's environment

Python 3.12 or newer: a working kukkiri install, e.g. `./install.sh` in its folder
(`PYTHON=/path/to/python3.12 ./install.sh` when the system's Python is older), with kiyo-ltx's weights
(`kukkiri download-weights --model kiyo-ltx-v1.2`). It runs the validation. Tell the trainer's side where it is:
`export KUKKIRI_PYTHON=/path/to/kukkiri/.venv/bin/python`. The validation inherits `PYTHONPATH`, so it runs the same
kukkiri source the trainer's side imports.

## Steps

1. **Pairs.** Make your training pairs, and a second, small folder of validation pairs from other videos
   ([The training data](../README.md#the-training-data)).

2. **Config.** Copy `example-config.yaml` (to `my-lora.yaml`, say) and set its paths:

   ```yaml
   start_lora: ~/.cache/kukkiri/weights/ltx-v1.2/ltx-v1.2-lora.safetensors   # or null: from scratch
   dataset: /path/to/pairs
   output: /path/to/runs/my-lora
   rank: 128
   steps: 1500
   low_vram: true
   validation:
     pairs: /path/to/validation_pairs
     pairs_every: 250
     clips: []
     clips_every: 1000
   ```

3. **Train**, in the trainer's environment: `python train.py my-lora.yaml`. The log has a loss line every 10 steps
   (ltx-trainer's `preprocess_manifest.json` warning is expected).
   `output` gets:

   | | |
   |---|---|
   | `trainer_config.yaml` | the full ltx-trainer config made from yours; written once, then used as it is, so any trainer setting can be changed there (`python make_config.py my-lora.yaml` writes it without training) |
   | `checkpoints/step_XXXXX/` | a checkpoint at every step a validation is due (every 250 without one), with the optimizer state continuing needs |
   | `loras/my-lora-step_N/` | the validated checkpoints and the last one, each as a custom model folder for kukkiri |
   | `validation/scores.csv` | a line per validated checkpoint, step 0 being the LoRA you started from: mean PSNR and SSIM of the restored validation pairs against their targets, and of the unrestored inputs. With other validation pairs a new file starts, and the earlier one is kept as `scores-<id>.csv` |
   | `validation/step_N/` | a video per pair (input, restored, target side by side), `scores.json`, and `clips/` with the restored validation clips |

4. **Restore**: `kukkiri restore input.mp4 --model /path/to/runs/my-lora/loras/my-lora-step_1500`. Your LoRA replaces
   kiyo-ltx's built-in one, and `--ltx-strength` applies to it. Any other checkpoint:
   `python export_lora.py /path/to/runs/my-lora/checkpoints/step_00750`.

**Validation**: [../README.md](../README.md#validation).

**Settings.** The defaults are 49-frame clips on the 512 canvas, rank 128, learning rate 1e-4 falling linearly to 1e-5
over the run, and 4 clips per step. Set `start_lora` to continue from a LoRA such as kiyo-ltx's, as in the example, or
leave it out to train from scratch; `rank` has to be the rank of `start_lora` (128 for kiyo-ltx's). `low_vram: true`
trains on the 8-bit base model with an 8-bit optimizer; `low_vram: false` needs `base_model:` set to the full-precision
`ltx-2.5-22b-dev-transformer-bf16.safetensors` from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5),
which `make_int8_base.py` converts to the 8-bit file. Train on one GPU. To continue a run, set `load_checkpoint` in its
`trainer_config.yaml` to the newest checkpoint folder and run `train.py` again (for more steps, set `steps` in both
files); `train.py` stops when the trainer cannot continue from that checkpoint. `trainer_config.yaml` has to agree
with your config on what your config sets; when it does not, `train.py` names the settings and stops: delete the file to
have it made again.

**Room.** Disk: about 2.5 GB per checkpoint and 1.3 GB per exported LoRA at rank 128 with `low_vram`, so about 23 GB
for 1500 steps validated every 250, plus 13 GB once for the base model (`keep_last_n` in `trainer_config.yaml` keeps
only the newest checkpoints). System memory: plan for about 32 GB, since during a validation the training model waits
there while kukkiri loads its own.

GPU: training nearly fills a 24 GB card, so give it the card to itself (no desktop or browser on it). Validation fits
next to the waiting training. On a 24 GB card a step of 4 clips takes about 15 s, so 1500 steps take about 6 hours plus
the validations. `train.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless you set that variable
yourself.

**Tests** run in the trainer's environment (plus `uv pip install pytest`), on the CPU:
`python -m pytest training`.

## What encoding writes

`train.py` encodes every pair once (`encode.py`, with the video VAE alone), into `.precomputed/` inside the dataset
folder, one file per pair in each of three folders, named after the target clip:

```
/path/to/set1/.precomputed/
├── latents/clip_001_clean.pt              the target, encoded
├── reference_latents/clip_001_clean.pt    the input, encoded
└── conditions/clip_001_clean.pt           a placeholder (the prompt's embedding is prompt/restore.safetensors)
```

Training reads these folders only, and takes every `.pt` file under `latents/` as one clip. A folder that holds
`latents/`, `reference_latents/` and `conditions/` itself (written by ltx-trainer's own preprocess, or by
`mix_latents.py`) can be given as `dataset:` too and is used as it is.

## Mixing and weighting sets

Encode each set (`python encode.py /path/to/set1 /path/to/ltx-2.5-video-vae-bf16.safetensors`), then link them into one
folder to train on:

```
python mix_latents.py /path/to/mix /path/to/set1/.precomputed /path/to/set2/.precomputed:2
```

Here every clip of set2 counts twice. Set `dataset:` to the mixed folder. Clip names have to be unique across the sets.

## Licences

The scripts are part of kukkiri (GPL-3.0-only). ltx-trainer is Apache-2.0. The LTX-2.5 model files, the 8-bit base model
and `prompt/restore.safetensors` made from them, and any LoRA trained from them, are under the [LTX-2.x Community
License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), which has use restrictions and applies to LoRAs you
share. `export_lora.py` writes that into the LoRA file's metadata.
