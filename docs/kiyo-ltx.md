# kiyo-ltx

The kiyo-ltx models restore with Lightricks' [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) video diffusion model,
fine-tuned to restore mosaics, for clearer detail on larger mosaics; small ones still go to kiyo. `kiyo-ltx-v1.2`
is recommended: it invents hands and fingers much less often. The earlier `kiyo-ltx-v1.1` and `kiyo-ltx-v1` are still
available.

```
kukkiri restore input.mp4 --model kiyo-ltx-v1.2
```

## Upstream GPU requirements

For macOS requirements, see the [Apple Silicon setup](#apple-silicon-experimental).

- A GPU with at least **8 GB** of memory, or an NVIDIA RTX 30-series or newer GPU with **6 GB**. Below 32 GB it keeps part of the model in system memory and streams it to
  the GPU as needed: the same result, but slower (about 1.5x on a 24 GB card, 1.75x on 16 GB). Below
  12 GB (16 GB for video above 1080p; on Windows PCs with 36 GB of RAM or less, 15 GB and 20 GB) it also runs in three passes (find the mosaics, restore the large ones with LTX, then the small ones and the
  video), so the models are never on the GPU together; it needs about 8 GB free, so close other GPU programs on an
  8 GB card. It stops with a message on less than 7.5 GB (5.5 GB on those 6 GB cards). If it runs out of GPU memory in one pass (other programs use some
  of the card), it carries on in three passes by itself.
- On those 6 GB cards the LTX pass works in smaller steps as well: slower, and the result differs very slightly
  from a larger card's. Videos above 1080p are restored at 1080p. It needs about 4.5 GB free, so close other GPU
  programs.
- System memory (RAM): **32 GB recommended** on Windows with a GPU under 32 GB. With less than 24 GB of RAM there it
  runs in the three passes too, which worked with 16 GB of RAM but left nothing free: close other programs first; it
  may still run out.
- Cards older than the RTX 30 series (RTX 20, GTX 16) work too, but slowly: they lack bf16 support, so kiyo-ltx
  computes some steps in smaller pieces (about 90 s per 3 s of video on a T4).
- About a 17 GB download on first use; later kiyo-ltx updates are much smaller.
- A few minutes on the first run on a machine, to build its GPU kernels (cached in the weights folder afterwards).

After that, a 10-second 1080p clip takes about 45 seconds on a high-end GPU, including loading the model.

Videos above 30 fps use a 30 fps output grid by default. The `--keep-fps` option preserves the source timing,
including variable frame rates. On Apple Silicon, VR processing uses the unified-memory budget described below ([VR](vr.md)).

`--ltx-strength` (default 1.0, recommended 0.7 to 1.2; **kiyo-ltx strength** in the app) sets how strongly the restoration
training applies. Lower values invent less detail but restore less firmly.

## Your own LoRA

`kiyo-ltx-v1.1` and `kiyo-ltx-v1.2` are the same base model plus a restoration LoRA each. A LoRA of your own restores
in place of the built-in one (it is not added on top of it) when it is in a [custom model folder](weights.md#custom-models):

```
kukkiri restore input.mp4 --model path/to/my-model
```

The file is a `.safetensors` with a `<layer>.lora_A.weight` / `<layer>.lora_B.weight` pair per adapted layer of the
video model, with alpha equal to its rank. LoRAs trained on the LTX-2.5 22B dev model work: kukkiri applies them to
the distilled model when restoring. `--ltx-strength` (**kiyo-ltx strength** in the app) applies to it.
[training/ltx2/](../training/ltx2/README.md) has the scripts to train one.

## Windows and Linux

This fork packages the MLX build for Apple Silicon macOS. For Windows and Linux installation instructions, see the
[upstream kukkiri project](https://github.com/treehog2/kukkiri).

## Full frame

`--full-frame` (kiyo-ltx only, not with `--vr`) redraws the whole picture instead of finding the mosaics, for mosaics
that are not found otherwise (on objects, for example). It is slow and needs a high-VRAM GPU, so leave it off for
ordinary censored video. It also redraws faces and areas without a mosaic. The result is generated, not recovered: do
not use it to try to identify real people. A 5-second clip takes about 40 seconds on a high-end GPU.

## Licence

The kiyo-ltx weights are a derivative of LTX-2.x and are licensed under the **LTX-2.x Community License**, not the GPL
(see `ltx-v1/LICENSE-LTX-2.x.txt` and `ltx-v1/NOTICE.md` on Hugging Face). That licence includes use restrictions, and
it asks that content made with the model be disclosed as machine-generated wherever it is published.

## Apple Silicon (experimental)

On an Apple Silicon Mac, the restore CLI uses PyTorch MPS for detection and
kiyo-v4, and MLX for the LTX pass. Install the MLX extra and the pinned MLX
core from the LTX-2.5 branch in an activated virtual environment. The source
path avoids an upstream packaging issue with the monorepo README.
MLX 0.33.0 requires Python 3.11 or newer; its prebuilt macOS packages require
macOS 15 or newer. See the main README for the packaged app's macOS requirement.

```sh
python -m pip install -e '.[mlx]'
gh repo clone xocialize/ltx-2-mlx "$VIRTUAL_ENV/ltx-2-mlx" -- --branch ltx-2.5
git -C "$VIRTUAL_ENV/ltx-2-mlx" checkout c952c8f
site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo "$VIRTUAL_ENV/ltx-2-mlx/packages/ltx-core-mlx/src" > "$site_dir/ltx_core_mlx.pth"
kukkiri restore input.mp4 --model kiyo-ltx-v1.2 --ltx-strength 0.9
```

### Apple Silicon backends

Choose **LTX Restoration → LTX backend** in the native app or use
`--ltx-backend mlx` (default) or `--ltx-backend mps` with `restore` and
`download-weights`. MPS uses the upstream PyTorch implementation and requires
at least 36 GB of installed unified memory. It supports flat video only.
Use MLX for VR and `--full-frame`. Both backends share the transformer,
prompt and adapter files. MPS downloads the combined PyTorch VAE.

For MPS from the CLI, use Python 3.13 and install the upstream dependencies
in the same environment. Local app builds require both sets of dependencies.

```sh
python -m pip install -e '.[ltx]'
LTX=https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip
python -m pip install --no-deps torchaudio==2.11.0 cloudpickle \
  "ltx-core @ $LTX#subdirectory=packages/ltx-core" "ltx-pipelines @ $LTX#subdirectory=packages/ltx-pipelines"
kukkiri restore input.mp4 --model kiyo-ltx-v1.2 --ltx-backend mps
```

For MLX on macOS, the first run and `download-weights` use the 1.45 GB split VAE from
[mlx-community/ltx-2.5-mlx](https://huggingface.co/mlx-community/ltx-2.5-mlx).
The combined PyTorch VAE is skipped. All three versions reuse a complete
`mlx/` cache in any sibling model folder. Existing files are preserved.
Set `KUKKIRI_MLX_DIR` to use a read-only local directory containing
`vae_encoder.safetensors` and `vae_decoder.safetensors`. All three versions use the same prompt and MLX VAE.
The Mac app offers all three under Advanced → Model. For kiyo-ltx-v1 the Transformer
already includes the restoration LoRA, so MLX applies only the difference
from strength 1.0. For kiyo-ltx-v1.1 and v1.2, MLX applies the version-specific LoRA to
the shared LTX-2.5 distilled Transformer at the requested strength. The signed INT8 weights are repacked
in memory for MLX affine projections. Numerical parity with CUDA is unverified.

Both SBS lenses use the VR detector. Each eye
is processed separately. VR cannot be combined with `--full-frame`.

```sh
kukkiri restore input.mp4 --model kiyo-ltx-v1 --gpu-memory 16
kukkiri restore stereo.mp4 --model kiyo-ltx-v1 --vr sbs --vr-lens fisheye --gpu-memory 16
```

In Advanced, choose VR video, GPU memory, RAM and GPU time.
The CLI shares one Metal working-set target between MPS and MLX. By default
it uses the device recommendation, reserving space in physical memory for
the frame window and 6 GiB of overhead. Use `--gpu-memory` (GiB, minimum 8)
to lower the combined target. `--ram` can further reduce the available
physical memory budget. The MPS allocator counts other Metal allocations in this process, including
MLX. For example, with a 16 GiB effective budget, the MPS watermark is
16 GiB and the MLX target is 12 GiB within that same budget.

MLX uses a soft allocation target and a bounded cache. The loader keeps
as many INT8 blocks resident as the budget allows and reads the rest from
the memory-mapped checkpoint on each denoising step. This may increase
disk traffic. The VAE uses overlapping tiles for large inputs. CPU buffers,
file mappings and other processes also use unified memory. Large frames,
especially with `--full-frame`, may still cause swapping or allocation errors.

Run `python -m unittest discover -s tests -p test_ltx_mlx.py -v` to test
routing and frame conversion. Set `KUKKIRI_MLX_DIR` to enable Metal tests.
