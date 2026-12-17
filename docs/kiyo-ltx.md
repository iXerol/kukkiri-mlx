# kiyo-ltx

The kiyo-ltx models restore with Lightricks' [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) video diffusion model,
fine-tuned to restore mosaics, for clearer detail on larger mosaics; small ones still go to kiyo. `kiyo-ltx-v1.2`
is recommended: it invents hands and fingers much less often. The earlier `kiyo-ltx-v1.1` and `kiyo-ltx-v1` are still
available.

```
kukkiri restore input.mp4 --model kiyo-ltx-v1.2
```

## What it needs

- A GPU with at least **8 GB** of memory. Below 32 GB it keeps part of the model in system memory and streams it to
  the GPU as needed: the same result, but slower (about 1.5x on a 24 GB card, 1.75x on 16 GB). Below
  15 GB (20 GB for video above 1080p) it also runs in three passes (find the mosaics, restore the large ones with LTX, then the small ones and the
  video), so the models are never on the GPU together; it needs about 8 GB free, so close other GPU programs on an
  8 GB card. It stops with a message on less than 7.5 GB.
- System memory (RAM): **32 GB recommended** on Windows with a GPU under 32 GB. With less than 24 GB of RAM there it
  runs in the three passes too, which worked with 16 GB of RAM but left nothing free: close other programs first; it
  may still run out.
- Cards older than the RTX 30 series (RTX 20, GTX 16) work too, but slowly: they lack bf16 support, so kiyo-ltx
  computes some steps in smaller pieces (about 90 s per 3 s of video on a T4).
- About a 17 GB download on first use; later kiyo-ltx updates are much smaller.
- A few minutes on the first run on a machine, to build its GPU kernels (cached in the weights folder afterwards).

After that, a 10-second 1080p clip takes about 45 seconds on a high-end GPU, including loading the model.

Videos above 30 fps are restored at 30 fps by default (59.94 becomes 29.97), which halves the work; `--keep-fps` keeps
the full frame rate at about twice the time. On NVIDIA and AMD, VR with kiyo-ltx needs a GPU with 32 GB ([VR](vr.md)).

`--ltx-strength` (default 1.0, recommended 0.7 to 1.2; **kiyo-ltx strength** in the app) sets how strongly the restoration
training applies. Lower values invent less detail but restore less firmly.

## Install on Linux

The Windows app, `./install.sh` and the Docker image include everything it needs. By hand, install the files in
[packaging/linux](../packaging/linux) in order: `requirements-torch.txt`, `requirements-base.txt`, then
`requirements-nodeps.txt` with `--no-deps` (the LTX packages' own pins are older than the versions kiyo-ltx uses).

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

```sh
python -m pip install -e '.[mlx]'
gh repo clone xocialize/ltx-2-mlx "$VIRTUAL_ENV/ltx-2-mlx" -- --branch ltx-2.5
git -C "$VIRTUAL_ENV/ltx-2-mlx" checkout c952c8f
site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo "$VIRTUAL_ENV/ltx-2-mlx/packages/ltx-core-mlx/src" > "$site_dir/ltx_core_mlx.pth"
kukkiri restore input.mp4 --model kiyo-ltx-v1.2 --ltx-strength 0.9
```

On macOS, the first run and `download-weights` use the 1.45 GB split VAE from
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
