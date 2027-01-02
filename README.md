<img src="docs/media/logo.png" width="96" alt="kukkiri logo">

# kukkiri-mlx

This fork of [treehog2/kukkiri](https://github.com/treehog2/kukkiri) adds experimental
**MLX support for Apple Silicon**. It keeps kukkiri's CLI, desktop app, detection,
tracking and compositing. On Mac, PyTorch MPS handles detection and kiyo-v4.
MLX is the default LTX backend for `kiyo-ltx-v1.2`, `kiyo-ltx-v1.1` and `kiyo-ltx-v1`.

[Install on Mac](#mac-apple-silicon-experimental) · [Set up kiyo-ltx with MLX](docs/kiyo-ltx.md#apple-silicon-experimental)

Restore mosaic-censored video. kukkiri finds the pixelated areas in every frame, follows them through the scene and
rebuilds what is under them, then writes the result back into the original video with its sound. It streams the
video, so a two-hour film needs no more memory than a two-minute clip.

It also works the other way: [`kukkiri add-mosaic`](#add-mosaics) adds a block mosaic over the areas that are
normally censored.

> **Apple Silicon support is experimental.** Please report issues to this fork.

[![original, mosaic and kukkiri side by side](docs/media/strawberry.webp)](docs/media/strawberry.mp4)

*Left to right: original, mosaic, kukkiri (kiyo-ltx-v1, `--sensitivity high`). An AI-generated clip with a synthetic mosaic; click for the full-quality video.*

## Requirements

- An Apple Silicon Mac ([experimental](#mac-apple-silicon-experimental))
- With pip: Python 3.10+ and `ffmpeg` on the `PATH`

## Install

### Windows and Linux

This fork's packaged application is for Apple Silicon macOS. For Windows and Linux builds and instructions, see the
[upstream kukkiri project](https://github.com/treehog2/kukkiri).
Use macOS 26.2 or later for the packaged app's MLX features. Earlier macOS 26 releases
may fail in MLX inference on M5 Macs ([MLX compatibility issue](https://github.com/ml-explore/mlx/issues/4525)).

### Mac (Apple Silicon, experimental)

Use Python 3.11 or newer for MLX. Clone this fork and set up the base package first.
The command remains `kukkiri`.

```sh
brew install ffmpeg gh
gh repo clone iXerol/kukkiri-mlx
cd kukkiri-mlx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

For **kiyo-ltx**, follow the [MLX setup guide](docs/kiyo-ltx.md#apple-silicon-experimental)
in the same virtual environment. It installs the MLX extra and pins
[`ltx-core-mlx` from xocialize/ltx-2-mlx](https://github.com/xocialize/ltx-2-mlx/tree/c952c8f601e4fc5371d91b609ef5e0d85ba23751/packages/ltx-core-mlx).
For the optional [PyTorch MPS backend](docs/kiyo-ltx.md#apple-silicon-backends), use a Mac with at least 36 GB of unified memory.
The fork loads kukkiri's Transformer and prompt weights directly and uses the split
video VAE from [mlx-community/ltx-2.5-mlx](https://huggingface.co/mlx-community/ltx-2.5-mlx).

- The base installation supports `kukkiri restore input.mp4` with kiyo-v4 and `kukkiri add-mosaic`.
- Side-by-side VR supports both equirectangular and fisheye lenses.
- kiyo-v4 uses about 3 GB of memory at 1080p and 9 GB at 4K; `--max-1080p` lowers that.

#### Resume an interrupted Apple Silicon restore

The app and CLI save checkpoints for kiyo-v4 (MPS) and kiyo-ltx (MLX or MPS) in
`<output>.kukkiri-resume/` beside the destination. Run the same job again with
the same input, output path, model and settings to resume. See
[Restore recovery and timing](docs/restore-recovery.md) for the files to keep
and how to start over.

#### Build a local Mac app

See [macOS releases](packaging/macos/README.md) for the GitHub Actions build, Developer ID signing and notarization.

Use an Apple Silicon Mac with Swift 6 and Xcode Command Line Tools, Homebrew Python and
Homebrew FFmpeg. Start with a dedicated virtual environment and finish the
[MLX setup](docs/kiyo-ltx.md#apple-silicon-experimental) and [MPS setup](docs/kiyo-ltx.md#apple-silicon-backends) above. The builder produces a small launcher and a separate runtime archive from the installed packages.

```sh
python -m pip install psutil certifi pillow
python packaging/macos/build.py
open "dist/Kukkiri MLX.app"
```

Keep the local app and `Kukkiri-Runtime-macOS-arm64-<version>.zip` together until the first
system check or restore. Release builds can also fetch the matching archive from
GitHub. The app verifies its SHA-256 digest and installs it in
`~/Library/Application Support/Kukkiri MLX/Runtimes`. Set `KUKKIRI_OFFLINE=1`
during a local build to embed the runtime.

Under **Settings**, choose a Python environment and a folder containing both FFmpeg
tools to use your own installation. The app creates an isolated environment in
`~/Library/Application Support/Kukkiri MLX/Python Environments`, reuses compatible
packages from the selected environment, and installs missing or incompatible
dependencies there with pip. Python 3.11 or later and Apple Silicon are required.
Automatic tool discovery checks the selected Python's bin directory and the standard
Homebrew locations. Clear both fields to restore automatic setup.
Choose **Settings → Weights folder** to reuse
existing weights. Finder launches do not inherit your shell profile.
The app uses a local ad hoc signature and has not been notarized. Move the
previous build out of `dist` before rebuilding.

The Mac app uses SwiftUI and includes its own Python restore worker. Drop videos
or folders on the form, choose **Restore Options**, then click **Add to Queue**
and **Start All**. Each job keeps its own options. Drag rows to reorder them
with all jobs visible. Use the pencil to edit a pending job. Stopping keeps
the checkpoint and destination for the next run. Removing a row keeps files on disk.

The native queue is saved in `~/Library/Application Support/Kukkiri MLX/Queue.json`.
On first launch the app reads the previous Qt queue and restore settings.
Qt stored shared options, so review imported jobs before starting them.
The optional `kukkiri-gui` Python entry point still runs the cross-platform Qt UI.

### ComfyUI

[ComfyUI-kukkiri](https://github.com/treehog2/ComfyUI-kukkiri) adds Kukkiri Mosaic Restore and Kukkiri Mosaic Add
nodes (they run an installed kukkiri), plus a core-nodes workflow for the kiyo-ltx LoRA alone.

## Models

| | kiyo-v4 (default) | kiyo-ltx-v1.2 |
|---|---|---|
| Best for | speed | the clearest detail on larger mosaics |
| GPU memory | 6 GB or more (videos above 1080p are restored at 1080p below 8 GB) | 8 GB or more, 6 GB on RTX 30 and newer (slower below 32 GB) |
| First-use download | about 450 MB | about 17 GB |
| Speed on a high-end GPU | a 2-minute 720p film in about 20 seconds | a 10-second 1080p clip in about 45 seconds, including loading the model |

Smaller GPUs are slower. The weights are downloaded on first use ([where they go](docs/weights.md)), and the first run
on a machine takes a few extra minutes to prepare the GPU. kiyo-ltx sends small mosaics to kiyo and the larger ones to
Lightricks' LTX-2.5 video model, fine-tuned to restore mosaics; its memory modes, system memory needs and licence are
in [docs/kiyo-ltx.md](docs/kiyo-ltx.md). The earlier `kiyo-ltx-v1.1` and `kiyo-ltx-v1` are still available.

In the native macOS app, choose **Model → Custom model…** and select the folder exported by
the [LoRA training tools](training/ltx2/README.md). A single LoRA uses kiyo-ltx-v1.2 and
the LTX strength setting. A folder containing only a custom detector uses kiyo-v4.
You can include a detector alongside a LoRA. VR always uses its own detector.
Profiles and queued jobs refer to the folder by path, so keep it available.

## Usage

```
kukkiri restore input.mp4 -o restored.mp4
kukkiri restore input.mp4 --model kiyo-ltx-v1.2
kukkiri restore movies/ extra.mkv -o restored/                       # several files and folders, one after another
kukkiri restore input.mp4 -o section.mp4 --start 37:45 --duration 30   # only part (mp4: from the keyframe before)
```

Without `-o` the result goes next to the input as `<name>.kukkiri-<model>.mp4`. Before restoring, kukkiri samples the
file and skips it when there is nothing to restore (already uncensored or already processed). In a batch, a file that
is declined or fails is reported and the rest go on; earlier kukkiri outputs in those folders are left out. Inputs the
GPU decoder cannot read directly (AVI, WMV, MPEG-TS, ...) are converted to MP4 first.

Subtitles are kept. Image subtitles (e.g. Blu-ray) need an `.mkv` output: `-o restored.mkv`.

Use **Watch** in the app to open the growing video in your default MP4 player. To pick a different player, use **Open with…** in the Watch menu.
If playback catches up and stops, click **Watch** again to open the updated file.
Only one restore can write to an output path at a time. The final file appears after muxing succeeds.

The source compatibility check uses ffprobe. Damage can still surface during decoding.
On a fatal source error, kukkiri stops without repairing the source or restarting the restore.
For `restored.mp4`, look for completed video in `restored.unfinished.mp4` or a numbered
copy such as `restored.unfinished.2.mp4`. If the file could not be moved, check
`restored.mp4.part`. Keep any recovery directory for a later manual resume.

Kukkiri can preserve variable frame rate video, including the timing of the last
picture. By default kiyo-ltx maps sources above 30 fps to a 30 fps output grid.
Use `--keep-fps` to preserve the source timing at higher rates. See [Restore recovery and timing](docs/restore-recovery.md)
for details on rate selection and stream alignment.

| Option | |
|---|---|
| `--model` | `kiyo-v4` (default), `kiyo-ltx-v1.2`, `kiyo-ltx-v1.1`, `kiyo-ltx-v1` or `kiyo-v3`; or the folder of a [custom model](docs/weights.md#custom-models): a detector and / or a kiyo-ltx LoRA of your own (**+ Custom…** in the app's model list) |
| `--sensitivity high` / `low` | `high` also finds faint or small mosaics (and may touch things that are not mosaics), `low` makes fewer false finds |
| `--max-1080p` | restore sources above 1080p (4K) at 1080p: faster, smaller files |
| `--ltx-strength 0.7` | kiyo-ltx: how strongly its restoration training applies (default 1.0; 0.7 to 1.2 recommended). Lower invents less detail but restores less firmly |
| `--keep-fps` | kiyo-ltx preserves source timing, including variable frame rates |
| `--full-frame` | kiyo-ltx: redraw the whole picture, for mosaics that are not found otherwise (see Limitations) |
| `--vr sbs` | side-by-side 180° VR video ([details](docs/vr.md)) |
| `--patch` | also write a small patch file; `kukkiri apply`, or the small kukkiri-apply program on Windows, rebuilds the restored video from it and the original, no GPU needed (alpha, [details](docs/patches.md)) |
| `--codec hevc` | HEVC output: about a third smaller at the same quality (`h264`, the default, plays everywhere) |
| `--quality smaller` / `higher` | Output size and quality: `same` (the default) is about the source's bitrate, `smaller` about 0.7x (a little softer), `higher` about 1.5x |
| `--restart` | start an interrupted restore over instead of resuming it |
| `--previews` | also write up to three watermarked before/after clips |
| `--skip-check` | restore even if the input looks uncensored |
| `kukkiri check` | test the GPU, driver, disk, model files and ffmpeg |

## Add mosaics

```
kukkiri add-mosaic input.mp4
```

Adds a block mosaic (blocks of about a 36th of the frame height, on a grid fixed to the frame) over the areas
that are normally censored, written next to the input as `<name>.kukkiri-mosaic.mp4` (or to `-o`). `--block` sets the
block size in pixels; `--sensitivity high` misses fewer. Subtitles are kept. It needs only the kiyo-v4 weights. It is best effort: a frame
the detector misses for longer than a few frames stays uncensored, so check the result before relying on it.

## Limitations

- Pixelated faces are recognised and left as they are; kukkiri never restores them.
- Content another tool has already "decensored" into smooth shapes cannot be recovered; the input check declines it.
- The restored detail is generated, not recovered.
- `--full-frame` is slow and needs a 16 GB GPU for 1080p, so leave it off for ordinary censored video. It also redraws
  faces and areas without a mosaic: do not use it to try to identify real people. A 5-second clip takes about 40
  seconds on a high-end GPU.

How kukkiri works: [docs/how-it-works.md](docs/how-it-works.md).

## Help

- **Restored areas look odd or misshapen (kiyo-ltx):** lower the kiyo-ltx strength, for example to 0.7 (Restore Options in the
  app, `--ltx-strength 0.7` on the command line). Lower values invent less detail but restore less firmly.
- **Some mosaic is left, often faint or in dark scenes:** set the detection sensitivity to High (Restore Options, or
  `--sensitivity high`).
- **The models do not download (no access to huggingface.co):** set a mirror, e.g. `HF_ENDPOINT=https://hf-mirror.com`
  or download the model's folder from
  [Hugging Face](https://huggingface.co/treehog/kukkiri/tree/main) by hand into one folder and use it as the Weights
  folder (`--weights`).

Report bugs and ask questions about this fork on [kukkiri-mlx Issues](https://github.com/iXerol/kukkiri-mlx/issues).
The [kukkiri-mlx repository](https://github.com/iXerol/kukkiri-mlx) contains the fork's source and releases.
This fork is maintained independently. For Windows and Linux support, visit the
[upstream kukkiri project](https://github.com/treehog2/kukkiri), its [discussions](https://github.com/treehog2/kukkiri/discussions)
and [issues](https://github.com/treehog2/kukkiri/issues).

When reporting a bug, include the log from **Save log** in the app or from the CLI run.
Every run keeps one in `~/.cache/kukkiri/logs` (the last 30). It lists
your GPU, RAM and versions. kukkiri replaces your user folder, video names and their folders in it, but please read
the log before posting it and remove anything you would rather keep private.

## License

Copyright (c) 2026 kukkiri authors. The code is licensed under the GNU General Public License v3.0 only
(`LICENSE`); the vendored BasicVSR++ code keeps its Apache-2.0 license (`licenses/APACHE-2.0.txt`). Third-party
components and their licenses are listed in `NOTICE.md`. The model weights are released under the same license.
`LICENSE-EXCEPTION.md` grants an additional permission to combine kukkiri with NVIDIA's CUDA, TensorRT and Video
Codec SDK libraries. The kiyo-ltx weights are not GPL: they are a derivative of Lightricks' LTX-2.x, under the LTX-2.x
Community License ([details](docs/kiyo-ltx.md#licence)). The kukkiri name and logo are not covered by the license;
see `CONTRIBUTING.md`.

## Acknowledgements

- [Lada](https://github.com/ladaapp/lada), for showing what open mosaic restoration can do
- [BasicVSR++](https://arxiv.org/abs/2104.13371) (Chan et al., CVPR 2022), via OpenMMLab's
  [MMagic](https://github.com/open-mmlab/mmagic): the restoration network
- Roboflow's [RF-DETR](https://github.com/roboflow/rf-detr): the detector
- Lightricks' [LTX-2](https://github.com/Lightricks/LTX-2): the video diffusion model behind kiyo-ltx
- Special thanks to testers: secretsecret
