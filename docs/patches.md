# Patch files (alpha)

A patch file holds only what a restore changed: the restored areas, not the whole video. It is small (about 1.5 MB for
30 seconds of 1080p, a few percent of the restored video), and with the same original video anyone can rebuild the
restored one from it, on any computer, without a GPU.

## Make one

```
kukkiri restore movie.mp4 --patch
```

Next to the restored video (`movie.kukkiri-<model>.mp4`) this also writes `movie.kukkiri-<model>.patch.mkv`.
A patch that fails is not written; the restore itself still finishes. `KUKKIRI_PATCH_QUALITY` sets the quality of the
patch's picture (x264's CRF; by default 18 below 720p and 24 from 720p up; lower is sharper and bigger).

## Apply one

```
kukkiri apply movie.mp4 movie.kukkiri-<model>.patch.mkv
```

This writes `movie.kukkiri-<model>.mp4` next to the patch (`-o` to name it; `.mkv` also works). It runs on the
CPU and re-encodes the video, so it takes about as long as converting the video would.

### What a patch was made with

```
kukkiri apply --info movie.kukkiri-<model>.patch.mkv
```

shows the model and settings it was made with and the original it fits (size, frames, length), without applying it.
Without kukkiri, ffprobe shows the same in the patch's `KUKKIRI_PATCH` tag:

```
ffprobe -v error -show_entries format_tags=KUKKIRI_PATCH -of default=nw=1 movie.kukkiri-<model>.patch.mkv
```

### Without kukkiri

On Windows, `kukkiri-apply-<version>-windows.zip` on the [releases page](https://github.com/treehog2/kukkiri/releases)
is a small program that only applies patches: no install, no GPU, ffmpeg included. Unzip it, start `kukkiri-apply.exe`,
pick the original video and the patch file (or drop both on the window) and press Apply. It does what `kukkiri apply`
does, for any frame rate, and checks the original the same way. The upstream Windows app supports upstream version 1 patches; patches created by this fork use version 2 and must be applied with this fork.

On a Mac or Linux, for a video at a steady frame rate of 30 fps or less, plain ffmpeg can apply a patch too:

```
ffmpeg -i movie.mp4 -itsoffset -0.001 -i movie.kukkiri-<model>.patch.mkv -filter_complex "[1:v:1]scale=iw*2:ih*2:flags=bilinear[m];[1:v:0][m]alphamerge[p];[0:v]format=yuv420p[o];[o][p]overlay=format=yuv420" -map "0:a?" -c:a copy -c:v libx264 -crf 16 restored.mp4
```

It does not check that the original is the right file, and it does not handle videos above 30 fps or with an uneven
frame rate: use `kukkiri apply` for those. Version 2 patches require this fork; preserving their timing also requires PyAV.

## The same original, exactly

A patch fits only the exact file it was made from. kukkiri checks the original (its size and samples from across
the file) and refuses any other file, even another copy of the same film from a different source, cut or encode.

## Not supported yet

`restore --patch` refuses, with a message, together with these options: restoring in part (`--start` /
`--duration`), VR (`--vr`), full frame (`--full-frame`), splitting across GPUs (`--gpus`) and downscaling
(`--max-1080p`).

Some videos cannot have a patch. They are restored as usual, without one, and a warning says why:

- an odd width or height
- cut without re-encoding (it starts with frames it does not show)
- a format that is converted before it is restored (wmv, avi, ts and some others)
- restored at a smaller size than its own (above 1080p on a GPU under 8 GB)

## Versions

This fork reads upstream version 1 patches and writes version 2 patches to preserve its timing metadata. Upstream kukkiri and kukkiri-apply may not read this fork’s version 2 patches. A patch made by a newer format may ask you to update before applying it.
