# Weights

The kiyo weights are licensed under the same terms as the code (GPL-3.0-only with the NVIDIA exception in
`LICENSE-EXCEPTION.md`); the kiyo-ltx weights are under the LTX-2.x Community License ([kiyo-ltx](kiyo-ltx.md#licence)).
They are published at [treehog/kukkiri](https://huggingface.co/treehog/kukkiri) on Hugging Face, one folder per version.

The first restore downloads them: the detector (RF-DETR seg-medium, 141 MB, plus its 65 MB ONNX export) and the
restorer (BasicVSR++, 39 MB) as safetensors, and a second detector for restoring (141 MB plus its 65 MB ONNX, in
`restore/`; the first one does the input check and add-mosaic), checked against the SHA-256 in `kukkiri/weights.py`. They go to a per-user folder
(`~/.cache/kukkiri/weights/<version>` on macOS), or to the folder in `KUKKIRI_WEIGHTS` or `--weights`. To fetch them
ahead of time:

```
kukkiri download-weights [folder]
```

Files that kiyo-ltx versions have in common are kept once, in `shared/` next to the version folders.

## The restore detector

Every model that restores with a detector of its own (kiyo-v4 and kiyo-ltx) uses the same one, picked with `--detector`
or `KUKKIRI_DETECTOR`:

- `v2` (the default): finds small mosaics and anime mosaics much more often. It is kept once, in
  `detectors/detector-v2/` next to the version folders, for every model: an existing install downloads it once
  (about 206 MB), and nothing else.
- `v1`: the detector each model shipped with, in its `restore/` folder. An install that already has it downloads nothing
  for it; a fresh install that picks `v1` downloads it (about 206 MB).

A restore detector of your own in a model's `restore/` folder (a trained `detector.pth`, or a `detector.safetensors`
other than the published one) is used instead, whichever detector is picked, and the log says so.
With `v1` picked, `kukkiri download-weights` replaces such a file with the published one, as it always has.

The MLX components and model weights are downloaded on first use and cached in the weights folder.
