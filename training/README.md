# Training a restoration LoRA

kukkiri restores with a base video model plus a restoration LoRA (kiyo-ltx: Lightricks' LTX-2.5 and its LoRA). The
scripts here train a LoRA of your own on clip pairs you made, and `kukkiri restore --model <folder>` restores with it.
Each base model's code has its own folder; the pairs and the validation are shared:

| folder | base model | |
|---|---|---|
| [`ltx2/`](ltx2/README.md) | Lightricks' LTX-2 code (LTX-2.5) | kiyo-ltx LoRAs: install, config, training, export |

`pairs.py` reads a folder of pairs, and `validate.py` scores a LoRA on validation pairs with kukkiri (a model folder's
`train.py` runs it as it trains). **Tests** run in a model folder's trainer environment (plus `pytest`), on the CPU:
`python -m pytest training`.

## Validation

`validation: pairs` is a fixed folder of held-out pairs, so that runs can be compared. Before training and at every
`pairs_every` steps kukkiri's own restorer restores each pair's input with the LoRA and the result is
scored against the target. Leave it empty to skip scoring; a validation file that is also in the training data is
reported at the start. `validation: clips` are whole videos that `kukkiri restore` runs on every `clips_every` steps.
While kukkiri restores, the training model waits in system memory, so one GPU does both. Scores are a guide: compare the
videos, on more than one clip. Later checkpoints are not always better.

## The training data

A training example is a **pair** of short clips showing the same frames: the **target**, clean, and the **input**,
the same pictures with a mosaic over the area to restore. The model is given the input and learns to draw the target.
For an adapter that works in kukkiri, a pair has to look like what the model sees when it restores, which this section
spells out for kiyo-ltx (other model folders say where theirs differ).

### One pair

| | |
|---|---|
| files | two video files, e.g. `<clip>_clean.mp4` (target) and `<clip>_mosaic.mp4` (input); H.264 at high quality (crf 10 or so) is fine |
| frames | **49**, the same moments frame for frame in both. Longer files are fine: their first 49 frames are used |
| size | **512 x 512** pixels, the canvas kiyo-ltx restores on |
| frame rate | the source's, up to 30 fps; from faster sources take every second (third, ...) frame, as kiyo-ltx does when it restores them. The files can be written as 30 fps whatever the real rate |
| picture | the same **window** of the source in both files (below) |
| difference | only the mosaic, and what a video encode does to it (below) |

**The window.** Start from the full picture of the source video, not a crop, because the window and the mosaic are
both measured against it. kiyo-ltx restores each clip in one fixed window:

1. take the box around the mosaic in every one of the clip's frames, and the box around all of those
2. make it square on its longer side, and add a margin of two mosaic blocks on every side (a block being 1/36 of the
   picture height: 30 pixels at 1080p, so 60 pixels of margin)
3. keep it inside the picture by moving it, not shrinking it; a window larger than the picture is cut to the picture
4. scale it so that its longer side is 512 pixels (area averaging when shrinking, bicubic when enlarging); if it is
   not square after step 3, centre it on the canvas and fill the rest by repeating the edge pixels

The window stays fixed for the whole clip, and both clips of a pair use the same one.

**The mosaic** of the input should look like a released video's:

- square blocks, each one flat colour (the mean of the pixels it covers), on a grid **fixed to the picture**: the grid
  starts at the picture's top-left corner and stays in place as the subject moves; only which blocks are filled changes
- block size about **1/36 of the picture height**, varied between clips (suggested: 0.6x to 1.8x of that)
- covering the area and a little around it, in whole blocks, in **every** frame of the clip
- applied to the source picture at its own resolution, **before** the window is cut and scaled
- for most clips, a video encode of the mosaicked picture at an everyday quality (suggested: H.264 at crf 18 to 30)
  before scaling, as released videos are compressed after the mosaic is added

The target is the clean source in the same window.

kukkiri restores areas of at least about 9 % of the picture height with kiyo-ltx (`--ltx-min-size`) and smaller ones
with kiyo, so pairs should have mosaics of at least that size.

### The list

One jsonl file names the pairs, one line each, with absolute paths:

```
{"video": "/path/to/set1/media/clip_001_clean.mp4", "reference_video": "/path/to/set1/media/clip_001_mosaic.mp4", "caption": "restore"}
```

| field | |
|---|---|
| `video` | the target clip (clean) |
| `reference_video` | the input clip (mosaicked), which the model sees next to the target |
| `caption` | always `restore`, the prompt kiyo-ltx runs with |

A layout that works (the names are up to you, as long as every clip's name is its own):

```
/path/to/set1/
├── media/
│   ├── clip_001_clean.mp4     target
│   ├── clip_001_mosaic.mp4    input
│   ├── clip_002_clean.mp4
│   ├── clip_002_mosaic.mp4
│   └── ...
└── train.jsonl
```

If the folder has no jsonl file, every `<name>_clean` video with a `<name>_mosaic` video next to it is a pair.
Paths in the list may be relative to the folder.

### What a good set looks like

- **Many different videos** rather than many clips of a few, with varied lighting, camera distances and picture
  quality. Spread the clips across the videos, well apart in time, and avoid near-duplicates.
- **Content like what you want restored**: the adapter gets better at what it sees, so keep some variety even when
  training for one kind.
- **Sharp, clean sources**, 1080p or more. The target is what the model learns to draw: blurry, heavily compressed or
  upscaled videos teach it blur.
- **Exactly aligned pairs.** A target and input that are shifted against each other, even by one frame or a few
  pixels, teach the model to blur. Making both from the same decoded frames avoids it.
- **One shot per clip**, with the area in view throughout and nothing else covering most of it: the model learns to
  draw whatever the target shows under the mosaic.
- **Uncensored sources only**, and keep the videos you will test with out of the training set.
