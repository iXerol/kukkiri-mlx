# Restore recovery and timing

## Resume a restore on Apple Silicon

The CLI and app checkpoint Apple Silicon restores with kiyo-v4 (MPS) and kiyo-ltx (MLX). Start the same job again with the same source, destination, model and restore settings. For a clip selected with `--start` or `--duration`, use the same selection.

```sh
kukkiri restore input.mp4 -o restored.mp4 --model kiyo-v4
```

Keep `restored.mp4.kukkiri-resume/` beside the destination. The checkpoint normally commits a segment about every two seconds of output, with matching patch segments when a patch is requested. The next run reads the source again to rebuild tracking and replays completed video segments from this directory. It reuses detections and cached model output for overlap blending and LTX temporal conditioning. A resume may still take time to reach that point. The directory can contain source-derived data and use additional disk space.

Successful completion removes the recovery directory. To start over, add `--restart` in the CLI. To keep existing recovery data while starting a separate restore, choose a different output path. The NVIDIA split mode has its own recovery state and also accepts `--restart`.

## When the source fails during a restore

Source preflight uses ffprobe. It checks container and stream information without validating every decoded picture. Decoder compatibility conversion, when needed, is prepared separately.

An unrecoverable decode error stops the current restore without a repair transcode or automatic retry. If the muxer has written usable video, kukkiri preserves it as `restored.unfinished.mp4`, adding a number if that name exists. If the move fails, look for `restored.mp4.part`. An error before video is written may leave no playable file.

During checkpointed restores, the playable prefix can end before the last decoded picture. An active track can still need later pictures to finish stitching its clips together. The next run can reuse completed segments if the same source becomes readable. A permanently damaged source can fail again, and a changed source can be rejected by checkpoint validation. The unfinished MP4 is for playback. Keep the recovery directory to resume.

During a run, GUI **Watch** opens the growing fragmented MP4 through a temporary `.mp4` link once the first complete fragment is available. It uses the system's default MP4 player and offers **Open with…** in the Watch menu. The native macOS app also allows a player to be selected in Settings for previews and completed videos. If playback stops at the current end, click **Watch** again. After a successful restore, the GUI removes its temporary Watch files. An open Watch stream can stop at that point, and the completed video is available at the output path. The optional CLI flag `--live FOLDER` publishes a separate HLS stream for one input at `FOLDER/index.m3u8`. Neither playback path is the checkpoint store.

On macOS, Finder hides the recovery, split-job and mux directories and their locks on volumes that support hidden file flags. Use Command–Shift–Period to show them. The growing `.part` file stays visible.

The `.kukkiri-watch` marker identifies the attempt that owns a growing file. On macOS it lives under `~/Library/Application Support/Kukkiri MLX/Watch/` and is keyed by the output path. Other platforms store it beside the growing file. Cleanup checks it while holding the output lock so an older GUI cannot remove a newer attempt's file. A normal GUI cleanup removes the marker. If the app is terminated before cleanup, the marker may remain and is replaced when a later attempt starts.

## Frame rate and stream timing

| Setting | Output cadence |
| --- | --- |
| kiyo-v4 default | Source presentation timing |
| kiyo-ltx default | Source timing up to 30 fps. Faster sources use a 30 fps grid. |
| kiyo-ltx with `--keep-fps` or the matching app checkbox | Source presentation timing, including variable frame rates |

For constant frame rate video, a standard rate such as 29.97 can be used when it matches the observed grid within timestamp rounding error. For variable frame rate video, each picture keeps its presentation timestamp relative to the first visible picture, including the duration of the final picture. MP4 preserves the source timestamp resolution. FFmpeg's Matroska muxer rounds timestamps to milliseconds.

To detect bursts above the cap, kukkiri compares elapsed time across consecutive intervals with the time those intervals would take at 30 fps. It allows less than one clock tick of rounding error, up to one millisecond. This keeps alternating 33 and 34 ms intervals intact while detecting sustained 33 ms intervals.

When a source exceeds the cap, kukkiri rounds each picture's presentation time down to its position on the 30 fps grid. If several pictures fall into one slot, the last one wins. Empty slots hold the preceding selected picture. For example, a 60 fps opening followed by a 20 fps section keeps both original cadences with `--keep-fps`, while the capped output uses a 30 fps grid across the video.

The decoder still reads the source stream to check for errors. Only selected pictures enter detection and restoration. A picture held across several output slots is processed once. Checkpoints count selected pictures and record the corresponding source position. Patches retain the full selection schedule, including skipped pictures, so replay uses the same originals.

Missing PTS trigger a constant-rate fallback based on available metadata, since the missing pictures cannot reliably be placed in presentation order. Duplicate PTS are spaced by one source clock tick to keep the picture order. Patches carry the VFR timing in their metadata so applying one to the original uses the same presentation times.

Final muxing uses the video time origin to align copied audio and supported subtitles. When a compatibility conversion shifts both audio and video, for example when it normalizes a transport stream timestamp discontinuity, the corrected timeline is used. Audio may need conversion during compatibility preparation if its codec cannot be copied into the intermediate MP4.

## Checkpoint implementation

- [`resume.py`](../kukkiri/resume.py) validates the job identity and frame schedule, replays committed segments, and persists detections and unblended clip output. Each committed segment records its source-frame range and file checksums in `index.json`. An incomplete `pending/` directory is discarded on resume.
- [`remaster.py`](../kukkiri/remaster.py) selects the output cadence and coordinates decoding, tracking and checkpoint publication. On a decode failure the tracker publishes only through the point with all required restoration clips available. A shortened detection batch can be extended on a later run using its cached prefix.
- [`video_io.py`](../kukkiri/video_io.py) maps packet timestamps to output frames. Checkpoint timing includes the source rate, output rate, stride, source frame count and a digest of the frame repetition schedule. Segment ranges count restored source frames after sampling, while the encoder and patch writer use their mapping to the output grid.
- [`mux.py`](../kukkiri/mux.py) publishes the final output and saves playable partial video. [`split.py`](../kukkiri/split.py) manages the separate split-job state.

The [resume tests](../tests/test_resume.py) exercise checkpoint replay and decode interruption. The [restore integrity tests](../tests/test_restore_integrity.py) exercise source failures, timing and publication with generated media.
