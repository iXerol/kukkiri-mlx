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

During a run, GUI **Watch** uses the growing `.part` file. The optional CLI flag `--live FOLDER` publishes a separate HLS stream for one input at `FOLDER/index.m3u8`. Neither playback path is the checkpoint store.

## Frame rate and stream timing

| Setting | Output cadence |
| --- | --- |
| kiyo-v4 default | Detected source rate |
| kiyo-ltx default | Detected source rate capped at 30 fps. An evenly spaced 59.94 fps input can be sampled at 29.97 fps. |
| kiyo-ltx with `--keep-fps` or the matching app checkbox | Detected source rate without the 30 fps cap |

The rate reported in the container can disagree with the timing of its pictures. Rate selection considers frame counts, stream duration and packet timestamps. For variable frame rate input, presentation timestamps determine which pictures appear on the constant-rate output grid. A picture may appear more than once or be skipped. Keeping the source rate in this mode preserves the detected cadence and playback timing on that grid.

Final muxing uses the video time origin to align copied audio and supported subtitles. When a compatibility conversion shifts both audio and video, for example when it normalizes a transport stream timestamp discontinuity, the corrected timeline is used. Audio may need conversion during compatibility preparation if its codec cannot be copied into the intermediate MP4.

## Checkpoint implementation

- [`resume.py`](../kukkiri/resume.py) validates the job identity and frame schedule, replays committed segments, and persists detections and unblended clip output. Each committed segment records its source-frame range and file checksums in `index.json`. An incomplete `pending/` directory is discarded on resume.
- [`remaster.py`](../kukkiri/remaster.py) selects the output cadence and coordinates decoding, tracking and checkpoint publication. On a decode failure the tracker publishes only through the point with all required restoration clips available. A shortened detection batch can be extended on a later run using its cached prefix.
- [`video_io.py`](../kukkiri/video_io.py) maps packet timestamps to output frames. Checkpoint timing includes the source rate, output rate, stride, source frame count and a digest of the frame repetition schedule. Segment ranges count restored source frames after sampling, while the encoder and patch writer use their mapping to the output grid.
- [`mux.py`](../kukkiri/mux.py) publishes the final output and saves playable partial video. [`split.py`](../kukkiri/split.py) manages the separate split-job state.

The [resume tests](../tests/test_resume.py) exercise checkpoint replay and decode interruption. The [restore integrity tests](../tests/test_restore_integrity.py) exercise source failures, timing and publication with generated media.
