# Restore benchmark

The upstream repository currently documents example restore times, but has no standalone benchmark runner or machine-readable result format. This runner measures the real CLI end to end and records the input, model, backend, hardware, revision, command, frame rate and per-run elapsed time.

Use the same input file, checkout, weights, model and options when comparing changes. Each run launches a fresh process and includes model loading. The optional first run is discarded to warm filesystem and OS caches. Results go to standard output unless `--output` is provided.

```sh
python benchmarks/restore.py sample.mp4 --model kiyo-v4 --warmup 1 --repeat 3 --output results/mps-v4.json
python benchmarks/restore.py sample.mp4 --model kiyo-ltx-v1.2 --gpu-memory 16 --warmup 1 --repeat 3 --output results/mlx-ltx-16g.json
```

Compare the JSON files with a diff. The script checks the output frame count for every run and fails if restore fails or frames are missing. Outputs are stored in a temporary directory and removed after measurement. Benchmark only footage you are authorized to process. Avoid committing private or copyrighted source footage with results.

## Checking that an optimization did not change the output

For most optimization changes the thing you actually want to know is "did it get faster *and produce the same pixels*?" The runner supports that, with one caveat: **it checks numerical equivalence against a baseline, not perceptual quality.** It cannot tell whether the restoration is any *good* — only whether it is *identical (or close) to a reference you produced earlier*. A wrong reference, or the model itself inventing detail, passes unchanged.

```sh
# On the "before" commit, produce a baseline (also measures it):
python benchmarks/restore.py sample.mp4 --model kiyo-ltx-v1.2 --gpu-memory 16 \
    --save-reference results/baseline-ltx.mp4 --output results/before.json

# On the "after" commit, compare against that baseline:
python benchmarks/restore.py sample.mp4 --model kiyo-ltx-v1.2 --gpu-memory 16 \
    --reference results/baseline-ltx.mp4 --output results/after.json
```

Comparison is over decoded pixels (never the container bytes, which embed timestamps and muxer metadata and always differ). Each run records `content_sha256`, and when `--reference` is given also `identical`, `max_abs_diff` and `psnr`.

- `--max-diff 0` (the default) requires **bit-identical** output. Use this for changes that should be exactly output-preserving (for example the MLX prompt-projection cache, which reuses the same projection). This fails on any floating-point reordering, so it is only reliable on the same machine and backend.
- `--max-diff N` tolerates up to `N` per-pixel difference. Use a small value (e.g. `1` or `2`) for batching/fusion changes that change the order of floating-point reductions, or for cross-backend comparisons, which are never bit-identical.

The `--reference` and `--save-reference` options may be combined: `--reference` compares against a baseline while `--save-reference` copies the first measured run's output to a stable path for later use.

## Notes

- `--extra` forwards everything after it to `kukkiri restore`, so it must be the **last** argument. `-o/--output`, `--reference`, `--save-reference` and `--max-diff` placed after it are treated as kukkiri options and are rejected.
- kukkiri's own progress output is captured; its `health:` lines (memory and the per-clip LTX timing) are reprinted, and each run records an `ltx` block (`clips`, `seconds_each`, `slowest_seconds`) when present. Full stderr is shown only if a run fails.
- The MLX prompt-projection cache only pays off within a single process across multiple clips, so to benchmark it use a video with **several mosaics**, not a single-mosaic clip. On a single clip it saves nothing in the run and the end-to-end timing is dominated by model loading either way.
