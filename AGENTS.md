# Repository instructions

## Language and collaboration

- Write code, comments, documentation, commit messages and PR descriptions in English. Communicate with the user in Chinese unless they request another language.
- Use the GitHub CLI (`gh`) for GitHub operations. Get user authorization before creating a PR or issue, posting or replying to a PR or issue comment, or changing the state of a PR. Keep review findings concise and cite the relevant code.
- Keep commits scoped to one change that can be reviewed independently. Use `/tmp` for disposable demos and `~/Developer/Demos` for demos intended to be kept.

## Development and verification

- The Python package is in `kukkiri/` and the pytest suite is in `tests/`. CLI and Qt entry points are `kukkiri/cli.py` and `kukkiri/gui.py`. Install FFmpeg and ffprobe for video tests.
- Use a virtual environment. For an editable base install with the test runner, run `python -m pip install -e . pytest`. Follow the [MLX setup guide](docs/kiyo-ltx.md#apple-silicon-experimental) for Apple LTX. See the [Linux release workflow](.github/workflows/macos-release.yml) for packaging and the [macOS verification workflow](.github/workflows/macos-verify.yml) for the offscreen tests and app smoke checks.
- Run the tests that cover the affected path. For restore recovery and timing, start with `python -m pytest -q tests/test_resume.py tests/test_restore_integrity.py tests/test_frame_repeats.py`. Add `tests/test_mux.py`, `tests/test_subtitles.py`, `tests/test_patch.py` or `tests/test_watch_button.py` when changing those paths. Some tests require the platform's video encoder even when model inference is mocked.
- Before pushing code, verify that the affected module builds and that all relevant tests pass. For the Python package, use `python -m pip wheel --no-deps --wheel-dir /tmp/kukkiri-wheels .`. For app builds, follow the [macOS build instructions](README.md#build-a-local-mac-app). The user may explicitly authorize skipping this verification.
- See [Contributing](CONTRIBUTING.md) for licensing and attribution.

## Restore behavior

- Keep source preflight ffprobe-only. On an unrecoverable decode error, stop the restore and preserve existing output. Do not retry by transcoding the source to repair it. Planned format conversion for decoder compatibility is handled separately.
- On Apple Silicon, save only output that can be replayed from the checkpoint. A decode failure must not finalize active tracks as if they reached EOF. Keep the source-frame checkpoint indices, the output cadence, and the patch timeline consistent.
- Respect the selected frame rate policy. Use timestamps for variable frame rate sources and keep copied audio and subtitles aligned with the resulting video.
- Keep GUI Watch, the optional CLI HLS output, and final output publication distinct when changing muxing or file cleanup. See [Restore recovery and timing](docs/restore-recovery.md) for the file lifecycle and implementation details.
