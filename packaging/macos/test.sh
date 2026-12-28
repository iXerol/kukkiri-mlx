#!/bin/bash
set -euo pipefail

pytest_args=(
  tests/test_mac_worker.py
  tests/test_mac_bootstrap.py
  tests/test_runtime_package.py
  tests/test_restore_integrity.py::test_initial_check_only_sees_keyframes_in_requested_section
  tests/test_restore_integrity.py::test_explicit_skip_bypasses_section_check
  tests/test_{when_done,update_check,queue_order,weights_folder,profiles,setup_options}.py
  tests/test_{apple_backend,mac_ltx_gate,ltx_mlx,ltx_shared_base,limits_budget,vr,sw_video,weights_root}.py
  tests/test_mux.py::test_mac_mux_worker_can_report_large_errors_before_reading_input
  tests/test_failures.py::test_health_lines_are_never_read_as_progress
  tests/test_amd.py::test_the_apps_amd_meter_reads_the_largest_card
)
if ! ffmpeg -v error -f lavfi -i color=size=64x64:rate=30:duration=0.1 \
  -c:v h264_videotoolbox -f null -; then
  echo "VideoToolbox encoding is unavailable; skipping its round-trip test on this runner."
  pytest_args+=(-k 'not test_read_and_write_keep_the_stored_colours')
fi
"${TEST_PYTHON:-.venv/bin/python}" -m pytest -q "${pytest_args[@]}"
xcrun swiftc -swift-version 6 -target arm64-apple-macosx14.0 \
  packaging/macos/Native/Models/*.swift packaging/macos/Native/Services/*.swift packaging/macos/NativeTests.swift \
  -o "$RUNNER_TEMP/NativeTests"
"$RUNNER_TEMP/NativeTests"
bash -n packaging/macos/sign-release.sh
bash -n packaging/macos/smoke.sh
