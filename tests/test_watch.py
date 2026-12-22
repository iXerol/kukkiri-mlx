import shutil
import subprocess
import time

import pytest

from kukkiri.mux import LiveMuxer, partial_path
from kukkiri.watch import playable


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("codec,encoder", [("h264", "libx264"), ("hevc", "libx265")])
def test_direct_playback_before_and_after_more_frames_arrive(tmp_path, codec, encoder):
    src, dst = tmp_path / "src.mp4", tmp_path / "#clip 복원 café.mp4"
    ff = ["ffmpeg", "-nostdin", "-v", "error"]
    subprocess.run([*ff, "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=30",
                    "-f", "lavfi", "-i", "sine=d=30", "-c:a", "aac", str(src)], check=True)
    data = subprocess.check_output([*ff, "-i", str(src), "-an", "-c:v", encoder, "-bf", "0", "-f", codec, "-"])
    mux = LiveMuxer(src, dst, 25, 30, codec=codec)
    part = partial_path(dst)
    try:
        start = previous = 0
        for end in (len(data) // 3, 2 * len(data) // 3):
            mux.stdin.write(data[start:end])
            mux.stdin.flush()
            start = end
            deadline = time.monotonic() + 10
            while not playable(part) or part.stat().st_size <= previous:
                assert time.monotonic() < deadline
                time.sleep(0.05)
            previous = part.stat().st_size
            decoded = subprocess.check_output([*ff, "-i", str(part), "-map", "0:v:0", "-frames:v", "1",
                                               "-f", "rawvideo", "-pix_fmt", "gray", "-"])
            assert len(decoded) == 320 * 240
            assert not dst.exists() and not list(tmp_path.glob("*.m3u8"))
        mux.stdin.write(data[start:])
        mux.close()
    finally:
        mux.kill()
