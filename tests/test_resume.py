import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kukkiri import remaster, resume, video_io_sw
from kukkiri.detector import Detection
from kukkiri.errors import Explained, SourceDecodeError
from kukkiri.patch import read_patch
from kukkiri.video_io import packet_times, probe


def test_guard_and_cleanup(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out.mp4"
    src.write_bytes(b"original")
    args = dst, src, remaster.RemasterConfig(ltx=True), None, tmp_path, False, None
    with pytest.raises(KeyboardInterrupt), resume.session(*args, False) as cp:
        cp.restore(1, 0, 3, (), lambda: np.zeros(4, np.uint8))
        cp.pending.mkdir()
        (cp.pending / "video").write_bytes(b"torn")
        raise KeyboardInterrupt
    src.write_bytes(b"different")
    with pytest.raises(Explained, match="different"), resume.session(*args, False):
        pytest.fail()
    with resume.session(*args, True) as cp:
        assert cp.start == 0 and not cp.pending.exists()
    assert not resume.resume_dir(dst).exists()


class Detector:
    trt = False
    count = 0

    def detect_frames(self, batch, batch_size):
        result = []
        for _ in batch:
            x = 15 + self.count // 5
            result.append([Detection((x, 12, x + 32, 44), 0.99, 0, np.ones((32, 32), bool))])
            self.count += 1
        return result


class Model:
    canvas = 64

    def __init__(self):
        self.calls = []

    def warm(self, n):
        pass

    def restore_clip(self, tr, sp, cc, lead=None):
        self.calls.append((sp[0], None if lead is None else lead.clone()))
        return np.full(cc.crops.shape, 100 + sp[0] // 3, np.uint8)


class V4Model:
    def __init__(self):
        self.calls = []

    def warm(self, n):
        pass

    def restore_canvases(self, crops):
        self.calls.extend(len(clip) for clip in crops)
        return [np.full(clip.shape, 100, np.uint8) for clip in crops]


@pytest.mark.parametrize("ltx", [False, True], ids=["v4", "ltx"])
@pytest.mark.parametrize("decode_stop", [None, 144, 147], ids=["writer", "decode", "short-batch"])
def test_resume_stream_and_patch(tmp_path, monkeypatch, ltx, decode_stop):
    src, dst, patch = tmp_path / "src.mp4", tmp_path / "out.mp4", tmp_path / "out.patch.mkv"
    rate = 60 if ltx and not decode_stop else 30
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"color=s=256x192:r={rate}:d=10",
                    "-f", "lavfi", "-i", "sine=d=10", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    monkeypatch.setenv("KUKKIRI_DEVICE", "mps")
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "1")
    monkeypatch.setattr(remaster, "_USER_ENV", None)
    monkeypatch.setattr(remaster.limits, "configure_apple", lambda *a: None)
    model, detector = Model() if ltx else V4Model(), Detector()
    restorer = SimpleNamespace(warm=model.warm, ltx=model, ltx_min_size=0) if ltx else model
    monkeypatch.setattr(remaster, "_load_models", lambda *args: (detector, restorer))
    cfg = remaster.RemasterConfig(ltx=ltx, codec="hevc", version="ltx-v1.2" if ltx else "v4")
    original = resume.SegmentWriter.write_frame

    def interrupt(self, frame, times):
        original(self, frame, times)
        if self.frames == 137:
            raise RuntimeError("simulated interruption")

    batches = video_io_sw.FfmpegFrameStore._batches

    def fail_decode(self):
        remaining = decode_stop
        for batch in batches(self):
            yield batch[:remaining]
            remaining -= len(batch)
            if remaining <= 0:
                raise SourceDecodeError("simulated interruption")

    with monkeypatch.context() as fault:
        if decode_stop:
            fault.setattr(video_io_sw.FfmpegFrameStore, "_batches", fail_decode)
        else:
            fault.setattr(resume.SegmentWriter, "write_frame", interrupt)
        with pytest.raises(SourceDecodeError if decode_stop else RuntimeError, match="simulated interruption"):
            remaster.remaster(src, dst, tmp_path, config=cfg, patch=patch)
    cp = resume.Checkpoint(resume.resume_dir(dst))
    # A continuing track has only one confirmed 96-frame clip with a 12-frame overlap.
    assert cp.start == (84 if decode_stop else 120) and len(cp.parts) == 2
    assert cp.source_end == cp.start * (rate // 30)
    assert cp.clips and all(last >= cp.start for last in cp.clips.values())
    if decode_stop:
        assert detector.count == decode_stop and len(model.calls) == 1
        assert len(packet_times(tmp_path / "out.unfinished.mp4")) == cp.start
    with pytest.raises(Explained, match="different"):
        other = remaster.RemasterConfig(ltx=not ltx, codec="hevc", version="v4" if ltx else "ltx-v1.2")
        remaster.remaster(src, dst, tmp_path, config=other, patch=patch)
    result = remaster.remaster(src, dst, tmp_path, config=cfg, patch=patch)
    assert result.frames == 300 and probe(dst)["nb_frames"] == 300
    assert detector.count == 300
    if ltx:
        assert [i for i, _ in model.calls] == [0, 84, 168, 252]
    else:
        assert model.calls == [96, 96, 96, 48]
    meta, output_frames = read_patch(patch)
    assert output_frames == 300 and meta["frames"] == rate * 10
    assert not resume.resume_dir(dst).exists()
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(dst), "-map", "0:a", "-map", "0:v",
                    "-f", "null", "-"], check=True)


def test_shorter_decode_keeps_cached_detections_for_later_resume(tmp_path):
    cp = resume.Checkpoint(tmp_path)
    detector = Detector()
    cuts = [False, True, False, True]

    def detect(images):
        return detector.detect_frames(images, 32)

    cp.detect(0, range(4), cuts, detect)
    cp.start = 4
    for n in (2, 6):
        flags, rows = cp.detect(0, range(n), [False] * n, detect)
        assert flags == (cuts + [False, False])[:n]
        assert len(rows) == n and detector.count == max(4, n)


def test_full_frame_model_failure_preserves_lead_and_blend(tmp_path):
    from kukkiri.full_frame import restore

    inputs = [torch.full((16, 16, 3), i % 200, dtype=torch.uint8) for i in range(300)]
    frames = SimpleNamespace(iter_batches=lambda: iter([inputs]), release=lambda i: None)
    leads = []

    def infer(x, lead):
        leads.append(lead)
        if len(leads) == 3:
            raise RuntimeError("GPU interruption")
        return (x.numpy() + (int(x[0, 0, 0, 0]) // 4))

    model = SimpleNamespace(restore_canvas=infer)
    cp = resume.Checkpoint(tmp_path)
    out = []

    def write(i, f):
        out.append(f)
        if i == 119:
            cp.end = 120
            cp.prune()

    with pytest.raises(RuntimeError, match="GPU interruption"):
        restore(frames, model, write, cp)
    cp = resume.Checkpoint(tmp_path)
    cp.start = cp.end = 120
    del out[120:]
    restore(frames, model, write, cp)
    assert torch.equal(leads[2], leads[3])
    reference = []
    restore(frames, model, lambda i, f: reference.append(f))
    assert torch.equal(torch.stack(out), torch.stack(reference))


def test_partial_batch_reuses_cached_crops_in_order(tmp_path):
    cp = resume.Checkpoint(tmp_path)
    clips = [(track, 0, 95, ("small",)) for track in range(4)]
    for i in (0, 2):
        cp.restore(*clips[i], lambda: np.array([i], dtype=np.uint8))

    def compute(indices):
        assert indices == [1, 3]
        return [np.array([i], dtype=np.uint8) for i in indices]

    outputs = resume.Checkpoint(tmp_path).restore_batch(clips, compute)
    assert [out.item() for out in outputs] == list(range(4))
    resume.Checkpoint(tmp_path).restore_batch(clips, lambda _: pytest.fail("repeated inference"))


def test_recovery_checks_the_entire_frame_schedule_before_replay(tmp_path):
    cp = resume.Checkpoint(tmp_path)
    timing = dict(source_fps=62.5, fps=30, stride=2, frames=500, repeats="original")
    cp.check_timing(timing)
    cp.check_timing(timing)
    for change in (dict(fps=31.25), dict(stride=3), dict(repeats="different")):
        with pytest.raises(Explained, match="incompatible video timing"):
            cp.check_timing({**timing, **change})
    (tmp_path / "timing.json").unlink()
    cp.restore(1, 0, 3, (), lambda: np.zeros(4, np.uint8))
    with pytest.raises(Explained, match="missing"):
        cp.check_timing(timing)
    assert cp.clips
