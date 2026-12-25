"""Crash recovery for Apple restores. Only completed segment directories are authoritative."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from kukkiri.errors import Explained, FFmpegError
from kukkiri.split import _fsync, _identity, _lock, _unlock, _write_json, hide_work_path, job_dir

logger = logging.getLogger(__name__)


def resume_dir(dst: Path) -> Path:
    return dst.with_name(dst.name + ".kukkiri-resume")


def _model_files(weights, cfg):
    from kukkiri.weights import MLX_VAE, lora_path, ltx_paths, mlx_codec_dir, restore_detector_dir, restorer_weights

    detector = weights / "vr" if cfg.vr else restore_detector_dir(weights, cfg.version)
    # detector.pth is generated on first use when the safetensors source exists.
    names = ("detector.safetensors", "detector.json") if (detector / "detector.safetensors").is_file() else ("detector.pth",)
    paths = [restorer_weights(weights), *(detector / name for name in names)]
    if cfg.ltx:
        transformer, vae, prompt = ltx_paths(weights, cfg.version)
        paths.extend((transformer, prompt))
        paths.append(lora_path(weights, cfg.version))
        if cfg.ltx_backend == "mps":
            paths.append(vae)
        else:
            paths.extend(mlx_codec_dir(weights) / name for name in MLX_VAE)
    return {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths if p.is_file()}


@contextmanager
def session(dst, src, cfg, threshold, weights, patch, section, restart):
    root = resume_dir(dst)
    held = _lock(job_dir(dst))
    try:
        ident = _identity(src, cfg, threshold, weights, section)
        ident.update(format=1, models=_model_files(weights, cfg), patch=bool(patch), mtime_ns=src.stat().st_mtime_ns,
                     match_mean=os.getenv("KUKKIRI_MATCH_MEAN"))
        marker = root / "restore.json"
        if root.is_symlink() or (root.exists() and not marker.is_file() and any(root.iterdir())):
            raise Explained(f"Cannot use {root} for recovery. Move it aside first.")
        if marker.exists():
            if restart:
                shutil.rmtree(root)
            elif json.loads(marker.read_text()) != ident:
                raise Explained(f"Saved progress in {root} belongs to a different input or settings. "
                                "Use the same settings, choose another output, or use --restart to discard it.")
        root.mkdir(mode=0o700, exist_ok=True)
        hide_work_path(root)
        if not marker.exists():
            _write_json(marker, ident)
        checkpoint = Checkpoint(root)
        try:
            yield checkpoint
        except BaseException:
            if checkpoint.end or checkpoint.clips or any(root.glob("detect-*.npz")):
                logger.warning("Saved %d frames and recovery data in %s. Run again with the same input, output "
                               "and settings to resume.", checkpoint.end, root)
            else:
                shutil.rmtree(root, ignore_errors=True)
            raise
        else:
            shutil.rmtree(root, ignore_errors=True)
    finally:
        _unlock(job_dir(dst), held)


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.start = 0
        self.source_ends = None
        self.source_end = 0
        self.parts = []
        self.pending = root / "pending"
        if self.pending.exists():
            shutil.rmtree(self.pending)
        for part in sorted(root.glob("segment-*")):
            meta = json.loads((part / "index.json").read_text())
            if meta["start"] != self.start or meta["end"] <= self.start:
                raise Explained(f"Invalid segment order in {root}. Start over with --restart.")
            self.parts.append((part, meta))
            self.start = meta["end"]
            self.source_end = meta.get("source_end", self.start)
        self.end = self.start
        self.clips = {p: int(p.name.split("-")[1]) for p in root.glob("clip-*.npy")}
        self.prune()
        if self.start:
            logger.warning("Resuming after %d source frames from %s. Rebuilding the stream and tracks.", self.source_end, root)

    def check_timing(self, timing):
        path = self.root / "timing.json"
        if path.exists():
            if json.loads(path.read_text()) == timing:
                return
        elif not self.parts and not self.clips and not any(self.root.glob("detect-*.npz")):
            _write_json(path, timing)
            return
        raise Explained("Saved progress has missing or incompatible video timing. "
                        "Choose another output or use --restart to discard it.")

    def prune(self):
        for path, last in list(self.clips.items()):
            if last < self.end:
                path.unlink(missing_ok=True)
                del self.clips[path]

    def detect(self, fi, batch, cuts, detect):
        from kukkiri.detector import Detection

        path = self.root / f"detect-{fi}.npz"
        result = []
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                flags, rows = json.loads(data["meta"].item())
                if len(flags) != len(rows):
                    raise Explained("Frame batch changed. Start over with --restart.")
                # A decoder failure can end a batch early on either run.
                # Keep the saved prefix and only detect newly available frames.
                result = [[Detection(tuple(b), s, label, data[key] if key else None)
                           for b, s, label, key in row] for row in rows[:len(batch)]]
                if len(result) == len(batch):
                    return flags[:len(batch)], result
                cuts = flags + cuts[len(result):]
        if fi + len(result) < self.start:
            raise Explained("Missing saved detections. Start over with --restart.")
        result.extend(detect(batch[len(result):]))
        masks, rows = {}, []
        for dets in result:
            row = []
            for d in dets:
                key = None
                if d.mask is not None:
                    key = f"m{len(masks)}"
                    masks[key] = d.mask
                row.append((d.box, d.score, d.label, key))
            rows.append(row)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, meta=json.dumps([cuts, rows]), **masks)
        _fsync(tmp)
        tmp.replace(path)
        return cuts, result

    def restore(self, track, first, last, layout, compute):
        return self.restore_batch([(track, first, last, layout)], lambda missing: [compute()])[0]

    def restore_batch(self, clips, compute):
        """Run inference only for missing clips, preserving the caller's batch order."""
        outputs = [None] * len(clips)
        missing = []
        paths = []
        for i, (track, first, last, layout) in enumerate(clips):
            key = hashlib.sha256(repr(layout).encode()).hexdigest()
            path = self.root / f"clip-{last}-{track}-{first}-{key}.npy"
            if path.exists():
                outputs[i] = np.load(path, allow_pickle=False)
            elif first < self.start:
                raise Explained("Missing or incompatible overlap at the resume point. Start over with --restart.")
            else:
                missing.append(i)
                paths.append(path)
        if missing:
            for i, path, out in zip(missing, paths, compute(missing), strict=True):
                self._save_clip(path, clips[i][2], out)
                outputs[i] = out
        return outputs

    def _save_clip(self, path, last, out):
        # Keep the unblended model output until the entire overlap is committed.
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, out, allow_pickle=False)
        _fsync(tmp)
        tmp.replace(path)
        self.clips[path] = last


def _digest(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


class SegmentWriter:
    """Encode independent closed GOPs, then replay their Annex B bytes through LiveMuxer."""

    def __init__(self, checkpoint, stream, period, video, patch, failed):
        self.cp, self.stream, self.period = checkpoint, stream, period
        self.video, self.patch, self.failed = video, patch, failed
        self.writer = self.file = self.layer = None
        self.frames = checkpoint.start
        if patch:
            self.path = patch["path"]

    def replay(self):
        for part, meta in self.cp.parts:
            if "video" not in meta["files"]:
                raise Explained(f"Missing video in {part}. Start over with --restart.")
            for name, digest in meta["files"].items():
                if name not in ("video", "patch.mkv") or _digest(part / name) != digest:
                    raise Explained(f"Corrupt saved segment {part}. Start over with --restart.")
            if self.patch and "patch.mkv" not in meta["files"]:
                self.failed.append("no patch was saved for an earlier segment")
            self.send(part)

    def send(self, part):
        with (part / "video").open("rb") as f:
            shutil.copyfileobj(f, self.stream)
        self.stream.flush()

    def begin(self):
        from kukkiri.video_io_sw import FfmpegVideoWriter

        if self.writer is None:
            self.cp.pending.mkdir()
            self.file = (self.cp.pending / "video").open("wb")
            self.writer = FfmpegVideoWriter(**self.video, stream=self.file, idr_period=self.period)

    def write_layer(self, layer, times):
        from kukkiri.patch import PatchWriter

        if self.layer is None:
            self.layer = PatchWriter(**{**self.patch, "path": self.cp.pending / "patch.mkv"})
        self.layer.write(layer, times)

    def write_frame(self, frame, times):
        self.begin()
        for _ in range(times):
            self.writer.write(frame)
        self.frames += 1
        if self.writer.n >= self.period:
            self.commit()

    def commit(self):
        if self.writer is None:
            return
        cp = self.cp
        self.writer.close()
        self.file.close()
        if not (cp.pending / "video").stat().st_size:
            raise FFmpegError("The encoder produced an empty recovery segment")
        self.writer = self.file = None
        names = ["video"]
        if self.layer:
            try:
                self.layer.finish_encoding()
                self.layer._coded.replace(self.layer.path)
                names.append("patch.mkv")
            except (OSError, FFmpegError) as e:
                self.failed.append(str(e))
                self.layer.abort()
            self.layer = None
        for name in names:
            _fsync(cp.pending / name)
        meta = dict(start=cp.end, end=self.frames, files={name: _digest(cp.pending / name) for name in names})
        if cp.source_ends is not None:
            meta["source_end"] = cp.source_ends[self.frames - 1]
        _write_json(cp.pending / "index.json", meta)
        part = cp.root / f"segment-{cp.end:012d}"
        cp.pending.rename(part)
        cp.parts.append((part, meta))
        cp.end = self.frames
        cp.prune()
        self.send(part)

    def abort_layer(self):
        if self.layer:
            self.layer.abort()
            self.layer = None

    def abort(self):
        self.abort_layer()
        if self.writer:
            self.writer.abort()
        if self.file:
            self.file.close()

    def close(self, source_slots=None):
        from kukkiri.patch import mux_patch

        listing = self.cp.root / "patch.txt"
        listing.write_text("".join(f"file {part.name}/patch.mkv\n" for part, _ in self.cp.parts))
        mux_patch(self.path, self.patch["meta"], source_slots or self.frames, self.patch["ffmpeg"],
                  ["-f", "concat", "-safe", "1", "-i", str(listing)])
