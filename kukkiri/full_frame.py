from __future__ import annotations

from kukkiri.geometry import CLIP, LEAD, SEAM, seam_weights

SIDE = 32


def _restore_clip(ltx, clip, lead=None):
    import torch
    import torch.nn.functional as F

    h, w = clip.shape[1:3]
    x = F.pad(clip.permute(0, 3, 1, 2).float(), (0, -w % SIDE, 0, -h % SIDE), mode="replicate")
    try:
        if lead is not None:
            lead = F.pad(lead.permute(0, 3, 1, 2).float(), (0, -w % SIDE, 0, -h % SIDE), mode="replicate")
            lead = lead.permute(0, 2, 3, 1).to(torch.uint8)
        out = ltx.restore_canvas(x.permute(0, 2, 3, 1).to(torch.uint8), lead)
    except torch.OutOfMemoryError as e:
        raise MemoryError(f"not enough GPU memory to restore the full frame at {w}x{h}: use a smaller video (or "
                          "--max-1080p above 1080p), or restore without --full-frame") from e
    return out[:, :h, :w]


def restore(frames, ltx, sink, checkpoint=None) -> int:
    import torch

    held, tail, lead = [], None, None
    start = 0
    resumed = checkpoint.start if checkpoint else 0

    def emit(clip, last: bool):
        nonlocal tail, lead, start
        sp = list(range(len(clip)))
        w = seam_weights(sp, tail is not None, not last)
        n = len(clip) if last else len(clip) - SEAM
        if start + len(clip) <= resumed:
            for i in range(n):
                frames.release(start + i)
            start += n
            return clip[n:]
        if checkpoint:
            def compute():
                return _restore_clip(ltx, torch.stack(clip), lead)

            raw = checkpoint.restore(0, start, start + len(clip) - 1, tuple(clip[0].shape), compute)
        else:
            raw = _restore_clip(ltx, torch.stack(clip), lead)
        y = torch.from_numpy(raw).to(clip[0].device).float()
        del raw
        lead = None if last else (y[n:n + LEAD] + 0.5).clamp(0, 255).to(torch.uint8)
        y *= torch.tensor([w[i] for i in sp], device=y.device).view(-1, 1, 1, 1)
        if tail is not None:
            y[:SEAM] += tail
        tail = None if last else y[n:].clone()
        done = (y[:n] + 0.5).clamp(0, 255).to(torch.uint8)
        for i in range(n):
            if start + i >= resumed:
                sink(start + i, done[i])
            frames.release(start + i)
        start += n
        return clip[n:]

    for batch in frames.iter_batches():
        held += batch
        while len(held) > CLIP:
            rest = held[CLIP:]
            held = emit(held[:CLIP], False) + rest
    if held:
        emit(held, True)
    return start
