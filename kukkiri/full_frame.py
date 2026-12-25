from __future__ import annotations

from kukkiri.geometry import CLIP, LEAD, SEAM, seam_weights

SIDE = 32


def _pad(x):
    import torch

    h, w = x.shape[1:3]
    if h % SIDE:
        x = torch.cat([x, x[:, -1:].expand(-1, -h % SIDE, -1, -1)], 1)
    if w % SIDE:
        x = torch.cat([x, x[:, :, -1:].expand(-1, -1, -w % SIDE, -1)], 2)
    return x


def _restore_clip(ltx, clip, lead, hw):
    import torch

    h, w = hw
    try:
        out = ltx.restore_canvas(clip, None if lead is None else _pad(lead))
    except torch.OutOfMemoryError as e:
        raise MemoryError(f"not enough GPU memory to restore the full frame at {w}x{h}: use a smaller video (or "
                          "--max-1080p above 1080p), or restore without --full-frame") from e
    return out[:, :h, :w]


def restore(frames, ltx, sink, checkpoint=None) -> int:
    import torch

    held, tail, lead = [], None, None
    start = 0
    resumed = checkpoint.start if checkpoint else 0

    def emit(last: bool):
        nonlocal tail, lead, start
        size = min(len(held), CLIP)
        sp = list(range(size))
        w = seam_weights(sp, tail is not None, not last)
        n = size if last else size - SEAM
        if start + size <= resumed:
            del held[:n]
            for i in range(n):
                frames.release(start + i)
            start += n
            return
        shape, device = tuple(held[0].shape), held[0].device
        x = _pad(torch.stack(held[:size])).cpu()
        del held[:n]
        for i in range(n):
            frames.release(start + i)

        def compute():
            return _restore_clip(ltx, x, lead, shape[:2])

        raw = checkpoint.restore(0, start, start + size - 1, shape, compute) if checkpoint else compute()
        y = torch.from_numpy(raw).to(device)
        lead = None if last else y[n:n + LEAD].clone()

        def weighted(part, idx):
            return part.float() * torch.tensor([w[i] for i in idx], device=y.device).view(-1, 1, 1, 1)

        if tail is not None:
            y[:SEAM] = (weighted(y[:SEAM], sp[:SEAM]) + tail + 0.5).clamp(0, 255).to(torch.uint8)
        tail = None if last else weighted(y[n:], sp[n:])
        for i in range(n):
            if start + i >= resumed:
                sink(start + i, y[i])
        start += n

    for batch in frames.iter_batches():
        held += batch
        while len(held) > CLIP:
            emit(False)
    if held:
        emit(True)
    return start
