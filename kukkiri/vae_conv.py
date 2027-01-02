from __future__ import annotations

import torch

CHUNK_BYTES = 64 << 20


def _chunk_frames(c: int, k: int, h: int, w: int, tk: int) -> int:
    per_in, per_out = c * (h + 2) * (w + 2), k * h * w
    return max(0, (CHUNK_BYTES // 2 - (tk - 1) * per_in) // (per_in + per_out))


@torch.library.custom_op("kukkiri::causal_conv3d_fp16", mutates_args=())
def causal_conv3d_fp16(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, front: int, back: int) -> torch.Tensor:
    import comfy_kitchen

    n, c, d, h, w = x.shape
    k, tk = weight.shape[0], weight.shape[2]
    frames = front + d + back - (tk - 1)
    per_in, per_out = c * (h + 2) * (w + 2), k * h * w
    elems = CHUNK_BYTES // 2
    step = min(frames, _chunk_frames(c, k, h, w, tk)) if n == 1 else 0
    if step < 1:
        step = 1 if n == 1 else frames
        elems = n * ((step + tk - 1) * per_in + step * per_out)
    used = n * (step + tk - 1) * per_in
    out = torch.empty((n, k, frames, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    flat = torch.empty(elems, dtype=torch.float16, device=x.device)
    buf = flat[:used].view(n, step + tk - 1, h + 2, w + 2, c).permute(0, 4, 1, 2, 3)
    part = flat[used : used + n * step * per_out].view(n, step, h, w, k).permute(0, 4, 1, 2, 3)
    buf.zero_()
    inner = buf[:, :, :, 1:-1, 1:-1]
    count = -(-frames // step)
    bounds = [frames * i // count for i in range(count + 1)]
    for t0, t1 in zip(bounds, bounds[1:]):
        m = t1 - t0 + tk - 1
        lo = t0 - front
        a, b = max(lo, 0), min(lo + m, d)
        inner[:, :, a - lo : b - lo] = x[:, :, a:b]
        if a > lo:
            inner[:, :, : a - lo] = x[:, :, :1]
        if lo + m > b:
            inner[:, :, b - lo : m] = x[:, :, -1:]
        comfy_kitchen.fp16_conv3d(buf[:, :, :m], weight, bias, None, 1, out=part[:, :, : t1 - t0])
        out[:, :, t0:t1] = part[:, :, : t1 - t0]
    return out


@causal_conv3d_fp16.register_fake
def _causal_conv3d_fp16_fake(x, weight, bias, front, back):
    n, _, d, h, w = x.shape
    shape = (n, weight.shape[0], front + d + back - weight.shape[2] + 1, h, w)
    return torch.empty(shape, dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)


def _eligible(conv: torch.nn.Conv3d) -> bool:
    return (
        tuple(conv.kernel_size) == (3, 3, 3)
        and tuple(conv.stride) == (1, 1, 1)
        and tuple(conv.dilation) == (1, 1, 1)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
        and tuple(conv.padding) == (0, 1, 1)
        and conv.in_channels % 8 == 0
        and conv.in_channels <= 512
        and conv.out_channels % 8 == 0
    )


def _wrap(m: torch.nn.Module) -> None:
    conv = m.conv
    conv.weight.data = conv.weight.data.to(torch.float16).contiguous(memory_format=torch.channels_last_3d)
    if conv.bias is not None:
        conv.bias.data = conv.bias.data.to(torch.float16)
    tk = m.time_kernel_size

    def forward(x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        front = tk - 1 if causal else (tk - 1) // 2
        return causal_conv3d_fp16(x, conv.weight, conv.bias, front, 0 if causal else front)

    m.forward = forward


def replace(*modules: torch.nn.Module) -> int:
    try:
        import comfy_kitchen
    except ImportError:
        return 0
    registry = getattr(comfy_kitchen, "registry", None)
    if not (callable(getattr(comfy_kitchen, "fp16_conv3d", None)) and registry is not None and registry.is_available("cuda")):
        return 0
    from ltx_core.model.video_vae.convolution import CausalConv3d

    done = 0
    for root in modules:
        for name, m in root.named_modules():
            if isinstance(m, CausalConv3d) and name != "conv_in" and _eligible(m.conv):
                _wrap(m)
                done += 1
    return done


@torch.library.custom_op("kukkiri::causal_conv3d_folded", mutates_args=())
def causal_conv3d_folded(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, front: int,
                         back: int) -> torch.Tensor:
    n, c, d, h, w = x.shape
    k, tk = weight.shape[0], weight.shape[1] // c
    frames = front + d + back - (tk - 1)
    src = torch.arange(-front, d + back, device=x.device).clamp_(0, d - 1)
    step = max(1, min(frames, (CHUNK_BYTES // x.element_size()) // (n * (tk * c + k) * h * w)))
    by_frame = x.permute(0, 2, 1, 3, 4)
    out = torch.empty((n, frames, k, h, w), dtype=x.dtype, device=x.device)
    for t0 in range(0, frames, step):
        t1 = min(frames, t0 + step)
        stacked = torch.cat([by_frame[:, src[t0 + j : t1 + j]] for j in range(tk)], dim=2)
        y = torch.nn.functional.conv2d(stacked.view(n * (t1 - t0), tk * c, h, w), weight, bias, padding=1)
        out[:, t0:t1] = y.view(n, t1 - t0, k, h, w)
    return out.permute(0, 2, 1, 3, 4)


@causal_conv3d_folded.register_fake
def _causal_conv3d_folded_fake(x, weight, bias, front, back):
    n, c, d, h, w = x.shape
    frames = front + d + back - weight.shape[1] // c + 1
    return x.new_empty((n, frames, weight.shape[0], h, w)).permute(0, 2, 1, 3, 4)


def _foldable(conv: torch.nn.Conv3d) -> bool:
    return (
        tuple(conv.kernel_size) == (3, 3, 3)
        and tuple(conv.stride) == (1, 1, 1)
        and tuple(conv.dilation) == (1, 1, 1)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
        and tuple(conv.padding) == (0, 1, 1)
    )


def _fold(m: torch.nn.Module) -> None:
    conv = m.conv
    k, c, tk = conv.weight.shape[:3]
    conv.weight.data = conv.weight.data.permute(0, 2, 1, 3, 4).reshape(k, tk * c, 3, 3).contiguous()

    def forward(x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        front = tk - 1 if causal else (tk - 1) // 2
        return causal_conv3d_folded(x, conv.weight, conv.bias, front, 0 if causal else front)

    m.forward = forward


def fold(*modules: torch.nn.Module) -> int:
    from ltx_core.model.video_vae.convolution import CausalConv3d

    done = 0
    for root in modules:
        for name, m in root.named_modules():
            if isinstance(m, CausalConv3d) and name != "conv_in" and _foldable(m.conv):
                _fold(m)
                done += 1
    return done
