import types

import pytest
import torch

from kukkiri import ltx, vae_conv


def _causal_conv3d():
    return pytest.importorskip("ltx_core.model.video_vae.convolution").CausalConv3d


def _conv(c, k, seed=0):
    torch.manual_seed(seed)
    m = _causal_conv3d()(c, k, 3).float()
    with torch.no_grad():
        m.conv.bias.normal_()
    return m


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("frames", [1, 2, 3, 9])
@pytest.mark.parametrize("batch", [1, 2])
def test_the_folded_conv_is_the_3d_conv(causal, frames, batch):
    m = _conv(8, 16)
    x = torch.randn(batch, 8, frames, 6, 7)
    want = m(x, causal)
    vae_conv._fold(m)
    got = m(x, causal)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_chunks_and_chained_folds_give_the_same(monkeypatch):
    a, b = _conv(8, 16, 1), _conv(16, 8, 2)
    x = torch.randn(1, 8, 9, 5, 5)
    want = b(a(x))
    vae_conv._fold(a)
    vae_conv._fold(b)
    torch.testing.assert_close(b(a(x)), want, rtol=1e-5, atol=1e-5)
    monkeypatch.setattr(vae_conv, "CHUNK_BYTES", 1)
    torch.testing.assert_close(b(a(x)), want, rtol=1e-5, atol=1e-5)


def test_fp16_folded_conv_is_close():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU for fp16 convolutions")
    m = _conv(32, 32).cuda()
    x = torch.randn(1, 32, 9, 16, 16, device="cuda")
    want = m(x)
    m.half()
    vae_conv._fold(m)
    got = m(x.half()).float()
    assert (got - want).norm() / want.norm() < 2e-3


def test_fold_takes_the_3x3x3_convs_but_conv_in():
    root = torch.nn.Module()
    root.conv_in, root.body, root.small = _conv(8, 8), _conv(8, 8), _causal_conv3d()(8, 8, 1)
    assert vae_conv.fold(root) == 1
    assert root.body.conv.weight.shape == (8, 24, 3, 3)
    assert root.conv_in.conv.weight.ndim == 5 and root.small.conv.weight.ndim == 5


def _sdpa(q, k, v, heads):
    b, t, width = q.shape
    q4, k4, v4 = (x.view(b, -1, heads, width // heads).transpose(1, 2) for x in (q, k, v))
    return torch.nn.functional.scaled_dot_product_attention(q4, k4, v4).transpose(1, 2).reshape(b, t, width)


@pytest.mark.parametrize("budget", [ltx.ATTENTION_FP32_BYTES, 3 * 40 * 24 * 4, 40 * 24 * 4, 100])
def test_fp32_attention_is_sdpa(monkeypatch, budget):
    monkeypatch.setattr(ltx, "ATTENTION_FP32_BYTES", budget)
    root = torch.nn.Module()
    root.attn = torch.nn.Module()
    root.attn.attention_function = _sdpa
    ltx._fp32_attention(root)
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 40, 8 * 16, generator=g).bfloat16()
    k, v = (torch.randn(1, 24, 8 * 16, generator=g).bfloat16() for _ in range(2))
    got = root.attn.attention_function(q, k, v, 8)
    assert got.dtype == q.dtype and got.shape == q.shape
    want = _sdpa(q.float(), k.float(), v.float(), 8)
    torch.testing.assert_close(got.float(), want, rtol=1e-2, atol=1e-2)


def _amd(monkeypatch, arch):
    monkeypatch.setattr(ltx, "rocm", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(gcnArchName=arch))


@pytest.mark.parametrize("arch, rdna2", [("gfx1030", True), ("gfx1031:xnack-", True), ("gfx1032", True),
                                         ("gfx1100", False), ("gfx1201", False), ("gfx1036", False), ("", False)])
def test_only_rdna2_takes_its_speedups(monkeypatch, arch, rdna2):
    _amd(monkeypatch, arch)
    assert (ltx._gpu_arch(torch.device("cuda")) in ltx.RDNA2) is rdna2
    monkeypatch.setattr(ltx, "rocm", lambda: False)
    assert ltx._gpu_arch(torch.device("cuda")) not in ltx.RDNA2


@pytest.mark.parametrize("env, on", [(None, True), ("off", False), ("on", True), ("", True)])
def test_one_switch_turns_rdna2s_speedups_off(monkeypatch, env, on):
    _amd(monkeypatch, "gfx1030")
    monkeypatch.delenv("KUKKIRI_EXPERIMENTAL_RDNA2", raising=False)
    if env is not None:
        monkeypatch.setenv("KUKKIRI_EXPERIMENTAL_RDNA2", env)
    assert ltx._rdna2_speedups(torch.device("cuda")) is on
    _amd(monkeypatch, "gfx1100")
    assert ltx._rdna2_speedups(torch.device("cuda")) is False


@pytest.mark.parametrize("arch, env, rocm_gpu, asked", [
    ("gfx1100", "1", True, True), ("gfx1201", "1", True, True), ("gfx1151", "1", True, True),
    ("gfx1100", None, True, False), ("gfx1100", "0", True, False),
    ("gfx1030", "1", True, False),
    ("", "1", False, False),
])
def test_the_vae_fold_can_be_asked_for_on_any_amd_gpu(monkeypatch, arch, env, rocm_gpu, asked):
    _amd(monkeypatch, arch)
    monkeypatch.setattr(ltx, "rocm", lambda: rocm_gpu)
    monkeypatch.delenv("KUKKIRI_EXPERIMENTAL_VAE_FOLD", raising=False)
    if env is not None:
        monkeypatch.setenv("KUKKIRI_EXPERIMENTAL_VAE_FOLD", env)
    assert ltx._vae_fold_asked(torch.device("cuda")) is asked
    assert ltx._vae_fold_asked(torch.device("mps")) is False
