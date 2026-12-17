import json

import pytest

torch = pytest.importorskip("torch")

from kukkiri import health, ltx, remaster


@pytest.mark.parametrize("ram, env, want", [
    (16, None, True), (32, None, True), (36, None, True), (48, None, False), (64, None, False),
    (None, None, False),
    (32, "0", False), (64, "1", True), (None, "1", True), (None, "0", False)])
def test_blocks_are_read_from_the_file_with_little_ram_or_when_asked(monkeypatch, ram, env, want):
    monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: ram)
    monkeypatch.setenv("KUKKIRI_RAM_GB", "16")
    monkeypatch.delenv("KUKKIRI_LTX_MAP", raising=False) if env is None else monkeypatch.setenv("KUKKIRI_LTX_MAP", env)
    assert remaster._ltx_map_blocks() is want


def test_the_log_says_so(monkeypatch, tmp_path):
    from kukkiri import cli

    monkeypatch.setattr(remaster, "_ltx_staged", lambda big=False: True)
    monkeypatch.delenv("KUKKIRI_LTX_MAP", raising=False)
    for ram, said in ((32, True), (64, False)):
        monkeypatch.setattr(remaster, "_windows_ram_gb", lambda ram=ram: ram)
        assert ("read from the model file" in cli._ltx_mode_line(tmp_path / "missing.mp4", None)) is said


class _Event:
    def record(self, stream=None):
        self.done = False

    def synchronize(self):
        self.done = True


class _Stream:
    def wait_event(self, event):
        pass


class _Slots(list):

    def __getitem__(self, s):
        assert self.ahead.copied[s] is None or self.ahead.copied[s].done
        return super().__getitem__(s)


def _blocks(n):
    g = torch.Generator().manual_seed(2)
    data = [[torch.randint(-127, 128, (8, 4), generator=g, dtype=torch.int8), torch.rand(8, generator=g)] for _ in range(n)]
    return data, [[(torch.nn.Parameter(cpu, requires_grad=False), cpu) for cpu in block] for block in data]


@pytest.fixture
def no_gpu(monkeypatch):
    import contextlib

    monkeypatch.setattr(torch.cuda, "Stream", lambda device: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _Stream())
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: None, raising=False)
    monkeypatch.setattr(ltx, "_PIN", [1 << 62])
    monkeypatch.setitem(health.pinned, "bytes", 0)
    monkeypatch.setitem(health.pinned, "refused", "")


def test_blocks_in_ordinary_memory_are_prefetched_through_two_buffers(no_gpu):
    data, parked = _blocks(5)
    ahead = ltx._Prefetch.buffered(parked, torch.device("cpu"))
    assert health.pinned["bytes"] == 2 * (8 * 4 + 8 * 4)
    ahead.host = _Slots(ahead.host)
    ahead.host.ahead = ahead
    for _ in range(2):
        for i, block in enumerate(parked):
            ahead.load(i)
            for (t, cpu), want in zip(block, data[i]):
                assert torch.equal(t.data, want) and t.data_ptr() != cpu.data_ptr()
            ahead.unload(i)
            assert all(t.data_ptr() == cpu.data_ptr() for t, cpu in block)
    assert all(torch.equal(cpu, want) for block, wants in zip(parked, data) for (_, cpu), want in zip(block, wants))


def test_no_buffers_beyond_the_pinning_budget_or_after_a_refusal(no_gpu, monkeypatch):
    _, parked = _blocks(3)
    monkeypatch.setitem(health.pinned, "refused", "Windows refused more")
    assert ltx._Prefetch.buffered(parked, torch.device("cpu")) is None
    monkeypatch.setitem(health.pinned, "refused", "")
    monkeypatch.setattr(ltx, "_PIN", [100])
    assert ltx._Prefetch.buffered(parked, torch.device("cpu")) is None
    monkeypatch.setattr(ltx, "_PIN", [1 << 62])
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: (_ for _ in ()).throw(RuntimeError("refused")))
    assert ltx._Prefetch.buffered(parked, torch.device("cpu")) is None
    assert health.pinned["bytes"] == 0


def _safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        dt = {torch.int8: "I8", torch.bfloat16: "BF16", torch.float32: "F32"}[t.dtype]
        header[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def test_mapped_weights_equal_read_ones(tmp_path):
    g = torch.Generator().manual_seed(0)
    tensors = {"blk.1.a.weight": torch.randint(-127, 128, (64, 32), generator=g, dtype=torch.int8),
               "blk.1.a.weight_scale": torch.rand(64, generator=g),
               "blk.1.b.weight": torch.randint(-127, 128, (16, 32), generator=g, dtype=torch.int8),
               "blk.0.weight": torch.randint(-127, 128, (8, 8), generator=g, dtype=torch.int8)}
    path = tmp_path / "m.safetensors"
    _safetensors(path, tensors)
    on_host = lambda name: name.startswith("blk.1")
    plain = ltx._read_to_device(path, torch.device("cpu"), on_host)
    mapped = ltx._read_to_device(path, torch.device("cpu"), on_host, mapped=True)
    for k, t in tensors.items():
        assert torch.equal(plain[k], t) and torch.equal(mapped[k], t)
    gap = mapped["blk.1.b.weight"].data_ptr() - mapped["blk.1.a.weight"].data_ptr()
    assert gap == 64 * 32 + 64 * 4
    assert not any(t.is_pinned() for t in mapped.values())


@pytest.mark.parametrize("rows", [4, 32])
@pytest.mark.parametrize("extra", [-0.3, 0.5])
def test_adapter_at_run_time(rows, extra):
    g = torch.Generator().manual_seed(1)
    out_f, in_f, r = 64, 128, 8
    w = torch.randint(-127, 128, (out_f, in_f), generator=g, dtype=torch.int8)
    sc = torch.rand(out_f, generator=g) * 0.01
    a, b = torch.randn(r, in_f, generator=g) * 0.3, torch.randn(out_f, r, generator=g) * 0.3
    lin = ltx.Int8Linear(in_f, out_f, False)
    lin.weight, lin.weight_scale = w, sc
    x = torch.randn(rows, in_f, generator=g)
    plain = lin(x)
    lin.register_buffer("lora_a", a.bfloat16())
    lin.register_buffer("lora_b", b.bfloat16())
    lin.lora_scale = extra
    effect = lin(x) - plain
    want = x @ (b @ a * extra).t()
    assert want.abs().mean() > 10 * (plain - x @ (w.float() * sc[:, None]).t()).abs().mean()
    assert torch.allclose(effect, want, rtol=0.05, atol=0.05 * want.abs().max().item())
