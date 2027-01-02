import pytest
import torch

from kukkiri import limits, remaster
from kukkiri.errors import Explained


@pytest.fixture
def card(monkeypatch):
    def set_free(gb, reserved_gb=0.0, cap=0.0):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(gb * 2**30), int(96 * 2**30)))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: int(reserved_gb * 2**30))
        monkeypatch.setattr(limits, "gpu_memory_cap", lambda: cap)
    return set_free


def test_8k_vr_is_refused_up_front_on_a_24_gb_card(card):
    card(21.7)
    with pytest.raises(Explained, match="8192x4096 video needs about 24 GB"):
        remaster._check_frame_room((4096, 8192), 134)


def test_8k_vr_fits_a_32_gb_card_and_4k_vr_a_16_gb_one(card):
    card(29.7)
    remaster._check_frame_room((4096, 8192), 134)
    card(12.0)
    remaster._check_frame_room((2048, 4096), 134)


def test_the_gpu_memory_limit_is_named(card):
    card(80.0, reserved_gb=1.0, cap=18.0)
    with pytest.raises(Explained, match="within the GPU memory limit"):
        remaster._check_frame_room((4096, 8192), 134)


def test_8k_vr_with_its_frames_in_system_memory_fits_a_16_gb_card(card):
    card(9.0)
    remaster._check_frame_room((4096, 8192), 134, host=True)
    card(4.0)
    with pytest.raises(Explained, match="8192x4096 video needs about"):
        remaster._check_frame_room((4096, 8192), 134, host=True)


def test_the_host_pool_bound():
    from kukkiri.video_io_gpu import SharedFrameStore

    store = SharedFrameStore.__new__(SharedFrameStore)
    store.max_window, store.batch = 134, 8
    assert store.host_frames() == 144


def _store(monkeypatch, pool, max_window, batch, n_frames):
    import threading
    import types

    from kukkiri import video_io_gpu as v

    store = v.SharedFrameStore.__new__(v.SharedFrameStore)
    store.pool, store.max_window, store.batch, store.hw, store.stride = pool, max_window, batch, pool.hw, 1
    store._buf, store._cv, store._head, store._low, store._done, store._stopped = {}, threading.Condition(), 0, 0, False, False
    store.decoded, store._src, store._end, store.n = 0, 0, None, n_frames

    def decode(st, want, keep=None):
        got = min(want, n_frames - st._src)
        return [torch.full((*pool.hw, 3), (st._src + k) % 251, dtype=torch.uint8) for k in range(got)], got

    monkeypatch.setattr(v, "_decode", decode)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(synchronize=lambda: None))
    return store


def test_one_pool_is_set_aside_zero_filled_and_shared_by_the_passes(monkeypatch):
    from kukkiri.video_io_gpu import HostPool

    pool = HostPool(20, (4, 6), 8)
    assert len(pool._free) == 20 and all(t.shape == (4, 6, 3) and not t.any() for t in pool._free)
    for _ in range(2):
        store = _store(monkeypatch, pool, 8, 4, 30)
        for batch in store.iter_batches():
            for i in range(store._low, store._head):
                assert int(store[i][0, 0, 0]) == i % 251
                store.release(i)
        assert len(pool._free) == 20


def _ltx_like_pass(store, clip):
    starts = sorted([s for s in range(0, store.n - clip, clip - 2)] + [s + 3 for s in range(0, store.n - clip, clip - 2)])
    k, head = 0, 0
    for batch in store.iter_batches():
        head += len(batch)
        while k < len(starts) and starts[k] + clip - 1 < head:
            assert all(int(store[i][0, 0, 0]) == i % 251 for i in range(starts[k], starts[k] + clip))
            k += 1
            for i in range(store._low, min(starts[k] if k < len(starts) else head, head)):
                store.release(i)
    return k == len(starts)


def test_the_ltx_pass_waits_for_buffers_without_deadlock(monkeypatch):
    import threading

    from kukkiri.video_io_gpu import HostPool

    def run(n_pool):
        store = _store(monkeypatch, HostPool(n_pool, (2, 2), 4), 12 + 64, 4, 200)
        done = []
        th = threading.Thread(target=lambda: done.append(_ltx_like_pass(store, 12)), daemon=True)
        th.start()
        th.join(timeout=5)
        store.stop()
        th.join(timeout=5)
        return done == [True]

    assert run(12 + 2 * 4)
    assert not run(12)


def test_a_pool_above_the_ram_limit_stops_with_what_to_do(monkeypatch):
    import types

    monkeypatch.setenv(limits.RAM_ENV, "12")
    frames = types.SimpleNamespace(host_frames=lambda: 144, hw=(4096, 8192))
    with pytest.raises(Explained, match="needs about 14 GB .*more than the 12 GB RAM limit") as e:
        remaster._host_pool(frames, remaster.RemasterConfig(ltx=True))
    assert "kiyo-v4" not in str(e.value)


def test_a_pool_that_fails_partway_gives_back_what_it_took(monkeypatch):
    import torch

    from kukkiri import video_io_gpu

    taken, real = [], torch.zeros

    def zeros(*a, **k):
        if len(taken) == 2:
            raise RuntimeError("DefaultCPUAllocator: not enough memory")
        taken.append(real(*a, **k))
        return taken[-1]

    monkeypatch.setattr(video_io_gpu.torch, "zeros", zeros)
    seen = []
    real_init = video_io_gpu.HostPool.__init__

    def init(self, *a, **k):
        seen.append(self)
        real_init(self, *a, **k)

    monkeypatch.setattr(video_io_gpu.HostPool, "__init__", init)
    with pytest.raises(RuntimeError):
        video_io_gpu.HostPool(40, (4, 4), 8)
    assert seen[0]._free == []


def test_a_pc_that_cannot_give_the_pool_stops_with_what_to_do(monkeypatch):
    import types

    from kukkiri import video_io_gpu

    monkeypatch.delenv(limits.RAM_ENV, raising=False)

    def refuse(*a, **k):
        raise RuntimeError("DefaultCPUAllocator: not enough memory")

    monkeypatch.setattr(video_io_gpu, "HostPool", refuse)
    frames = types.SimpleNamespace(host_frames=lambda: 144, hw=(4096, 8192))
    with pytest.raises(Explained, match="8192x4096 VR on this GPU needs about 14 GB of free system memory .*could not give it.* kiyo-v4"):
        remaster._host_pool(frames, remaster.RemasterConfig(ltx=True))
    with pytest.raises(Explained) as e:
        remaster._host_pool(frames, remaster.RemasterConfig())
    assert "kiyo-v4" not in str(e.value)
