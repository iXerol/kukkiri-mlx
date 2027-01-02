from kukkiri import remaster


def test_staged_blocks_by_card_size():
    assert remaster._staged_blocks_for(8) == 0
    assert remaster._staged_blocks_for(12) == 11
    assert remaster._staged_blocks_for(16) == 25
    assert remaster._staged_blocks_for(20) == 40
    assert remaster._staged_blocks_for(24) == 48


def test_staged_blocks_override(monkeypatch):
    monkeypatch.setenv("KUKKIRI_LTX_RESIDENT_BLOCKS", "7")
    assert remaster._ltx_staged_resident_blocks() == 7
    assert remaster._ltx_staged_resident_blocks(big=True) == 7


def test_no_staged_blocks_above_1080p(monkeypatch):
    import types

    import torch

    for k in ("KUKKIRI_LTX_RESIDENT_BLOCKS", "KUKKIRI_GPU_MEMORY_GB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=int(15.5 * 2**30)))
    assert remaster._ltx_staged_resident_blocks() == 24
    assert remaster._ltx_staged_resident_blocks(big=True) == 0


def test_vr_above_1080p_counts_as_big_whatever_the_1080p_limit():
    vr = remaster.RemasterConfig(vr="sbs", max_pixels=1920 * 1080)
    assert remaster._above_1080p({"height": 4096, "width": 8192}, vr)
    assert not remaster._above_1080p({"height": 960, "width": 1920}, vr)
