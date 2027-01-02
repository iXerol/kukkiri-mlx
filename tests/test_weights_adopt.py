import hashlib

import pytest

from kukkiri import weights


@pytest.fixture
def release(monkeypatch):
    blob = {k: (k.encode() * 50)[:n] for k, n in (("det", 100), ("res", 100), ("onnx", 60), ("onnx-r", 60), ("big", 300))}
    row = lambda local, k: (local, len(blob[k]), hashlib.sha256(blob[k]).hexdigest())
    table = {"detector.safetensors": row("detector.safetensors", "det"),
             "big.safetensors": row("ltx-big.safetensors", "big"),
             "detector-b32-fp16.onnx": row("export_b32_fp16/d.onnx", "onnx"),
             "detector-restore.safetensors": row("restore/detector.safetensors", "res"),
             "detector-restore-b32-fp16.onnx": row("restore/export_b32_fp16/d.onnx", "onnx-r")}
    monkeypatch.setitem(weights.RELEASES, "t1", ("seg_medium", table))
    monkeypatch.setattr(weights, "NEEDS_ONNX", True)
    return {f"kiyo-t1-{k}": blob[b] for k, b in zip(table, ("det", "big", "onnx", "res", "onnx-r"))}


@pytest.mark.parametrize("sub", ["", "t1"])
def test_hand_downloaded_files_are_moved_into_place(tmp_path, release, sub):
    (tmp_path / sub).mkdir(exist_ok=True)
    for name, data in release.items():
        (tmp_path / sub / name).write_bytes(data)
    assert weights.pending_bytes("t1", tmp_path) == 0
    got = weights.adopt(tmp_path, "t1", log=lambda m: None)
    assert sorted(got) == sorted(local for local, _, _ in weights.RELEASES["t1"][1].values())
    assert weights.verify(tmp_path, "t1") == []
    assert (tmp_path / "restore/detector.safetensors").read_bytes() == release["kiyo-t1-detector-restore.safetensors"]
    assert not any((tmp_path / sub).glob("kiyo-t1-*"))


def test_a_wrong_or_incomplete_file_is_left_alone(tmp_path, release):
    for name, data in release.items():
        (tmp_path / name).write_bytes(data)
    swapped = release["kiyo-t1-detector-restore.safetensors"]
    (tmp_path / "kiyo-t1-detector.safetensors").write_bytes(swapped)
    (tmp_path / "kiyo-t1-big.safetensors").write_bytes(release["kiyo-t1-big.safetensors"][:-1])
    logs = []
    got = weights.adopt(tmp_path, "t1", log=logs.append)
    assert "detector.safetensors" not in got and "ltx-big.safetensors" not in got
    assert "export_b32_fp16/d.onnx" not in got
    assert "restore/detector.safetensors" in got and "restore/export_b32_fp16/d.onnx" in got
    assert (tmp_path / "kiyo-t1-detector.safetensors").is_file() and any("does not match" in m for m in logs)
    assert sorted(weights.verify(tmp_path, "t1")) == ["kiyo-t1-big.safetensors", "kiyo-t1-detector-b32-fp16.onnx",
                                                      "kiyo-t1-detector.safetensors"]


def test_offline_download_names_what_is_missing(tmp_path, release, monkeypatch):
    def offline(url, part, size, log):
        raise RuntimeError("the download stopped at 0.0 of 0.0 GB")

    monkeypatch.setattr(weights, "_fetch", offline)
    for name in ("kiyo-t1-detector.safetensors", "kiyo-t1-detector-b32-fp16.onnx"):
        (tmp_path / name).write_bytes(release[name])
    logs = []
    with pytest.raises(RuntimeError) as e:
        weights.download(tmp_path, "http://127.0.0.1:9/t1", logs.append, "t1")
    assert "Still missing: kiyo-t1-big.safetensors, kiyo-t1-detector-restore.safetensors" in str(e.value)
    assert (tmp_path / "detector.safetensors").is_file() and (tmp_path / "export_b32_fp16/d.onnx").is_file()
    assert any("not in" in m and "kiyo-t1-big.safetensors (as ltx-big.safetensors)" in m for m in logs)


def test_a_file_in_place_is_never_replaced(tmp_path, monkeypatch):
    import hashlib

    from kukkiri import weights as w

    data = b"good weights" * 100
    monkeypatch.setitem(w.RELEASES, "t9", ("seg_small", {
        "big.safetensors": ("ltx-big.safetensors", len(data), hashlib.sha256(data).hexdigest())}))
    for own in (b"x" * len(data), b"fine-tuned, other size"):
        (tmp_path / "ltx-big.safetensors").write_bytes(own)
        (tmp_path / "kiyo-t9-big.safetensors").write_bytes(data)
        assert w.adopt(tmp_path, "t9", log=lambda m: None) == []
        assert (tmp_path / "ltx-big.safetensors").read_bytes() == own
        assert (tmp_path / "kiyo-t9-big.safetensors").read_bytes() == data


def _release(monkeypatch, w, data):
    import hashlib

    monkeypatch.setitem(w.RELEASES, "t7", ("seg_small", {
        "detector.safetensors": ("detector.safetensors", len(data), hashlib.sha256(data).hexdigest())}))


def test_a_folder_with_its_own_trained_detector_is_left_alone(tmp_path, monkeypatch):
    from kukkiri import weights as w

    data = b"release detector" * 30
    _release(monkeypatch, w, data)
    (tmp_path / "detector.pth").write_bytes(b"my training run")
    (tmp_path / "kiyo-t7-detector.safetensors").write_bytes(data)
    assert w.adopt(tmp_path, "t7", log=lambda m: None) == []
    assert (tmp_path / "detector.pth").read_bytes() == b"my training run"
    assert not (tmp_path / "detector.safetensors").exists()


def test_a_linked_file_is_linked_not_moved(tmp_path, monkeypatch):
    from kukkiri import weights as w

    data = b"release detector" * 30
    _release(monkeypatch, w, data)
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "abc").write_bytes(data)
    (tmp_path / "t7").mkdir()
    try:
        (tmp_path / "t7" / "kiyo-t7-detector.safetensors").symlink_to("../blobs/abc")
    except OSError:
        pytest.skip("no permission to create links here (Windows)")
    assert w.adopt(tmp_path, "t7", log=lambda m: None) == ["detector.safetensors"]
    assert (tmp_path / "detector.safetensors").read_bytes() == data
    assert (tmp_path / "t7" / "kiyo-t7-detector.safetensors").is_symlink()


def _fake_release(monkeypatch, w, files):
    table = {n: (local, len(b), hashlib.sha256(b).hexdigest()) for n, (local, b) in files.items()}
    monkeypatch.setitem(w.RELEASES, "t6", ("seg_small", table))
    fetched = []

    def fetch(url, part, size, log, **kw):
        fetched.append(url)
        data = next(b for n, (_, b) in files.items() if url.endswith(f"kiyo-t6-{n}"))
        part.write_bytes(data)
        return hashlib.sha256(data), len(data)

    monkeypatch.setattr(w, "_fetch", fetch)
    monkeypatch.setattr(w.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    return fetched


def test_download_uses_the_mirror_and_keeps_files_already_there(tmp_path, monkeypatch):
    from kukkiri import weights as w

    fetched = _fake_release(monkeypatch, w, {"a.safetensors": ("a.safetensors", b"aaaa" * 9),
                                             "b.safetensors": ("b.safetensors", b"bbbb" * 9)})
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    (tmp_path / "a.safetensors").write_bytes(b"my own, fine-tuned")
    w.download(tmp_path, version="t6", log=lambda m: None)
    assert fetched == ["https://hf-mirror.com/treehog/kukkiri/resolve/main/t6/kiyo-t6-b.safetensors"]
    assert (tmp_path / "a.safetensors").read_bytes() == b"my own, fine-tuned"
    w.download(tmp_path, version="t6", log=lambda m: None, repair=True)
    assert (tmp_path / "a.safetensors").read_bytes() == b"aaaa" * 9


def test_no_download_into_a_folder_with_its_own_trained_detector(tmp_path, monkeypatch):
    from kukkiri import weights as w

    fetched = _fake_release(monkeypatch, w, {"detector.safetensors": ("detector.safetensors", b"det" * 9)})
    (tmp_path / "detector.pth").write_bytes(b"my training run")
    with pytest.raises(RuntimeError, match="your own trained detector"):
        w.download(tmp_path, version="t6", log=lambda m: None)
    assert fetched == [] and (tmp_path / "detector.pth").read_bytes() == b"my training run"


def test_the_onnx_only_next_to_the_release_detector(tmp_path, monkeypatch):
    from kukkiri import weights as w

    monkeypatch.setattr(w, "NEEDS_ONNX", True)
    fetched = _fake_release(monkeypatch, w, {
        "detector.safetensors": ("detector.safetensors", b"release detector" * 4),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", b"onnx" * 9)})
    (tmp_path / "detector.safetensors").write_bytes(b"an older detector")
    monkeypatch.setattr(w.sys, "platform", "linux")
    w.download(tmp_path, version="t6", log=lambda m: None)
    assert fetched == [] and not (tmp_path / "export_b32_fp16").exists()
    monkeypatch.setattr(w.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="download-weights"):
        w.download(tmp_path, version="t6", log=lambda m: None)


def test_an_adapter_of_another_size_is_kept(tmp_path, monkeypatch):
    from kukkiri import weights as w

    monkeypatch.setitem(w.LORAS, "t6", (40, "0" * 64))
    (w.lora_path(tmp_path)).write_bytes(b"my own adapter")
    with pytest.raises(RuntimeError, match="move it aside"):
        w.fetch_lora(tmp_path, "t6", log=lambda m: None)
    assert w.lora_path(tmp_path).read_bytes() == b"my own adapter"


@pytest.mark.parametrize("value, hub", [(None, "https://huggingface.co"), ("https://hf-mirror.com/", "https://hf-mirror.com"),
                                        ("hf-mirror.com", "https://hf-mirror.com"), (" http://10.0.0.2:8080/hf ", "http://10.0.0.2:8080/hf")])
def test_the_mirror_setting(monkeypatch, value, hub):
    from kukkiri import update
    from kukkiri.constants import hf_hub

    monkeypatch.delenv("HF_ENDPOINT", raising=False) if value is None else monkeypatch.setenv("HF_ENDPOINT", value)
    monkeypatch.delenv(update.ANNOUNCE_ENV, raising=False)
    assert hf_hub() == hub
    assert update.announce_url() == f"{hub}/treehog/kukkiri/resolve/main/announcements.json"
    assert update.parse({"tag_name": "v1.2.3"}).setup_url.startswith(f"{hub}/treehog/kukkiri/resolve/main/windows/")


def test_windows_stops_before_downloading_anything(tmp_path, monkeypatch):
    from kukkiri import weights as w

    monkeypatch.setattr(w, "NEEDS_ONNX", True)
    fetched = _fake_release(monkeypatch, w, {
        "detector.safetensors": ("detector.safetensors", b"release detector" * 4),
        "big.safetensors": ("ltx-big.safetensors", b"big" * 50),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", b"onnx" * 9)})
    (tmp_path / "detector.safetensors").write_bytes(b"an older detector")
    monkeypatch.setattr(w.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="download-weights"):
        w.download(tmp_path, version="t6", log=lambda m: None)
    assert fetched == []


def test_a_hand_put_release_onnx_is_kept(tmp_path, monkeypatch):
    from kukkiri import weights as w

    det, onnx = b"release detector" * 4, b"onnx" * 9
    monkeypatch.setattr(w, "NEEDS_ONNX", True)
    fetched = _fake_release(monkeypatch, w, {"detector.safetensors": ("detector.safetensors", det),
                                             "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", onnx)})
    (tmp_path / "kiyo-t6-detector.safetensors").write_bytes(det)
    (tmp_path / "export_b32_fp16").mkdir()
    (tmp_path / "export_b32_fp16" / "rfdetr-seg-medium.h16.onnx").write_bytes(onnx)
    w.download(tmp_path, version="t6", log=lambda m: None)
    assert fetched == []
    w._drop_stale_derived(tmp_path)
    assert (tmp_path / "export_b32_fp16" / "rfdetr-seg-medium.h16.onnx").read_bytes() == onnx


def test_a_hand_placed_release_keeps_only_its_own_published_onnx_on_first_use(tmp_path, monkeypatch):
    from kukkiri import weights as w

    det, onnx = b"vr detector", b"onnx"
    sha = lambda b: hashlib.sha256(b).hexdigest()
    monkeypatch.setitem(w.RELEASES, "t7", ("seg_medium", {
        "detector.safetensors": ("detector.safetensors", len(det), sha(det)),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", len(onnx), sha(onnx))}))
    exp = tmp_path / "export_b32_fp16"
    exp.mkdir()
    (exp / "rfdetr-seg-medium.h16.onnx").write_bytes(onnx)
    (tmp_path / "detector.safetensors").write_bytes(det)
    w._drop_stale_derived(tmp_path)
    assert (exp / "rfdetr-seg-medium.h16.onnx").read_bytes() == onnx
    own = tmp_path / "own"
    (own / "export_b32_fp16").mkdir(parents=True)
    (own / "export_b32_fp16" / "rfdetr-seg-medium.h16.onnx").write_bytes(onnx)
    (own / "detector.safetensors").write_bytes(b"my own detector")
    w._drop_stale_derived(own)
    assert not (own / "export_b32_fp16").exists()
