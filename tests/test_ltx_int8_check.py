import sys
from pathlib import Path
import types

import pytest
import torch

from kukkiri import ltx


def _amd(monkeypatch, arch):
    monkeypatch.setattr(ltx, "rocm", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(gcnArchName=arch))


@pytest.mark.parametrize("arch, want", [("gfx1030", "gfx1030"), ("gfx1031:xnack-", "gfx1031"), ("gfx1032", "gfx1032"),
                                        ("gfx1100", "gfx1100"), ("", ""), (None, "")])
def test_the_amd_gpu_architecture_is_read_from_the_device(monkeypatch, arch, want):
    _amd(monkeypatch, arch)
    assert ltx._gpu_arch(torch.device("cuda")) == want


def test_no_architecture_off_amd(monkeypatch):
    _amd(monkeypatch, "gfx1030")
    assert ltx._gpu_arch(torch.device("cpu")) == ""
    monkeypatch.setattr(ltx, "rocm", lambda: False)
    assert ltx._gpu_arch(torch.device("cuda")) == ""


NO_INT_MM = "error: HIPBLAS_STATUS_NOT_SUPPORTED"


@pytest.mark.parametrize("arch", ["gfx1030", "gfx1031:xnack-", "gfx1032"])
@pytest.mark.parametrize("int_mm, direct, env, layer, line", [
    ("ok", "", None, "Int8Linear", "INT8 matrix products (PyTorch's; rocBLAS's not tried)"),
    (NO_INT_MM, "ok", None, "RocblasInt8Linear", f"INT8 matrix products through rocBLAS (PyTorch's: {NO_INT_MM})"),
    (NO_INT_MM, "ok", "off", "DequantizedInt8Linear",
     f"no INT8 matrix products (PyTorch's: {NO_INT_MM}; rocBLAS's: turned off), computing them in fp32 (slower)"),
    (NO_INT_MM, "the check exited with code -11", None, "DequantizedInt8Linear",
     f"no INT8 matrix products (PyTorch's: {NO_INT_MM}; rocBLAS's: the check exited with code -11), computing them in "
     "fp32 (slower)"),
    (NO_INT_MM, "wrong result (37 x 4096 x 4096)", None, "DequantizedInt8Linear",
     f"no INT8 matrix products (PyTorch's: {NO_INT_MM}; rocBLAS's: wrong result (37 x 4096 x 4096)), computing them in "
     "fp32 (slower)"),
])
def test_rx_6000_takes_pytorchs_int8_then_rocblas_then_fp32(monkeypatch, caplog, arch, int_mm, direct, env, layer,
                                                             line):
    _amd(monkeypatch, arch)
    monkeypatch.delenv("KUKKIRI_EXPERIMENTAL_RDNA2_INT8", raising=False)
    if env:
        monkeypatch.setenv("KUKKIRI_EXPERIMENTAL_RDNA2_INT8", env)
    monkeypatch.setattr(ltx, "_int8_check", lambda device: (int_mm, direct))
    with caplog.at_level("INFO", logger="kukkiri.ltx"):
        assert ltx._int8_layer(torch.device("cuda")).__name__ == layer
    assert [r.message for r in caplog.records] == [f"kiyo-ltx: {arch.split(':')[0]}: {line}"]


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201", "gfx1036", "", None])
def test_other_gpus_keep_int8_without_the_check(monkeypatch, caplog, arch):
    _amd(monkeypatch, arch)

    def never(device):
        raise AssertionError("checked")

    monkeypatch.setattr(ltx, "_int8_check", never)
    with caplog.at_level("INFO", logger="kukkiri.ltx"):
        assert ltx._int8_layer(torch.device("cuda")) is ltx.Int8Linear
    assert [r.message for r in caplog.records if r.levelname == "WARNING"] == (
        [] if arch else ["kiyo-ltx: the GPU reports architecture '', not a gfx name: the 8-bit check is skipped"])
    caplog.clear()
    monkeypatch.setattr(ltx, "rocm", lambda: False)
    assert ltx._int8_layer(torch.device("cuda")) is ltx.Int8Linear
    assert ltx._int8_layer(torch.device("mps")) is ltx.Int8Linear
    assert not caplog.records


def test_no_warning_in_the_amd_test_mode_on_an_nvidia_card(monkeypatch, caplog):
    _amd(monkeypatch, "NVIDIA RTX PRO 6000")
    monkeypatch.setattr(torch.version, "hip", None)
    with caplog.at_level("INFO", logger="kukkiri.ltx"):
        assert ltx._int8_layer(torch.device("cuda")) is ltx.Int8Linear
    assert not caplog.records


def test_the_check_is_made_before_the_weights_are_read(monkeypatch, tmp_path):
    class Checked(Exception):
        pass

    def check(device):
        raise Checked

    monkeypatch.setattr(ltx, "_int8_layer", check)
    with pytest.raises(Checked):
        ltx._load_transformer(tmp_path / "missing.safetensors", torch.device("cpu"))


def test_the_check_runs_a_real_product_in_its_own_process(monkeypatch):
    monkeypatch.setattr(ltx, "_INT8_GEMM", {})
    assert ltx._int8_check(torch.device("cpu")) == ("ok", "")


def _failing_int_mm(error):
    return f"import torch\ndef _fail(*a):\n    raise {error}\ntorch._int_mm = _fail\n" + ltx.INT8_CHECK_CODE


def test_the_rocblas_check_runs_kukkiri_rocblas_on_the_transformers_sizes(tmp_path):
    import subprocess

    (tmp_path / "kukkiri").mkdir()
    (tmp_path / "kukkiri" / "__init__.py").write_text("")
    (tmp_path / "kukkiri" / "rocblas.py").write_text(
        "import torch\n"
        "def int8_mm(a, w):\n    print('SIZE', a.shape[0], a.shape[1], w.shape[0])\n"
        "    return (a.double() @ w.double().t()).int()\n")
    safe = ["-P"] if sys.version_info >= (3, 11) else []
    out = subprocess.run([sys.executable, *safe, "-c", ltx.INT8_CHECK_CODE, "cpu", "rocblas", str(tmp_path)],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    lines = out.stdout.split("\n")
    assert "KUKKIRI_INT8=ok" in lines
    assert [line for line in lines if line.startswith("SIZE")] == [
        "SIZE 1000 4096 4096", "SIZE 200 4096 16384", "SIZE 200 16384 4096", "SIZE 37 4096 4096",
        "SIZE 6656 4096 16384"]


@pytest.mark.parametrize("where", ["-1, -1", "0, 0", "3001, 7777", "6655, 0"])
def test_a_wrong_rocblas_product_is_found(tmp_path, where):
    import subprocess

    (tmp_path / "kukkiri").mkdir()
    (tmp_path / "kukkiri" / "__init__.py").write_text("")
    (tmp_path / "kukkiri" / "rocblas.py").write_text(
        f"def int8_mm(a, w):\n    y = (a.double() @ w.double().t()).int()\n    if a.shape[0] == 6656:\n"
        f"        y[{where}] += 1\n    return y\n")
    out = subprocess.run([sys.executable, "-c", ltx.INT8_CHECK_CODE, "cpu", "rocblas", str(tmp_path)],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert out.stdout.strip() == "KUKKIRI_INT8=wrong result (6656 x 4096 x 16384)"


def _child(monkeypatch, answers):
    import subprocess

    monkeypatch.setattr(ltx, "_INT8_GEMM", {})
    stages = []

    def run(cmd, **kw):
        assert kw["timeout"] == ltx.INT8_CHECK_TIMEOUT_S and cmd[0] == sys.executable
        assert (cmd[1] == "-P") == (sys.version_info >= (3, 11))
        assert cmd[-3] == "cuda:0" and cmd[-1] == str(Path(ltx.__file__).resolve().parents[1])
        stages.append(cmd[-2])
        answer = answers[cmd[-2]]
        if isinstance(answer, BaseException):
            raise answer
        return subprocess.CompletedProcess(cmd, answer.get("returncode", 0), answer.get("stdout", ""),
                                           answer.get("stderr", ""))

    monkeypatch.setattr(subprocess, "run", run)
    return stages


ABORT = dict(returncode=-6, stderr="rocblas error: Cannot read TensileLibrary.dat\n")


@pytest.mark.parametrize("answers, found", [
    ({"int_mm": dict(stdout="noise\nKUKKIRI_INT8=ok\n")}, ("ok", "")),
    ({"int_mm": dict(stdout="a library's line without its endKUKKIRI_INT8=ok\n")}, ("ok", "")),
    ({"int_mm": dict(stdout="KUKKIRI_INT8=wrong result\nKUKKIRI_INT8=ok")}, ("ok", "")),
    ({"int_mm": dict(stdout="KUKKIRI_INT8=wrong result\n"), "rocblas": dict(stdout="KUKKIRI_INT8=ok\n")},
     ("wrong result", "ok")),
    ({"int_mm": dict(stdout="KUKKIRI_INT8=error: x\n"),
      "rocblas": dict(stdout="KUKKIRI_INT8=wrong result (37 x 4096 x 4096)\n")},
     ("error: x", "wrong result (37 x 4096 x 4096)")),
    ({"int_mm": dict(stdout="KUKKIRI_INT8=error: x\n"), "rocblas": ABORT},
     ("error: x", "the check exited with code -6: rocblas error: Cannot read TensileLibrary.dat")),
    ({"int_mm": ABORT, "rocblas": dict(stdout="KUKKIRI_INT8=ok\n")},
     ("the check exited with code -6: rocblas error: Cannot read TensileLibrary.dat", "ok")),
    ({"int_mm": dict(returncode=3221225477), "rocblas": dict(returncode=3221225477)},
     ("the check exited with code 3221225477",) * 2),
])
def test_what_the_check_processes_report(monkeypatch, answers, found):
    stages = _child(monkeypatch, answers)
    assert ltx._int8_check(torch.device("cuda", 0)) == found
    assert ltx._int8_check(torch.device("cuda", 0)) == found
    assert stages == list(answers)


def test_a_check_that_hangs_is_no_int8(monkeypatch):
    import subprocess

    hang = subprocess.TimeoutExpired("python", ltx.INT8_CHECK_TIMEOUT_S)
    _child(monkeypatch, {"int_mm": hang, "rocblas": hang})
    assert ltx._int8_check(torch.device("cuda", 0)) == ("the check took over 180 s",) * 2


@pytest.mark.parametrize("answers", [{"int_mm": dict(stdout="KUKKIRI_INT8=oom\n")},
                                     {"int_mm": dict(stdout="KUKKIRI_INT8=error: x\n"),
                                      "rocblas": dict(stdout="KUKKIRI_INT8=oom\n")}])
def test_running_out_of_memory_in_the_check_is_not_a_missing_gemm(monkeypatch, answers):
    _child(monkeypatch, answers)
    with pytest.raises(torch.OutOfMemoryError):
        ltx._int8_check(torch.device("cuda", 0))
    assert ltx._INT8_GEMM == {}


@pytest.mark.parametrize("error", ['torch.OutOfMemoryError("x")', 'RuntimeError("HIP out of memory. Tried to")',
                                   'RuntimeError("hipErrorOutOfMemory: OUT_OF_MEMORY")'])
def test_the_check_process_tells_amds_out_of_memory_errors(error):
    import subprocess

    code = _failing_int_mm(error)
    out = subprocess.run([sys.executable, "-c", code, "cpu", "int_mm"], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL)
    assert out.stdout.strip() == "KUKKIRI_INT8=oom"


def _layers(bias, lora):
    g = torch.Generator().manual_seed(0)
    full = torch.randn(96, 64, generator=g) * 0.02
    scale = full.abs().amax(1) / 127
    state = {"weight": (full / scale[:, None]).round().to(torch.int8), "weight_scale": scale}
    if bias:
        state["bias"] = (torch.randn(96, generator=g) * 0.1).bfloat16()
    out = []
    for cls in (ltx.Int8Linear, ltx.DequantizedInt8Linear):
        with torch.device("meta"):
            layer = cls(64, 96, bias)
        layer.load_state_dict(state, assign=True)
        if lora:
            pair = torch.randn(4, 64 + 96, generator=torch.Generator().manual_seed(1)).bfloat16() / 10
            layer.register_buffer("lora_a", pair[:, :64].contiguous())
            layer.register_buffer("lora_b", pair[:, 64:].t().contiguous())
            layer.lora_scale = 0.7
        out.append(layer)
    return out, state


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("lora", [True, False])
@pytest.mark.parametrize("rows", [40, 8])
def test_the_fp32_layer_is_the_dequantized_product(bias, lora, rows):
    (int8, fp32), state = _layers(bias, lora)
    x = torch.randn(2, rows, 64, generator=torch.Generator().manual_seed(3)).bfloat16()
    w = state["weight"].float() * state["weight_scale"][:, None]
    want = x.reshape(-1, 64).float() @ w.t()
    if lora:
        want = want + (x.reshape(-1, 64) @ fp32.lora_a.t() @ fp32.lora_b.t()).float() * 0.7
    want = want.bfloat16()
    if bias:
        want = want + state["bias"]
    got = fp32(x)
    assert got.dtype == x.dtype and got.shape == (2, rows, 96)
    assert torch.equal(got, want.reshape(2, rows, 96))
    if rows <= 16:
        assert torch.equal(got, int8(x))
    else:
        ref = int8(x).float()
        assert (got.float() - ref).norm() / ref.norm() < 0.02


def test_the_fp32_layer_takes_long_inputs_in_parts(monkeypatch):
    (_, fp32), _ = _layers(True, False)
    x = torch.randn(1, 50, 64, generator=torch.Generator().manual_seed(4)).bfloat16()
    whole = fp32(x)
    monkeypatch.setattr(ltx.DequantizedInt8Linear, "ROWS", 16)
    assert torch.equal(fp32(x), whole)


def test_the_fp32_layer_leaves_the_weights_int8():
    (_, fp32), state = _layers(False, False)
    fp32(torch.randn(1, 20, 64).bfloat16())
    assert fp32.weight.dtype == torch.int8 and torch.equal(fp32.weight, state["weight"])


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("lora", [True, False])
@pytest.mark.parametrize("rows", [40, 8, 50])
def test_the_rocblas_layer_gives_int8linears_numbers(monkeypatch, bias, lora, rows):
    from kukkiri import rocblas

    (int8, _), state = _layers(bias, lora)
    with torch.device("meta"):
        direct = ltx.RocblasInt8Linear(64, 96, bias)
    direct.load_state_dict(state, assign=True)
    if lora:
        direct.register_buffer("lora_a", int8.lora_a)
        direct.register_buffer("lora_b", int8.lora_b)
        direct.lora_scale = int8.lora_scale
    calls = []
    monkeypatch.setattr(rocblas, "int8_mm", lambda a, w: calls.append(a.shape) or torch._int_mm(a, w.t()))
    monkeypatch.setattr(ltx.RocblasInt8Linear, "ROWS", 32)
    monkeypatch.setattr(ltx.Int8Linear, "ROWS", 32)
    x = torch.randn(1, rows, 64, generator=torch.Generator().manual_seed(5)).bfloat16()
    assert torch.equal(direct(x), int8(x))
    parts = [min(32, rows - i) for i in range(0, rows, 32)]
    assert calls == [(p, 64) for p in parts if p > 16]
