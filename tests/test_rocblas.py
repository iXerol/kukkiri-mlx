import ctypes
import types

import numpy as np
import pytest
import torch

from kukkiri import rocblas


class FakeRocblas:

    def __init__(self):
        self.calls, self.status = [], 0
        for name in rocblas.SIGNATURES:
            setattr(self, name, types.SimpleNamespace(argtypes=None, restype=None))
        self.rocblas_create_handle = self._create
        self.rocblas_destroy_handle = lambda h: self.calls.append(("destroy", h)) or 0
        self.rocblas_set_stream = lambda h, s: self.calls.append(("stream", h, s)) or 0
        self.rocblas_gemm_ex = self._gemm

    def _create(self, ref):
        ref._obj.value = 1000 + sum(c[0] == "create" for c in self.calls)
        self.calls.append(("create", ref._obj.value))
        return 0

    @staticmethod
    def _matrix(ptr, dtype, rows, cols, ld):
        flat = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(dtype)), shape=(ld * cols,))
        return flat.reshape(cols, ld).T[:rows]

    def _gemm(self, *args):
        assert len(args) == len(rocblas.SIGNATURES["rocblas_gemm_ex"])
        (h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc, d, dt, ldd, compute, algo, sol,
         flags) = args
        self.calls.append(("gemm", h, ta, tb, m, n, k, at, lda, bt, ldb, ct, ldc, dt, ldd, compute, algo, sol, flags))
        assert (at, bt, ct, dt, compute) == (160, 160, 162, 162, 162) and c == d and ldc == ldd
        alpha, beta = alpha._obj.value, beta._obj.value
        rows_a, cols_a = (k, m) if ta == 112 else (m, k)
        rows_b, cols_b = (n, k) if tb == 112 else (k, n)
        A = self._matrix(a, ctypes.c_int8, rows_a, cols_a, lda).astype(np.int64)
        B = self._matrix(b, ctypes.c_int8, rows_b, cols_b, ldb).astype(np.int64)
        A, B = (A.T if ta == 112 else A), (B.T if tb == 112 else B)
        D = self._matrix(d, ctypes.c_int32, m, n, ldd)
        D[:] = alpha * (A @ B) + beta * D
        return self.status


@pytest.fixture
def fake(monkeypatch):
    lib = FakeRocblas()
    monkeypatch.setattr(rocblas, "library", lambda: lib)
    monkeypatch.setattr(rocblas, "_handle", lambda lib, device: 77)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: types.SimpleNamespace(cuda_stream=4242))
    return lib


@pytest.mark.parametrize("m, k, n", [(17, 64, 48), (40, 128, 256), (3, 32, 8)])
def test_the_product_is_int_mms(fake, m, k, n):
    g = torch.Generator().manual_seed(m)
    a = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8)
    w = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8)
    got = rocblas.int8_mm(a, w)
    assert got.dtype == torch.int32 and got.shape == (m, n)
    assert torch.equal(got, a.int() @ w.int().t())


def test_the_gemm_ex_call(fake):
    a, w = torch.ones(20, 64, dtype=torch.int8), torch.ones(48, 64, dtype=torch.int8)
    rocblas.int8_mm(a, w)
    assert fake.calls[0] == ("stream", 77, 4242)
    assert fake.calls[1] == ("gemm", 77, 112, 111, 48, 20, 64, 160, 64, 160, 64, 162, 48, 162, 48, 162, 0, 0, 0)


def test_a_failing_status_raises(fake):
    fake.status = 2
    with pytest.raises(RuntimeError, match="gemm_ex failed with status 2"):
        rocblas.int8_mm(torch.ones(20, 64, dtype=torch.int8), torch.ones(8, 64, dtype=torch.int8))


I8 = torch.int8


@pytest.mark.parametrize("a, w", [(torch.ones(4, 8), torch.ones(4, 8, dtype=I8)),
                                  (torch.ones(4, 8, dtype=I8), torch.ones(4, 9, dtype=I8))])
def test_only_int8_matrices_that_fit(fake, a, w):
    with pytest.raises(ValueError):
        rocblas.int8_mm(a, w)
    assert fake.calls == []


def test_the_signature_is_the_headers():
    sig = rocblas.SIGNATURES["rocblas_gemm_ex"]
    assert len(sig) == 24
    p, i, i32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32
    assert [sig[n] for n in (0, 6, 7, 10, 13, 14, 17)] == [p] * 7
    assert [sig[n] for n in (3, 4, 5, 9, 12, 16, 19, 22)] == [i32] * 8
    assert [sig[n] for n in (1, 2, 8, 11, 15, 18, 20, 21)] == [i] * 8
    assert sig[23] is ctypes.c_uint32


def test_the_library_is_typed_once(monkeypatch):
    lib = FakeRocblas()
    for name in rocblas.SIGNATURES:
        setattr(lib, name, types.SimpleNamespace(argtypes=None, restype=None))
    loads = []
    monkeypatch.setattr(rocblas, "_lib", None)
    monkeypatch.setattr(rocblas, "_loaded_library", lambda: loads.append(1) or lib)
    assert rocblas.library() is lib and rocblas.library() is lib and loads == [1]
    for name, args in rocblas.SIGNATURES.items():
        assert getattr(lib, name).argtypes == args and getattr(lib, name).restype is ctypes.c_int


def test_no_library_when_none_is_loaded(monkeypatch):
    if rocblas.sys.platform == "win32":
        pytest.skip("Linux's lookup")
    maps = "7f00-7f01 r-xp 0 0 0 /x/libtorch.so\n"
    monkeypatch.setattr(rocblas, "open", lambda *a, **k: __import__("io").StringIO(maps), raising=False)
    with pytest.raises(OSError, match="not loaded"):
        rocblas._loaded_library()


def test_one_handle_per_thread_and_gpu(monkeypatch):
    import threading

    lib = FakeRocblas()
    monkeypatch.setattr(rocblas, "_local", threading.local())
    monkeypatch.setattr(torch.cuda, "device", lambda index: __import__("contextlib").nullcontext())
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)
    first = rocblas._handle(lib, dev0)
    assert rocblas._handle(lib, dev0) is first and rocblas._handle(lib, dev1) is not first
    other = []
    t = threading.Thread(target=lambda: other.append(rocblas._handle(lib, dev0).value))
    t.start()
    t.join()
    assert sum(c[0] == "create" for c in lib.calls) == 3 and other[0] not in (first.value,)
    import gc

    gc.collect()
    destroyed = [getattr(c[1], "value", c[1]) for c in lib.calls if c[0] == "destroy"]
    assert destroyed == [other[0]]


def test_rocblas_running_out_of_memory_is_out_of_memory(fake):
    fake.status = 5
    with pytest.raises(torch.OutOfMemoryError):
        rocblas.int8_mm(torch.ones(20, 64, dtype=torch.int8), torch.ones(8, 64, dtype=torch.int8))


@pytest.mark.parametrize("mapped, want", [
    (["/opt/rocm/lib/librocblas.so.5", "{site}/_rocm_sdk_libraries/lib/librocblas.so.5"],
     "{site}/_rocm_sdk_libraries/lib/librocblas.so.5"),
    (["/opt/rocm/lib/librocblas.so.5", "{site}/_rocm_sdk_libraries/lib/librocblas.so.5", "{torch}/lib/librocblas.so.5"],
     "{torch}/lib/librocblas.so.5"),
    (["/opt/rocm/lib/librocblas.so.5", "/usr/lib/librocblas.so.4"], "/opt/rocm/lib/librocblas.so.5"),
])
def test_the_library_pytorch_brought_is_preferred(monkeypatch, mapped, want):
    import io
    import os

    if rocblas.sys.platform == "win32":
        pytest.skip("Linux's lookup")
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    fill = {"site": os.path.dirname(torch_dir), "torch": torch_dir}
    maps = "".join(f"7f00-7f01 r-xp 0 0 0 {p.format(**fill)}\n" for p in mapped * 2)
    monkeypatch.setattr(rocblas, "open", lambda *a, **k: io.StringIO(maps), raising=False)
    opened = []
    monkeypatch.setattr(rocblas.ctypes, "CDLL", lambda path, mode=0: opened.append((path, mode)) or "lib")
    assert rocblas._loaded_library() == "lib"
    assert opened == [(want.format(**fill), os.RTLD_NOLOAD)]
