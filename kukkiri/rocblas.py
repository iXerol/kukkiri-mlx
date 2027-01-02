from __future__ import annotations

import ctypes
import os
import sys
import threading
import weakref

import torch

STATUS_SUCCESS, STATUS_MEMORY_ERROR = 0, 5
OPERATION_NONE, OPERATION_TRANSPOSE = 111, 112
DATATYPE_I8, DATATYPE_I32 = 160, 162
GEMM_ALGO_STANDARD = 0
GEMM_FLAGS_NONE = 0

_P, _I, _I32, _U32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_uint32
SIGNATURES = {
    "rocblas_create_handle": (ctypes.POINTER(_P),),
    "rocblas_destroy_handle": (_P,),
    "rocblas_set_stream": (_P, _P),
    "rocblas_gemm_ex": (_P, _I, _I, _I32, _I32, _I32, _P, _P, _I, _I32, _P, _I, _I32, _P, _P, _I, _I32, _P, _I, _I32,
                        _I, _I, _I32, _U32),
}

_lib = None
_local = threading.local()


def _loaded_library():
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.restype, kernel32.GetModuleHandleW.argtypes = _P, (ctypes.c_wchar_p,)
        module = kernel32.GetModuleHandleW("rocblas.dll")
        if not module:
            raise OSError("rocblas.dll is not loaded in this process")
        return ctypes.CDLL("rocblas.dll", handle=module)
    with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
        paths = list(dict.fromkeys(line.split(None, 5)[-1].strip() for line in f if "/librocblas.so" in line))
    if not paths:
        raise OSError("librocblas is not loaded in this process")
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    near = [p for p in paths if p.startswith(torch_dir + os.sep)] or [
        p for p in paths if p.startswith(os.path.dirname(torch_dir) + os.sep)]
    return ctypes.CDLL((near or paths)[0], mode=os.RTLD_NOLOAD)


def library():
    global _lib
    if _lib is None:
        lib = _loaded_library()
        for name, args in SIGNATURES.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, _I
        _lib = lib
    return _lib


def _check(status: int, what: str) -> None:
    if status == STATUS_MEMORY_ERROR:
        raise torch.OutOfMemoryError(f"rocBLAS {what} ran out of GPU memory (status {status})")
    if status != STATUS_SUCCESS:
        raise RuntimeError(f"rocBLAS {what} failed with status {status}")


class _Handles(dict):
    pass


def _destroy(lib, handles: list) -> None:
    for h in handles:
        lib.rocblas_destroy_handle(h)


def _handle(lib, device: torch.device):
    handles = getattr(_local, "handles", None)
    if handles is None:
        handles = _local.handles = _Handles()
        owned: list = []
        handles.owned = owned
        weakref.finalize(handles, _destroy, lib, owned).atexit = False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in handles:
        h = _P()
        with torch.cuda.device(index):
            _check(lib.rocblas_create_handle(ctypes.byref(h)), "create_handle")
        handles[index] = h
        handles.owned.append(h)
    return handles[index]


@torch.library.custom_op("kukkiri::rocblas_int8_mm", mutates_args=())
def int8_mm(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if a.dtype != torch.int8 or w.dtype != torch.int8 or a.dim() != 2 or w.dim() != 2 or a.shape[1] != w.shape[1]:
        raise ValueError(f"int8_mm needs (m, k) and (n, k) int8 matrices, not {tuple(a.shape)} {a.dtype} and "
                         f"{tuple(w.shape)} {w.dtype}")
    a, w = a.contiguous(), w.contiguous()
    m, k = a.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.int32, device=a.device)
    lib = library()
    h = _handle(lib, a.device)
    _check(lib.rocblas_set_stream(h, torch.cuda.current_stream(a.device).cuda_stream), "set_stream")
    alpha, beta = ctypes.c_int32(1), ctypes.c_int32(0)
    status = lib.rocblas_gemm_ex(
        h, OPERATION_TRANSPOSE, OPERATION_NONE, n, m, k, ctypes.byref(alpha),
        w.data_ptr(), DATATYPE_I8, k, a.data_ptr(), DATATYPE_I8, k, ctypes.byref(beta),
        out.data_ptr(), DATATYPE_I32, n, out.data_ptr(), DATATYPE_I32, n,
        DATATYPE_I32, GEMM_ALGO_STANDARD, 0, GEMM_FLAGS_NONE,
    )
    _check(status, "gemm_ex")
    return out


@int8_mm.register_fake
def _int8_mm_fake(a, w):
    return a.new_empty((a.shape[0], w.shape[0]), dtype=torch.int32)
