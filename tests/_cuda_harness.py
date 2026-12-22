"""Shared CUDA ctypes/nvcc test harness for Kernel Arena tests."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

REG_WARN_THRESHOLD = int(os.environ.get("ARENA_PTX_REG_WARN", "192"))
_SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
_REG_RE = re.compile(r"Used\s+(\d+)\s+registers")
_FN_RE = re.compile(r"Function properties for\s+(\S+)")


def find_nvcc() -> str | None:
    env_nvcc = os.environ.get("ARENA_NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda-12.9/bin/nvcc"):
        if Path(cand).is_file():
            return cand
    return None


def load_cudart() -> ctypes.CDLL:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            lib = None
    if lib is None:
        raise RuntimeError("libcudart.so not found")
    lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cudaGetDeviceCount.restype = ctypes.c_int
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int
    lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.cudaMemset.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.cudaStreamBeginCapture.restype = ctypes.c_int
    lib.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamEndCapture.restype = ctypes.c_int
    lib.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaGraphDestroy.restype = ctypes.c_int
    return lib


def has_sm121_gpu() -> bool:
    if find_nvcc() is None:
        return False
    try:
        lib = load_cudart()
        cnt = ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return False
    except Exception:
        return False
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return False
    res = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
    return res.returncode == 0 and any(line.strip().startswith("12.1") for line in res.stdout.splitlines())


def parse_ptxas(log: str, reg_warn: int = REG_WARN_THRESHOLD) -> tuple[int, int, list[str]]:
    spills = 0
    max_regs = 0
    warnings: list[str] = []
    cur_fn = "<unknown>"
    for line in log.splitlines():
        m_fn = _FN_RE.search(line)
        if m_fn:
            cur_fn = m_fn.group(1)
        m_sp = _SPILL_RE.search(line)
        if m_sp:
            st, ld = int(m_sp.group(1)), int(m_sp.group(2))
            if st > 0 or ld > 0:
                spills += st + ld
        m_reg = _REG_RE.search(line)
        if m_reg:
            regs = int(m_reg.group(1))
            max_regs = max(max_regs, regs)
            if regs >= reg_warn:
                warnings.append(f"{cur_fn}: {regs} regs (>= {reg_warn})")
    return spills, max_regs, warnings


def compile_shared_so(
    cu_path: Path,
    out_so: Path,
    *,
    arch: str = "sm_121",
    strict_ptx: bool | None = None,
    extra_flags: tuple[str, ...] = (),
) -> dict[str, Any]:
    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not available")
    enforce = (os.environ.get("ARENA_STRICT_PTX") == "1") if strict_ptx is None else strict_ptx
    cmd = [
        nvcc,
        "-O3",
        f"-arch={arch}",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-cudart",
        "shared",
        "-Xptxas",
        "-v",
        *extra_flags,
        str(cu_path),
        "-o",
        str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    log = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed ({res.returncode}):\n{log[-2000:]}")
    spills, max_regs, reg_warnings = parse_ptxas(log)
    if enforce and spills > 0:
        raise RuntimeError(f"PTX register spill detected ({spills} bytes) in {cu_path.name}:\n{log[-1500:]}")
    return {"so": out_so, "spills_bytes": spills, "max_regs": max_regs, "reg_warnings": reg_warnings, "log": log}


class DeviceBuf:
    """RAII CUDA device allocation with typed ctypes transfers."""

    def __init__(self, cudart: ctypes.CDLL, nbytes: int) -> None:
        self.cudart = cudart
        self.nbytes = nbytes
        self.ptr = ctypes.c_void_p(0)
        rc = cudart.cudaMalloc(ctypes.byref(self.ptr), ctypes.c_size_t(max(1, nbytes)))
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) failed: rc={rc}")

    def close(self) -> None:
        if self.ptr.value:
            self.cudart.cudaFree(self.ptr)
            self.ptr = ctypes.c_void_p(0)

    def __enter__(self) -> "DeviceBuf":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def copy_from_bytes(self, data: bytes) -> None:
        src = ctypes.create_string_buffer(data, len(data))
        rc = self.cudart.cudaMemcpy(self.ptr, ctypes.cast(src, ctypes.c_void_p), len(data), 1)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy H2D failed: rc={rc}")

    def copy_to_bytes(self, nbytes: int | None = None) -> bytes:
        n = self.nbytes if nbytes is None else nbytes
        dst = ctypes.create_string_buffer(n)
        rc = self.cudart.cudaMemcpy(ctypes.cast(dst, ctypes.c_void_p), self.ptr, n, 2)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy D2H failed: rc={rc}")
        return dst.raw


@contextmanager
def capture_graph(cudart: ctypes.CDLL, stream: ctypes.c_void_p, fn: Callable[[], None]) -> Iterator[ctypes.c_void_p]:
    graph = ctypes.c_void_p(0)
    rc = cudart.cudaStreamBeginCapture(stream, 0)
    if rc != 0:
        raise RuntimeError(f"cudaStreamBeginCapture failed: rc={rc}")
    try:
        fn()
    finally:
        end_rc = cudart.cudaStreamEndCapture(stream, ctypes.byref(graph))
        if end_rc != 0:
            raise RuntimeError(f"cudaStreamEndCapture failed: rc={end_rc}")
    try:
        yield graph
    finally:
        if graph.value:
            cudart.cudaGraphDestroy(graph)
