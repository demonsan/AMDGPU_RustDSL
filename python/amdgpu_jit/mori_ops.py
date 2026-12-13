"""Mori CCO compute-communication fused ops powered by native AMDGPU_RustDSL kernels (zero FlyDSL dependency).

Provides drop-in ``RustGemmA2AOp`` and ``RustA2aGemmOp`` built directly over Mori's host
``mori.cco.Communicator``, ``RegisteredWindow``, and ``DevCommHandle``:

* ``RustGemmA2AOp``: FP8 PTPC GEMM + Ulysses All-to-All over SDMA (supports ``256x256`` and ``128x256``
  CTA tiles, write-through staging, rank-rotated self-last ordering, and single-kernel inline drain).
* ``RustA2aGemmOp``: Ulysses All-to-All + FP8 PTPC GEMM over SDMA (supports ``wait="tile"`` and
  ``wait="segment"``, ``acquire="none"|"inv"``, and single-kernel inline barrier1).
* ``verify_mori_cco_abi()``: checks that the installed ``mori`` package's ``cco.hpp`` struct layout
  matches ``amdgpu_stage::mori_cco::MoriCcoAbi::default()``.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import tempfile

from . import _hip
from ._compile import cache_dir, get_kernel

MAX_WORLD = 8
MAX_CHUNKS = 16
BLOCK_N = 256
BLOCK_K = 128

# Expected byte offsets matching `crates/amdgpu-stage/src/mori_cco.rs` (`MoriCcoAbi::default()`).
EXPECTED_CCO_ABI = {
    "ccoWindowDevice.winBase": 0,
    "ccoWindowDevice.stride4G": 8,
    "ccoWindowDevice.lsaRank": 12,
    "ccoDevComm.rank": 0,
    "ccoDevComm.worldSize": 4,
    "ccoDevComm.lsaSize": 8,
    "ccoDevComm.lsaRank": 12,
    "ccoDevComm.sdma": 168,
    "ccoSdmaContext.sdmaNumQueue": 0,
    "ccoSdmaContext.deviceHandles": 8,
    "ccoSdmaContext.signalBuf": 16,
    "ccoSdmaContext.peerSignalPtrs": 24,
    "ccoSdmaQueueDeviceHandle.queueBuf": 0,
    "ccoSdmaQueueDeviceHandle.rptr": 8,
    "ccoSdmaQueueDeviceHandle.wptr": 16,
    "ccoSdmaQueueDeviceHandle.doorbell": 24,
    "ccoSdmaQueueDeviceHandle.cachedWptr": 32,
    "ccoSdmaQueueDeviceHandle.committedWptr": 40,
    "ccoSdmaQueueDeviceHandle.cachedHwReadIndex": 48,
}

_ABI_VERIFIED = False


def verify_mori_cco_abi(*, force: bool = False) -> dict[str, int]:
    """Verify that the installed Mori ``cco.hpp`` struct offsets match RustDSL's ``MoriCcoAbi``.

    Caches the check keyed by the SHA-256 of ``cco.hpp`` under ``amdgpu_jit``'s cache directory.
    Raises ``RuntimeError`` on any offset mismatch so upstream Mori layout changes never silently
    corrupt memory.
    """
    global _ABI_VERIFIED
    if _ABI_VERIFIED and not force:
        return dict(EXPECTED_CCO_ABI)

    import mori

    mori_dir = pathlib.Path(mori.__file__).resolve().parent
    candidates = [
        mori_dir / "_jit-sources" / "include" / "mori" / "cco" / "cco.hpp",
        mori_dir / "include" / "mori" / "cco" / "cco.hpp",
        mori_dir.parents[1] / "include" / "mori" / "cco" / "cco.hpp",
    ]
    hdr = next((p for p in candidates if p.is_file()), None)
    if hdr is None:
        raise RuntimeError(
            "verify_mori_cco_abi: could not locate Mori's cco.hpp header to verify C++ struct offsets; "
            "pass verify_abi=False to explicitly skip ABI verification"
        )

    h = hashlib.sha256(hdr.read_bytes()).hexdigest()[:24]
    stamp = pathlib.Path(cache_dir()) / f"mori_cco_abi_{h}.ok"
    if stamp.is_file() and not force:
        _ABI_VERIFIED = True
        return dict(EXPECTED_CCO_ABI)

    hipcc = os.environ.get("HIPCC", "/opt/rocm/bin/hipcc")
    if not os.path.isfile(hipcc):
        raise RuntimeError(
            f"verify_mori_cco_abi: hipcc not found at {hipcc!r} (set HIPCC or pass verify_abi=False to skip)"
        )

    inc_dir = hdr.parents[2]
    src = """
#include <cstddef>
#include <cstdio>
#define BUILD_CCO_SDMA 1
#include "mori/cco/cco.hpp"
using namespace mori::cco;
int main() {
  printf("ccoWindowDevice.winBase=%zu\\n", offsetof(ccoWindowDevice, winBase));
  printf("ccoWindowDevice.stride4G=%zu\\n", offsetof(ccoWindowDevice, stride4G));
  printf("ccoWindowDevice.lsaRank=%zu\\n", offsetof(ccoWindowDevice, lsaRank));
  printf("ccoDevComm.rank=%zu\\n", offsetof(ccoDevComm, rank));
  printf("ccoDevComm.worldSize=%zu\\n", offsetof(ccoDevComm, worldSize));
  printf("ccoDevComm.lsaSize=%zu\\n", offsetof(ccoDevComm, lsaSize));
  printf("ccoDevComm.lsaRank=%zu\\n", offsetof(ccoDevComm, lsaRank));
  printf("ccoDevComm.sdma=%zu\\n", offsetof(ccoDevComm, sdma));
  printf("ccoSdmaContext.sdmaNumQueue=%zu\\n", offsetof(ccoSdmaContext, sdmaNumQueue));
  printf("ccoSdmaContext.deviceHandles=%zu\\n", offsetof(ccoSdmaContext, deviceHandles));
  printf("ccoSdmaContext.signalBuf=%zu\\n", offsetof(ccoSdmaContext, signalBuf));
  printf("ccoSdmaContext.peerSignalPtrs=%zu\\n", offsetof(ccoSdmaContext, peerSignalPtrs));
  printf("ccoSdmaQueueDeviceHandle.queueBuf=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, queueBuf));
  printf("ccoSdmaQueueDeviceHandle.rptr=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, rptr));
  printf("ccoSdmaQueueDeviceHandle.wptr=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, wptr));
  printf("ccoSdmaQueueDeviceHandle.doorbell=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, doorbell));
  printf("ccoSdmaQueueDeviceHandle.cachedWptr=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, cachedWptr));
  printf("ccoSdmaQueueDeviceHandle.committedWptr=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, committedWptr));
  printf("ccoSdmaQueueDeviceHandle.cachedHwReadIndex=%zu\\n", offsetof(ccoSdmaQueueDeviceHandle, cachedHwReadIndex));
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "probe.cpp")
        exe = os.path.join(td, "probe")
        with open(cpp, "w") as f:
            f.write(src)
        subprocess.run(
            [hipcc, "--offload-arch=gfx950", "-std=c++17", f"-I{inc_dir}", "-I/opt/rocm/include", cpp, "-o", exe],
            check=True,
            capture_output=True,
            text=True,
        )
        out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout

    got: dict[str, int] = {}
    for line in out.strip().splitlines():
        k, v = line.split("=", 1)
        got[k.strip()] = int(v.strip())

    diffs = [f"{k}: expected {exp}, got {got.get(k)}" for k, exp in EXPECTED_CCO_ABI.items() if got.get(k) != exp]
    if diffs:
        raise RuntimeError(
            "Mori CCO C++ ABI mismatch with RustDSL MoriCcoAbi::default():\n  " + "\n  ".join(diffs)
        )
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text("ok\n")
    except OSError:
        pass
    _ABI_VERIFIED = True
    return got


def _align(v: int, a: int = 128) -> int:
    return ((v + a - 1) // a) * a


def _cur_stream(stream=None):
    if stream is not None:
        return int(getattr(stream, "cuda_stream", stream))
    import torch

    return int(torch.cuda.current_stream().cuda_stream)


def _validate_fp8_gemm_inputs(a_fp8, b_preshuffled, a_scale, b_scale, *, exp_a_shape, exp_b_shape, m: int, n: int):
    import torch

    for name, t, shape, dtype in (
        ("a_fp8", a_fp8, exp_a_shape, torch.float8_e4m3fn),
        ("b_preshuffled", b_preshuffled, exp_b_shape, torch.float8_e4m3fn),
    ):
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise ValueError(f"{name} must be a CUDA/HIP torch.Tensor")
        if t.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")
        if tuple(t.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    for name, t, min_elems in (("a_scale", a_scale, m), ("b_scale", b_scale, n)):
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise ValueError(f"{name} must be a CUDA/HIP torch.Tensor")
        if t.dtype != torch.float32:
            raise ValueError(f"{name} must have dtype torch.float32, got {t.dtype}")
        if t.numel() < min_elems:
            raise ValueError(f"{name} must have at least {min_elems} elements, got {t.numel()}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _stream_ctx(stream):
    import contextlib
    import torch

    if stream is None:
        return contextlib.nullcontext()
    s_obj = stream if isinstance(stream, torch.cuda.Stream) else torch.cuda.ExternalStream(int(stream))
    return torch.cuda.stream(s_obj)


def _gpu_tensor_view(ptr: int, shape: tuple[int, ...], dtype):
    from mori.tensor_utils import from_gpu_ptr

    return from_gpu_ptr(ptr, shape, dtype)


# ------------------------------------------------------------------------------------------------
# RustGemmA2AOp (FP8 PTPC GEMM + Ulysses All-to-All over Mori CCO SDMA)
# ------------------------------------------------------------------------------------------------


def _default_gemm_a2a_block_m(m: int, n: int, *, num_cus: int = 256, transport: str = "sdma") -> tuple[int, int]:
    """Return ``(block_m, block_n)`` for ``gemm_a2a``."""
    if transport == "cu":
        # Keep 64x128 strictly to 1-wave small shapes (<= num_cus CTAs); above that 128x256 halves B traffic.
        if m < 128 or (m <= 512 and (m // 64) * (n // 128) <= num_cus):
            return (64, 128)
        if m % 256 != 0 or (m // 256) * (n // 256) < 2 * num_cus:
            return (128, 256)
        return (256, 256)
    if m % 256 != 0:
        return (128, 256)
    if (m // 256) * (n // 256) < 2 * num_cus:
        return (128, 256)
    return (256, 256)


def _sdma_enabled_in_env() -> bool:
    return os.environ.get("MORI_ENABLE_SDMA", "0") in ("1", "true", "TRUE", "on", "ON")


def _resolve_transport(
    transport: str, *, m: int, world: int, sdma_avail: bool, cu_max_m: int = 1024
) -> str:
    if transport not in ("auto", "sdma", "cu"):
        raise ValueError(f"transport must be 'auto', 'sdma', or 'cu', got {transport!r}")
    if transport == "cu":
        return "cu"
    if transport == "sdma":
        if not sdma_avail:
            raise RuntimeError("transport='sdma' requested but SDMA queues are not enabled (set MORI_ENABLE_SDMA=1)")
        return "sdma"
    # 'auto': use zero-copy CU xGMI P2P when SDMA is unavailable OR for small/medium SP shapes (M <= cu_max_m).
    if not sdma_avail or m <= cu_max_m:
        return "cu"
    return "sdma"


def _default_gemm_a2a_chunks(m: int, n: int, world: int, block_m: int) -> int:
    m_tiles = m // block_m
    shard_n = n // world
    min_bytes = 1 << 20
    for c in range(min(8, m_tiles), 0, -1):
        if m_tiles % c == 0 and (m // c) * shard_n * 2 >= min_bytes:
            return c
    return 1


class _GemmA2aWindowLayout:
    """Exact Mori ``A2aConfig`` window layout: ``[ signal | counters | locks | staging | recv ]``."""

    def __init__(self, world_size: int, m_max: int, n: int, max_chunks: int = 16):
        self.world_size = world_size
        self.m_max = m_max
        self.n = n
        self.shard_n = n // world_size
        self.cap_slab_bytes = m_max * self.shard_n * 2

        # Signal block: start_off (80 * 8 * 4 B), flag_off (128B block; +64 holds inline_drain done_ctr), credit_off (8 * 4 B).
        self.start_off = 0
        self.flag_off = _align(self.start_off + 80 * MAX_WORLD * 4, 128)
        self.credit_off = _align(self.flag_off + 128, 128)
        self.counter_off = _align(self.credit_off + MAX_WORLD * 4, 128)
        self.lock_off = _align(self.counter_off + MAX_WORLD * max_chunks * 4, 128)
        self.staging_off = _align(self.lock_off + MAX_WORLD * 4, 4096)
        self.recv_off = self.staging_off + world_size * self.cap_slab_bytes
        self.window_bytes = self.recv_off + world_size * self.cap_slab_bytes

    def recv_slot_off(self, src_rank: int) -> int:
        return self.recv_off + src_rank * self.cap_slab_bytes


class RustGemmA2AOp:
    """Native RustDSL FP8 PTPC GEMM + Ulysses All-to-All over Mori CCO SDMA.

    Drop-in compatible with ``mori.ops.gemm_a2a.GemmA2AOp``.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        quant: str = "ptpc",
        mode: str = "fused",
        transport: str = "auto",
        sdma_queues: int = 1,
        chunks: int | None = None,
        block_m: int | None = None,
        single_kernel: bool = True,
        wt_staging: bool = True,
        war_credit: bool = True,
        verify_abi: bool = True,
    ):
        from mori.cco import CCODevCommRequirements

        if verify_abi:
            verify_mori_cco_abi()
        if quant != "ptpc":
            raise ValueError(f"RustGemmA2AOp currently supports quant='ptpc' only, got {quant!r}")
        if transport not in ("auto", "sdma", "cu"):
            raise ValueError(f"transport must be 'auto', 'sdma', or 'cu', got {transport!r}")

        world = comm.nranks
        rank = comm.rank
        if not (2 <= world <= MAX_WORLD):
            raise ValueError(f"world_size must be in [2, {MAX_WORLD}], got {world}")
        min_bn = 128 if transport == "cu" else BLOCK_N
        if n % (world * min_bn) != 0:
            raise ValueError(f"n={n} must be a multiple of world_size * {min_bn} ({world * min_bn})")
        if k % BLOCK_K != 0 or k < 256:
            raise ValueError(f"k={k} must be a multiple of 128 and >= 256")
        if m_max < 1:
            raise ValueError(f"m_max must be >= 1, got {m_max}")
        if mode not in ("fused", "split"):
            raise ValueError(f"mode must be 'fused' or 'split', got {mode!r}")
        if sdma_queues < 1:
            raise ValueError(f"sdma_queues must be >= 1, got {sdma_queues}")
        if block_m is not None and block_m not in (64, 128, 256):
            raise ValueError(f"block_m must be None, 64, 128, or 256, got {block_m}")
        if chunks is not None and not (1 <= chunks <= MAX_CHUNKS):
            raise ValueError(f"chunks must be None or in [1, {MAX_CHUNKS}], got {chunks}")

        self.comm = comm
        self.rank = rank
        self.world_size = world
        self.n = n
        self.k = k
        self.transport = transport
        self.war_credit = bool(war_credit)
        self.m_granule = 64 if (transport == "cu" or block_m == 64 or m_max < 128) else 128
        self.m_max = self.padded_m(m_max)
        self.shard_n = n // world
        self.quant = quant
        self.mode = mode
        self.sdma_queues = sdma_queues
        self.chunks = chunks
        self._fixed_block_m = block_m
        self.single_kernel = single_kernel
        self.wt_staging = wt_staging
        self._closed = False
        self._pad_buf = None
        self._kernels: dict[tuple[str, int], object] = {}

        self.layout = _GemmA2aWindowLayout(world, self.m_max, n, max_chunks=MAX_CHUNKS)
        self.window_bytes = self.layout.window_bytes

        reqs = CCODevCommRequirements()
        reqs.sdma_queue_count = 0 if transport == "cu" else sdma_queues
        self.dev_comm = comm.create_dev_comm(reqs)
        if self.dev_comm.lsa_size != world:
            raise RuntimeError("RustGemmA2AOp needs every rank in one LSA domain (one node)")
        self._sdma_avail = (
            transport != "cu"
            and _sdma_enabled_in_env()
            and self.dev_comm.sdma_num_queue >= sdma_queues
            and (n % (world * BLOCK_N) == 0)
        )
        if transport == "sdma" and not self._sdma_avail:
            raise RuntimeError(
                f"RustGemmA2AOp transport='sdma' needs MORI_ENABLE_SDMA=1 and {sdma_queues} SDMA queue(s), "
                f"got sdma_num_queue={self.dev_comm.sdma_num_queue}"
            )

        self._mem = comm.alloc_mem(self.window_bytes)
        self.win = None
        try:
            self.win = comm.register_window(self._mem.ptr, self._mem.size)
            _hip.memset(self._mem.ptr, 0, self.window_bytes)
            _hip.synchronize()
            comm.barrier()
            self._k_drain = get_kernel("mori_a2a_sdma_drain") if self._sdma_avail else None
            self._k_scatter = get_kernel("mori_a2a_sdma_scatter") if self._sdma_avail else None
        except Exception:
            self.close()
            raise

    @staticmethod
    def window_bytes_for(world_size: int, *, n: int, m_max: int) -> int:
        mp = ((m_max + 127) // 128) * 128
        return _GemmA2aWindowLayout(world_size, mp, n, max_chunks=MAX_CHUNKS).window_bytes

    def padded_m(self, m: int) -> int:
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        return ((m + self.m_granule - 1) // self.m_granule) * self.m_granule

    def pad_rows(self, x, m_pad: int):
        import torch

        if x.ndim != 2:
            raise ValueError(f"pad_rows expects a 2-D tensor, got shape {tuple(x.shape)}")
        m, cols = x.shape
        if m_pad < m:
            raise ValueError(f"m_pad={m_pad} < m={m}")
        if m_pad == m:
            return x
        if self._pad_buf is None or self._pad_buf.shape != (m_pad, cols) or self._pad_buf.dtype != x.dtype:
            self._pad_buf = torch.zeros((m_pad, cols), dtype=x.dtype, device=x.device)
        else:
            self._pad_buf[m:].zero_()
        self._pad_buf[:m].copy_(x)
        return self._pad_buf

    def transport_for(self, m: int) -> str:
        if self._fixed_block_m == 64 or m % 128 != 0:
            return "cu"
        return _resolve_transport(self.transport, m=m, world=self.world_size, sdma_avail=self._sdma_avail)

    def tile_for(self, m: int) -> tuple[int, int]:
        tr = self.transport_for(m)
        if self._fixed_block_m is not None:
            return (64, 128) if self._fixed_block_m == 64 else (self._fixed_block_m, 256)
        bm, bn = _default_gemm_a2a_block_m(m, self.n, transport=tr)
        if bn == 256 and self.shard_n % 256 != 0:
            return (64, 128)
        return (bm, bn)

    def block_m_for(self, m: int) -> int:
        return self.tile_for(m)[0]

    def chunks_for(self, m: int) -> int:
        bm = self.block_m_for(m)
        if self.chunks is not None:
            return self.chunks
        return _default_gemm_a2a_chunks(m, self.n, self.world_size, bm)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this RustGemmA2AOp has been closed")

    def _get_gemm_kernel(self, m: int, bm: int, bn: int, tr: str):
        if tr == "cu":
            kname = f"gemm_a2a_fp8_{bm}x{bn}_cu_1k"
        else:
            use_8w = bm == 256 and self.k > 8192 and (self.mode == "split" or self.single_kernel or self.wt_staging)
            wtag = "_8w" if use_8w else ""
            if self.mode == "split":
                kname = f"gemm_a2a_fp8_{bm}x256{wtag}_split"
            elif self.single_kernel:
                kname = f"gemm_a2a_fp8_{bm}x256{wtag}_fused_1k"
            elif self.wt_staging:
                kname = f"gemm_a2a_fp8_{bm}x256{wtag}_fused_wt"
            else:
                kname = f"gemm_a2a_fp8_{bm}x256_fused"
        key = (kname, m)
        kern = self._kernels.get(key)
        if kern is None:
            kern = self._kernels[key] = get_kernel(kname, {"m": m, "n_dim": self.n, "k": self.k})
        return kern

    def _phase_vals(self, m: int) -> dict:
        L = self.layout
        return {
            "dev_comm": self.dev_comm.ptr,
            "win": self.win.handle,
            "rank": self.rank,
            "world_size": self.world_size,
            "queues": self.sdma_queues,
            "start_off": L.start_off,
            "flag_off": L.flag_off,
            "credit_off": L.credit_off,
            "staging_off": L.staging_off,
            "my_recv_slot": L.recv_slot_off(self.rank),
            "slab_bytes": m * self.shard_n * 2,
            "cap_slab_bytes": L.cap_slab_bytes,
            "war_credit": 1,
        }

    def self_test(self) -> None:
        """Collective SDMA/LSA health check across all ranks."""
        self._check_open()
        if self._k_scatter is None:
            # Pure CU transport (`transport='cu'` or `MORI_ENABLE_SDMA=0`): verify LSA window & barrier.
            if self.dev_comm.lsa_size != self.world_size or self.win is None:
                raise RuntimeError("gemm_a2a CU self-test failed: LSA window is not initialized")
            _hip.synchronize()
            self.comm.barrier()
            return
        L = self.layout
        slab = self.m_max * self.shard_n * 2
        for dst in range(self.world_size):
            val = (self.rank * 17 + dst + 1) & 0xFF
            _hip.memset(self._mem.ptr + L.staging_off + dst * L.cap_slab_bytes, val, slab)
        _hip.memset(self._mem.ptr + L.recv_slot_off(self.rank), (self.rank * 17 + self.rank + 1) & 0xFF, slab)
        _hip.synchronize()
        self.comm.barrier()
        self._k_scatter.launch(self._phase_vals(self.m_max), (1, 1, 1), {}, {}, _cur_stream(), check=False)
        _hip.synchronize()
        self.comm.barrier()
        for src in range(self.world_size):
            exp = (src * 17 + self.rank + 1) & 0xFF
            got = _hip.memcpy_dtoh(self._mem.ptr + L.recv_slot_off(src), 64)
            if not all(b == exp for b in got):
                raise RuntimeError(
                    f"gemm_a2a self-test failed: recv block from rank {src} holds {got[0]}, expected {exp}"
                )

    def __call__(self, a_fp8, b_preshuffled, a_scale, b_scale, *, stream=None):
        import torch

        self._check_open()
        if a_fp8.ndim != 2:
            raise ValueError(f"a_fp8 must be 2-D, got shape {tuple(a_fp8.shape)}")
        m, k = a_fp8.shape
        if k != self.k:
            raise ValueError(f"a_fp8 k={k} != op.k={self.k}")
        if m % self.m_granule != 0 or m > self.m_max:
            raise ValueError(f"M={m} must be a multiple of {self.m_granule} and <= m_max={self.m_max}")
        _validate_fp8_gemm_inputs(
            a_fp8, b_preshuffled, a_scale, b_scale,
            exp_a_shape=(m, self.k), exp_b_shape=(self.n, self.k), m=m, n=self.n,
        )
        tr = self.transport_for(m)
        bm, bn = self.tile_for(m)
        ch = 1 if tr == "cu" else self.chunks_for(m)
        if (m // bm) % ch != 0:
            raise ValueError(f"chunks={ch} must divide M//block_m={m // bm}")
        mtpc = (m // bm) // ch
        nbpp = (self.n // bn) // self.world_size
        L = self.layout

        kern = self._get_gemm_kernel(m, bm, bn, tr)
        rvals = {
            "ptr_a": a_fp8.data_ptr(),
            "ptr_b": b_preshuffled.data_ptr(),
            "ptr_c": self._mem.ptr + L.staging_off,
            "m": m,
            "n_dim": self.n,
            "k": self.k,
            "kb": self.k // BLOCK_K,
            "ptr_sfa": a_scale.data_ptr(),
            "ptr_sfb": b_scale.data_ptr(),
            "dev_comm": self.dev_comm.ptr,
            "win": self.win.handle,
            "rank": self.rank,
            "world_size": self.world_size,
            "queues": self.sdma_queues,
            "chunks": ch,
            "m_tiles_per_chunk": mtpc,
            "n_blocks_per_peer": nbpp,
            "shard_n": self.shard_n,
            "cap_slab_bytes": L.cap_slab_bytes,
            "chunk_bytes": mtpc * bm * self.shard_n * 2,
            "staging_off": L.staging_off,
            "my_recv_slot": L.recv_slot_off(self.rank),
            "recv_rel_off": L.recv_slot_off(self.rank) - L.staging_off,
            "counter_off": L.counter_off,
            "lock_off": L.lock_off,
            "flag_off": L.flag_off,
            "credit_off": L.credit_off,
            "war_credit": 1 if self.war_credit else 0,
            "self_to_recv": 1,
            "start_off": L.start_off,
        }
        grid = ((m // bm) * (self.n // bn), 1, 1)
        st = _cur_stream(stream)
        kern.launch(rvals, grid, {}, {}, st, check=False)
        if tr == "sdma":
            if self.mode == "split":
                self._k_scatter.launch(self._phase_vals(m), (1, 1, 1), {}, {}, st, check=False)
            elif not self.single_kernel:
                self._k_drain.launch(self._phase_vals(m), (1, 1, 1), {}, {}, st, check=False)

        if m == self.m_max:
            return _gpu_tensor_view(self._mem.ptr + L.recv_off, (self.world_size * m, self.shard_n), torch.bfloat16)
        # When m < m_max, slabs sit at cap_slab_bytes stride; compact on the caller's stream!
        full = _gpu_tensor_view(self._mem.ptr + L.recv_off, (self.world_size, self.m_max, self.shard_n), torch.bfloat16)
        with _stream_ctx(stream):
            return full[:, :m, :].reshape(self.world_size * m, self.shard_n)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.win is not None:
            self.win.close()
        if self._mem is not None:
            self._mem.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ------------------------------------------------------------------------------------------------
# RustA2aGemmOp (Ulysses All-to-All + FP8 PTPC GEMM over Mori CCO SDMA)
# ------------------------------------------------------------------------------------------------


def _default_a2a_gemm_chunks(m: int, world: int) -> int:
    m_tiles = m // 256
    raw = max(1, m // 2048) if world < 8 else (1 if m <= 2048 else m // 1024)
    c = min(raw, MAX_CHUNKS, m_tiles)
    while c > 1 and m_tiles % c != 0:
        c -= 1
    return max(1, c)


def _default_a2a_gemm_wait(m: int, world: int) -> str:
    if world == 8 and m >= 4096:
        return "tile"
    return "segment"


class _A2aGemmWindowLayout:
    """Exact Mori ``A2aGemmConfig`` window layout: ``[ control (4 KiB) | send[P][M][K/P] | recv[P][M][K/P] ]``."""

    def __init__(self, world_size: int, m_local: int, k: int):
        self.world_size = world_size
        self.m_local = m_local
        self.k = k
        self.k_shard = k // world_size
        self.epoch_off = 0
        self.sig_base_off = 128
        self.bar_off = 256
        # bar_off + 64 = 320 is used for inline_bar1's CTA completion counter (well inside 4 KiB control).
        self.send_off = 4096
        self.slab_bytes = m_local * self.k_shard
        self.recv_off = self.send_off + world_size * self.slab_bytes
        self.window_bytes = self.recv_off + world_size * self.slab_bytes

    def recv_slot_off(self, src_rank: int) -> int:
        return self.recv_off + src_rank * self.slab_bytes


class RustA2aGemmOp:
    """Native RustDSL Ulysses All-to-All + FP8 PTPC GEMM over Mori CCO SDMA.

    Drop-in compatible with ``mori.ops.a2a_gemm.A2aGemmOp``.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        mode: str = "fused",
        transport: str = "auto",
        chunks: int | None = None,
        wait: str | None = None,
        acquire: str = "inv",
        block_m: int | None = None,
        waves: int = 8,
        sdma_queues: int = 1,
        single_kernel: bool = True,
        verify_abi: bool = True,
    ):
        from mori.cco import CCODevCommRequirements

        if verify_abi:
            verify_mori_cco_abi()
        if transport not in ("auto", "sdma", "cu"):
            raise ValueError(f"transport must be 'auto', 'sdma', or 'cu', got {transport!r}")

        uncached_env = os.environ.get("CCO_UNCACHED_WINDOW", "1").lower() not in ("0", "false", "off")
        if acquire == "none" and not uncached_env:
            raise ValueError("acquire='none' requires an uncached CCO window (CCO_UNCACHED_WINDOW != 0)")
        if block_m is not None and block_m not in (64, 128, 256):
            raise ValueError(f"block_m must be None, 64, 128, or 256, got {block_m}")
        if waves not in (4, 8):
            raise ValueError(f"waves must be 4 or 8, got {waves}")

        world = comm.nranks
        rank = comm.rank
        if not (2 <= world <= MAX_WORLD):
            raise ValueError(f"world_size must be in [2, {MAX_WORLD}], got {world}")
        min_bn = 128 if transport == "cu" else BLOCK_N
        if n % min_bn != 0:
            raise ValueError(f"n={n} must be a multiple of {min_bn}")
        if k % (world * BLOCK_K) != 0 or k < 256:
            raise ValueError(f"k={k} must be a multiple of world_size * 128 and >= 256")
        if m_max < 1:
            raise ValueError(f"m_max must be >= 1, got {m_max}")
        if mode not in ("fused", "split"):
            raise ValueError(f"mode must be 'fused' or 'split', got {mode!r}")
        if wait not in (None, "tile", "segment"):
            raise ValueError(f"wait must be None, 'tile', or 'segment', got {wait!r}")
        if acquire not in ("inv", "none"):
            raise ValueError(f"acquire must be 'inv' or 'none', got {acquire!r}")
        if chunks is not None and not (1 <= chunks <= MAX_CHUNKS):
            raise ValueError(f"chunks must be None or in [1, {MAX_CHUNKS}], got {chunks}")

        self.comm = comm
        self.rank = rank
        self.world_size = world
        self.n = n
        self.k = k
        self.k_shard = k // world
        self.transport = transport
        self.m_granule = 64 if (transport == "cu" or block_m in (64, 128) or m_max < 256) else 256
        self.m_max = self.padded_m(m_max)
        if 2 * self.m_max * k >= (1 << 31):
            raise ValueError("2 * m_max * k must stay below 2 GiB (32-bit buffer descriptor limit)")
        self.mode = mode
        self.chunks = chunks
        self.wait = wait
        self.acquire = acquire
        self._fixed_block_m = block_m
        self.waves = waves
        self.sdma_queues = sdma_queues
        self.single_kernel = single_kernel
        self._closed = False
        self._outs: dict[int, object] = {}
        self._kernels: dict[tuple[str, int], object] = {}

        self.layout = _A2aGemmWindowLayout(world, self.m_max, k)
        self.window_bytes = self.layout.window_bytes

        reqs = CCODevCommRequirements()
        reqs.sdma_queue_count = 0 if transport == "cu" else sdma_queues
        self.dev_comm = comm.create_dev_comm(reqs)
        if self.dev_comm.lsa_size != world:
            raise RuntimeError("RustA2aGemmOp needs every rank in one LSA domain (one node)")
        self._sdma_avail = (
            transport != "cu"
            and _sdma_enabled_in_env()
            and self.dev_comm.sdma_num_queue >= sdma_queues
            and (n % BLOCK_N == 0)
        )
        if transport == "sdma" and not self._sdma_avail:
            raise RuntimeError(
                f"RustA2aGemmOp transport='sdma' needs MORI_ENABLE_SDMA=1 and {sdma_queues} SDMA queue(s), "
                f"got sdma_num_queue={self.dev_comm.sdma_num_queue}"
            )

        self._mem = comm.alloc_mem(self.window_bytes)
        self.win = None
        try:
            self.win = comm.register_window(self._mem.ptr, self._mem.size)
            _hip.memset(self._mem.ptr, 0, self.window_bytes)
            _hip.synchronize()
            comm.barrier()

            if self._sdma_avail:
                self._k_arm = get_kernel("mori_a2a_gemm_arm")
                self._k_push = get_kernel("mori_a2a_gemm_push")
                self._k_bar0 = get_kernel("mori_a2a_gemm_barrier0")
                self._k_bar1 = get_kernel("mori_a2a_gemm_barrier1")
                self._k_arm.launch(self._phase_vals(self.m_max, 1), (1, 1, 1), {}, {}, _cur_stream(), check=False)
                _hip.synchronize()
                comm.barrier()
            else:
                self._k_arm = self._k_push = self._k_bar0 = self._k_bar1 = None
        except Exception:
            self.close()
            raise

    @staticmethod
    def window_bytes_for(world_size: int, *, k: int, m_max: int) -> int:
        mp = ((m_max + 255) // 256) * 256
        return 4096 + 2 * mp * k

    def padded_m(self, m: int) -> int:
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        g = getattr(self, "m_granule", 256)
        return ((m + g - 1) // g) * g

    def transport_for(self, m: int) -> str:
        if self._fixed_block_m == 64 or m % 256 != 0:
            return "cu"
        cu_max_m = 2048 if (self.chunks is None or self.chunks >= 4) else 1024
        return _resolve_transport(
            self.transport, m=m, world=self.world_size, sdma_avail=self._sdma_avail, cu_max_m=cu_max_m
        )

    def tile_for(self, m: int) -> tuple[int, int]:
        tr = self.transport_for(m)
        if self._fixed_block_m is not None:
            return (64, 128) if self._fixed_block_m == 64 else (self._fixed_block_m, 256)
        if tr == "cu":
            # Reserve headroom for dedicated CU Push CTAs so GEMM + Push fit in a single 256-CU wave.
            if m < 128 or (m <= 256 and (m // 64) * (self.n // 128) <= 128):
                return (64, 128)
            if m % 256 != 0 or (m // 256) * (self.n // 256) < 128:
                return (128, 256)
            return (256, 256)
        return (256, 256)

    def chunks_for(self, m: int, *, tr: str | None = None, bm: int | None = None) -> int:
        if self.chunks is not None:
            return self.chunks
        if tr == "cu":
            mt = m // (bm or self.tile_for(m)[0])
            raw = max(1, min(4, mt))
            while raw > 1 and (mt % raw != 0 or ((m * self.k_shard) // raw) % 4096 != 0):
                raw -= 1
            return max(1, raw)
        return _default_a2a_gemm_chunks(m, self.world_size)

    def wait_for(self, m: int) -> str:
        if self.wait is not None:
            return self.wait
        return _default_a2a_gemm_wait(m, self.world_size)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this RustA2aGemmOp has been closed")

    def send_buffer(self, m: int):
        import torch

        self._check_open()
        if m % self.m_granule != 0 or m < self.m_granule or m > self.m_max:
            raise ValueError(f"m={m} must be a multiple of {self.m_granule} in [{self.m_granule}, {self.m_max}]")
        return _gpu_tensor_view(self._mem.ptr + self.layout.send_off, (self.world_size * m, self.k_shard), torch.float8_e4m3fn)

    def _phase_vals(self, m: int, ch: int) -> dict:
        L = _A2aGemmWindowLayout(self.world_size, m, self.k)
        return {
            "dev_comm": self.dev_comm.ptr,
            "win": self.win.handle,
            "rank": self.rank,
            "world_size": self.world_size,
            "queues": self.sdma_queues,
            "epoch_off": L.epoch_off,
            "sig_base_off": L.sig_base_off,
            "bar_off": L.bar_off,
            "send_off": L.send_off,
            "my_recv_slot": L.recv_slot_off(self.rank),
            "slab_bytes": L.slab_bytes,
            "chunks": ch,
            "chunk_bytes": L.slab_bytes // ch,
        }

    def block_m_for(self, m: int) -> int:
        return self.tile_for(m)[0]

    def _get_gemm_kernel(self, m: int, wait_mode: str, bm: int, bn: int, tr: str):
        if tr == "cu":
            sfx = "" if self.acquire == "inv" else "_an"
            kname = f"a2a_gemm_fp8_{bm}x{bn}_cu_1k{sfx}"
        else:
            wtag = "8w_" if (self.waves == 8 and bm == 256) else ""
            if self.mode == "split":
                kname = f"a2a_gemm_fp8_256x256_{wtag}plain"
            elif self.single_kernel:
                sfx = "_inv" if self.acquire == "inv" else ""
                kname = f"a2a_gemm_fp8_{bm}x256_{wtag}{'tile' if wait_mode == 'tile' else 'seg'}_1k{sfx}"
            else:
                sfx = "" if self.acquire == "inv" else "_an"
                kname = f"a2a_gemm_fp8_256x256_{'tile' if wait_mode == 'tile' else 'seg'}{sfx}"
        key = (kname, m)
        kern = self._kernels.get(key)
        if kern is None:
            kern = self._kernels[key] = get_kernel(kname, {"m": m, "n_dim": self.n, "k": self.k})
        return kern

    def self_test(self) -> None:
        """Collective SDMA/LSA remote-signal exchange check across all ranks."""
        self._check_open()
        if self._k_push is None:
            if self.dev_comm.lsa_size != self.world_size or self.win is None:
                raise RuntimeError("a2a_gemm CU self-test failed: LSA window is not initialized")
            _hip.synchronize()
            self.comm.barrier()
            return
        L = self.layout
        for dst in range(self.world_size):
            _hip.memset(self._mem.ptr + L.send_off + dst * L.slab_bytes, (self.rank + 1) & 0xFF, L.slab_bytes)
        _hip.synchronize()
        self.comm.barrier()
        pvals = self._phase_vals(self.m_max, 1)
        st = _cur_stream()
        self._k_push.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
        self._k_bar0.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
        self._k_bar1.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
        _hip.synchronize()
        self.comm.barrier()
        for src in range(self.world_size):
            if src == self.rank:
                continue
            exp = (src + 1) & 0xFF
            got = _hip.memcpy_dtoh(self._mem.ptr + L.recv_slot_off(src), 64)
            if not all(b == exp for b in got):
                raise RuntimeError(f"a2a_gemm self-test failed: recv slab from rank {src} holds {got[0]}, expected {exp}")

    def __call__(self, a_fp8, b_preshuffled, a_scale, b_scale, *, stream=None):
        import torch

        self._check_open()
        if a_fp8.ndim != 2:
            raise ValueError(f"a_fp8 must be 2-D, got shape {tuple(a_fp8.shape)}")
        pm, ks = a_fp8.shape
        if ks != self.k_shard or pm % self.world_size != 0:
            raise ValueError(f"a_fp8 must be [P*M, K/P] with K/P={self.k_shard}, got {tuple(a_fp8.shape)}")
        m = pm // self.world_size
        if m % self.m_granule != 0 or m > self.m_max:
            raise ValueError(f"M={m} must be a multiple of {self.m_granule} and <= m_max={self.m_max}")
        _validate_fp8_gemm_inputs(
            a_fp8, b_preshuffled, a_scale, b_scale,
            exp_a_shape=(self.world_size * m, self.k_shard), exp_b_shape=(self.n, self.k), m=m, n=self.n,
        )

        L = _A2aGemmWindowLayout(self.world_size, m, self.k)
        sb_ptr = self._mem.ptr + L.send_off
        if a_fp8.data_ptr() != sb_ptr:
            with _stream_ctx(stream):
                self.send_buffer(m).copy_(a_fp8.contiguous())

        tr = self.transport_for(m)
        if tr == "cu":
            bm, bn = self.tile_for(m)
            ch = self.chunks_for(m, tr="cu", bm=bm)
            if (m // bm) % ch != 0:
                raise ValueError(f"chunks={ch} must divide M//{bm}={m // bm}")
            wait_mode = "segment"
        else:
            ch = self.chunks_for(m, tr="sdma")
            bm = 256 if (self.mode == "split" or not self.single_kernel) else self.block_m_for(m)
            bn = BLOCK_N
            if (m // bm) % ch != 0:
                bm = 256
            if (m // bm) % ch != 0:
                raise ValueError(f"chunks={ch} must divide M//{bm}={m // bm}")
            wait_mode = self.wait_for(m)
        out = self._outs.get(m)
        if out is None:
            out = self._outs[m] = torch.empty((m, self.n), dtype=torch.bfloat16, device=a_fp8.device)

        kern = self._get_gemm_kernel(m, wait_mode, bm, bn, tr)
        rvals = {
            "ptr_a": sb_ptr,
            "ptr_b": b_preshuffled.data_ptr(),
            "ptr_c": out.data_ptr(),
            "m": m,
            "n_dim": self.n,
            "k": self.k,
            "kb": self.k // BLOCK_K,
            "ptr_sfa": a_scale.data_ptr(),
            "ptr_sfb": b_scale.data_ptr(),
            "dev_comm": self.dev_comm.ptr,
            "win": self.win.handle,
            "rank": self.rank,
            "world_size": self.world_size,
            "queues": self.sdma_queues,
            "chunks": ch,
            "m_tiles_per_chunk": (m // bm) // ch,
            "k_shard": self.k_shard,
            "slab_bytes": L.slab_bytes,
            "chunk_bytes": L.slab_bytes // ch,
            "send_off": L.send_off,
            "my_recv_slot": L.recv_slot_off(self.rank),
            "sig_base_off": L.sig_base_off,
            "recv_rel_off": L.recv_off - L.send_off,
            "epoch_off": L.epoch_off,
            "bar_off": L.bar_off,
        }
        st = _cur_stream(stream)
        if tr == "cu":
            num_push = (self.world_size - 1) * ch
            grid = ((m // bm) * (self.n // bn) + num_push, 1, 1)
            kern.launch(rvals, grid, {}, {}, st, check=False)
        else:
            grid = ((m // bm) * (self.n // bn), 1, 1)
            pvals = self._phase_vals(m, ch)
            if self.mode == "split":
                self._k_push.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
                self._k_bar0.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
                kern.launch(rvals, grid, {}, {}, st, check=False)
                self._k_bar1.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
            else:
                kern.launch(rvals, grid, {}, {}, st, check=False)
                if not self.single_kernel:
                    self._k_bar1.launch(pvals, (1, 1, 1), {}, {}, st, check=False)
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.win is not None:
            self.win.close()
        if self._mem is not None:
            self._mem.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


__all__ = ["RustGemmA2AOp", "RustA2aGemmOp", "verify_mori_cco_abi", "EXPECTED_CCO_ABI"]
