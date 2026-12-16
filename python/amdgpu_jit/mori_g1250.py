"""MI450 (`gfx1250`, wave32) intranode Mori CCO communication & fused TDM+WMMA GEMM+Comm operators.

Provides:
  - `RustG1250CommOp`: standalone intranode All-to-All (`cu` + `sdma`), All-Gather (`cu` + split-phase
    `sdma`), BF16 All-Reduce (`1shot` + fused single-kernel `2stage` Reduce-Scatter+Broadcast), and
    LSA barrier over Mori CCO `Communicator` + `RegisteredWindow`.
  - `RustG1250GemmCommOp`: zero-copy fused MI450 TDM + WMMA GEMM (`bf16` and `mxfp8`) + intranode
    All-to-All (`mode="a2a"`), All-Gather (`mode="ag"`), and All-Reduce (`mode="ar"`).
"""

from __future__ import annotations

import os
from typing import Optional

from . import _hip
from ._compile import get_kernel


def _cur_stream(stream=None) -> int:
    if stream is not None:
        return int(getattr(stream, "cuda_stream", stream))
    import torch

    return int(torch.cuda.current_stream().cuda_stream)


def _sdma_env_on() -> bool:
    return os.environ.get("MORI_ENABLE_SDMA", "0") in ("1", "true", "TRUE", "on", "ON")


def _gpu_view(ptr: int, shape: tuple[int, ...], dtype):
    from mori.tensor_utils import from_gpu_ptr

    return from_gpu_ptr(ptr, shape, dtype)


class RustG1250CommOp:
    """Standalone MI450 (`gfx1250`) intranode collective op over Mori CCO (LSA CU + SDMA)."""

    HEADER_BYTES = 4096
    BAR_OFF = 0        # [0..64) inbox, [64..68) done_cnt
    EPOCH_OFF = 128
    CREDIT_OFF = 256
    SDMA_EP_OFF = 512
    SDMA_WAIT_EP_OFF = 576
    LSA_BAR_OFF = 1024
    LSA_EP_OFF = 1152

    def __init__(self, comm, *, max_bytes: int, sdma_queues: int = 1):
        """`max_bytes`: maximum per-rank buffer size (i.e. full gathered/reduced tensor bytes, % 4096 == 0)."""
        from mori.cco import CCODevCommRequirements

        if max_bytes < 4096 or max_bytes % 4096 != 0:
            raise ValueError(f"max_bytes must be a multiple of 4096, got {max_bytes}")
        self.comm = comm
        self.rank = comm.rank
        self.world_size = comm.nranks
        self.max_bytes = max_bytes
        self.sdma_queues = sdma_queues
        self._closed = False

        reqs = CCODevCommRequirements()
        reqs.sdma_queue_count = sdma_queues if _sdma_env_on() else 0
        self.dev_comm = comm.create_dev_comm(reqs)
        if self.dev_comm.lsa_size != self.world_size:
            raise RuntimeError("RustG1250CommOp requires all ranks in one intranode LSA domain")
        self._sdma_avail = _sdma_env_on() and self.dev_comm.sdma_num_queue >= sdma_queues

        # Symmetric window: [header 4 KiB | send (max_bytes) | recv (max_bytes)]
        self.send_off = self.HEADER_BYTES
        self.recv_off = self.send_off + max_bytes
        self.window_bytes = self.recv_off + max_bytes

        self._mem = comm.alloc_mem(self.window_bytes)
        self.win = None
        try:
            self.win = comm.register_window(self._mem.ptr, self._mem.size)
            _hip.memset(self._mem.ptr, 0, self.window_bytes)
            _hip.synchronize()
            comm.barrier()
            self._k_bar = get_kernel("mori_g1250_lsa_barrier")
            self._k_a2a_cu = get_kernel("mori_g1250_a2a_cu")
            self._k_ag_cu = get_kernel("mori_g1250_ag_cu")
            self._k_ar1 = get_kernel("mori_g1250_ar_bf16_1shot")
            self._k_ar2 = get_kernel("mori_g1250_ar_bf16_2stage")
            if self._sdma_avail:
                self._k_a2a_sdma = get_kernel("mori_g1250_a2a_sdma")
                self._k_ag_start = get_kernel("mori_g1250_ag_sdma_start")
                self._k_ag_wait = get_kernel("mori_g1250_ag_sdma_wait")
            else:
                self._k_a2a_sdma = self._k_ag_start = self._k_ag_wait = None
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "RustG1250CommOp":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.win is not None:
                self.win.close()
        finally:
            self.win = None
            if getattr(self, "_mem", None) is not None:
                self._mem.close()
                self._mem = None
            if getattr(self, "dev_comm", None) is not None:
                self.dev_comm.close()
                self.dev_comm = None

    def send_view(self, shape: tuple[int, ...], dtype):
        return _gpu_view(self._mem.ptr + self.send_off, shape, dtype)

    def recv_view(self, shape: tuple[int, ...], dtype):
        return _gpu_view(self._mem.ptr + self.recv_off, shape, dtype)

    def _pick_ctas_per_peer(self, slab_bytes: int) -> int:
        # Pick largest power-of-two ctas_per_peer keeping slice_bytes >= 4096 and total CTAs <= 128
        max_cpp = max(1, min(32, 128 // self.world_size))
        cpp = 1
        while cpp * 2 <= max_cpp and (slab_bytes % (cpp * 2 * 4096) == 0):
            cpp *= 2
        return cpp

    def lsa_barrier(self, *, stream=None) -> None:
        self._k_bar.launch(
            {
                "win": self.win.handle,
                "rank": self.rank,
                "world_size": self.world_size,
                "bar_off": self.LSA_BAR_OFF,
                "epoch_off": self.LSA_EP_OFF,
            },
            (1, 1, 1),
            {},
            {},
            _cur_stream(stream),
            check=False,
        )

    def all_to_all(self, slab_bytes: int, *, transport: str = "auto", stream=None):
        """All-to-All of `world_size` slabs of `slab_bytes` (`send_view` -> `recv_view`)."""
        if slab_bytes % 4096 != 0 or slab_bytes * self.world_size > self.max_bytes:
            raise ValueError(f"invalid slab_bytes={slab_bytes}")
        tr = transport
        if tr == "auto":
            tr = "sdma" if (self._sdma_avail and slab_bytes >= (8 << 20)) else "cu"
        st = _cur_stream(stream)
        if tr == "sdma":
            if self._k_a2a_sdma is None:
                raise RuntimeError("SDMA not available (set MORI_ENABLE_SDMA=1)")
            nctas = max(1, min(32, slab_bytes // 4096))
            self._k_a2a_sdma.launch(
                {
                    "dev_comm": self.dev_comm.ptr,
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "slab_bytes": slab_bytes,
                    "send_off": self.send_off,
                    "recv_off": self.recv_off,
                    "credit_off": self.CREDIT_OFF,
                    "epoch_off": self.SDMA_EP_OFF,
                    "num_ctas": nctas,
                },
                (nctas, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        else:
            cpp = self._pick_ctas_per_peer(slab_bytes)
            self._k_a2a_cu.launch(
                {
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "ctas_per_peer": cpp,
                    "slab_bytes": slab_bytes,
                    "slice_bytes": slab_bytes // cpp,
                    "send_off": self.send_off,
                    "recv_off": self.recv_off,
                    "bar_off": self.BAR_OFF,
                    "epoch_off": self.EPOCH_OFF,
                },
                (self.world_size * cpp, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        import torch

        return self.recv_view((self.world_size, slab_bytes), torch.uint8)

    def all_gather_sdma_start(self, slab_bytes: int, *, qid: int = 0, stream=None) -> None:
        """Async split-phase SDMA All-Gather START (in-place on `recv_view[rank]`)."""
        if self._k_ag_start is None:
            raise RuntimeError("SDMA not available (set MORI_ENABLE_SDMA=1)")
        self._k_ag_start.launch(
            {
                "dev_comm": self.dev_comm.ptr,
                "win": self.win.handle,
                "rank": self.rank,
                "world_size": self.world_size,
                "qid": qid,
                "slab_bytes": slab_bytes,
                "dst_off": self.recv_off,
                "credit_off": self.CREDIT_OFF,
                "epoch_off": self.SDMA_EP_OFF,
            },
            (1, 1, 1),
            {},
            {},
            _cur_stream(stream),
            check=False,
        )

    def all_gather_sdma_wait(self, *, qid: int = 0, stream=None) -> None:
        """Async split-phase SDMA All-Gather WAIT."""
        if self._k_ag_wait is None:
            raise RuntimeError("SDMA not available (set MORI_ENABLE_SDMA=1)")
        self._k_ag_wait.launch(
            {
                "dev_comm": self.dev_comm.ptr,
                "win": self.win.handle,
                "rank": self.rank,
                "world_size": self.world_size,
                "qid": qid,
                "wait_epoch_off": self.SDMA_WAIT_EP_OFF,
            },
            (1, 1, 1),
            {},
            {},
            _cur_stream(stream),
            check=False,
        )

    def all_gather(self, slab_bytes: int, *, transport: str = "auto", stream=None):
        """All-Gather of `slab_bytes` per rank (`send_view[:slab]` or in-place `recv_view[rank]` -> `recv_view`)."""
        if slab_bytes % 4096 != 0 or slab_bytes * self.world_size > self.max_bytes:
            raise ValueError(f"invalid slab_bytes={slab_bytes}")
        tr = transport
        if tr == "auto":
            tr = "sdma" if (self._sdma_avail and slab_bytes >= (8 << 20)) else "cu"
        st = _cur_stream(stream)
        if tr == "sdma":
            self.all_gather_sdma_start(slab_bytes, stream=st)
            self.all_gather_sdma_wait(stream=st)
        else:
            cpp = self._pick_ctas_per_peer(slab_bytes)
            self._k_ag_cu.launch(
                {
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "ctas_per_peer": cpp,
                    "slab_bytes": slab_bytes,
                    "slice_bytes": slab_bytes // cpp,
                    "src_off": self.send_off,
                    "dst_off": self.recv_off,
                    "bar_off": self.BAR_OFF,
                    "epoch_off": self.EPOCH_OFF,
                },
                (self.world_size * cpp, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        import torch

        return self.recv_view((self.world_size, slab_bytes), torch.uint8)

    def all_reduce_bf16(
        self,
        numel: int,
        *,
        algo: str = "auto",
        entry_barrier: bool = True,
        stream=None,
    ):
        """BF16 All-Reduce (`send_view` -> `recv_view`). `total_bytes = numel * 2`."""
        import torch

        total_bytes = numel * 2
        if total_bytes % 4096 != 0 or total_bytes > self.max_bytes:
            raise ValueError(f"total_bytes={total_bytes} must be a multiple of 4096 <= {self.max_bytes}")
        st = _cur_stream(stream)
        entry_bar = 1 if entry_barrier else 0

        use_2stage = (
            algo == "2stage"
            or (algo == "auto" and total_bytes >= (2 << 20) and (total_bytes // self.world_size) % 4096 == 0)
        )
        if use_2stage:
            shard_bytes = total_bytes // self.world_size
            if shard_bytes % 4096 != 0:
                raise ValueError(f"2stage AR requires shard_bytes={shard_bytes} % 4096 == 0")
            nctas = max(1, min(128, shard_bytes // 4096))
            self._k_ar2.launch(
                {
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "num_ctas": nctas,
                    "shard_bytes": shard_bytes,
                    "in_off": self.send_off,
                    "out_off": self.recv_off,
                    "bar_off": self.BAR_OFF,
                    "epoch_off": self.EPOCH_OFF,
                    "entry_bar": entry_bar,
                },
                (nctas, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        else:
            max_ctas = 128 if entry_barrier else 256
            nctas = max(1, min(max_ctas, total_bytes // 4096))
            self._k_ar1.launch(
                {
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "num_ctas": nctas,
                    "total_bytes": total_bytes,
                    "in_off": self.send_off,
                    "out_off": self.recv_off,
                    "bar_off": self.BAR_OFF,
                    "epoch_off": self.EPOCH_OFF,
                    "entry_bar": entry_bar,
                },
                (nctas, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        return self.recv_view((numel,), torch.bfloat16)


class RustG1250GemmCommOp:
    """Zero-copy fused MI450 (`gfx1250`) TDM + WMMA GEMM + Mori CCO Intranode Collective.

    - `mode="a2a"`: 1-kernel fused `GEMM(M, N, K)` -> column-sharded All-to-All `[world * M, N // world]` BF16.
    - `mode="ag"`:  1-kernel fused `GEMM(M, N, K)` -> All-Gather `[world * M, N]` BF16.
    - `mode="ar"`:  zero-copy `GEMM(M, N, K)` directly into symmetric LSA buffer + inline barrier ->
                    `mori_g1250_ar_bf16_{1shot,2stage}` (zero entry barrier, zero staging copy) -> `[M, N]` BF16.
    - `quant`: `"bf16"` or `"mxfp8"` (1x32 E8M0 scales).
    """

    HEADER_BYTES = 4096
    BAR_OFF = 0
    EPOCH_OFF = 128
    AR_BAR_OFF = 256
    AR_EPOCH_OFF = 384

    def __init__(
        self,
        comm,
        *,
        m_max: int,
        n: int,
        k: int,
        mode: str = "a2a",
        quant: str = "bf16",
        tile: str = "128x128w4",
        epi: str = "auto",
    ):
        from mori.cco import CCODevCommRequirements

        if mode not in ("a2a", "ag", "ar"):
            raise ValueError(f"mode must be 'a2a', 'ag', or 'ar', got {mode!r}")
        if quant not in ("bf16", "mxfp8"):
            raise ValueError(f"quant must be 'bf16' or 'mxfp8', got {quant!r}")
        if tile not in ("128x128w4", "256x256w4"):
            raise ValueError(f"tile must be '128x128w4' or '256x256w4', got {tile!r}")
        if epi not in ("auto", "tdm", "cu"):
            raise ValueError(f"epi must be 'auto', 'tdm', or 'cu', got {epi!r}")

        use_tdm = (epi == "tdm") or (epi == "auto" and quant == "mxfp8")
        if use_tdm and quant != "mxfp8":
            raise ValueError("TDM direct peer LSA store (`epi='tdm'`) currently supports quant='mxfp8'")

        self.comm = comm
        self.rank = comm.rank
        self.world_size = comm.nranks
        self.m_max = m_max
        self.n = n
        self.k = k
        self.mode = mode
        self.quant = quant
        self.tile = tile
        self.epi = "tdm" if use_tdm else "cu"
        self.bm = 256 if tile == "256x256w4" else 128
        self.bn = self.bm
        self._closed = False

        if mode == "a2a":
            if n % (self.world_size * self.bn) != 0:
                raise ValueError(f"a2a requires n={n} divisible by world*bn={self.world_size * self.bn}")
            self.shard_n = n // self.world_size
            self.slot_bytes_max = m_max * self.shard_n * 2
            self.recv_bytes_max = self.world_size * self.slot_bytes_max
            self.out_off = self.HEADER_BYTES
            self.window_bytes = self.out_off + self.recv_bytes_max
            sfx = "tdm_1k" if use_tdm else "cu_1k"
            kname = f"gemm_a2a_{quant}_g1250_{tile}_{sfx}"
        elif mode == "ag":
            if n % self.bn != 0:
                raise ValueError(f"ag requires n={n} divisible by bn={self.bn}")
            self.shard_n = n
            self.slot_bytes_max = m_max * n * 2
            self.recv_bytes_max = self.world_size * self.slot_bytes_max
            self.out_off = self.HEADER_BYTES
            self.window_bytes = self.out_off + self.recv_bytes_max
            sfx = "tdm_1k" if use_tdm else "cu_1k"
            kname = f"gemm_ag_{quant}_g1250_128x128w4_{sfx}"
        else:
            if n % self.bn != 0:
                raise ValueError(f"ar requires n={n} divisible by bn={self.bn}")
            self.shard_n = n
            self.slot_bytes_max = m_max * n * 2
            self.partial_off = self.HEADER_BYTES
            self.out_off = self.partial_off + self.slot_bytes_max
            self.window_bytes = self.out_off + self.slot_bytes_max
            sfx = "tdm_1k" if use_tdm else "1k"
            kname = f"gemm_ar_{quant}_g1250_128x128w4_{sfx}"

        reqs = CCODevCommRequirements()
        reqs.sdma_queue_count = 0
        self.dev_comm = comm.create_dev_comm(reqs)
        if self.dev_comm.lsa_size != self.world_size:
            raise RuntimeError("RustG1250GemmCommOp requires intranode LSA")

        self._mem = comm.alloc_mem(self.window_bytes)
        self.win = None
        try:
            self.win = comm.register_window(self._mem.ptr, self._mem.size)
            _hip.memset(self._mem.ptr, 0, self.window_bytes)
            _hip.synchronize()
            comm.barrier()
            self._k_gemm = get_kernel(kname)
            self._k_ar1 = get_kernel("mori_g1250_ar_bf16_1shot") if mode == "ar" else None
            self._k_ar2 = get_kernel("mori_g1250_ar_bf16_2stage") if mode == "ar" else None
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "RustG1250GemmCommOp":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.win is not None:
                self.win.close()
        finally:
            self.win = None
            if getattr(self, "_mem", None) is not None:
                self._mem.close()
                self._mem = None
            if getattr(self, "dev_comm", None) is not None:
                self.dev_comm.close()
                self.dev_comm = None

    def __call__(self, a, b, sa=None, sb=None, *, ar_algo: str = "auto", stream=None):
        import torch

        m = int(a.shape[0])
        if m % self.bm != 0 or m > self.m_max:
            raise ValueError(f"m={m} must be a multiple of {self.bm} <= {self.m_max}")
        st = _cur_stream(stream)

        if self.mode == "a2a":
            slot_bytes = m * self.shard_n * 2
            my_recv_slot = self.out_off + self.rank * slot_bytes
        elif self.mode == "ag":
            slot_bytes = m * self.n * 2
            my_recv_slot = self.out_off + self.rank * slot_bytes
        else:
            slot_bytes = m * self.n * 2
            my_recv_slot = self.partial_off

        vals = {
            "a": a.data_ptr(),
            "b": b.data_ptr(),
            "c": self._mem.ptr + self.out_off,  # unused by comm epilogue; satisfies MxAbi contract
            "m": m,
            "n": self.n,
            "k": self.k,
            "win": self.win.handle,
            "rank": self.rank,
            "world_size": self.world_size,
            "my_recv_slot": my_recv_slot,
            "shard_n": self.shard_n,
            "bar_off": self.BAR_OFF,
            "epoch_off": self.EPOCH_OFF,
        }
        if self.quant == "mxfp8":
            if sa is None or sb is None:
                raise ValueError("mxfp8 requires sa and sb scale tensors")
            vals["sa"] = sa.data_ptr()
            vals["sb"] = sb.data_ptr()

        grid = (self.n // self.bn, m // self.bm, 1)
        self._k_gemm.launch(vals, grid, {}, {}, st, check=False)

        if self.mode == "a2a":
            return _gpu_view(self._mem.ptr + self.out_off, (self.world_size * m, self.shard_n), torch.bfloat16)
        if self.mode == "ag":
            return _gpu_view(self._mem.ptr + self.out_off, (self.world_size * m, self.n), torch.bfloat16)

        # mode == "ar": GEMM already executed the inline cross-GPU LSA barrier -> run AR reduction directly!
        total_bytes = slot_bytes
        use_2stage = (
            ar_algo == "2stage"
            or (ar_algo == "auto" and total_bytes >= (2 << 20) and (total_bytes // self.world_size) % 4096 == 0)
        )
        if use_2stage:
            shard_bytes = total_bytes // self.world_size
            nctas = max(1, min(128, shard_bytes // 4096))
            self._k_ar2.launch(
                {
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "num_ctas": nctas,
                    "shard_bytes": shard_bytes,
                    "in_off": self.partial_off,
                    "out_off": self.out_off,
                    "bar_off": self.AR_BAR_OFF,
                    "epoch_off": self.AR_EPOCH_OFF,
                    "entry_bar": 0,
                },
                (nctas, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        else:
            nctas = max(1, min(256, total_bytes // 4096))
            self._k_ar1.launch(
                {
                    "win": self.win.handle,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "num_ctas": nctas,
                    "total_bytes": total_bytes,
                    "in_off": self.partial_off,
                    "out_off": self.out_off,
                    "bar_off": self.AR_BAR_OFF,
                    "epoch_off": self.AR_EPOCH_OFF,
                    "entry_bar": 0,
                },
                (nctas, 1, 1),
                {},
                {},
                st,
                check=False,
            )
        return _gpu_view(self._mem.ptr + self.out_off, (m, self.n), torch.bfloat16)
