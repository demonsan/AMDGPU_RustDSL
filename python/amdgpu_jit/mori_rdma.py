"""Cross-node RDMA operators over Mori CCO (`ccoProxy` + Pensando Ionic IBGDA) in RustDSL (`gfx950`).

Supports both **rail-only** (`connection="rail"`) and **full-mesh** (`connection="crossnode"` /
`"full"`) multi-node RDMA fabrics (e.g., multi-node MI355X clusters with 8× 400 Gb/s AMD Pollara AINICs).

Host control plane reuses Mori's `Communicator`, symmetric VMM `RegisteredWindow`, and
`ccoDevCommCreate` (`ccoProxy` host-proxy RC QPs with `ibv_reg_dmabuf_mr` zero-copy GPU HBM MRs,
requiring neither `amd-peermem` nor dmabuf CQ rings). Device hot paths are emitted natively by
`amdc` (`mori_rdma_proxy_put_signal`, `mori_rdma_proxy_rail_barrier`, `mori_rdma_proxy_hier_a2a`,
`mori_rdma_ionic_put_signal_{ccqe,ring}`) and strictly verified by `amdc gpu-verify --strict`.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from typing import Optional

from . import _hip
from ._compile import get_kernel

# Exact ccoGdaConnectionType enum values (mori/cco/cco.hpp)
CCO_CONN_NONE = 0
CCO_CONN_FULL = 1
CCO_CONN_CROSSNODE = 2
CCO_CONN_RAIL = 3

_CONN_MAP = {
    "none": CCO_CONN_NONE,
    "full": CCO_CONN_FULL,
    "crossnode": CCO_CONN_CROSSNODE,
    "rail": CCO_CONN_RAIL,
}

# Machine-verified offsets matching `crates/amdgpu-stage/src/mori_rdma.rs::MoriRdmaAbi::default()`.
_EXPECTED_RDMA_ABI = {
    "sizeof_ccoDevComm": 256,
    "ccoDevComm_myNodeStart": 16,
    "ccoDevComm_gdaConnType": 20,
    "ccoDevComm_ibgda": 88,
    "ccoDevComm_proxy": 200,
    "ccoWindowDevice_ibgdaWin": 16,
    "ccoIbgdaWin_peerRkeys": 0,
    "ccoIbgdaWin_lkey": 8,
    "ccoIbgdaWin_iovaBias": 12,
    "ccoProxyContext_spscContext": 8,
    "ccoProxyContext_flushDone": 24,
    "ccoProxyContext_flushTicket": 32,
    "ccoProxyContext_maxPutBytes": 40,
    "ccoProxyContext_connType": 44,
    "sizeof_SpscHandle": 40,
    "SpscHandle_chunks": 0,
    "SpscHandle_consumer_index": 8,
    "SpscHandle_producer_index": 16,
    "SpscHandle_consumer_cached": 24,
    "SpscHandle_log2_capacity": 32,
    "sizeof_RdmaEndpointDevice": 224,
    "RdmaEndpointDevice_wq": 8,
    "RdmaEndpointDevice_cq": 128,
    "RdmaEndpointDevice_ibuf": 192,
    "WorkQueueHandle_postIdx": 0,
    "WorkQueueHandle_dbTouchIdx": 4,
    "WorkQueueHandle_doneIdx": 8,
    "WorkQueueHandle_sqAddr": 24,
    "WorkQueueHandle_dbrAddr": 56,
    "WorkQueueHandle_sqWqeNum": 76,
    "WorkQueueHandle_postSendLock": 88,
    "WorkQueueHandle_sq_dbval": 96,
    "CompletionQueueHandle_cqAddr": 0,
    "CompletionQueueHandle_consumer": 36,
    "CompletionQueueHandle_cqeNum": 44,
    "sizeof_ionic_v1_wqe": 64,
    "sizeof_ionic_v1_cqe": 32,
}

_RDMA_ABI_CACHE: Optional[dict[str, int]] = None
_LIBMORI_CCO: Optional[ctypes.CDLL] = None


def _load_libmori_cco() -> ctypes.CDLL:
    global _LIBMORI_CCO
    if _LIBMORI_CCO is None:
        import mori

        so_path = os.path.join(os.path.dirname(mori.__file__), "libmori_cco.so")
        _LIBMORI_CCO = ctypes.CDLL(so_path)
    return _LIBMORI_CCO


class _CcoDevCommRequirementsC(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("resourceRequirementsList", ctypes.c_void_p),
        ("gdaConnectionType", ctypes.c_int32),
        ("gdaContextCount", ctypes.c_int32),
        ("gdaSignalCount", ctypes.c_int32),
        ("gdaCounterCount", ctypes.c_int32),
        ("gdaQueueDepth", ctypes.c_int32),
        ("gdaTrafficClass", ctypes.c_int32),
        ("lsaBarrierCount", ctypes.c_int32),
        ("railGdaBarrierCount", ctypes.c_int32),
        ("sdmaQueueCount", ctypes.c_int32),
        ("barrierCount", ctypes.c_int32),
        ("proxySpscQueueCount", ctypes.c_int32),
        ("proxyMpscQueueCount", ctypes.c_int32),
        ("proxyThreadCount", ctypes.c_int32),
        ("proxyQueueCapacity", ctypes.c_int32),
        ("proxyQpsPerPeer", ctypes.c_int32),
        ("proxyConnectionType", ctypes.c_int32),
    ]


def verify_mori_rdma_abi(*, force: bool = False) -> dict[str, int]:
    """Fail-closed ABI probe verifying `MoriRdmaAbi` against installed Mori headers."""
    global _RDMA_ABI_CACHE
    if _RDMA_ABI_CACHE is not None and not force:
        return dict(_RDMA_ABI_CACHE)

    import mori

    inc = os.path.join(os.path.dirname(mori.__file__), "_jit-sources", "include")
    if not os.path.isfile(os.path.join(inc, "mori", "cco", "cco_scale_out.hpp")):
        raise RuntimeError(f"Mori RDMA headers not found under {inc}")

    probe_cpp = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "mori/cco/cco.hpp"
#include "mori/cco/cco_scale_out.hpp"
#include "mori/cco/proxy/invoke/device_context.hip.hpp"
#include "mori/cco/proxy/queue/device_to_host_queue.hip.hpp"
#include "mori/core/transport/rdma/core_device_types.hpp"
#include "mori/core/transport/rdma/providers/ionic/ionic_fw.h"
using namespace mori::cco;
using namespace mori::core;
using QH = mori::cco::proxy::queue::SPSCD2HQueue::DeviceHandle;
int main() {
  printf("sizeof_ccoDevComm=%zu\n", sizeof(ccoDevComm));
  printf("ccoDevComm_myNodeStart=%zu\n", offsetof(ccoDevComm, myNodeStart));
  printf("ccoDevComm_gdaConnType=%zu\n", offsetof(ccoDevComm, gdaConnType));
  printf("ccoDevComm_ibgda=%zu\n", offsetof(ccoDevComm, ibgda));
  printf("ccoDevComm_proxy=%zu\n", offsetof(ccoDevComm, proxy));
  printf("ccoWindowDevice_ibgdaWin=%zu\n", offsetof(ccoWindowDevice, ibgdaWin));
  printf("ccoIbgdaWin_peerRkeys=%zu\n", offsetof(ccoIbgdaWin, peerRkeys));
  printf("ccoIbgdaWin_lkey=%zu\n", offsetof(ccoIbgdaWin, lkey));
  printf("ccoIbgdaWin_iovaBias=%zu\n", offsetof(ccoIbgdaWin, iovaBias));
  printf("ccoProxyContext_spscContext=%zu\n", offsetof(ccoProxyContext, spscContext));
  printf("ccoProxyContext_flushDone=%zu\n", offsetof(ccoProxyContext, flushDone));
  printf("ccoProxyContext_flushTicket=%zu\n", offsetof(ccoProxyContext, flushTicket));
  printf("ccoProxyContext_maxPutBytes=%zu\n", offsetof(ccoProxyContext, maxPutBytes));
  printf("ccoProxyContext_connType=%zu\n", offsetof(ccoProxyContext, connType));
  printf("sizeof_SpscHandle=%zu\n", sizeof(QH));
  printf("SpscHandle_chunks=%zu\n", offsetof(QH, chunks));
  printf("SpscHandle_consumer_index=%zu\n", offsetof(QH, consumer_index));
  printf("SpscHandle_producer_index=%zu\n", offsetof(QH, producer_index));
  printf("SpscHandle_consumer_cached=%zu\n", offsetof(QH, consumer_index_cached));
  printf("SpscHandle_log2_capacity=%zu\n", offsetof(QH, log2_capacity));
  printf("sizeof_RdmaEndpointDevice=%zu\n", sizeof(RdmaEndpointDevice));
  printf("RdmaEndpointDevice_wq=%zu\n", offsetof(RdmaEndpointDevice, wqHandle));
  printf("RdmaEndpointDevice_cq=%zu\n", offsetof(RdmaEndpointDevice, cqHandle));
  printf("RdmaEndpointDevice_ibuf=%zu\n", offsetof(RdmaEndpointDevice, atomicIbuf));
  printf("WorkQueueHandle_postIdx=%zu\n", offsetof(WorkQueueHandle, postIdx));
  printf("WorkQueueHandle_dbTouchIdx=%zu\n", offsetof(WorkQueueHandle, dbTouchIdx));
  printf("WorkQueueHandle_doneIdx=%zu\n", offsetof(WorkQueueHandle, doneIdx));
  printf("WorkQueueHandle_sqAddr=%zu\n", offsetof(WorkQueueHandle, sqAddr));
  printf("WorkQueueHandle_dbrAddr=%zu\n", offsetof(WorkQueueHandle, dbrAddr));
  printf("WorkQueueHandle_sqWqeNum=%zu\n", offsetof(WorkQueueHandle, sqWqeNum));
  printf("WorkQueueHandle_postSendLock=%zu\n", offsetof(WorkQueueHandle, postSendLock));
  printf("WorkQueueHandle_sq_dbval=%zu\n", offsetof(WorkQueueHandle, sq_dbval));
  printf("CompletionQueueHandle_cqAddr=%zu\n", offsetof(CompletionQueueHandle, cqAddr));
  printf("CompletionQueueHandle_consumer=%zu\n", offsetof(CompletionQueueHandle, cq_consumer));
  printf("CompletionQueueHandle_cqeNum=%zu\n", offsetof(CompletionQueueHandle, cqeNum));
  printf("sizeof_ionic_v1_wqe=%zu\n", sizeof(ionic_v1_wqe));
  printf("sizeof_ionic_v1_cqe=%zu\n", sizeof(ionic_v1_cqe));
  return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="mori_rdma_abi_") as td:
        src = os.path.join(td, "probe.cpp")
        exe = os.path.join(td, "probe")
        with open(src, "w", encoding="utf-8") as f:
            f.write(probe_cpp)
        hipcc = os.environ.get("AMDGPU_JIT_HIPCC", "/opt/rocm/bin/hipcc")
        res = subprocess.run([hipcc, "-std=c++17", f"-I{inc}", src, "-o", exe], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Mori RDMA ABI probe compilation failed:\n{res.stderr}")
        out = subprocess.check_output([exe], text=True)

    got: dict[str, int] = {}
    for line in out.strip().splitlines():
        k, v = line.split("=", 1)
        got[k.strip()] = int(v.strip())
    mismatches = [
        f"{k}: expected {exp}, got {got.get(k)}"
        for k, exp in _EXPECTED_RDMA_ABI.items()
        if got.get(k) != exp
    ]
    if mismatches:
        raise RuntimeError("Mori RDMA ABI mismatch:\n  " + "\n  ".join(mismatches))
    _RDMA_ABI_CACHE = got
    return dict(got)


def _cur_stream(stream=None) -> int:
    if stream is not None:
        return int(getattr(stream, "cuda_stream", stream))
    import torch

    return int(torch.cuda.current_stream().cuda_stream)


class RustCrossNodeRdmaOp:
    """Multi-node RDMA collective & point-to-point operator over Mori CCO `ccoProxy`.

    Layout inside one symmetric VMM window (all control slots in the first 4 KiB header,
    requiring `gdaSignalCount=0` so only a single VMM allocation is made per communicator):

    - `[0 .. 4096)`    : control header (`epoch_off=0`, `bar_off=64` (256B), `sig_off=512` (`[num_nodes]` u64),
                         `p2p_sig_off=1024`, `p2p_epoch_off=1088`)
    - `[send_off ..)`  : `[world_size, max_slab_bytes]` send buffer
    - `[stage_off ..)` : `[num_nodes, lsa_size, max_slab_bytes]` intra-node gathered RDMA send buffer
    - `[recv_off ..)`  : `[world_size, max_slab_bytes]` receive buffer
    """

    HEADER_BYTES = 4096
    EPOCH_OFF = 0
    BAR_OFF = 64
    SIG_OFF = 512
    P2P_SIG_OFF = 1024
    P2P_EPOCH_OFF = 1088
    RAIL_BAR_OFF = 1536
    RAIL_SIG_OFF = 2048
    RAIL_EPOCH_OFF = 2560

    def __init__(
        self,
        comm,
        *,
        max_slab_bytes: int,
        transport: str = "proxy",
        connection: str = "rail",
        fast: bool = True,
        ccqe: Optional[bool] = None,
        proxy_queues: int = 2,
        proxy_threads: int = 2,
        proxy_capacity: int = 1024,
        proxy_qps_per_peer: int = 2,
        gda_contexts: int = 1,
        verify_abi: bool = True,
    ):
        if transport not in ("proxy", "ionic"):
            raise ValueError(f"transport must be 'proxy' or 'ionic', got {transport!r}")
        if connection not in _CONN_MAP:
            raise ValueError(f"connection must be one of {tuple(_CONN_MAP)}, got {connection!r}")
        if max_slab_bytes < 4096 or max_slab_bytes % 4096 != 0:
            raise ValueError(f"max_slab_bytes must be a multiple of 4096, got {max_slab_bytes}")
        if verify_abi:
            verify_mori_rdma_abi()

        import torch

        self.comm = comm
        self.rank = comm.rank
        self.world_size = comm.nranks
        self.max_slab_bytes = max_slab_bytes
        self.transport = transport
        self.connection = connection
        self.fast = bool(fast)
        if ccqe is None and transport == "ionic":
            try:
                from mori.jit.core import is_ccqe_enabled

                ccqe = bool(is_ccqe_enabled())
            except Exception:
                ccqe = True
        self.ccqe = bool(ccqe) if ccqe is not None else False
        self._closed = False

        # 1. Create ccoDevComm (`ccoProxy` OR direct GPU-initiated `ccoGda` Ionic IBGDA!)
        lib = _load_libmori_cco()
        self._fn_create = lib._ZN4mori3cco16ccoDevCommCreateEPNS0_7ccoCommEPKNS0_22ccoDevCommRequirementsEPNS0_10ccoDevCommE
        self._fn_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CcoDevCommRequirementsC), ctypes.c_void_p]
        self._fn_create.restype = ctypes.c_int
        self._fn_destroy = lib._ZN4mori3cco17ccoDevCommDestroyEPNS0_7ccoCommEPNS0_10ccoDevCommE
        self._fn_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._fn_destroy.restype = ctypes.c_int

        is_ionic = transport == "ionic"
        reqs = _CcoDevCommRequirementsC(
            size=ctypes.sizeof(_CcoDevCommRequirementsC),
            magic=0x0CC0AAAA,
            version=1,
            resourceRequirementsList=None,
            gdaConnectionType=_CONN_MAP[connection] if is_ionic else CCO_CONN_NONE,
            gdaContextCount=gda_contexts if is_ionic else 0,
            gdaSignalCount=0,
            gdaCounterCount=0,
            gdaQueueDepth=0,
            gdaTrafficClass=-1,
            lsaBarrierCount=0,
            railGdaBarrierCount=0,
            sdmaQueueCount=0,
            barrierCount=0,
            proxySpscQueueCount=0 if is_ionic else proxy_queues,
            proxyMpscQueueCount=0,
            proxyThreadCount=0 if is_ionic else proxy_threads,
            proxyQueueCapacity=0 if is_ionic else proxy_capacity,
            proxyQpsPerPeer=0 if is_ionic else proxy_qps_per_peer,
            proxyConnectionType=CCO_CONN_NONE if is_ionic else _CONN_MAP[connection],
        )
        self._dc_host = ctypes.create_string_buffer(256)
        rc = self._fn_create(ctypes.c_void_p(int(comm.ptr)), ctypes.byref(reqs), self._dc_host)
        if rc != 0:
            raise RuntimeError(
                f"ccoDevCommCreate(transport={transport!r}, connection={connection!r}) failed: rc={rc}"
            )

        # Parse topology directly from the initialized ccoDevComm struct
        vals = ctypes.cast(self._dc_host, ctypes.POINTER(ctypes.c_int32))
        self.lsa_size = int(vals[2])
        self.lsa_rank = int(vals[3])
        self.my_node_start = int(vals[4])
        if self.world_size % self.lsa_size != 0:
            raise RuntimeError(f"world_size={self.world_size} not divisible by lsa_size={self.lsa_size}")
        self.num_nodes = self.world_size // self.lsa_size
        self.my_node = self.my_node_start // self.lsa_size

        # Upload ccoDevComm snapshot to GPU memory so device kernels read it via `dev_comm` kernarg
        self._dc_gpu = torch.empty((256,), dtype=torch.uint8, device="cuda")
        self._dc_gpu.copy_(torch.frombuffer(bytearray(self._dc_host.raw), dtype=torch.uint8))
        self.dev_comm_ptr = int(self._dc_gpu.data_ptr())

        # 2. Allocate ONE symmetric VMM window for send + stage + recv + control header
        ws_bytes = self.world_size * max_slab_bytes
        self.send_off = self.HEADER_BYTES
        self.stage_off = self.send_off + ws_bytes
        self.recv_off = self.stage_off + ws_bytes
        self.window_bytes = self.recv_off + ws_bytes

        self._mem = comm.alloc_mem(self.window_bytes)
        self.win = None
        try:
            self.win = comm.register_window(self._mem.ptr, self._mem.size)
            _hip.memset(self._mem.ptr, 0, self.window_bytes)
            _hip.synchronize()
            comm.barrier()
            if is_ionic:
                cq_tag = "ccqe" if self.ccqe else "ring"
                ftag = "fast_" if self.fast else ""
                self._k_put = get_kernel(f"mori_rdma_ionic_put_signal_{ftag}{cq_tag}")
                self._k_bar = None
                self._k_a2a = get_kernel(f"mori_rdma_ionic_hier_a2a_{cq_tag}")
            else:
                self._k_put = get_kernel("mori_rdma_proxy_put_signal")
                self._k_bar = get_kernel("mori_rdma_proxy_rail_barrier")
                self._k_a2a = get_kernel("mori_rdma_proxy_hier_a2a")
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "RustCrossNodeRdmaOp":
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
            if getattr(self, "_dc_host", None) is not None:
                self._fn_destroy(ctypes.c_void_p(int(self.comm.ptr)), self._dc_host)
                self._dc_host = None

    def send_buffer(self, slab_bytes: int, dtype=None):
        """Zero-copy `[world_size, slab_bytes]` uint8 (or typed) view into symmetric `send`."""
        import torch
        from mori.tensor_utils import from_gpu_ptr

        dt = dtype if dtype is not None else torch.uint8
        elem = torch.tensor([], dtype=dt).element_size()
        if slab_bytes > self.max_slab_bytes or slab_bytes % elem != 0:
            raise ValueError(f"invalid slab_bytes={slab_bytes} (max={self.max_slab_bytes})")
        return from_gpu_ptr(self._mem.ptr + self.send_off, (self.world_size, slab_bytes // elem), dt)

    def recv_buffer(self, slab_bytes: int, dtype=None):
        """Zero-copy `[world_size, slab_bytes]` uint8 (or typed) view into symmetric `recv`."""
        import torch
        from mori.tensor_utils import from_gpu_ptr

        dt = dtype if dtype is not None else torch.uint8
        elem = torch.tensor([], dtype=dt).element_size()
        if slab_bytes > self.max_slab_bytes or slab_bytes % elem != 0:
            raise ValueError(f"invalid slab_bytes={slab_bytes} (max={self.max_slab_bytes})")
        return from_gpu_ptr(self._mem.ptr + self.recv_off, (self.world_size, slab_bytes // elem), dt)

    def put_signal(
        self,
        peer_rank: int,
        num_bytes: int,
        *,
        src_off: Optional[int] = None,
        dst_off: Optional[int] = None,
        queue_id: int = 0,
        wait_peer: bool = True,
        do_flush: bool = True,
        stream=None,
    ) -> None:
        """Issue cross-node GPUDirect RDMA Put + fused WindowSignalSet (+ optional wait & flush)."""
        st = _cur_stream(stream)
        q_key = "qp_idx" if self.transport == "ionic" else "queue_id"
        vals = {
            "dev_comm": self.dev_comm_ptr,
            "win": self.win.handle,
            "lsa_rank": self.lsa_rank,
            "peer_rank": int(peer_rank),
            q_key: int(queue_id),
            "src_off": self.send_off if src_off is None else int(src_off),
            "dst_off": self.recv_off if dst_off is None else int(dst_off),
            "bytes": int(num_bytes),
            "sig_off": self.P2P_SIG_OFF,
            "epoch_off": self.P2P_EPOCH_OFF,
            "wait_peer": 1 if wait_peer else 0,
            "do_flush": 1 if do_flush else 0,
        }
        self._k_put.launch(vals, (1, 1, 1), {}, {}, st, check=False)

    def rail_barrier(self, *, queue_id: int = 0, stream=None) -> None:
        """2-stage Hybrid World Barrier across all `num_nodes × lsa_size` GPUs."""
        st = _cur_stream(stream)
        vals = {
            "dev_comm": self.dev_comm_ptr,
            "win": self.win.handle,
            "my_node": self.my_node,
            "lsa_rank": self.lsa_rank,
            "lsa_size": self.lsa_size,
            "num_nodes": self.num_nodes,
            "queue_id": int(queue_id),
            "bar_off": self.RAIL_BAR_OFF,
            "sig_off": self.RAIL_SIG_OFF,
            "epoch_off": self.RAIL_EPOCH_OFF,
        }
        self._k_bar.launch(vals, (1, 1, 1), {}, {}, st, check=False)

    def all_to_all(
        self,
        slab_bytes: int,
        *,
        queue_id: int = 0,
        dtype=None,
        stream=None,
    ):
        """Single-kernel Hierarchical 2-Stage Rail-Only Multi-Node All-to-All.

        Caller writes input slabs into `op.send_buffer(slab_bytes)` (`[world_size, ...]`);
        returns zero-copy view `op.recv_buffer(slab_bytes)` (`[world_size, ...]`).
        """
        if slab_bytes < 4096 or slab_bytes % 4096 != 0 or slab_bytes > self.max_slab_bytes:
            raise ValueError(f"slab_bytes={slab_bytes} must be a multiple of 4096 in [4096, {self.max_slab_bytes}]")
        st = _cur_stream(stream)
        q_key = "qp_idx" if self.transport == "ionic" else "queue_id"
        vals = {
            "dev_comm": self.dev_comm_ptr,
            "win": self.win.handle,
            "rank": self.rank,
            "world_size": self.world_size,
            "lsa_rank": self.lsa_rank,
            "lsa_size": self.lsa_size,
            "my_node": self.my_node,
            "num_nodes": self.num_nodes,
            q_key: int(queue_id),
            "slab_bytes": int(slab_bytes),
            "send_off": self.send_off,
            "stage_off": self.stage_off,
            "recv_off": self.recv_off,
            "bar_off": self.BAR_OFF,
            "sig_off": self.SIG_OFF,
            "epoch_off": self.EPOCH_OFF,
        }
        self._k_a2a.launch(vals, (self.world_size, 1, 1), {}, {}, st, check=False)
        return self.recv_buffer(slab_bytes, dtype=dtype)
