#!/usr/bin/env python3
"""End-to-end numerical verification & frozen kloop-style cold-rotating CUDAGraph + SOL
benchmark for `dsv41_attn_mono_g1250` (DeepSeek-V4.1-Flash Reuse-Layer Attention Mono).

Strictly preserves all precision contracts:
  - `bf16` 2-source paged KV (`kv_pool [P, 512] bf16` + `win_kv [W, 512] bf16` + `attn_sink [64] f32`)
  - `mxfp8` (`e4m3fn` + `32x32` / `1x32` `e8m0` `RoundUp` block scale) on `wqkv_a`, `wq_b`, `wo_a`, `wo_b`
  - `f32`/`bf16` Delayed-Seam `mHC` (`D = 5120, hc = 4`, `20`-iter Sinkhorn) on `attn_mhc` and `ffn_mhc`
"""

import argparse
import ctypes
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch

# Also support file-based import of this launcher without changing sys.path.
_queue_spec = importlib.util.spec_from_file_location("g1250_mono_queue", Path(__file__).with_name("g1250_mono_queue.py"))
queue = importlib.util.module_from_spec(_queue_spec)
_queue_spec.loader.exec_module(queue)

D_MODEL = 5120
HC = 4
Q_LORA = 1280
KV_DIM = 512
N_QKV_A = Q_LORA + KV_DIM  # 1792
H_Q = 64
HEAD_DIM = 512
ROPE_DIM = 64
O_GROUPS = 8
O_LORA = 1024
TOPK_P = 512
SWA_W = 128
MONO_THREADS = 512
CLUSTER_PROBE = "dsv41_attn_mono_g1250_cluster_check"
MAX_BM = 128
SCR_STAMPS = 67 * 1024 * 1024  # diagnostic M=96 launch


VALID_BMS = (16, 48, 80, 96, 128)
LAUNCH_WEIGHT_KEYS = (
    "hc_attn_fn", "hc_attn_sb", "attn_norm_w", "wqkv_a_w", "wqkv_a_s", "qk_norm_w",
    "wq_b_w", "wq_b_s", "attn_sink", "wo_a_w", "wo_a_s", "wo_b_w", "wo_b_s",
    "hc_ffn_fn", "hc_ffn_sb", "ffn_norm_w",
)


class PageStore(NamedTuple):
    data: torch.Tensor  # Aligned view owns the oversized backing storage.
    bits: int


class PvStore(NamedTuple):
    """Two upper PV windows on one live workspace, not the A/SA PageStore."""
    data: torch.Tensor
    bits: int
    base: int


class JointScratch(NamedTuple):
    data: torch.Tensor
    arena_bits: int
    aux_bits: int
    base: int
    qy: bool = False


class JointRotation(NamedTuple):
    slot: int
    wqb: PageStore
    woa: PageStore
    wob: PageStore
    record: tuple[int, ...]


class Experiment(NamedTuple):
    mode: str | None = None
    key: tuple[int, int] | None = None
    scratch: PageStore | PvStore | JointScratch | None = None
    weights: tuple[PageStore, ...] = ()
    reverse: bool = False
    pv_identity: bool = False


STOCK = Experiment()
_STOCK_SUFFIX = r"(?:_w8|_nopf|_stamps)*"


def _check_hw_shape(mode, bm, threads=512):
    if mode in queue.HW_MODES and (type(bm) is not int or bm != 128 or type(threads) is not int or threads != 512):
        raise ValueError("hardware routing requires BM128 W16")


def kernel_symbol(bm, suffix="", mode=None):
    _check_hw_shape(mode, bm)
    if (not isinstance(suffix, str) or not re.fullmatch(_STOCK_SUFFIX, suffix)
            or (mode is not None and (mode not in queue.EXPERIMENTS + queue.HW_MODES or suffix))):
        raise ValueError("invalid BM128 experiment or suffix combination")
    tail = f"_{mode}" if bm == 128 and mode else suffix
    return f"dsv41_attn_mono_g1250_bm{bm}{tail}"


_EXPERIMENT_SYMBOLS = {kernel_symbol(128, mode=mode): mode for mode in queue.EXPERIMENTS + queue.HW_MODES}
_CONTROL_ARGS = {**dict.fromkeys(queue.ROUTED, "aid_control"), "aid_hw": "hw_placement", "pv_hi_hw": "pv_hi_map",
                 "joint_hw": "joint_slot", "joint_qy_hw": "joint_qy_slot",
                 **{mode: layout.marker[1:] for mode, layout in queue.WEIGHT_MODES.items()}}
_WEIGHT_MARKERS = {layout.marker for layout in queue.WEIGHT_MODES.values()}
_JOINT_LAYOUTS = tuple(queue.WEIGHT_MODES[mode] for mode in ("wqb_w_hw", "woa_w_hw", "wob_w_hw"))
_JOINT_KEYS = {key for layout in _JOINT_LAYOUTS for key in (layout.w, layout.sw)}


def kernel_threads(kernel_name: str) -> int:
    return 256 if "_w8" in kernel_name else 512


def check_kernel_threads_contract():
    """Switch variants in one process, including the fixed-width cluster probe."""
    name = "dsv41_attn_mono_g1250_bm128"
    assert kernel_threads(name + "_w8") == 256
    assert kernel_threads(name) == 512
    assert kernel_threads(CLUSTER_PROBE) == 512
    assert kernel_threads(name + "_stamps") == 512
    assert kernel_threads(name + "_w8_nopf_stamps") == 256
    assert MONO_THREADS == 512


def workspace_layout(bm: int):
    if bm not in VALID_BMS:
        raise ValueError(f"unsupported compiled BM bucket {bm}; expected one of {VALID_BMS}")
    # Match Workspace::new(bm) in crates/amdgpu-stage/src/g1250_attn_mono.rs. Offsets in bytes.
    size, grouped = (68, 62) if bm <= 96 else (90, 80)
    return size << 20, grouped << 20, (grouped << 20) + 8 * MAX_BM * 4096


def check_workspace_contract():
    """Host-side regression: bm128 with M=96 must reject a 68 MiB workspace before dispatch."""
    class _StubPtr:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes
        def data_ptr(self) -> int:
            return 0x10000

    ptr_keys = (
        "h_in", "sub_prev", "pre_mix", "post_mix", "comb_mix", "cos_sin", "positions",
        "kv_pool", "kv_idx_p", "win_kv", "kv_idx_w", "swa_slots", "h_out", "x_ffn",
        "gates_out", "sync_ctr",
    )
    wt = {k: _StubPtr(256) for k in LAUNCH_WEIGHT_KEYS}
    act68 = {k: _StubPtr(256) for k in ptr_keys}
    act68.update(m_rows=96, kv_rows=4096, win_rows=512, max_pos=1024, sm_scale=0.044, scratch=_StubPtr(68 << 20))

    # 68 MiB is valid for bm96 at M=96, but MUST be rejected for bm128 even when M=96!
    assert len(pack_mono_kernarg(act68, wt, bm=96)) == 288
    try:
        pack_mono_kernarg(act68, wt, bm=128)
        raise AssertionError("bm128 accepted 68 MiB workspace at M=96")
    except ValueError as exc:
        assert "90 MiB" in str(exc) or "insufficient" in str(exc)

    # m_rows > bm must also be rejected before dispatch!
    try:
        pack_mono_kernarg(act68, wt, bm=48)
        raise AssertionError("bm48 accepted M=96")
    except ValueError as exc:
        assert "exceeds compiled" in str(exc)

    act90 = {**act68, "scratch": _StubPtr(90 << 20)}
    assert len(pack_mono_kernarg(act90, wt, bm=128)) == 288


# Nominal `gfx1250` max shader clock (`2.40 GHz`) and calibrated WMMA reference clock (`2.17 GHz`).
NOMINAL_SCLK_GHZ = 2.40
CALIBRATED_WMMA_GHZ = 2.17
# Serial-cost scenario at `2.40 GHz`, not a measured floor. Scales as `NOMINAL_SCLK_GHZ / sclk_ghz`.
PERSIST_SYNC_NOMINAL_US = (3 * 687 + 3 * 388) / 1e3
PERSIST_SERIAL_NOMINAL_US = (2 * 1990) / 1e3
PERSIST_MODEL_US = PERSIST_SYNC_NOMINAL_US + PERSIST_SERIAL_NOMINAL_US


def compute_freq_aware_sol_us(m_rows: int, sol_hbm_us: float, sclk_ghz: float) -> float:
    """Frequency-aware composite persistent SOL matching `opgraph::roofline::HwRates::at_clock_ghz`.

    * `sol_hbm_us` (`kloop` stream floor) is MCLK-governed and stays invariant to shader clock throttling.
    * Per-stage WMMA compute, on-chip L2 RW, Sinkhorn serial dependency chains, and barrier syncs scale with `SCLK`.
    """
    f = max(float(sclk_ghz), 0.1)
    # L2 and persistent overheads are calibrated at 2.40 GHz, not the device's reported maximum.
    sclk_scale = NOMINAL_SCLK_GHZ / f
    wmma_fp8_pflops = 15.69 * (f / CALIBRATED_WMMA_GHZ)
    wmma_bf16_pflops = 4.39 * (f / CALIBRATED_WMMA_GHZ)
    l2_rw_tbps = 64.0 * (f / NOMINAL_SCLK_GHZ)
    hbm_sol_tbps = 12.13
    hbm_wr_tbps = 18.97

    # Stage tuples: (hbm_rd_bytes, hbm_wr_bytes, l2_rw_bytes, flops, is_bf16)
    stages = [
        (m_rows * (40960 + 10240 + 96) + 24 * 20480 * 4 + 10240, 0, m_rows * (40960 + 5120 + 160), m_rows * 983040, True),
        (1792 * 5120 + 56 * 160 + 3584 + 112 + m_rows * 136, m_rows * 1024, m_rows * (5120 + 160 + 1280 + 40 + 128 + 96), 2 * m_rows * 1792 * 5120, False),
        (32768 * 1280 + 1024 * 40, 0, m_rows * (1280 + 40 + 128 + 65536), 2 * m_rows * 32768 * 1280, False),
        (m_rows * (640 * 1024 + 640 * 4) + 256, 0, m_rows * (65536 + 128 + 32768 + 1024), 4 * m_rows * 64 * 640 * 512, True),
        (8 * 1024 * 4096 + 8 * 32 * 128, 0, m_rows * (32768 + 1024 + 8192 + 256), 2 * 8 * m_rows * 1024 * 4096, False),
        (5120 * 8192 + 160 * 256, 0, m_rows * (8192 + 256 + 6 * 5120 * 4), 2 * m_rows * 5120 * 8192, False),
        (24 * 20480 * 4 + 112 + 10240, m_rows * (40960 + 10240 + 96), m_rows * (40960 + 96 + 6 * 5120 * 4), m_rows * 983040, True),
    ]
    stage_sum_us = 0.0
    for rd_b, wr_b, l2_b, flops, is_bf16 in stages:
        t_hbm = rd_b / (hbm_sol_tbps * 1e6) + wr_b / (hbm_wr_tbps * 1e6)
        pflops = wmma_bf16_pflops if is_bf16 else wmma_fp8_pflops
        t_wmma = flops / (pflops * 1e9)
        t_l2 = l2_b / (l2_rw_tbps * 1e6)
        stage_sum_us += max(t_hbm, t_wmma, t_l2)

    sclk_overhead_us = (PERSIST_SYNC_NOMINAL_US + PERSIST_SERIAL_NOMINAL_US) * sclk_scale
    return max(sol_hbm_us + sclk_overhead_us, stage_sum_us + sclk_overhead_us)

# Reference 4-GPU DEP4 C64 trace baseline (11-kernel Attention Mono segment; no trace at M=128)
TRACE_BASELINE_US = {
    36: {"kernel_sum_us": 95.97, "wall_us": 103.50},
    72: {"kernel_sum_us": 101.50, "wall_us": 109.00},
    96: {"kernel_sum_us": 106.96, "wall_us": 114.40},
}

_HIP_SHIM_CPP = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

// Post-replay full-chip FMA proxy: all 256 WGs x 512 threads work, only one lane samples.
__global__ void mono_sclk_sample_k(uint64_t* out, int iters) {
    const bool sample = threadIdx.x == 0 && blockIdx.x == 0;
    uint64_t w0 = 0, c0 = 0;
    if (sample) {
        w0 = wall_clock64();
        c0 = clock64();
    }
    float acc = 1.0f;
    for (int i = 0; i < iters; ++i) {
        asm volatile("v_fma_f32 %0, %0, %0, 1.0" : "+v"(acc));
    }
    if (sample) {
        uint64_t c1 = clock64();
        uint64_t w1 = wall_clock64();
        out[0] = c1 - c0;
        out[1] = w1 - w0;
    }
    if (acc == -999999.0f) out[2] = 1;
}

static bool mono_runnable_name(const char* name) {
    return name && *name && std::strcmp(name, "dsv41_attn_mono_g1250_bm128_joint_qy_hw") != 0;
}

extern "C" {

int mono_check_fn(hipFunction_t fn, const char* expected) {
    if (!fn || !expected) return (int)hipErrorInvalidValue;
    const char* actual = hipKernelNameRef(fn);
    if (!mono_runnable_name(actual) || std::strcmp(actual, expected) != 0) return (int)hipErrorInvalidValue;
    return 0;
}

int mono_load_fn(const char* co_path, const char* sym, void** out_mod, void** out_fn) {
    if (!mono_runnable_name(sym)) return (int)hipErrorInvalidValue;
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    hipError_t e = hipModuleLoad(&mod, co_path);
    if (e != hipSuccess) return (int)e;
    e = hipModuleGetFunction(&fn, mod, sym);
    if (e != hipSuccess) return (int)e;
    *out_mod = (void*)mod;
    *out_fn = (void*)fn;
    return 0;
}

int mono_sample_sclk_ghz(uintptr_t stream_u, uint64_t* d_buf, double* out_sclk_ghz, double* out_max_ghz) {
    int dev = 0;
    hipError_t e = hipGetDevice(&dev);
    if (e != hipSuccess) return (int)e;
    int wall_khz = 0, max_khz = 0;
    e = hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, dev);
    if (e != hipSuccess) return (int)e;
    e = hipDeviceGetAttribute(&max_khz, hipDeviceAttributeClockRate, dev);
    if (e != hipSuccess) return (int)e;
    if (wall_khz <= 0 || max_khz <= 0) return (int)hipErrorInvalidValue;
    hipStream_t stream = (hipStream_t)stream_u;
    hipLaunchKernelGGL(mono_sclk_sample_k, dim3(256), dim3(512), 0, stream, d_buf, 16384);
    e = hipGetLastError();
    if (e != hipSuccess) return (int)e;
    uint64_t h_buf[3] = {0, 0, 0};
    e = hipMemcpyAsync(h_buf, d_buf, sizeof(h_buf), hipMemcpyDeviceToHost, stream);
    if (e != hipSuccess) return (int)e;
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) return (int)e;
    if (!h_buf[0] || !h_buf[1]) return (int)hipErrorInvalidValue;
    const double dt_s = (double)h_buf[1] / (wall_khz * 1e3);
    *out_max_ghz = max_khz / 1e6;
    *out_sclk_ghz = (double)h_buf[0] / (dt_s * 1e9);
    return 0;
}

int mono_launch_cluster(
    void* fn_ptr,
    unsigned int gx,
    unsigned int thr,
    unsigned int cx,
    uintptr_t stream_u,
    void* karg_buf,
    size_t karg_size
) {
    hipFunction_t fn = (hipFunction_t)fn_ptr;
    hipStream_t stream = (hipStream_t)stream_u;
    void* cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, karg_buf,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &karg_size,
        HIP_LAUNCH_PARAM_END
    };
    // A non-cluster fallback is invalid for multicast and grid synchronization.
    if (gx != 256 || (thr != 512 && thr != 256) || cx != 16 || karg_size != 288) return (int)hipErrorInvalidValue;
    if (!fn || !mono_runnable_name(hipKernelNameRef(fn))) return (int)hipErrorInvalidValue;
    HIP_LAUNCH_CONFIG lc{};
    lc.gridDimX = gx; lc.gridDimY = 1; lc.gridDimZ = 1;
    lc.blockDimX = thr; lc.blockDimY = 1; lc.blockDimZ = 1;
    lc.sharedMemBytes = 0;
    lc.hStream = stream;
    hipLaunchAttribute at{};
    at.id = hipLaunchAttributeClusterDimension;
    at.val.clusterDim.x = cx;
    at.val.clusterDim.y = 1;
    at.val.clusterDim.z = 1;
    lc.attrs = &at;
    lc.numAttrs = 1;
    return (int)hipDrvLaunchKernelEx(&lc, fn, nullptr, cfg);
}

}
"""

def build_shim_libs(work_dir: Path):
    shim_so = work_dir / "libmono_shim_v2.so"
    if not shim_so.exists():
        cpp = work_dir / "mono_shim.cpp"
        cpp.write_text(_HIP_SHIM_CPP)
        subprocess.run(
            [
                "hipcc",
                "-O3",
                "--offload-arch=gfx1250",
                "-shared",
                "-fPIC",
                str(cpp),
                "-o",
                str(shim_so),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(shim_so))
    lib.mono_load_fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.mono_load_fn.restype = ctypes.c_int
    lib.mono_check_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.mono_check_fn.restype = ctypes.c_int
    lib.mono_launch_cluster.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.mono_launch_cluster.restype = ctypes.c_int
    lib.mono_sample_sclk_ghz.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mono_sample_sclk_ghz.restype = ctypes.c_int
    return lib


def _experiment_metadata(kernel_name, mode, asm, stderr):
    if kernel_name not in _EXPERIMENT_SYMBOLS or _EXPERIMENT_SYMBOLS[kernel_name] != mode:
        raise ValueError(f"{kernel_name}: wrong experiment symbol")
    if mode in queue.HW_MODES:
        reads = [line.strip() for line in asm.splitlines() if "s_getreg" in line]
        if len(reads) != 1 or not re.fullmatch(r"s_getreg_b32\s+s[0-9]+,\s*hwreg\(24,\s*0,\s*6\)", reads[0]):
            raise ValueError(f"{kernel_name}: expected exactly one six-bit HW route read")
    fallback = "sched: falling back to the unscheduled code"
    if fallback in stderr:
        raise ValueError(f"{kernel_name}: {fallback}")
    if any(op in asm for op in ("memtime", "memrealtime", "s_get_shader_cycles")):
        raise ValueError(f"{kernel_name}: unexpected timing instrumentation")
    loads = [line.strip() for line in asm.splitlines() if "tensor_load_to_lds" in line]
    expected_loads = 27 if mode == "joint_qy_hw" else 9
    if len(loads) != expected_loads or any(
            not line.startswith("tensor_load_to_lds ") or line.count("scope:") != 1
            or "scope:SCOPE_DEV" not in line.split() or re.search(r"\b(th|nv)\b", line) for line in loads):
        raise ValueError(f"{kernel_name}: unsafe TDM loads")

    # gfx1250 own emits one kernel and five lines per non-padding argument.
    # Check the entire <33Q4if> layout: both the old table ABI and the original
    # 284-byte payload also report a padded segment size of 288.
    try:
        _, metadata = asm.split(".amdgpu_metadata\n")
        header, args = metadata.split("    .args:\n")
        records, _ = args.split("\namdhsa.target:")
    except ValueError as exc:
        raise ValueError(f"{kernel_name}: malformed kernel metadata") from exc
    if (re.findall(r"(?m)^  - \.name: (.*)$", header) != [kernel_name]
            or re.findall(r"(?m)^    \.symbol: (.*)$", header) != [kernel_name + ".kd"]):
        raise ValueError(f"{kernel_name}: wrong kernel symbol")
    for reg in ("sgpr", "vgpr"):
        if re.findall(rf"(?m)^    \.{reg}_spill_count: (.*)$", header) != ["0"]:
            raise ValueError(f"{kernel_name}: missing or nonzero {reg} spill count")
    layout = ["ptr"] * 33 + ["i32"] * 4 + ["f32"]
    control = _CONTROL_ARGS.get(mode)
    if control is not None:
        layout.append("i32")
    lines = [line.strip() for line in records.splitlines()]
    if len(lines) != 5 * len(layout):
        raise ValueError(f"{kernel_name}: unexpected argument list")
    offset = 0
    reserved = {"aid_phases", *_CONTROL_ARGS.values()}
    seen = set()
    for i, dtype in enumerate(layout):
        name, *fields = lines[5 * i:5 * (i + 1)]
        if dtype == "ptr":
            expected = [f".offset: {offset}", ".size: 8", ".value_kind: global_buffer", ".address_space: global"]
        else:
            expected = [f".offset: {offset}", ".size: 4", ".value_kind: by_value", f".value_type: {dtype}"]
        arg = re.fullmatch(r'- \.name: "(\w+)"', name)
        if (fields != expected or not arg or name in seen
                or (arg[1] != control if offset == 284 else arg[1] in reserved)):
            raise ValueError(f"{kernel_name}: incompatible argument at offset {offset}: {name}")
        seen.add(name)
        offset += 8 if dtype == "ptr" else 4
    return header


def compile_mono_kernel(repo_root: Path, amdc_bin: Path, kernel_name: str, out_dir: Path) -> Path:
    mode = _EXPERIMENT_SYMBOLS.get(kernel_name)
    if mode is None and kernel_name != CLUSTER_PROBE and not re.fullmatch(
            r"dsv41_attn_mono_g1250(?:_bm(?:16|48|80|96|128))?" + _STOCK_SUFFIX, kernel_name):
        raise ValueError(f"invalid Mono kernel symbol: {kernel_name}")
    asm_path = out_dir / f"{kernel_name}.s"
    co_path = out_dir / f"{kernel_name}.co"
    res = subprocess.run(
        [str(amdc_bin), "emit", kernel_name, "--target", "gfx1250", "--backend", "own"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    metadata = res.stdout
    if mode is not None:
        metadata = _experiment_metadata(kernel_name, mode, res.stdout, res.stderr)
    # The persistent grid must fit as a whole. Fail closed if a candidate
    # exceeds the wave budget, even if the assembler would accept it.
    def field(key):
        match = re.search(rf"(?m)^\s*\.{key}:\s*(\d+)\s*$", metadata)
        if not match:
            raise ValueError(f"{kernel_name}: missing {key} in kernel metadata")
        return int(match[1])

    if field("kernarg_segment_size") != 288:
        raise ValueError(f"{kernel_name}: invalid launch ABI")
    if field("cluster_workgroups") != 16:
        raise ValueError(f"{kernel_name}: incompatible cluster requirement")
    exp_threads = kernel_threads(kernel_name)
    is_w8 = exp_threads == 256
    vgpr_cap = 512 if is_w8 else 256
    vgprs = field("vgpr_count")
    if not 0 < vgprs <= vgpr_cap or field("private_segment_fixed_size") != 0:
        raise ValueError(f"{kernel_name}: unsafe register budget or private scratch ({vgprs} VGPRs > {vgpr_cap})")
    if field("max_flat_workgroup_size") != exp_threads or field("group_segment_fixed_size") != 320 * 1024:
        raise ValueError(f"{kernel_name}: unexpected workgroup or LDS allocation")
    if re.search(r"\bds_b?permute_b32\b", res.stdout) or (not is_w8 and re.search(r"\bs_set_vgpr_msb\b", res.stdout)):
        raise ValueError(f"{kernel_name}: unexpected register bank switch or DS permute")
    asm_path.write_text(res.stdout)
    subprocess.run(
        [
            "/opt/rocm/llvm/bin/clang",
            "-x",
            "assembler",
            "-target",
            "amdgcn-amd-amdhsa",
            "-mcpu=gfx1250",
            str(asm_path),
            "-o",
            str(co_path),
        ],
        check=True,
    )
    return co_path


# ---- Exact OCP / Quark MXFP8 (`e4m3fn` + `e8m0` `RoundUp`) & GPT-J RoPE Reference Helpers ----

def e8m0_to_f32(e_u8: torch.Tensor) -> torch.Tensor:
    u32 = e_u8.to(torch.int32) << 23
    return u32.view(torch.float32)


def mxfp8_quant_roundup(x_f32: torch.Tensor):
    """Quantize `[..., K]` `f32` into `(q_fp8 [..., K] float8_e4m3fn, e8m0 [..., K // 32] uint8, dq_f32 [..., K])`
    using exact `RoundUp` (`ceil(log2(amax / 448.0))`) matching `amdgpu_tile::mx::MxRoundMode::RoundUp`."""
    orig_shape = x_f32.shape
    k = orig_shape[-1]
    assert k % 32 == 0
    g = x_f32.reshape(*orig_shape[:-1], k // 32, 32)
    amax = g.abs().amax(dim=-1)
    # Exact integer ceiling exponent of `amax / 448.0` (with zero-block -> exp byte 0 -> 2^-127):
    scaled = amax * struct.unpack("<f", struct.pack("<I", 0x3B124925))[0]
    bits = scaled.view(torch.int32)
    nz = amax > 0.0
    # If mantissa != 0, bump exponent by 1 (`ceil(log2)`), clamp biased exponent to `[0, 254]`.
    exp_biased = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp_u8 = torch.where(nz, exp_biased.clamp(0, 254), torch.zeros_like(exp_biased)).to(torch.uint8)
    dq_scale = e8m0_to_f32(exp_u8)
    inv_scale = torch.where(dq_scale > 0, 1.0 / dq_scale, torch.zeros_like(dq_scale))
    q_fp8 = (g * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    dq = q_fp8.to(torch.float32) * dq_scale.unsqueeze(-1)
    return q_fp8.reshape(orig_shape), exp_u8, dq.reshape(orig_shape)


def preshuffle_fp8_16x16(w_fp8: torch.Tensor) -> torch.Tensor:
    """Standard `(16, 16)` weight preshuffle (`[N, K]` -> `[N // 16, K // 16, 16, 16]` uint8)."""
    u8 = w_fp8.view(torch.uint8)
    if u8.ndim == 2:
        n, k = u8.shape
        return u8.view(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).contiguous()
    b, n, k = u8.shape
    return u8.view(b, n // 16, 16, k // 16, 16).permute(0, 1, 3, 2, 4).contiguous()


def make_mxfp8_weight_32x32(shape, device, seed: int, std: float = 0.02):
    gen = torch.Generator(device=device).manual_seed(seed)
    if len(shape) == 2:
        n, k = shape
        w = torch.randn((n, k), generator=gen, device=device, dtype=torch.float32) * std
        wb = w.view(n // 32, 32, k // 32, 32)
        amax = wb.abs().amax(dim=(1, 3)).clamp_min(1e-12)
        exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32) + 127
        s_u8 = exp.clamp(1, 254).to(torch.uint8)
        sc = e8m0_to_f32(s_u8)[:, None, :, None]
        q_fp8 = (wb / sc).to(torch.float8_e4m3fn).reshape(n, k)
        w_dq = (q_fp8.to(torch.float32).view(n // 32, 32, k // 32, 32) * sc).reshape(n, k)
        return preshuffle_fp8_16x16(q_fp8), s_u8.contiguous(), w_dq
    b, n, k = shape
    w = torch.randn((b, n, k), generator=gen, device=device, dtype=torch.float32) * std
    wb = w.view(b, n // 32, 32, k // 32, 32)
    amax = wb.abs().amax(dim=(2, 4)).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32) + 127
    s_u8 = exp.clamp(1, 254).to(torch.uint8)
    sc = e8m0_to_f32(s_u8)[:, :, None, :, None]
    q_fp8 = (wb / sc).to(torch.float8_e4m3fn).reshape(b, n, k)
    w_dq = (q_fp8.to(torch.float32).view(b, n // 32, 32, k // 32, 32) * sc).reshape(b, n, k)
    return preshuffle_fp8_16x16(q_fp8), s_u8.contiguous(), w_dq


def apply_gptj_rope_tail64(x: torch.Tensor, positions: torch.Tensor, cos_sin_bf16: torch.Tensor, inverse: bool) -> torch.Tensor:
    """Apply GPT-J interleaved RoPE on last 64 dims of `x` (`[M, ..., 512]` f32)."""
    out = x.clone()
    cs = cos_sin_bf16[positions].to(torch.float32)  # [M, 64]
    cos = cs[:, :32]
    sin = cs[:, 32:]
    if x.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    tail = x[..., 448:512]
    x0 = tail[..., 0::2]
    x1 = tail[..., 1::2]
    if inverse:
        y0 = x0 * cos + x1 * sin
        y1 = x1 * cos - x0 * sin
    else:
        y0 = x0 * cos - x1 * sin
        y1 = x1 * cos + x0 * sin
    out[..., 448:512:2] = y0
    out[..., 449:512:2] = y1
    return out


def delayed_seam_mhc_ref(h_in_bf16, sub_bf16, pre_mix, post_mix, comb_mix, hc_fn, hc_sb, norm_w_bf16):
    """Exact Delayed-Seam mHC reference (`mega_ref`)."""
    m = h_in_bf16.shape[0]
    h = h_in_bf16.float().view(m, HC, D_MODEL)
    comb = comb_mix.view(m, HC, HC)
    post = post_mix.view(m, HC)
    pre = pre_mix.view(m, HC)
    r = (torch.einsum("thj,thd->tjd", comb, h) + post.unsqueeze(-1) * sub_bf16.float().unsqueeze(1)).to(torch.bfloat16)
    rf = r.float()
    x = (rf * pre.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16).float()
    flat = rf.reshape(m, HC * D_MODEL)
    dots = flat @ hc_fn.float().t()
    inv = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    z = dots * inv
    sc = hc_sb[:3]
    bs = hc_sb[3:27]
    next_pre = torch.sigmoid(z[:, 0:4] * sc[0] + bs[0:4]) + 1e-6
    post_out = 2.0 * torch.sigmoid(z[:, 4:8] * sc[1] + bs[4:8])
    c = (z[:, 8:24] * sc[2] + bs[8:24]).view(m, 4, 4)
    c = torch.softmax(c, dim=-1) + 1e-6
    c = c / (c.sum(dim=-2, keepdim=True) + 1e-6)
    for _ in range(19):
        c = c / (c.sum(dim=-1, keepdim=True) + 1e-6)
        c = c / (c.sum(dim=-2, keepdim=True) + 1e-6)
    gates = torch.cat([next_pre, post_out, c.reshape(m, 16)], dim=-1)
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-20)
    y_bf16 = (x * rstd * norm_w_bf16.float()).to(torch.bfloat16)
    return r, gates, y_bf16


def attn_mono_pytorch_golden(inp: dict):
    """Exact 7-stage Reuse-Layer Attention Mono reference in PyTorch."""
    m = inp["m_rows"]
    sm_scale = inp["sm_scale"]

    # Stage 0: Attn mHC + MXFP8 quant
    h_mid, gates_mid, x_norm_bf16 = delayed_seam_mhc_ref(
        inp["h_in"], inp["sub_prev"], inp["pre_mix"], inp["post_mix"], inp["comb_mix"],
        inp["hc_attn_fn"], inp["hc_attn_sb"], inp["attn_norm_w"],
    )
    _, _, x_dq = mxfp8_quant_roundup(x_norm_bf16.float())

    # Stage 1: wqkv_a + DualRMSNormMXFP8 + KV RoPE + SWA window write
    qkv_bf16 = (x_dq @ inp["wqkv_a_dq"].t()).to(torch.bfloat16)
    q_raw = qkv_bf16[:, :Q_LORA].float()
    kv_raw = qkv_bf16[:, Q_LORA:].float()
    q_norm_w = inp["qk_norm_w"][:Q_LORA].float()
    kv_norm_w = inp["qk_norm_w"][Q_LORA:].float()
    qr_f32 = q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-20) * q_norm_w
    _, _, qr_dq = mxfp8_quant_roundup(qr_f32)

    kv_bf16 = (kv_raw * torch.rsqrt(kv_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-20) * kv_norm_w).to(torch.bfloat16)
    kv_rot_bf16 = apply_gptj_rope_tail64(kv_bf16.float(), inp["positions"], inp["cos_sin"], inverse=False).to(torch.bfloat16)
    win_kv_ref = inp["win_kv_init"].clone()
    for row_i in range(m):
        sl = int(inp["swa_slots"][row_i].item())
        if 0 <= sl < win_kv_ref.shape[0]:
            win_kv_ref[sl] = kv_rot_bf16[row_i]

    # Stage 2: wq_b + Q GPT-J RoPE
    q_b_bf16 = (qr_dq @ inp["wq_b_dq"].t()).to(torch.bfloat16).view(m, H_Q, HEAD_DIM)
    q_roped_bf16 = apply_gptj_rope_tail64(q_b_bf16.float(), inp["positions"], inp["cos_sin"], inverse=False).to(torch.bfloat16)

    # Stage 3: 2-Source BF16 Sparse MLA (`kv_pool` + updated `win_kv_ref` + `attn_sink`) + Inverse-RoPE + Group-32 MXFP8
    mla_out = torch.zeros((m, H_Q, HEAD_DIM), device=q_roped_bf16.device, dtype=torch.bfloat16)
    sink = inp["attn_sink"].float()  # [64]
    for row_i in range(m):
        idx_p = inp["kv_idx_p"][row_i]
        idx_w = inp["kv_idx_w"][row_i]
        vp = idx_p >= 0
        vw = idx_w >= 0
        kp = inp["kv_pool"][idx_p.clamp_min(0)].float()
        kw = win_kv_ref[idx_w.clamp_min(0)].float()
        k_all = torch.cat([kp, kw], dim=0)  # [640, 512]
        valid = torch.cat([vp, vw], dim=0)  # [640]
        qi = q_roped_bf16[row_i].float()  # [64, 512]
        scores = (qi @ k_all.t()) * sm_scale  # [64, 640]
        scores = torch.where(valid.unsqueeze(0), scores, torch.full_like(scores, -1e30))
        if valid.any():
            lse = torch.logsumexp(scores[:, valid], dim=-1)  # [64]
            m_all = torch.maximum(lse, sink)
            denom = torch.exp(lse - m_all) + torch.exp(sink - m_all)
            lse_final = m_all + torch.log(denom)
            probs = torch.where(valid.unsqueeze(0), torch.exp(scores - lse_final.unsqueeze(-1)), torch.zeros_like(scores))
            mla_out[row_i] = (probs @ k_all).to(torch.bfloat16)
        else:
            mla_out[row_i] = 0

    o_inv_bf16 = apply_gptj_rope_tail64(mla_out.float(), inp["positions"], inp["cos_sin"], inverse=True).to(torch.bfloat16)
    o_grouped = o_inv_bf16.view(m, O_GROUPS, (H_Q // O_GROUPS) * HEAD_DIM).permute(1, 0, 2).contiguous()  # [8, M, 4096]
    _, _, og_dq = mxfp8_quant_roundup(o_grouped.float())

    # Stage 4: wo_a Grouped BMM + MXFP8 quant
    y_woa_bf16 = torch.bmm(og_dq, inp["wo_a_dq"].transpose(1, 2)).permute(1, 0, 2).reshape(m, O_GROUPS * O_LORA).to(torch.bfloat16)
    _, _, y_woa_dq = mxfp8_quant_roundup(y_woa_bf16.float())

    # Stage 5: wo_b -> sub_attn bf16
    sub_attn_bf16 = (y_woa_dq @ inp["wo_b_dq"].t()).to(torch.bfloat16)

    # Stage 6: FFN mHC
    pre1 = gates_mid[:, 0:4]
    post1 = gates_mid[:, 4:8]
    comb1 = gates_mid[:, 8:24]
    h_out, gates_out, x_ffn = delayed_seam_mhc_ref(
        h_mid, sub_attn_bf16, pre1, post1, comb1, inp["hc_ffn_fn"], inp["hc_ffn_sb"], inp["ffn_norm_w"]
    )
    return {
        "h_out": h_out,
        "x_ffn": x_ffn,
        "gates_out": gates_out,
        "win_kv": win_kv_ref,
        "og_dq": og_dq,
    }


def build_weight_set(device, seed: int, include_dq: bool):
    gen = torch.Generator(device=device).manual_seed(seed)
    hc_attn_fn = torch.randn((24, HC * D_MODEL), generator=gen, device=device, dtype=torch.float32) * 0.02
    hc_attn_sb = torch.zeros((28,), device=device, dtype=torch.float32)
    hc_attn_sb[:3] = torch.tensor([0.25, 0.25, 0.25], device=device)
    hc_attn_sb[3:27] = torch.randn((24,), generator=gen, device=device, dtype=torch.float32) * 0.1
    attn_norm_w = (1.0 + 0.1 * torch.randn((D_MODEL,), generator=gen, device=device)).to(torch.bfloat16)

    wqkv_a_w, wqkv_a_s, wqkv_a_dq = make_mxfp8_weight_32x32((N_QKV_A, D_MODEL), device, seed + 1)
    qk_norm_w = (1.0 + 0.1 * torch.randn((N_QKV_A,), generator=gen, device=device)).to(torch.bfloat16)
    wq_b_w, wq_b_s, wq_b_dq = make_mxfp8_weight_32x32((H_Q * HEAD_DIM, Q_LORA), device, seed + 2)
    attn_sink = torch.randn((H_Q,), generator=gen, device=device, dtype=torch.float32) * 0.5 - 2.0
    wo_a_w, wo_a_s, wo_a_dq = make_mxfp8_weight_32x32((O_GROUPS, O_LORA, 4096), device, seed + 3)
    wo_b_w, wo_b_s, wo_b_dq = make_mxfp8_weight_32x32((D_MODEL, O_GROUPS * O_LORA), device, seed + 4)

    hc_ffn_fn = torch.randn((24, HC * D_MODEL), generator=gen, device=device, dtype=torch.float32) * 0.02
    hc_ffn_sb = torch.zeros((28,), device=device, dtype=torch.float32)
    hc_ffn_sb[:3] = torch.tensor([0.25, 0.25, 0.25], device=device)
    hc_ffn_sb[3:27] = torch.randn((24,), generator=gen, device=device, dtype=torch.float32) * 0.1
    ffn_norm_w = (1.0 + 0.1 * torch.randn((D_MODEL,), generator=gen, device=device)).to(torch.bfloat16)

    d = {
        "hc_attn_fn": hc_attn_fn,
        "hc_attn_sb": hc_attn_sb,
        "attn_norm_w": attn_norm_w,
        "wqkv_a_w": wqkv_a_w,
        "wqkv_a_s": wqkv_a_s,
        "qk_norm_w": qk_norm_w,
        "wq_b_w": wq_b_w,
        "wq_b_s": wq_b_s,
        "attn_sink": attn_sink,
        "wo_a_w": wo_a_w,
        "wo_a_s": wo_a_s,
        "wo_b_w": wo_b_w,
        "wo_b_s": wo_b_s,
        "hc_ffn_fn": hc_ffn_fn,
        "hc_ffn_sb": hc_ffn_sb,
        "ffn_norm_w": ffn_norm_w,
    }
    if include_dq:
        d.update(
            {
                "wqkv_a_dq": wqkv_a_dq,
                "wq_b_dq": wq_b_dq,
                "wo_a_dq": wo_a_dq,
                "wo_b_dq": wo_b_dq,
            }
        )
    return d


def _probe_layout(scratch, weight_pages):
    if type(weight_pages) is not int or weight_pages not in (17, 21) or (scratch and weight_pages != 17):
        raise ValueError("expected a 17- or 21-page weight bank or the original scratch window")
    if scratch:
        size, offset, _ = workspace_layout(128)
        return size, offset, 3  # A at 80 MiB; SA starts two pages later.
    return weight_pages * queue.PAGE, 0, weight_pages


def probe_store(device, probe_phase, *, scratch=False, weight_pages=17):
    """Bind phases to the actual live allocation, never to a cached address."""
    if torch.cuda.is_current_stream_capturing():
        raise queue.CalibrationUnavailable("cannot probe page phases during capture")
    page = queue.PAGE
    size, offset, pages = _probe_layout(scratch, weight_pages)
    raw = torch.empty(size + page - 1, dtype=torch.uint8, device=device)
    start = -raw.data_ptr() % page
    data = raw[start:start + size]
    window = data[offset:offset + pages * page]
    if window.data_ptr() % page or window.numel() != pages * page or not window.is_contiguous():
        raise queue.CalibrationUnavailable("invalid Mono probe window")
    return PageStore(data, queue.probe_bits(probe_phase(window), pages))


def prepare_experiment(args, device):
    """Decide once, before loading the symbol or capturing any candidate graph."""
    mode = args.bm128_experiment
    if mode in queue.HW_MODES:
        raise ValueError("hardware routing is split API only")
    try:
        key = queue.route_key(mode, args.aid_profile, args.aid_reverse)
        if mode not in queue.PLACED:
            if mode == "route":
                basis = "identity overhead control; no locality claim" if args.aid_profile is None else "profile; no placement"
                print(f"[route] b,F={key} ({basis})")
            return Experiment(mode, key)
        try:
            from aiter.ops.flydsl.kernels.iod_loc_probe import probe_phase
        except ImportError as exc:
            raise queue.CalibrationUnavailable(f"AITER probe_phase unavailable: {exc}") from exc
        # Sequential parity cases reuse the first store. Cold rotations each
        # have a distinct store, probed up front so fallback is all-or-nothing.
        scratch = probe_store(device, probe_phase, scratch=True)
        weights = tuple(probe_store(device, probe_phase) for _ in range(1 if args.verify_only else args.rotations))
    except queue.CalibrationUnavailable as exc:
        print(f"[SKIP] BM128 {mode} unavailable: {exc}; using original clustered {kernel_symbol(128)} and stock layout")
        return STOCK
    print(f"[{mode}] profile b,F={key}, reverse={args.aid_reverse}, {len(weights)} calibrated weight store(s)")
    return Experiment(mode, key, scratch, weights)


def granule_index(kind, phases, device):
    return torch.tensor(queue.granule_indices(kind, phases), dtype=torch.long, device=device)


def _check_placed_view(view, nbytes, expected_ptr=None):
    ptr = view.data_ptr()
    if (type(ptr) is not int or ptr <= 0 or ptr % queue.PAGE or (expected_ptr is not None and ptr != expected_ptr)
            or view.dtype != torch.uint8 or view.nbytes != nbytes or not view.is_contiguous()):
        raise ValueError("invalid calibrated byte view")
    return ptr


def _check_joint_scratch(store, device, *, qy=False):
    size = workspace_layout(128)[0]
    if (not isinstance(store, JointScratch) or store.qy is not qy or type(store.base) is not int
            or not 0 < store.base <= (1 << 64) - size or device is None or getattr(store.data, "device", None) != device):
        raise ValueError("expected bound joint scratch on the launch device with matching Q/Y layout")
    _check_placed_view(store.data, size, store.base)
    queue.joint_record(0, 0, 0, store.arena_bits, store.aux_bits, qy=qy)


def _joint_record_bytes(scratch, slot, record):
    if not isinstance(scratch, JointScratch):
        raise ValueError("joint metadata requires joint scratch")
    _check_joint_scratch(scratch, scratch.data.device, qy=scratch.qy)
    queue.launch_word("joint_qy_hw" if scratch.qy else "joint_hw", joint_slot=slot)
    if (not isinstance(record, tuple) or len(record) != 8 or any(type(x) is not int for x in record)
            or record != queue.joint_record(*record[:5], qy=scratch.qy)):
        raise ValueError("invalid joint metadata record")
    start = queue.JOINT_META_OFFSET + queue.JOINT_META_STRIDE * slot
    return scratch.data[start:start + queue.JOINT_META_STRIDE], struct.pack("<8I", *record)


def write_joint_record(scratch, slot, record):
    dst, payload = _joint_record_bytes(scratch, slot, record)
    dst.copy_(torch.tensor(list(payload), device=dst.device, dtype=torch.uint8))


def _verify_joint_record(scratch, slot, record):
    src, payload = _joint_record_bytes(scratch, slot, record)
    if bytes(src.tolist()) != payload:
        raise ValueError(f"missing or stale joint metadata at slot {slot}")


def _check_joint_disjoint(device, tensors):
    """Check full byte intervals, including the unused tails of calibrated banks."""
    spans = []
    for tensor in tensors:
        if not hasattr(tensor, "data_ptr"):  # Skip activation scalars and placement markers.
            continue
        ptr = tensor.data_ptr()
        if (type(ptr) is not int or ptr <= 0 or not 0 < tensor.nbytes <= (1 << 64) - ptr
                or tensor.device != device or not tensor.is_contiguous()):
            raise ValueError("invalid joint launch storage")
        spans.append((ptr, ptr + tensor.nbytes))
    spans.sort()
    if any(end > following for (_, end), (following, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping joint launch storage")


def _check_pv_store(store, device):
    size = workspace_layout(128)[0]
    if (not isinstance(store, PvStore) or type(store.base) is not int or not 0 < store.base <= (1 << 64) - size
            or device is None or getattr(store.data, "device", None) != device):
        raise ValueError("expected bound upper PV scratch on the launch device")
    _check_placed_view(store.data, size, store.base)


def _check_pv_experiment(exp, device):
    if exp.mode == "pv_hi_hw":
        _check_pv_store(exp.scratch, device)
        if exp.weights != ():
            raise ValueError("pv_hi_hw requires original weights")
        queue.launch_word(exp.mode, exp.key, scratch_bits=exp.scratch.bits,
                          reverse=exp.reverse, pv_identity=exp.pv_identity)
    elif isinstance(exp.scratch, PvStore) or exp.pv_identity is not False:
        raise ValueError("upper PV scratch and identity require pv_hi_hw")


def _check_pv_disjoint(store, tensors, *, activation=False):
    for name, tensor in tensors.items():
        if (activation and name == "scratch") or not hasattr(tensor, "data_ptr"):
            continue
        ptr = tensor.data_ptr()
        if (type(ptr) is not int or ptr <= 0 or not 0 < tensor.nbytes <= (1 << 64) - ptr
                or tensor.device != store.data.device or not tensor.is_contiguous()):
            raise ValueError(f"invalid PV launch tensor {name}")
        if ptr < store.base + store.data.nbytes and store.base < ptr + tensor.nbytes:
            raise ValueError(f"PV scratch overlaps {name}")


def _check_bank_disjoint(store, tensors, skip=()):
    # Include the unused part of the final page, not just the scale payload.
    base = store.data.data_ptr()
    end = base + store.data.nbytes
    for name, tensor in tensors.items():
        if name not in skip and hasattr(tensor, "data_ptr"):
            ptr = tensor.data_ptr()
            if ptr < end and base < ptr + tensor.nbytes:
                raise ValueError(f"weight storage overlaps {name}")


def _check_weight_views(wt, store, layout, *, linear=False, device=None):
    base = _check_placed_view(store.data, layout.pages * queue.PAGE)
    for name, (offset, size) in layout.views(linear=linear).items():
        if wt.get(name) is None:
            raise ValueError(f"missing placed {name} view")
        _check_placed_view(wt[name], size, base + offset)
        if device is not None and (store.data.device != device or wt[name].device != device):
            raise ValueError(f"wrong {name} storage device")


def _check_weight_binding(wt, store, layout, control, device):
    marker = layout.marker
    if (wt.get("_aid_weights") is not store or _WEIGHT_MARKERS.intersection(wt) != {marker}
            or type(wt[marker]) is not int or wt[marker] != control):
        raise ValueError("weight store or scatter map does not match projection and launch direction")
    _check_weight_views(wt, store, layout, device=device)
    _check_bank_disjoint(store, wt, skip=(layout.w, layout.sw))


def _weight_destinations(wt, store, layout, *, linear=False):
    """Validate both original tensors and the entire bank before either write."""
    if "_aid_weights" in wt or "_joint_rotation" in wt or _WEIGHT_MARKERS.intersection(wt):
        raise ValueError("weights already placed")
    if not isinstance(store, PageStore):
        raise ValueError("expected calibrated weight storage")
    queue._weight_map(store.bits, layout.pages)
    _check_placed_view(store.data, layout.pages * queue.PAGE)
    _check_bank_disjoint(store, wt)
    views = {}
    extents = layout.views(linear=linear)
    for name, shape in ((layout.w, layout.w_shape), (layout.sw, layout.sw_shape)):
        src = wt.get(name)
        if (src is None or src.dtype != torch.uint8 or src.device != store.data.device
                or src.nbytes != math.prod(shape) or tuple(src.shape) != shape or not src.is_contiguous()):
            raise ValueError(f"unexpected {name} preshuffle layout")
        offset, size = extents[name]
        dst = store.data[offset:offset + size]
        views[name] = dst.view_as(src) if size == src.nbytes else dst
    _check_weight_views(views, store, layout, linear=linear, device=store.data.device)
    return views


def _b_weight_units(projection, w, sw):
    """Linear preshuffle -> domain-major 16 KiB rows, before page scattering."""
    if projection == "wqb":
        blocks = w.view(2, 1024, 10, 2048)
        heads = blocks[:, :, :8].reshape(2, 1024, queue.GRANULE)
        tails = blocks[:, :, 8:].reshape(2, 256, queue.GRANULE)  # Four adjacent 4 KiB tails per unit.
        units = torch.cat((heads, tails), dim=1)
        scales = sw.new_zeros((2, 512, 64))
        scales[:, :, :40].copy_(sw.view(2, 512, 40))
    elif projection == "wob":
        units = w.view(320, 2, 4, queue.GRANULE).transpose(0, 1)
        scales = sw.new_zeros((2, 256, 128))
        scales[:, :160].copy_(sw.view(160, 2, 128).transpose(0, 1))
    else:
        raise ValueError("expected wqb or wob")
    return units.reshape(-1, queue.GRANULE), scales.view(-1, queue.GRANULE)


def _inverse_b_weight_units(projection, units, scales):
    """Undo domain packing after gather, rejecting any nonzero unused scale byte."""
    layout = queue.WEIGHT_MODES[queue.weight_mode(projection)]
    if projection == "wqb":
        units = units.view(2, 1280, queue.GRANULE)
        heads = units[:, :1024].view(2, 1024, 8, 2048)
        tails = units[:, 1024:].view(2, 1024, 2, 2048)
        w = torch.cat((heads, tails), dim=2)
        scales = scales.view(2, 512, 64)
        sw, padding = scales[:, :, :40], scales[:, :, 40:]
    elif projection == "wob":
        w = units.view(2, 320, 4, queue.GRANULE).transpose(0, 1)
        scales = scales.view(2, 256, 128)
        sw, padding = scales[:, :160].transpose(0, 1), scales[:, 160:]
    else:
        raise ValueError("expected wqb or wob")
    if torch.count_nonzero(padding).item():
        raise RuntimeError(f"{projection} scale padding failed byte round trip")
    return w.reshape(layout.w_shape), sw.reshape(layout.sw_shape)


def place_weights(wt, store, *, weight_only_reverse=None, projection="woa"):
    """Scatter W/SW only. None is legacy WoA AID; False/True select local/remote weight-only."""
    mode = queue.weight_mode(projection)
    layout = queue.WEIGHT_MODES[mode]
    if weight_only_reverse is None and projection != "woa":
        raise ValueError("B projections require a boolean weight-only direction")
    views = _weight_destinations(wt, store, layout)
    placed = {**wt, **views, "_aid_weights": store}
    phases = store.bits
    if weight_only_reverse is not None:
        phases = queue.launch_word(mode, weight_bits=store.bits, reverse=weight_only_reverse)
        placed[layout.marker] = phases

    def scatter(name, kind, rows):
        index = granule_index(kind, phases, store.data.device)
        packed = views[name].view(-1, queue.GRANULE)
        packed.index_copy_(0, index, rows)
        return packed.index_select(0, index)

    w, sw = wt[layout.w], wt[layout.sw]
    if projection == "woa":
        w, sw = w.view(-1, queue.GRANULE), sw.view(-1, queue.GRANULE)
        units, scales = w, sw
    else:
        units, scales = _b_weight_units(projection, w, sw)
    recovered_w = scatter(layout.w, layout.w_kind, units)
    recovered_sw = scatter(layout.sw, layout.sw_kind, scales)
    if projection != "woa":
        recovered_w, recovered_sw = _inverse_b_weight_units(projection, recovered_w, recovered_sw)
    if not torch.equal(recovered_w, w) or not torch.equal(recovered_sw, sw):
        raise RuntimeError(f"{projection} placement failed byte round trip")
    return placed


def _joint_map(stores, scratch, device, *, reverse, qy):
    _check_joint_scratch(scratch, device, qy=qy)
    if not isinstance(stores, tuple) or len(stores) != 3 or not all(isinstance(s, PageStore) for s in stores):
        raise ValueError("joint placement requires one WQ_B, WO_A, WO_B store triple")
    for store, layout in zip(stores, _JOINT_LAYOUTS, strict=True):
        _check_placed_view(store.data, layout.pages * queue.PAGE)
    wqb, woa, wob = stores
    return queue.joint_record(wqb.bits, woa.bits, wob.bits, scratch.arena_bits, scratch.aux_bits,
                              reverse=reverse, qy=qy)


def place_joint_weights(wt, stores_triple, scratch, slot, *, reverse=False, qy=False):
    """Scatter from the same original set three times; retain only the six new views."""
    queue.launch_word("joint_qy_hw" if qy else "joint_hw", joint_slot=slot, reverse=reverse)
    device = wt["wq_b_w"].device
    record = _joint_map(stores_triple, scratch, device, reverse=reverse, qy=qy)
    _check_joint_disjoint(device, [scratch.data, *(s.data for s in stores_triple), *wt.values()])
    placed = dict(wt)
    for store, layout in zip(stores_triple, _JOINT_LAYOUTS, strict=True):
        single = place_weights(wt, store, weight_only_reverse=reverse, projection=layout.projection)
        placed[layout.w], placed[layout.sw] = single[layout.w], single[layout.sw]
    placed["_joint_rotation"] = JointRotation(slot, *stores_triple, record)
    return placed


def _joint_control(act, wt, experiment):
    scratch = experiment.scratch
    rot = wt.get("_joint_rotation")
    if (not isinstance(rot, JointRotation) or "_aid_weights" in wt or _WEIGHT_MARKERS.intersection(wt)
            or act.get("_joint_reverse") is not experiment.reverse):
        raise ValueError("expected exclusively joint weights and matching placement direction")
    control = queue.launch_word(experiment.mode, experiment.key, reverse=experiment.reverse,
                                pv_identity=experiment.pv_identity, joint_slot=rot.slot)
    stores = (rot.wqb, rot.woa, rot.wob)
    device = act["h_in"].device
    expected = _joint_map(stores, scratch, device, reverse=experiment.reverse, qy=experiment.mode == "joint_qy_hw")
    if act["scratch"] is not scratch.data or rot.record != expected:
        raise ValueError("joint scratch or rotation does not match launch")
    if experiment.weights and (len(experiment.weights) != 3 or any(
            bound is not store for bound, store in zip(experiment.weights, stores))):
        raise ValueError("joint weight banks differ from the bound triple")
    for store, layout in zip(stores, _JOINT_LAYOUTS, strict=True):
        _check_weight_views(wt, store, layout, device=device)
    _check_joint_disjoint(device, [*(s.data for s in stores), *act.values(),
                                   *(v for k, v in wt.items() if k not in _JOINT_KEYS)])
    _verify_joint_record(scratch, rot.slot, rot.record)
    return control


def build_activation_set(device, bm: int, m_rows: int, kv_rows: int = 16384, win_rows: int = 2048, max_pos: int = 4096, seed: int = 100, seq_len: int | None = None, *, experiment=STOCK):
    _check_hw_shape(experiment.mode, bm)
    _check_pv_experiment(experiment, device)
    if experiment.mode in queue.JOINT_MODES:
        _check_joint_scratch(experiment.scratch, device, qy=experiment.mode == "joint_qy_hw")
        queue.launch_word(experiment.mode, experiment.key, reverse=experiment.reverse, joint_slot=0)
    elif isinstance(experiment.scratch, JointScratch):
        raise ValueError("joint scratch requires a joint experiment")
    if experiment.mode in queue.WEIGHT_MODES and experiment.scratch is not None:
        raise ValueError(f"{experiment.mode} requires linear scratch")
    gen = torch.Generator(device=device).manual_seed(seed)
    h_in = (torch.randn((m_rows, HC, D_MODEL), generator=gen, device=device) * 0.5).to(torch.bfloat16)
    sub_prev = (torch.randn((m_rows, D_MODEL), generator=gen, device=device) * 0.5).to(torch.bfloat16)
    pre_mix = torch.sigmoid(torch.randn((m_rows, HC), generator=gen, device=device, dtype=torch.float32))
    post_mix = 2.0 * torch.sigmoid(torch.randn((m_rows, HC), generator=gen, device=device, dtype=torch.float32))
    comb_mix = torch.softmax(torch.randn((m_rows, HC, HC), generator=gen, device=device, dtype=torch.float32), dim=-1)

    angles = torch.randn((max_pos, 32), generator=gen, device=device, dtype=torch.float32) * 0.5
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16).contiguous()
    positions = torch.randint(0, max_pos, (m_rows,), generator=gen, device=device, dtype=torch.int32)

    kv_pool = (torch.randn((kv_rows, KV_DIM), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    win_kv_init = (torch.randn((win_rows, KV_DIM), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    win_kv = win_kv_init.clone()

    # Each sequence shares a prefix but has distinct causal window masks.
    kv_idx_p = torch.empty((m_rows, TOPK_P), device=device, dtype=torch.int32)
    kv_idx_w = torch.empty((m_rows, SWA_W), device=device, dtype=torch.int32)
    swa_slots = torch.arange(m_rows, device=device, dtype=torch.int32)
    if m_rows >= 4:
        swa_slots[-1] = -1  # Exercise `-1` pad-row SWA skip!
    slen = seq_len if seq_len is not None else (8 if m_rows > 96 else 6)
    n_seqs = (m_rows + slen - 1) // slen
    for s in range(n_seqs):
        base_p = torch.randint(0, kv_rows, (TOPK_P,), generator=gen, device=device, dtype=torch.int32)
        base_p[-16:] = -1  # Exercise `-1` masked prefix slots!
        base_w = torch.randint(m_rows + 16, win_rows, (SWA_W,), generator=gen, device=device, dtype=torch.int32)
        for prev_t in range(slen):
            r_prev = s * slen + prev_t
            sl = int(swa_slots[r_prev].item()) if r_prev < m_rows else -1
            base_w[SWA_W - slen + prev_t] = sl
        for t in range(slen):
            r = s * slen + t
            if r >= m_rows:
                break
            kv_idx_p[r] = base_p
            w_row = base_w.clone()
            # Causal SWA draft mask (`future draft slots `> t` masked `-1`, `<= t` read newly written Stage 1 SWA slots!):
            if t < slen - 1:
                w_row[SWA_W - (slen - 1 - t) :] = -1
            kv_idx_w[r] = w_row

    h_out = torch.zeros((m_rows, HC, D_MODEL), device=device, dtype=torch.bfloat16)
    x_ffn = torch.zeros((m_rows, D_MODEL), device=device, dtype=torch.bfloat16)
    gates_out = torch.zeros((m_rows, 24), device=device, dtype=torch.float32)
    if not 1 <= m_rows <= bm:
        raise ValueError(f"m_rows={m_rows} outside 1..={bm}")
    if experiment.scratch is not None:
        scratch = experiment.scratch.data
        scratch.zero_()
    else:
        scratch = torch.zeros((workspace_layout(bm)[0],), device=device, dtype=torch.uint8)
    sync_ctr = torch.zeros((64,), device=device, dtype=torch.int32)

    return {
        "m_rows": m_rows,
        "kv_rows": kv_rows,
        "win_rows": win_rows,
        "max_pos": max_pos,
        "sm_scale": 1.0 / math.sqrt(HEAD_DIM),
        "h_in": h_in,
        "sub_prev": sub_prev,
        "pre_mix": pre_mix,
        "post_mix": post_mix,
        "comb_mix": comb_mix,
        "cos_sin": cos_sin,
        "positions": positions,
        "kv_pool": kv_pool,
        "kv_idx_p": kv_idx_p,
        "win_kv_init": win_kv_init,
        "win_kv": win_kv,
        "kv_idx_w": kv_idx_w,
        "swa_slots": swa_slots,
        "h_out": h_out,
        "x_ffn": x_ffn,
        "gates_out": gates_out,
        "scratch": scratch,
        "sync_ctr": sync_ctr,
        "_aid_scratch": experiment.scratch,
        **({"_joint_reverse": experiment.reverse} if experiment.mode in queue.JOINT_MODES else {}),
        "_kcluster": experiment.mode == "kcluster",
        "_hw": experiment.mode in queue.HW_MODES,
    }


def _placement_control(act, wt, experiment, req_bytes):
    scratch, weights = act.get("_aid_scratch"), wt.get("_aid_weights")
    if (scratch is not experiment.scratch or act.get("_kcluster", False) != (experiment.mode == "kcluster")
            or act.get("_hw", False) is not (experiment.mode in queue.HW_MODES)):
        raise ValueError("workspace does not match kernel variant")
    if experiment.mode in queue.JOINT_MODES:
        return _joint_control(act, wt, experiment)
    if "_joint_rotation" in wt or act.get("_joint_reverse", False) is not False:
        raise ValueError("joint placement requires a joint experiment")
    weight_only = queue.WEIGHT_MODES.get(experiment.mode)
    full_placement = experiment.mode in queue.PLACED or experiment.mode == "aid_hw"
    if full_placement:
        if not isinstance(scratch, PageStore) or act["scratch"] is not scratch.data:
            raise ValueError("placed scratch differs from calibrated storage")
        _check_placed_view(scratch.data, req_bytes)
    elif experiment.mode == "pv_hi_hw":
        _check_pv_store(scratch, act["h_in"].device)
        if act["scratch"] is not scratch.data or experiment.weights != ():
            raise ValueError("pv_hi_hw requires the calibrated workspace and original weights")
        _check_pv_disjoint(scratch, act, activation=True)
        _check_pv_disjoint(scratch, wt)
    elif scratch is not None:
        raise ValueError("kernel requires linear scratch")
    if weight_only or full_placement:
        if not isinstance(weights, PageStore) or not any(weights is store for store in experiment.weights):
            raise ValueError("placed weights differ from calibrated storage")
    elif "_aid_weights" in wt or experiment.weights:
        raise ValueError("kernel requires original weights")
    control = queue.launch_word(
        experiment.mode, experiment.key,
        weights.bits if weights is not None else None,
        scratch.bits if scratch is not None else None,
        reverse=experiment.reverse, pv_identity=experiment.pv_identity,
    )
    if weight_only:
        _check_weight_binding(wt, weights, weight_only, control, act["h_in"].device)
        _check_bank_disjoint(weights, act)
    elif _WEIGHT_MARKERS.intersection(wt):
        raise ValueError("unexpected weight-only layout")
    elif full_placement:
        _check_weight_views(wt, weights, queue.WEIGHT_MODES["woa_w_hw"])
    return control


def pack_mono_kernarg(act: dict, wt: dict, bm: int, *, experiment=STOCK) -> bytes:
    _check_hw_shape(experiment.mode, bm)
    req_bytes = workspace_layout(bm)[0]
    if experiment.mode and bm != 128:
        raise ValueError("experiments require compiled bm128")
    control = _placement_control(act, wt, experiment, req_bytes)
    m_rows = int(act["m_rows"])
    if not 1 <= m_rows <= bm:
        raise ValueError(f"m_rows={m_rows} exceeds compiled bm={bm}")
    if act["scratch"].nbytes < req_bytes:
        raise ValueError(f"insufficient Mono workspace for bm={bm}: got {act['scratch'].nbytes} B, need {req_bytes} B ({req_bytes >> 20} MiB)")
    ptrs = [
        act["h_in"].data_ptr(),
        act["sub_prev"].data_ptr(),
        act["pre_mix"].data_ptr(),
        act["post_mix"].data_ptr(),
        act["comb_mix"].data_ptr(),
        wt["hc_attn_fn"].data_ptr(),
        wt["hc_attn_sb"].data_ptr(),
        wt["attn_norm_w"].data_ptr(),
        wt["wqkv_a_w"].data_ptr(),
        wt["wqkv_a_s"].data_ptr(),
        wt["qk_norm_w"].data_ptr(),
        wt["wq_b_w"].data_ptr(),
        wt["wq_b_s"].data_ptr(),
        act["cos_sin"].data_ptr(),
        act["positions"].data_ptr(),
        act["kv_pool"].data_ptr(),
        act["kv_idx_p"].data_ptr(),
        act["win_kv"].data_ptr(),
        act["kv_idx_w"].data_ptr(),
        act["swa_slots"].data_ptr(),
        wt["attn_sink"].data_ptr(),
        wt["wo_a_w"].data_ptr(),
        wt["wo_a_s"].data_ptr(),
        wt["wo_b_w"].data_ptr(),
        wt["wo_b_s"].data_ptr(),
        wt["hc_ffn_fn"].data_ptr(),
        wt["hc_ffn_sb"].data_ptr(),
        wt["ffn_norm_w"].data_ptr(),
        act["h_out"].data_ptr(),
        act["x_ffn"].data_ptr(),
        act["gates_out"].data_ptr(),
        act["scratch"].data_ptr(),
        act["sync_ctr"].data_ptr(),
    ]
    return struct.pack(
        "<33Q4ifI",
        *ptrs,
        act["m_rows"],
        act["kv_rows"],
        act["win_rows"],
        act["max_pos"],
        act["sm_scale"],
        control,
    )


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def check_sync(act, launches):
    counters = act["sync_ctr"].tolist()
    if counters[63]:
        raise RuntimeError(f"persistent rendezvous timed out ({counters[63]}); discard output and workspace")
    if act.get("_kcluster"):
        expected = [16, 0] * 3 + [8, 8] * 3 + [16, 0] * 2 + [0, 0]
    else:
        expected = [16, 0] * 4 + [8, 8] * 3 + [16, 0] * 2
    if counters[:18] != [v * launches for v in expected]:
        raise RuntimeError(f"incorrect barrier counts after {launches} launches: {counters[:18]}")
    if act.get("_hw"):
        start = queue.HW_OFFSET
        words = act["scratch"][start:start + 4 * queue.HW_WORDS].view(torch.int32)
        return queue.validate_hw_history(words.tolist())


def mla_error(act, ref, m_rows: int, bm: int):
    buf = act["scratch"]
    _, grouped, scale_start = workspace_layout(bm)
    q = buf[grouped:scale_start]
    scales = buf[scale_start:scale_start + 8 * MAX_BM * 128]
    scratch = act.get("_aid_scratch")
    if isinstance(scratch, (PageStore, JointScratch)):  # PvStore leaves grouped A and SA linear.
        if isinstance(scratch, JointScratch):
            phases = ((scratch.aux_bits & 7) ^ (7 if act.get("_joint_reverse") else 0)) << 17
        else:
            phases = scratch.bits << 17
        q = q.view(-1, queue.GRANULE).index_select(0, granule_index("A", phases, buf.device))
        q = q.view(8, 4, 128, 1024).permute(0, 2, 1, 3).reshape(8, 128, 4096)
        scales = scales.view(-1, queue.GRANULE).index_select(0, granule_index("SA", phases, buf.device))
    q = q.view(torch.float8_e4m3fn).view(8, MAX_BM, 128, 32)[:, :m_rows]
    scales = scales.view(8, MAX_BM, 128)[:, :m_rows]
    og = (q.float() * e8m0_to_f32(scales).unsqueeze(-1)).flatten(2)
    delta = (og - ref["og_dq"]).norm(dim=(0, 2))
    worst = (delta / ref["og_dq"].norm(dim=(0, 2)).clamp_min(1e-9)).max().item()
    if not worst < 0.05:
        raise RuntimeError(f"MLA worst token rel_l2={worst}")
    return og, worst


def verify_bucket(shim, fn_ptr, bm: int, m_rows: int, device, *, threads: int = 512, adversarial=False,
                  seq_len: int | None = None, experiment=STOCK, observe_act=None):
    _check_hw_shape(experiment.mode, bm, threads)
    if experiment.mode == "joint_qy_hw":
        raise ValueError("joint_qy_hw is static verification only")
    _check_pv_experiment(experiment, device)
    joint = experiment.mode in queue.JOINT_MODES
    if joint:
        queue.launch_word(experiment.mode, experiment.key, reverse=experiment.reverse, joint_slot=0)
        _joint_map(experiment.weights, experiment.scratch, device, reverse=experiment.reverse, qy=False)
    if experiment.mode == "route_hw" and (experiment.weights or experiment.scratch is not None):
        raise ValueError("route_hw requires original weights and scratch")
    weight_only = queue.WEIGHT_MODES.get(experiment.mode)
    if weight_only and (not experiment.weights or experiment.key is not None
                        or experiment.scratch is not None or type(experiment.reverse) is not bool):
        raise ValueError(f"{experiment.mode} requires only weight stores and a boolean direction")
    wt = build_weight_set(device, seed=42 + m_rows + (seq_len or 0), include_dq=True)
    if joint:
        wt = place_joint_weights(wt, experiment.weights, experiment.scratch, slot=0, reverse=experiment.reverse)
    elif weight_only:
        options = {} if weight_only.projection == "woa" else {"projection": weight_only.projection}
        wt = place_weights(wt, experiment.weights[0], weight_only_reverse=experiment.reverse, **options)
    elif experiment.weights:
        wt = place_weights(wt, experiment.weights[0])
    act = build_activation_set(device, bm=bm, m_rows=m_rows, kv_rows=4096, win_rows=512, max_pos=1024,
                               seed=100 + m_rows + (seq_len or 0), seq_len=seq_len, experiment=experiment)
    if joint:
        write_joint_record(experiment.scratch, 0, wt["_joint_rotation"].record)
    if adversarial:
        # Only a nonzero lane differs. A lane-0-only sharing check would read
        # the wrong key. Also exercise an empty row and a partial final sequence.
        act["kv_idx_p"][:6].fill_(-1)
        act["kv_idx_w"][:6].fill_(-1)
        act["kv_idx_p"][:5, 159] = torch.arange(5, device=device, dtype=torch.int32)
        act["kv_idx_w"][6:12, 127] = torch.arange(6, device=device, dtype=torch.int32)
    ref = attn_mono_pytorch_golden({**act, **wt})

    karg = bytearray(pack_mono_kernarg(act, wt, bm=bm, experiment=experiment))
    karg_ptr = (ctypes.c_char * len(karg)).from_buffer(karg)
    stream_u = torch.cuda.current_stream().cuda_stream
    rc = shim.mono_launch_cluster(fn_ptr, 256, threads, 16, stream_u, ctypes.cast(karg_ptr, ctypes.c_void_p), len(karg))
    assert rc == 0, f"HIP launch failed with error {rc}"
    torch.cuda.synchronize()

    check_sync(act, 1)
    first = {k: act[k].clone() for k in ("h_out", "x_ffn", "gates_out", "win_kv")}
    # Check 2nd consecutive launch WITHOUT resetting `sync_ctr` (verifying CUDAGraph monotonic replay safety!)
    act["win_kv"].copy_(act["win_kv_init"])
    act["h_out"].zero_()
    act["x_ffn"].zero_()
    act["gates_out"].zero_()
    rc = shim.mono_launch_cluster(fn_ptr, 256, threads, 16, stream_u, ctypes.cast(karg_ptr, ctypes.c_void_p), len(karg))
    assert rc == 0, f"2nd HIP launch failed with error {rc}"
    torch.cuda.synchronize()

    for k, value in first.items():
        assert torch.equal(value, act[k]), f"non-deterministic {k} at M={m_rows}"
    check_sync(act, 2)
    if observe_act is not None:
        observe_act(act)  # Synchronized repeat, before the changed-SWA input and capture.
    og, worst = mla_error(act, ref, m_rows, bm=bm)
    if adversarial:
        assert torch.count_nonzero(og[:, 5]).item() == 0, "fully masked row must be zero"
    metrics = {"mla": {"worst_token_rel_l2": worst}}
    for k in first:
        got = act[k].float()
        exp = ref[k].float()
        if k == "win_kv":
            selected = act["swa_slots"]
            selected = selected[selected >= 0].long()
            untouched = torch.ones(len(got), device=device, dtype=torch.bool)
            untouched[selected] = False
            assert torch.equal(got[untouched], exp[untouched]), "unexpected SWA write"
            got, exp = got[selected], exp[selected]
        assert not torch.isnan(got).any(), f"{k} contains NaN at M={m_rows}"
        assert not torch.isinf(got).any(), f"{k} contains Inf at M={m_rows}"
        cs = cosine_sim(got, exp)
        max_abs = float((got - exp).abs().max().item())
        rel_l2 = float(((got - exp).norm() / (exp.norm() + 1e-9)).item())
        metrics[k] = {"cos": cs, "rel_l2": rel_l2, "max_abs": max_abs}
    # Same allocations and SWA slots; make row zero depend solely on a newly
    # published window row. Capture before replay, without resetting tickets.
    act["h_in"].mul_(-0.75)
    act["sub_prev"].mul_(0.5)
    act["kv_idx_p"][0].fill_(-1)
    act["kv_idx_w"][0].fill_(-1)
    act["kv_idx_w"][0, -1] = 0
    ref3 = attn_mono_pytorch_golden({**act, **wt})
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stream = torch.cuda.current_stream().cuda_stream
        rc = shim.mono_launch_cluster(fn_ptr, 256, threads, 16, stream, ctypes.cast(karg_ptr, ctypes.c_void_p), len(karg))
        if rc:
            raise RuntimeError(f"changed-SWA capture failed: {rc}")
    graph.replay()
    check_sync(act, 3)
    assert not torch.equal(first["win_kv"][0], act["win_kv"][0]), "unchanged SWA payload"
    _, metrics["mla"]["changed_swa_rel_l2"] = mla_error(act, ref3, m_rows, bm=bm)
    assert cosine_sim(act["h_out"].float(), ref3["h_out"].float()) > 0.999, "changed-SWA h_out mismatch"

    ok = (
        metrics["h_out"]["cos"] > 0.999
        and metrics["x_ffn"]["cos"] > 0.995
        and metrics["gates_out"]["cos"] > 0.998
        and metrics["win_kv"]["cos"] > 0.9999
    )
    return ok, metrics


BLOCK, ITERS = 4096, 8
CHUNK_BYTES = BLOCK * ITERS * 4
ROTATE_BYTES = 1 << 30


def kloop_graph_us(func, args: tuple, iters: int = 20, reps: int = 5, warmup: int = 3) -> tuple[float, float]:
    """Exact `kloop/benchlib.py::graph_ns` (in us), plus host wall-clock median cross-check."""
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    size = sum(t.numel() * t.element_size() for a in tensors for t in [a]) or 1
    copies = max(1, min(iters, -(-ROTATE_BYTES // size)))
    sets = [args] + [
        tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)
        for _ in range(copies - 1)
    ]
    for _ in range(warmup):
        func(*args)
    torch.cuda.synchronize()
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        func(*args)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        for i in range(iters):
            func(*sets[i % len(sets)])
    graph.replay()
    torch.cuda.synchronize()
    ev_times = []
    wl_times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        t1 = time.perf_counter()
        ev_times.append(start.elapsed_time(end) * 1e3 / (10 * iters))
        wl_times.append((t1 - t0) * 1e6 / (10 * iters))
    ev_times.sort()
    wl_times.sort()
    del graph, sets
    return ev_times[len(ev_times) // 2], wl_times[len(wl_times) // 2]


def measure_kloop_sol_us(m_rows: int, seq_len: int) -> tuple[float, float, int, int]:
    """Exact `kloop/benchlib.py::sol_ns` (Triton `read_kernel` + `min(write_kernel, fill_)` via `kloop_graph_us`)."""
    import triton
    import triton.language as tl

    @triton.jit
    def read_kernel(x_ptr, out_ptr, BLOCK_C: tl.constexpr, ITERS_C: tl.constexpr):
        pid = tl.program_id(0)
        base = pid.to(tl.int64) * (BLOCK_C * ITERS_C)
        offs = tl.arange(0, BLOCK_C)
        acc = tl.zeros([BLOCK_C], dtype=tl.int32)
        for i in range(ITERS_C):
            acc += tl.load(x_ptr + base + i * BLOCK_C + offs)
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))

    @triton.jit
    def write_kernel(y_ptr, BLOCK_C: tl.constexpr, ITERS_C: tl.constexpr):
        pid = tl.program_id(0)
        base = pid.to(tl.int64) * (BLOCK_C * ITERS_C)
        offs = tl.arange(0, BLOCK_C)
        one = tl.full([BLOCK_C], 1, dtype=tl.int32)
        for i in range(ITERS_C):
            tl.store(y_ptr + base + i * BLOCK_C + offs, one)

    def make_stream(kind: str, nbytes: int):
        programs = max(1, -(-nbytes // CHUNK_BYTES))
        buf = (torch.ones if kind == "read" else torch.empty)(
            programs * BLOCK * ITERS, dtype=torch.int32, device="cuda"
        )
        if kind == "read":
            out = torch.empty(programs, dtype=torch.int32, device="cuda")
            return (lambda x: read_kernel[(programs,)](x, out, BLOCK_C=BLOCK, ITERS_C=ITERS)), (buf,)
        if kind == "fill":
            return (lambda y: y.fill_(1)), (buf,)
        return (lambda y: write_kernel[(programs,)](y, BLOCK_C=BLOCK, ITERS_C=ITERS)), (buf,)

    n_seqs = (m_rows + seq_len - 1) // seq_len
    weight_bytes = (
        24 * 20480 * 4 * 2
        + 28 * 4 * 2
        + 5120 * 2 * 2
        + 1792 * 5120
        + 56 * 160
        + 1792 * 2
        + 32768 * 1280
        + 1024 * 40
        + 64 * 4
        + 8 * 1024 * 4096
        + 8 * 32 * 128
        + 5120 * 8192
        + 160 * 256
    )
    # Logical input bytes (not physical traffic) (matching `dsv41_attn_mono.graph.json` byte-for-byte):
    meta_per_row = 4 * 5120 * 2 + 5120 * 2 + 96 + 64 * 2 + 4 + 4 + (TOPK_P + SWA_W) * 4
    ext_read_unshared = m_rows * meta_per_row + m_rows * (TOPK_P + SWA_W) * 1024
    ext_read_shared = m_rows * meta_per_row + n_seqs * (TOPK_P + SWA_W) * 1024
    ext_write = m_rows * (4 * 5120 * 2 + 5120 * 2 + 96 + 1024)

    f_rd_u, a_rd_u = make_stream("read", weight_bytes + ext_read_unshared)
    rd_u_us, _ = kloop_graph_us(f_rd_u, a_rd_u)
    del a_rd_u
    f_rd_s, a_rd_s = make_stream("read", weight_bytes + ext_read_shared)
    rd_s_us, _ = kloop_graph_us(f_rd_s, a_rd_s)
    del a_rd_s

    wr_candidates = []
    for k in ("write", "fill"):
        fw, aw = make_stream(k, ext_write)
        wu, _ = kloop_graph_us(fw, aw)
        wr_candidates.append(wu)
        del aw
    torch.cuda.empty_cache()
    wr_us = min(wr_candidates)
    return rd_u_us + wr_us, rd_s_us + wr_us, weight_bytes + ext_read_unshared, ext_write


def _cold_activation_set(device, bm, m_rows, seq_len, experiment):
    return build_activation_set(device, bm=bm, m_rows=m_rows, kv_rows=32768, win_rows=4096, max_pos=4096,
                                seed=700 + m_rows, seq_len=seq_len, experiment=experiment)


class _ColdGraph:
    """One serial replay stream's graph, live launch storage and cumulative tickets."""

    def __init__(self, shim, fn_ptr, bm, m_rows, weight_sets, device, seq_len, *, threads, experiment, act=None):
        _check_hw_shape(experiment.mode, bm, threads)
        if experiment.mode == "joint_qy_hw":
            raise ValueError("joint_qy_hw is static verification only")
        self.shim, self.device = shim, device
        self.weight_sets = weight_sets
        if act is None:
            act = _cold_activation_set(device, bm, m_rows, seq_len, experiment)
        self.act = act
        self.kargs = []
        for wt in weight_sets:
            buf = bytearray(pack_mono_kernarg(act, wt, bm=bm, experiment=experiment))
            self.kargs.append((buf, (ctypes.c_char * len(buf)).from_buffer(buf)))

        def launch(kp, stream):
            rc = shim.mono_launch_cluster(fn_ptr, 256, threads, 16, stream, ctypes.cast(kp, ctypes.c_void_p), 288)
            assert rc == 0

        self.stream = torch.cuda.current_stream()
        for _, kp in self.kargs[:2]:
            launch(kp, self.stream.cuda_stream)
        torch.cuda.synchronize()
        check_sync(act, 2)

        # The direct warmup is checked separately; capture itself executes no dispatches.
        act["sync_ctr"].zero_()
        act["h_out"].zero_()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            s_cap = torch.cuda.current_stream().cuda_stream
            for _, kp in self.kargs:
                launch(kp, s_cap)
        torch.cuda.synchronize()

        self.launches = 0
        for _ in range(3):
            self.graph.replay()
        torch.cuda.synchronize()
        self._check_replays(3)
        assert float(act["h_out"].abs().max().item()) > 0.0, "CUDAGraph replay wrote all zeros to h_out!"
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def _check_replays(self, count):
        self.launches += count * len(self.kargs)
        return check_sync(self.act, self.launches)

    def time_block(self, n_replays):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.start.record()
        for _ in range(n_replays):
            self.graph.replay()
        self.end.record()
        self.end.synchronize()
        t1 = time.perf_counter()
        # Snapshot before the extra proxy replay can change the last tag.
        self.timed_hw = self._check_replays(n_replays)
        dispatches = n_replays * len(self.kargs)
        return self.start.elapsed_time(self.end) * 1e3 / dispatches, (t1 - t0) * 1e6 / dispatches

    def post_replay_clock(self):
        # Full-chip FMA proxy immediately after one extra, untimed rotation.
        clk_buf = torch.zeros((4,), device=self.device, dtype=torch.int64)
        s_ghz = ctypes.c_double()
        m_ghz = ctypes.c_double()
        self.graph.replay()
        rc = self.shim.mono_sample_sclk_ghz(self.stream.cuda_stream, ctypes.c_void_p(clk_buf.data_ptr()),
                                            ctypes.byref(s_ghz), ctypes.byref(m_ghz))
        if rc != 0:
            raise RuntimeError(f"mono_sample_sclk_ghz failed: {rc}")
        self._check_replays(1)
        return s_ghz.value, m_ghz.value


def measure_cudagraph_cold_us(
    shim, fn_ptr, bm: int, m_rows: int, weight_sets: list, device, seq_len: int, n_replays: int = 30, *, threads: int = 512, experiment=STOCK
):
    leg = _ColdGraph(shim, fn_ptr, bm, m_rows, weight_sets, device, seq_len, threads=threads, experiment=experiment)
    times = []
    wall_times = []
    for _ in range(5):
        event_us, wall_us = leg.time_block(n_replays)
        times.append(event_us)
        wall_times.append(wall_us)
    s_ghz, m_ghz = leg.post_replay_clock()
    times.sort()
    wall_times.sort()
    assert abs(times[2] - wall_times[2]) / max(times[2], 1.0) < 0.10, (
        f"Timer mismatch: event={times[2]:.2f} us vs wall={wall_times[2]:.2f} us"
    )
    return times[len(times) // 2], times[0], wall_times[len(wall_times) // 2], s_ghz, m_ghz


PAIR_MODES = ("route", "gl2", "s5", "kcluster")
PAIR_SEQ_LENS = (8, 4, 2, 1)


def _require_current_cuda_device(device):
    if not isinstance(device, torch.device) or device.type != "cuda" or device.index != torch.cuda.current_device():
        raise ValueError("expected an indexed torch.device matching the current CUDA device")


def _pair_function_address(handle):
    address = handle.value if isinstance(handle, ctypes.c_void_p) else handle
    if type(address) is not int or address <= 0 or ctypes.c_void_p(address).value != address:
        raise ValueError("BM128 pair requires a non-null function handle")
    return address


def _pair_leg_summary(symbol, samples):
    times = sorted(s["event_us"] for s in samples)
    event_us = median(times)
    wall_us = median(s["wall_us"] for s in samples)
    if abs(event_us - wall_us) >= 0.10 * event_us:
        raise RuntimeError(f"{symbol} timer mismatch: event={event_us:.2f} us vs wall={wall_us:.2f} us")
    return {
        "kernel": symbol, "median_us": event_us, "median_wall_us": wall_us,
        "p95_block_mean_us_per_dispatch": times[math.ceil(0.95 * len(times)) - 1],
        "median_post_replay_sclk_ghz": median(s["post_replay_sclk_ghz"] for s in samples),
    }


def _pair_pointers(acts):
    return {(i, key): buf.data_ptr() for i, act in enumerate(acts)
            for key, buf in act.items() if hasattr(buf, "data_ptr")}


def _pair_sample(leg, label, endpoint, n_replays):
    event_us, wall_us = leg.time_block(n_replays)
    if not all(math.isfinite(t) and t > 0 for t in (event_us, wall_us)):
        raise RuntimeError(f"{label}: invalid replay timing: {event_us}, {wall_us} us")
    sclk, maximum = leg.post_replay_clock()
    if not all(math.isfinite(f) and f > 0 for f in (sclk, maximum)):
        raise RuntimeError(f"{label}: invalid SCLK sample: {sclk}/{maximum} GHz")
    sample = {"endpoint": endpoint, "event_us": event_us, "wall_us": wall_us,
              "post_replay_sclk_ghz": sclk, "max_sclk_ghz": maximum}
    if leg.act.get("_hw") is True:
        last_tag, seen = leg.timed_hw
        sample.update(hw_last_timed_tag=last_tag, hw_cumulative_seen_keys=seen)
    return sample


def measure_bm128_pair(shim, stock_fn, other_fn, weight_sets, device, seq_len, *, experiment=STOCK, n_pairs=16, n_replays=6):
    """Cross two verified BM128 W16 functions over fixed endpoints and opposite block orders."""
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    if type(seq_len) is not int or seq_len not in PAIR_SEQ_LENS:
        raise ValueError("BM128 pair requires sequence length 8, 4, 2 or 1")
    if type(n_pairs) is not int or n_pairs < 4 or n_pairs % 4 or type(n_replays) is not int or n_replays < 1:
        raise ValueError("expected integer n_pairs >= 4 divisible by 4 and positive integer n_replays")
    _require_current_cuda_device(device)
    mode = experiment.mode
    key = queue.route_key("route") if mode == "route" else None
    if (mode not in (None, *PAIR_MODES, "route_hw") or experiment.reverse is not False
            or experiment.pv_identity is not False or experiment != Experiment(mode, key)):
        raise ValueError("BM128 pair requires stock or an unplaced experiment (identity route only)")
    same_address = _pair_function_address(stock_fn) == _pair_function_address(other_fn)
    if same_address != (mode is None):
        raise ValueError("BM128 pair requires the same function address for A/A and distinct addresses for A/B")
    _validate_pair_weights(weight_sets, device)
    roles = {"A": (stock_fn, STOCK, weight_sets), "B": (other_fn, experiment, weight_sets)}
    return _cross_pair(shim, roles, device, seq_len, n_pairs=n_pairs, n_replays=n_replays,
                       comparison="A/A" if mode is None else "A/B")


def _validate_pair_weights(weight_sets, device):
    if (len(weight_sets) != 16 or len({id(wt) for wt in weight_sets}) != 16
            or any("_aid_weights" in wt or "_joint_rotation" in wt or _WEIGHT_MARKERS.intersection(wt) for wt in weight_sets)):
        raise ValueError("BM128 pair requires 16 distinct original weight sets")
    weight_ptrs = set()
    for rotation, wt in enumerate(weight_sets):
        for key in LAUNCH_WEIGHT_KEYS:
            tensor = wt.get(key)
            if not isinstance(tensor, torch.Tensor) or tensor.device != device:
                raise ValueError(f"rotation {rotation} requires weight {key} on {device}")
            ptr = tensor.data_ptr()
            if type(ptr) is not int or ptr <= 0 or ptr in weight_ptrs:
                raise ValueError(f"rotation {rotation} requires a distinct non-null address for weight {key}")
            weight_ptrs.add(ptr)


def _check_pv_pair(roles, stores, device):
    if stores is None or len(stores) != 2:
        raise ValueError("PV crossover requires X and Y workspaces")
    original = roles["A"][2]
    same_fn = _pair_function_address(roles["A"][0]) == _pair_function_address(roles["B"][0])
    if same_fn != (roles["A"][1].mode == roles["B"][1].mode):
        raise ValueError("PV crossover requires one distinct handle per mode")
    for label, store in zip("AB", stores, strict=True):
        _, exp, sets = roles[label]
        if (exp.mode not in ("route_hw", "pv_hi_hw") or exp.scratch is not None
                or exp.weights != () or sets is not original):
            raise ValueError("PV crossover requires unbound route/PV roles sharing original weights")
        _check_pv_store(store, device)
        queue.launch_word("pv_hi_hw", scratch_bits=store.bits)  # Even a linear leg must own a calibrated endpoint.
        queue.launch_word(exp.mode, exp.key, scratch_bits=store.bits if exp.mode == "pv_hi_hw" else None,
                          reverse=exp.reverse, pv_identity=exp.pv_identity)
    if abs(stores[0].base - stores[1].base) < workspace_layout(128)[0]:
        raise ValueError("overlapping PV workspaces")
    for wt in original:
        if "_aid_weights" in wt or "_joint_rotation" in wt or _WEIGHT_MARKERS.intersection(wt):
            raise ValueError("PV crossover requires original weights")
        for store in stores:
            _check_pv_disjoint(store, wt)


def _cross_pair(shim, roles, device, seq_len, *, n_pairs=16, n_replays=6, scratch_stores=None, comparison="A/B",
                prepare_phase=None):
    """Cross roles over X/Y. Optional prepare_phase(labels) binds both weight banks before capture."""
    rotations = len(roles["A"][2])
    pv_pair = (any(exp.mode == "pv_hi_hw" or isinstance(exp.scratch, PvStore) or exp.pv_identity is not False
                   for _, exp, _ in roles.values()) or any(isinstance(s, PvStore) for s in scratch_stores or ()))
    joint_pair = (any(exp.mode in queue.JOINT_MODES for _, exp, _ in roles.values())
                  or any(isinstance(s, JointScratch) for s in scratch_stores or ()))
    if joint_pair:
        if pv_pair or prepare_phase is None or scratch_stores is None or len(scratch_stores) != 2:
            raise ValueError("joint crossover requires two joint endpoints and a phase preparer")
        scratch_stores = tuple(scratch_stores)
        for store in scratch_stores:
            _check_joint_scratch(store, device)
        _check_joint_disjoint(device, [store.data for store in scratch_stores])
        for _, exp, _ in roles.values():
            if exp.mode not in ("route_hw", "joint_hw") or exp.weights:
                raise ValueError("joint crossover requires unbound route_hw or joint_hw roles")
            queue.launch_word(exp.mode, exp.key, reverse=exp.reverse, joint_slot=0 if exp.mode == "joint_hw" else None)
    if pv_pair:
        _check_pv_pair(roles, scratch_stores, device)
    if prepare_phase is not None:
        if (scratch_stores is not None and not joint_pair) or any(exp.scratch is not None for _, exp, _ in roles.values()):
            raise ValueError("weight-bank crossover cannot use scratch stores")
        if len(roles["B"][2]) != rotations:
            raise ValueError("weight-bank crossover requires equal rotation counts")
        # Snapshot assignments before calling user code (including mutable ctypes handles).
        roles = dict(roles)
        addresses = {label: _pair_function_address(fn) for label, (fn, _, _) in roles.items()}
    acts = []
    for i, label in enumerate("AB"):
        exp = roles[label][1]
        if scratch_stores is not None:
            # Allocate on the endpoint's backing even for a linear role. Bind launch metadata below.
            mode = "joint_hw" if joint_pair else "pv_hi_hw" if pv_pair else exp.mode
            exp = exp._replace(scratch=scratch_stores[i], mode=mode)
        acts.append(_cold_activation_set(device, 128, 128, seq_len, exp))
    pointers = _pair_pointers(acts)
    if len(set(pointers.values())) != len(pointers):
        raise ValueError("BM128 pair requires independent activation buffers")

    half = n_pairs // 2
    pairs, ratios = [], []
    for phase, labels in enumerate(("AB", "BA"), 1):
        # Always prepare and capture X then Y, reversing the roles on the same storage.
        endpoints = dict(zip(labels, "XY"))
        if pv_pair:
            for store, act in zip(scratch_stores, acts, strict=True):
                _check_pv_store(store, device)
                if act["scratch"] is not store.data:
                    raise ValueError("PV crossover changed endpoint backing")
                for other in acts:
                    _check_pv_disjoint(store, other, activation=True)
        if phase == 2:
            for label, act in zip(labels, acts):
                act["win_kv"].copy_(act["win_kv_init"])
                for key in ("h_out", "x_ffn", "gates_out", "scratch", "sync_ctr"):
                    act[key].zero_()
                act["_kcluster"] = roles[label][1].mode == "kcluster"
                act["_hw"] = roles[label][1].mode in queue.HW_MODES
            if _pair_pointers(acts) != pointers:
                raise RuntimeError("BM128 pair activation storage changed across swap")
        torch.cuda.synchronize()

        phase_roles = roles
        if prepare_phase is not None:
            # Both previous graphs have been reset and scratch cleared. Repack both banks
            # and publish all joint slots before even the first warmup.
            phase_roles = prepare_phase(labels)
            if not isinstance(phase_roles, dict) or set(phase_roles) != {"A", "B"}:
                raise ValueError("prepare_phase must bind both A and B")
            for label, binding in phase_roles.items():
                if not isinstance(binding, tuple) or len(binding) != 3:
                    raise ValueError("expected phase (function, experiment, weight sets)")
                fn, exp, sets = binding
                assigned = roles[label][1]
                if (_pair_function_address(fn) != addresses[label] or not isinstance(exp, Experiment)
                        or exp.mode != assigned.mode or exp.reverse is not assigned.reverse
                        or exp.pv_identity is not assigned.pv_identity
                        or exp.key != assigned.key or (exp.scratch is not assigned.scratch and not (
                            joint_pair and exp.mode == "joint_hw" and exp.scratch is scratch_stores[labels.index(label)]))
                        or not isinstance(sets, (list, tuple)) or len(sets) != rotations):
                    raise ValueError(f"prepare_phase changed role {label}")
            if _pair_pointers(acts) != pointers:
                raise RuntimeError("BM128 pair activation storage changed during weight preparation")
            if joint_pair:
                for act, store in zip(acts, scratch_stores, strict=True):
                    _check_joint_scratch(store, device)
                    if act["scratch"] is not store.data:
                        raise ValueError("joint crossover changed endpoint backing")
                _check_joint_disjoint(device, (t for act in acts for t in act.values()))
            torch.cuda.synchronize()

        legs = {}
        try:
            for i, (label, act) in enumerate(zip(labels, acts)):
                fn, exp, weight_sets = phase_roles[label]
                if scratch_stores is not None:
                    if exp.mode in ("aid_hw", "pv_hi_hw", "joint_hw"):
                        exp = exp._replace(scratch=scratch_stores[i])
                    act["_aid_scratch"] = exp.scratch
                    if joint_pair:
                        act["_joint_reverse"] = exp.reverse if exp.mode == "joint_hw" else False
                legs[label] = _ColdGraph(shim, fn, 128, 128, weight_sets, device, seq_len,
                                         threads=512, experiment=exp, act=act)
            for i in range(half):
                order = labels if i % 2 == 0 else labels[::-1]
                pair = {"phase": phase, "order": order}
                for label in order:
                    pair[label] = _pair_sample(legs[label], label, endpoints[label], n_replays)
                ratio = pair["B"]["event_us"] / pair["A"]["event_us"]
                pair["change_pct"] = 100 * (ratio - 1)
                ratios.append(ratio)
                pairs.append(pair)
        finally:
            # Each proxy replay was ticket-checked in post_replay_clock. Keep both
            # legs (including their kernargs) alive through graph retirement.
            torch.cuda.synchronize()
            for label in legs:
                legs[label].graph.reset()

    changes = [p["change_pct"] for p in pairs]
    crossed = [100 * (math.sqrt(ratios[i] * ratios[i + half]) - 1) for i in range(half)]
    summaries = {}
    for label in "AB":
        exp = roles[label][1]
        summaries[label] = _pair_leg_summary(kernel_symbol(128, mode=exp.mode), [p[label] for p in pairs])
        if scratch_stores is not None or prepare_phase is not None or exp.mode in queue.WEIGHT_MODES:
            summaries[label]["reverse"] = exp.reverse
        if pv_pair:
            summaries[label]["pv_identity"] = exp.pv_identity
    return {
        "comparison": comparison, "m": 128, "bm": 128, "seq_len": seq_len,
        "n_pairs": n_pairs, "n_replays": n_replays, "rotations": rotations,
        **summaries,
        "median_paired_change_pct": median(changes), "median_abs_paired_change_pct": median(map(abs, changes)),
        "phase_median_change_pct": [median(changes[:half]), median(changes[half:])],
        "crossed_change_pct": crossed, "median_crossed_change_pct": median(crossed),
        "median_abs_crossed_change_pct": median(map(abs, crossed)),
        "pairs": pairs,
    }


def _valid_pair_options(args):
    return (args.pair_bm128 in PAIR_SEQ_LENS and args.bm128_experiment in (None, *PAIR_MODES)
            and not args.suffix and args.aid_profile is None and not args.aid_reverse
            and not (args.compile_only or args.verify_only or args.cluster_check_only)
            and args.rotations == 16 and args.min_sol_fraction == args.min_persist_fraction == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--amdc", type=Path, default=None)
    ap.add_argument("--suffix", help="Optional kernel suffix, e.g. _stamps or _nopf")
    ap.add_argument("--bm128-experiment", choices=queue.EXPERIMENTS, help="Opt-in BM128 W16 variant only")
    ap.add_argument("--pair-bm128", type=int, choices=PAIR_SEQ_LENS,
                    help="BM128 W16 sequence length for stock A/A, then optional unplaced A/B")
    ap.add_argument("--aid-profile", type=Path, help="Measured mono.cluster-home/1 JSON for this direct and replay path")
    ap.add_argument("--aid-reverse", action="store_true", help="Swap routed domains without changing placement")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--cluster-check-only", action="store_true")
    ap.add_argument("--rotations", type=int, default=16)
    ap.add_argument("--min-sol-fraction", type=float, default=0.0,
                    help="Fail if any timed bucket falls below this unrounded logical SOL fraction")
    ap.add_argument("--min-persist-fraction", type=float, default=0.0,
                    help="Separate acceptance threshold using the serial-cost model")
    args = ap.parse_args()
    if not __debug__:
        ap.error("verification requires assertions enabled")
    if args.pair_bm128 is not None and (args.suffix is not None or not _valid_pair_options(args)):
        ap.error("--pair-bm128 requires full W16 timing with 16 rotations, no suffix, AID options or SOL gates; "
                 "optional experiment: route, gl2, s5 or kcluster")
    if not 0 <= args.min_persist_fraction <= 1:
        ap.error("--min-persist-fraction must be in [0, 1]")
    if args.bm128_experiment == "kcluster" and args.min_persist_fraction > 0:
        ap.error("--min-persist-fraction uses a six-sync model incompatible with kcluster")
    if not 0.0 <= args.min_sol_fraction <= 1.0:
        ap.error("--min-sol-fraction must be in [0, 1]")
    if (args.min_sol_fraction or args.min_persist_fraction) and (args.verify_only or args.compile_only or args.cluster_check_only):
        ap.error("--min-sol-fraction requires timing")

    if args.bm128_experiment and (args.suffix is not None or args.cluster_check_only):
        ap.error("--bm128-experiment cannot be combined with --suffix or --cluster-check-only")
    if args.aid_reverse and args.bm128_experiment not in queue.PLACED:
        ap.error("--aid-reverse requires a placed BM128 variant")
    if args.aid_profile is not None and args.bm128_experiment not in queue.ROUTED:
        ap.error("--aid-profile requires route or a placed BM128 variant")
    args.suffix = args.suffix or ""
    if args.suffix not in ("", "_stamps", "_nopf", "_nopf_stamps", "_w8", "_w8_stamps", "_w8_nopf", "_w8_nopf_stamps"):
        ap.error("invalid Mono suffix")
    if args.suffix.endswith("_stamps") and not (args.verify_only or args.compile_only):
        ap.error("instrumented kernels are diagnostic only; specify --verify-only")
    if args.amdc is None:
        args.amdc = Path(os.getenv("CARGO_TARGET_DIR", args.repo / "target")) / "release" / "amdc"
    args.amdc = args.amdc.resolve()
    if not (args.verify_only or args.compile_only or args.cluster_check_only) and args.rotations < 9:
        ap.error("cold timing requires at least 9 weight sets (1 GiB)")
    with tempfile.TemporaryDirectory(prefix="mono-bench-") as work:
        run(args, Path(work))


def check_cluster_launch(shim, args, work_dir, device):
    co = compile_mono_kernel(args.repo, args.amdc, CLUSTER_PROBE, work_dir)
    if not args.compile_only:
        verify_cluster_launch(shim, co, device)


def verify_cluster_launch(shim, co, device):
    """Run the checked no-TDM probe on direct launch and replay before any Mono launch."""
    _require_current_cuda_device(device)
    name = CLUSTER_PROBE
    probe_threads = kernel_threads(name)
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    rc = shim.mono_load_fn(str(co).encode(), name.encode(), ctypes.byref(module), ctypes.byref(fn))
    if rc:
        raise RuntimeError(f"cluster probe load failed: {rc}")
    hits = torch.zeros((16, 16, probe_threads), device=device, dtype=torch.int32)
    sync_ctr = torch.zeros((64,), device=device, dtype=torch.int32)
    buf = ctypes.create_string_buffer(struct.pack("<2Q272x", hits.data_ptr(), sync_ctr.data_ptr()), 288)

    def launch():
        stream = torch.cuda.current_stream().cuda_stream
        rc = shim.mono_launch_cluster(fn, 256, probe_threads, 16, stream, buf, len(buf))
        if rc:
            raise RuntimeError(f"cluster probe launch failed: {rc}")

    def verify(mode, exp_leaders):
        torch.cuda.synchronize()
        if int(sync_ctr[63].item()) != 0 or int(sync_ctr[0].item()) != exp_leaders:
            raise RuntimeError(f"{mode}: 256-WG concurrent co-residency rendezvous failed (ctr0={int(sync_ctr[0].item())}, timeout={int(sync_ctr[63].item())})")
        bad = int((hits != 1).sum().item())
        if bad:
            raise RuntimeError(f"{mode}: {bad} missing or duplicate thread coordinates, refusing Mono launch")

    launch()
    verify("direct", 16)
    hits.zero_()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    hits.zero_()
    sync_ctr.zero_()
    torch.cuda.synchronize()
    graph.replay()
    verify("graph", 16)
    print("[PASS] cluster rendezvous & coordinate coverage: 16 x 16 x 512 (direct + graph)")


def run(args, work_dir):
    if args.bm128_experiment in queue.HW_MODES:
        raise ValueError("hardware routing is split API only")
    pair_seq = getattr(args, "pair_bm128", None)
    if pair_seq is not None and not _valid_pair_options(args):
        raise ValueError("incompatible BM128 pair options")
    check_kernel_threads_contract()
    check_workspace_contract()
    if args.compile_only and args.bm128_experiment:
        name = kernel_symbol(128, mode=args.bm128_experiment)
        compile_mono_kernel(args.repo, args.amdc, name, work_dir)
        print(f"Compile-only complete: {name}")
        return
    device = torch.device("cuda:0")
    shim = build_shim_libs(work_dir)
    check_cluster_launch(shim, args, work_dir, device)
    if args.cluster_check_only:
        return

    experiment = prepare_experiment(args, device) if args.bm128_experiment else STOCK
    buckets = [
        (label, bm, rows, kernel_symbol(bm, args.suffix, experiment.mode))
        for label, bm, rows in (("m16_smoke", 16, 16), ("m36", 48, 36), ("m72", 80, 72),
                                ("m96", 96, 96), ("m128", 128, 128))
    ]

    to_load = buckets.copy()
    if pair_seq is not None and experiment.mode:
        to_load.append(("stock128", 128, 128, kernel_symbol(128)))
    loaded = {}
    for bname, bm, m_rows, kname in to_load:
        co = compile_mono_kernel(args.repo, args.amdc, kname, work_dir)
        if args.compile_only:
            continue
        mod_p = ctypes.c_void_p()
        fn_p = ctypes.c_void_p()
        rc = shim.mono_load_fn(str(co).encode(), kname.encode(), ctypes.byref(mod_p), ctypes.byref(fn_p))
        assert rc == 0, f"Failed to load {kname}: {rc}"
        loaded[bname] = (bm, m_rows, kname, fn_p)

    if args.compile_only:
        print("Compile-only complete.")
        return

    print("=== Phase 1: Numerical Parity Verification vs Pure-PyTorch 7-Stage Reference ===")
    for bname, bm, m_rows, kname in buckets:
        _, _, _, fn_p = loaded[bname]
        thr = kernel_threads(kname)
        ok, met = verify_bucket(shim, fn_p, bm, m_rows, device, threads=thr,
                                experiment=experiment if bm == 128 else STOCK)
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {bname:10s} ({kname}, M={m_rows:3d}): "
            f"h_out cos={met['h_out']['cos']:.6f} (rel={met['h_out']['rel_l2']:.4f}) | "
            f"x_ffn cos={met['x_ffn']['cos']:.6f} (rel={met['x_ffn']['rel_l2']:.4f}) | "
            f"gates cos={met['gates_out']['cos']:.6f} | "
            f"win_kv cos={met['win_kv']['cos']:.6f}"
        )
        if not ok:
            raise SystemExit(f"Numerical check failed on {bname}: {json.dumps(met, indent=2)}")

    _, _, kname, fn_p = loaded["m128"]
    thr = kernel_threads(kname)
    for rows, seq in [(128, 4), (128, 2), (128, 1), (97, 6), (96, 6)]:
        ok, met = verify_bucket(shim, fn_p, 128, rows, device, threads=thr, seq_len=seq, experiment=experiment)
        if not ok:
            raise SystemExit(f"bm128 M={rows} seq_len={seq} failed: {met}")
        label = kname if args.bm128_experiment else "bm128"
        print(f"  [PASS] {label} M={rows} seq_len={seq}: {met['mla']}")

    _, _, kname, fn_p = loaded["m36"]
    thr = kernel_threads(kname)
    ok, met = verify_bucket(shim, fn_p, 48, 35, device, threads=thr, adversarial=True)
    if not ok:
        raise SystemExit(f"Non-shared KV check failed: {met}")
    print(f"  [PASS] m35 mixed KV, masked row, partial sequence: {met['mla']}")

    if pair_seq is not None:
        # The suite above already verified every timed sequence for the selected symbol.
        stock_fn = loaded["stock128" if experiment.mode else "m128"][3]
        comparisons = [(stock_fn, STOCK)]
        if experiment.mode:
            # Match the suite's implicit length 8 (including its parity seeds).
            ok, met = verify_bucket(shim, stock_fn, 128, 128, device, threads=512,
                                    seq_len=None if pair_seq == 8 else pair_seq, experiment=STOCK)
            if not ok:
                raise SystemExit(f"stock BM128 seq_len={pair_seq} failed: {met}")
            print(f"  [PASS] {kernel_symbol(128)} M=128 seq_len={pair_seq}: {met['mla']}")
            comparisons.append((loaded["m128"][3], experiment))
        weight_sets = [build_weight_set(device, seed=1000 + i, include_dq=False) for i in range(16)]
        for other_fn, variant in comparisons:
            report = measure_bm128_pair(shim, stock_fn, other_fn, weight_sets, device, pair_seq, experiment=variant)
            print("JSON_PAIR:" + json.dumps(report, allow_nan=False), flush=True)
        return

    if args.suffix.endswith("_stamps"):
        labels = [
            "0. attn_mhc",
            "   sync 0->1 (full)",
            "1. wqkv_a + dual_norm + swa",
            "   sync 1->2 (full)",
            "2. wq_b + rope",
            "   sync 2->3 (half)",
            "3. mla_h64_bf16 + inv_rope_q",
            "   sync 3->4 (half)",
            "4. wo_a + group_q",
            "   sync 4->5 (half)",
            "5. wo_b_khalf",
            "   sync 5->6 (full)",
            "6. ffn_mhc",
        ]
        for sb_key, sb_bm, sb_m, sb_seq in [("m96", 96, 96, 6), ("m128", 128, 128, 8), ("m128", 128, 128, 1)]:
            print(f"\n=== Per-Stage & 16-Cluster Shader-Cycle Breakdown (Cold Rotated Launch: {sb_key} M={sb_m} seq_len={sb_seq}) ===")
            _, _, kname, fn_p = loaded[sb_key]
            thr = kernel_threads(kname)
            ws_bytes, _, _ = workspace_layout(sb_bm)
            st_off = ws_bytes - 1024 * 1024
            wt_cold = [build_weight_set(device, seed=2000 + sb_m + sb_seq + i, include_dq=False) for i in range(8)]
            act_s = build_activation_set(device, bm=sb_bm, m_rows=sb_m, kv_rows=32768, win_rows=4096, max_pos=4096, seed=999 + sb_seq, seq_len=sb_seq)
            s_u = torch.cuda.current_stream().cuda_stream
            ev_a = torch.cuda.Event(enable_timing=True)
            ev_b = torch.cuda.Event(enable_timing=True)
            for w_i in wt_cold[:-1]:
                kb = bytearray(pack_mono_kernarg(act_s, w_i, bm=sb_bm))
                kp = (ctypes.c_char * len(kb)).from_buffer(kb)
                rc = shim.mono_launch_cluster(fn_p, 256, thr, 16, s_u, ctypes.cast(kp, ctypes.c_void_p), 288)
                assert rc == 0, f"stamp launch failed: {rc}"
            torch.cuda.synchronize()
            kb = bytearray(pack_mono_kernarg(act_s, wt_cold[-1], bm=sb_bm))
            kp = (ctypes.c_char * len(kb)).from_buffer(kb)
            ev_a.record()
            rc = shim.mono_launch_cluster(fn_p, 256, thr, 16, s_u, ctypes.cast(kp, ctypes.c_void_p), 288)
            assert rc == 0, f"stamp launch failed: {rc}"
            ev_b.record()
            ev_b.synchronize()
            check_sync(act_s, len(wt_cold))
            tot_us = ev_a.elapsed_time(ev_b) * 1e3
            st_mat = act_s["scratch"][st_off : st_off + 16 * 32 * 4].cpu().numpy().view("uint32").reshape(16, 32)
            raw_st = st_mat[0]
            cl_tots = [int((int(st_mat[c, 13]) - int(st_mat[c, 0])) & 0xFFFFFFFF) for c in range(16)]
            tot_cyc = int((int(raw_st[13]) - int(raw_st[0])) & 0xFFFFFFFF)
            max_cyc = max(cl_tots)
            ghz = max_cyc / (tot_us * 1e3) if tot_us > 0 else 2.0
            print(f"  Total event={tot_us:.2f} us | wg0_cyc={tot_cyc} | max_cluster_cyc={max_cyc} (min={min(cl_tots)}, implied SCLK={ghz:.3f} GHz):")
            for idx, lbl in enumerate(labels):
                dcs = [int((int(st_mat[c, idx + 1]) - int(st_mat[c, idx])) & 0xFFFFFFFF) for c in range(16)]
                dc = dcs[0]
                est_us = dc / (ghz * 1e3)
                print(
                    f"    {lbl:30s}: wg0={dc:8d} cyc (~{est_us:6.2f} us, {100.0 * dc / max(tot_cyc, 1):4.1f}%) | "
                    f"16-cl [min={min(dcs):7d}, max={max(dcs):7d}]"
                )
            for a, b, label in [
                (4, 19, "stage A (TDM)"),
                (19, 20, "weights + WMMA"),
                (20, 21, "LDS transpose"),
                (21, 5, "RoPE + store"),
                (6, 22, "Q staging (TDM mcast)"),
                (22, 23, "MLA core (KV+QKT+PV)"),
                (23, 7, "MLA epilogue (combine+quant)"),
            ]:
                delta = (int(raw_st[b]) - int(raw_st[a])) & 0xFFFFFFFF
                print(f"    {label:30s}: {delta:8d} cyc (~{delta / (ghz * 1e3):6.2f} us)")

    if args.verify_only:
        return

    print(f"\n=== Phase 2: Cold-Rotating CUDAGraph Benchmark ({args.rotations} weight sets > 1 GiB) & kloop SOL ===")
    cases = [(name, bm, m, 8 if m == 128 else 6) for name, bm, m, _ in buckets[1:]]
    cases.extend((f"m128_c{128 // seq}x{seq}", 128, 128, seq) for seq in (4, 2, 1))
    sol_map = {name: measure_kloop_sol_us(m, seq) for name, _, m, seq in cases}

    weight_sets = [build_weight_set(device, seed=1000 + i, include_dq=False) for i in range(args.rotations)]
    bm128_sets = weight_sets
    if experiment.weights:
        bm128_sets = [place_weights(wt, store) for wt, store in zip(weight_sets, experiment.weights, strict=True)]
    if experiment.mode == "kcluster":
        print("[kcluster] BM128 persistent/frequency SOL: six-sync reference only; persistent model gate skipped")
    summary = []
    passed = []
    for bname, bm, m_rows, seq_len in cases:
        _, _, kname, fn_p = loaded["m128" if bm == 128 else bname]
        thr = kernel_threads(kname)
        variant = experiment if bm == 128 else STOCK
        med_us, min_us, wall_med_us, post_replay_sclk_ghz, max_sclk_ghz = measure_cudagraph_cold_us(
            shim, fn_p, bm, m_rows, bm128_sets if bm == 128 else weight_sets, device, seq_len, threads=thr, experiment=variant
        )
        sol_u_us, sol_s_us, rd_b, wr_b = sol_map[bname]
        persist_sol_us = sol_u_us + PERSIST_MODEL_US
        freq_sol_max_us = compute_freq_aware_sol_us(m_rows, sol_u_us, max_sclk_ghz)
        freq_sol_us = compute_freq_aware_sol_us(m_rows, sol_u_us, post_replay_sclk_ghz)
        sol_u_pct = 100.0 * sol_u_us / med_us
        sol_s_pct = 100.0 * sol_s_us / med_us
        persist_pct = 100.0 * persist_sol_us / med_us
        freq_sol_pct = 100.0 * freq_sol_us / med_us
        passed.append(sol_u_us / med_us >= args.min_sol_fraction and
                      persist_sol_us / med_us >= args.min_persist_fraction)
        baseline = TRACE_BASELINE_US.get(m_rows, {})
        base_wall = baseline.get("wall_us")
        base_ksum = baseline.get("kernel_sum_us")
        comparison = f"vs Trace {base_wall:.2f} us = {base_wall / med_us:.2f}x" if base_wall else "Trace unavailable"
        eff_tbps = (rd_b + wr_b) / (med_us * 1e6)
        row = {
            "bucket": bname,
            "seq_len": seq_len,
            "bytes_read": rd_b,
            "bytes_written": wr_b,
            "m": m_rows,
            "kernel": kname,
            "median_us": round(med_us, 2),
            "wall_us": round(wall_med_us, 2),
            "min_us": round(min_us, 2),
            "post_replay_sclk_ghz": round(post_replay_sclk_ghz, 3),
            "max_sclk_ghz": round(max_sclk_ghz, 3),
            "kloop_sol_us": round(sol_u_us, 2),
            "kloop_sol_pct": round(sol_u_pct, 2),
            "persist_sol_us": round(persist_sol_us, 2),
            "persist_sol_pct": round(persist_pct, 2),
            "freq_sol_nom_us": round(freq_sol_max_us, 2),  # Legacy key for SOL at max_sclk_ghz.
            "freq_sol_us": round(freq_sol_us, 2),
            "freq_sol_pct": round(freq_sol_pct, 2),
            "shared_kv_sol_us": round(sol_s_us, 2),
            "shared_kv_sol_pct": round(sol_s_pct, 2),
            "eff_tbps": round(eff_tbps, 2),
            "trace_ksum_us": base_ksum,
            "trace_wall_us": base_wall,
            "speedup_vs_wall": round(base_wall / med_us, 2) if base_wall else None,
        }
        label = bname
        if bm == 128 and args.bm128_experiment:
            row.update(requested_experiment=args.bm128_experiment, experiment=variant.mode,
                       candidate_skipped=variant.mode is None, route_key=variant.key,
                       aid_reverse=bool(variant.weights and args.aid_reverse))
            if variant.mode == "kcluster":
                row["persist_and_freq_sol"] = "six-sync reference only"
            label = f"{bname} [{kname}]"
        summary.append(row)
        print(
            f"  {label:10s} (M={m_rows:3d}, post-replay 256-WG FMA proxy SCLK={post_replay_sclk_ghz:.2f}/{max_sclk_ghz:.2f} GHz): "
            f"{med_us:6.2f} us (wall {wall_med_us:6.2f} us) | "
            f"kloop={sol_u_us:5.2f} us ({sol_u_pct:4.1f}%) | "
            f"freqSOL={freq_sol_us:5.2f} us ({freq_sol_pct:4.1f}%, @{max_sclk_ghz:.2f}G={freq_sol_max_us:5.2f} us) | "
            f"shared={sol_s_us:.2f} us | {eff_tbps:4.2f} TB/s | {comparison}"
        )
    print("\nJSON_SUMMARY:" + json.dumps(summary))
    if not all(passed):
        raise SystemExit("At least one timed case missed the requested SOL threshold")


if __name__ == "__main__":
    main()
