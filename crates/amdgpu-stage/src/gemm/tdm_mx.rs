//! The composable gfx1250 TDM + WMMA GEMM and epilogue stage library (docs/g1250-gemm-compose.md): `C[M][N] = A[M][K] x B[N][K]^T` on the four 16 x 16 matrix atoms of
//! MI450 (`MxGemmKind`), with the operand tiles streamed by the tensor data mover into a 2-slot LDS ring, a WMMA main loop, and composable epilogue stages.
//!
//! | kind | atom | A (per row) | B (per row) | scales | K per ring slot |
//! |---|---|---|---|---|---|
//! | `MxFp8` | `v_wmma_scale_f32_16x16x128_f8f6f4` FP8 x FP8 | 128 B | 128 B | E8M0 1x32, 4 B per row and 128 K | 128 |
//! | `MxFp8Fp4` | the same, `matrix_b_fmt` FP4 | 128 B (FP8) | 64 B (FP4) | E8M0 | 128 |
//! | `MxFp4_16x16` | the same, both FP4 | 128 B | 128 B | E8M0 (8 B per row per slot) | 256 (two atoms per slot) |
//! | `MxFp4K128` | the same, both FP4, one atom per slot | 64 B | 64 B | E8M0 (4 B) | 128 |
//! | `Bf16` | `v_wmma_f32_16x16x32_bf16` | 128 B | 128 B | none | 64 (two atoms per slot) |
//!
//! Stage instances (all [`StageInst`]s of `crate::stage`, so `compose` / the graph layer fuse them like the row stages of `g1250_rows`):
//! * [`mainloop_stage`] (`Prim::A`, key `mma.tdm_mx_tile`): the pipeline driver (`Cadence::OneWindow`, `slots` ring slots) around [`MxGemmBody`]: the producer part of the
//!   body is the TDM ring stage (`move.tdm_mx_ring`: one tensor load per operand per wave per K slot, every wave a row slice, the LDS pad of 16 B per row so the 16-lane
//!   fragment reads hit 16 distinct 16-byte bank groups), the consumer part the window (fragment reads of the current slot + `tm x tn` WMMAs per atom step). It hands
//!   the `tm x tn` accumulators over as a [`StageVal`].
//! * the epilogue stages ([`G1250GemmEpi`]): `epi_gather_stage` (`Prim::E`, `map.tdm_mx_gather`: the accumulators through a per-wave LDS scratch into row-contiguous
//!   8-value chunks), `bias_add_stage` (`Prim::E`, `map.tdm_mx_bias_add`: per-column bias and optional `[M, N]` residual), `store_bf16_stage` / `store_f32_stage`
//!   (`Prim::M`), `mx_quant_stage` + `mx_store_stage` (`Prim::Q` / `Prim::M`, the block-32 quantizer of `g1250_rows` on the quads of the gathered rows: no bf16 round trip).
//!
//! `MxGemmCfg::q4` (`_q4`) replaces the window by the 4-quadrant schedule with loop-carried next-window fragments and a split workgroup barrier (`MxGemmBody::window_q4`, `Pipeline::body_sync`); `MxGemmCfg::etdm` (`_etdm`) is the FP8 x FP8 / FP8 x FP4
//! bf16 epilogue through swapped WMMA operands (FP8 x FP4 is issued as the FP4 x FP8 atom `ScaleF4F8_16x16x128`) and `tensor_store_from_lds` (`epi_tdm_store_bf16_stage`): docs/g1250-gemm-compose.md section 6.11; `MxGemmCfg::carry` (`_carry`, persistent q4 etdm)
//! overlaps the next tile's first two K slots with this tile's epilogue (section 6.12).
//!
//! `epi_gather_store_bf16_stage` (`move.tdm_mx_gather_store`) is the gather and the bf16 store fused per block row (the plain bf16 epilogue: few live gathered values next to the accumulators).
//!
//! Tiles ([`MxTile`]): `S` skinny / decode / split-K `32x128` (2 x 2 waves) and `64x128` (2 x 4 waves); `M` mid-batch `128x128` (4 x 2 waves); `L` prefill `256x128` and
//! `256x256` (4 x 4 waves, optional `4 x 4` workgroup cluster multicast) and `256x256w8` (2 x 4 waves, 512 VGPRs per wave); `MxGemmCfg::seg_sep` places A and B in different 64 KB LDS segments.
//! The 4-wave (`w4`, 2 x 2 waves, 128 threads) tiles `64x64`, `64x128w4`, `64x256w4`, `128x128w4`, `128x256w4`, `256x128w4`, `256x256w4` give every wave `tm x tn` blocks of up to `8 x 8` (512 accumulator VGPRs):
//! half the LDS fragment reads per FLOP of a 4 x 2-wave tile. `MxGemmCfg::bpre` reads B pre-shuffled (the vendor `shuffle_weight` 16 x 16-byte layout, [`bpre_offset`]: every lane's `ds_load_b128` of a
//! fragment is 16 contiguous bytes of a 512-byte run, no LDS pad, the B ring FIRST in the LDS so A and B never share a 64 KB segment) and `MxGemmCfg::persist` runs a tile loop over any number of tiles. Split-K (`split_k`): grid z = the split count S, each split owns `K / S` of the reduction and
//! writes its FP32 partial `[S, M, N]`.
//!
//! Host contract of every kernel (the verifier proves every tile and store against these extents): `N = grid x * BN`, `grid y = ceil(M / BM)`, `A` / `SA` are
//! allocated for `grid y * BM` rows (the pad rows may hold anything: their output rows are dropped by the store descriptors), `K` a multiple of the slot's K.
//! Lane layouts (docs/target-gfx1250.md section 3): a lane `l` (`h = l / 16`, `m = l % 16`) holds matrix row `m` of the 16-dword (FP8) / 8-dword (FP4, BF16)
//! operand as 16-byte chunks at K bytes `16 h + 32 c` of the atom's row bytes; the scale of a block row is read by the 16 lanes `m` (both halves hold the same word);
//! the accumulator dword `r` is row `r + 8 h`, column `m`.

use amdgpu_dsl::{ev, AtomicOp, CachePolicy, CmpPred, CmpTy, DType, Ext, FnBuilder, Function, MemTy, Op, Opnd, StageContract, StageVal, TdmCpol, TensorTile, ValueId, VarId, WmmaKind};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::mx::{block32_e8m0, MxDtype, ScaleLayout};
use amdgpu_tile::prims::bf16x8_to_f32;
use amdgpu_tile::shared::{Layout, LdsPlan, Shared, SlotIdx};

use super::tdm::tdm_group0;
use crate::g1250_mhc::fsel;
use crate::g1250_rows::{pack_bf16x8, MxCfg, OOB};
use crate::stage::{Prim, StageInst};
use crate::weave::Units;
use crate::{Cadence, PipeBody, Pipeline};

/// `MxGemmCfg::carry`: the tile-protocol generation shift of the carried K slots of the next tile (any positive constant: the verifier checks that the carried stages are the prologue's with one constant shift).
pub const CARRY_GEN: i32 = 1 << 16;

/// The LDS bytes of a workgroup of gfx1250 (320 KiB).
pub const LDS_LIMIT: i64 = 320 * 1024;

/// One physical LDS segment (a 64 KB window `[64K s, 64K (s + 1))`).
pub const SEG_BYTES: i64 = 64 * 1024;

/// The matrix atom / operand formats of the GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxGemmKind {
    /// FP8 x FP8, E8M0 1x32 scales (`gemm_a8w8_mxfp8`)
    MxFp8,
    /// FP8 activations x FP4 weights (`gemm_a8w4_mxfp`)
    MxFp8Fp4,
    /// FP4 x FP4 on the 16 x 16 x 128 atom (`gemm_a4w4_mxfp4`: K a multiple of 256, skinny M of 16 / 32)
    MxFp4_16x16,
    /// FP4 x FP4 on the 16 x 16 x 128 atom with ONE atom (128 K) per ring slot (`nsub = 1`: the shuffled-scale `sshuf` and the 4-quadrant `q4` forms; the grouped MoE `a4w4` kernels)
    MxFp4K128,
    /// `MxFp8` / `MxFp8Fp4` with 256 K per ring slot (two atoms per slot, K a multiple of 256): half the K-slot barriers, a 2-slot ring of 287 KB for `256x256`
    MxFp8K256,
    MxFp8Fp4K256,
    /// `MxFp8` with 512 K per ring slot (four atoms per slot, K a multiple of 512; `_k4`): the batched `K = 512` GEMM (`bmm_a8w8`) loads its whole K range in ONE tensor load per operand (a single slot: no K loop, one barrier)
    MxFp8K512,
    /// BF16 x BF16, no scales (`gemm_a16w16_bf16`)
    Bf16,
}

impl MxGemmKind {
    pub fn wmma(self) -> WmmaKind {
        match self {
            MxGemmKind::MxFp8 | MxGemmKind::MxFp8K256 | MxGemmKind::MxFp8K512 => WmmaKind::ScaleF8F8_16x16x128,
            MxGemmKind::MxFp8Fp4 | MxGemmKind::MxFp8Fp4K256 => WmmaKind::ScaleF8F4_16x16x128,
            MxGemmKind::MxFp4_16x16 | MxGemmKind::MxFp4K128 => WmmaKind::ScaleF4F4_16x16x128,
            MxGemmKind::Bf16 => WmmaKind::Bf16_16x16x32,
        }
    }
    pub fn scaled(self) -> bool {
        self != MxGemmKind::Bf16
    }
    /// WMMA atoms per ring slot along K.
    pub fn nsub(self) -> i32 {
        match self {
            MxGemmKind::MxFp8 | MxGemmKind::MxFp8Fp4 | MxGemmKind::MxFp4K128 => 1,
            MxGemmKind::MxFp8K512 => 4,
            MxGemmKind::MxFp4_16x16 | MxGemmKind::Bf16 | MxGemmKind::MxFp8K256 | MxGemmKind::MxFp8Fp4K256 => 2,
        }
    }
    /// K elements per ring slot (the pipeline's tile rows).
    pub fn k_slot(self) -> i32 {
        match self {
            MxGemmKind::MxFp8 | MxGemmKind::MxFp8Fp4 | MxGemmKind::MxFp4K128 => 128,
            MxGemmKind::MxFp4_16x16 | MxGemmKind::MxFp8K256 | MxGemmKind::MxFp8Fp4K256 => 256,
            MxGemmKind::MxFp8K512 => 512,
            MxGemmKind::Bf16 => 64,
        }
    }
    /// Element bits of A / B.
    pub fn a_bits(self) -> i32 {
        match self {
            MxGemmKind::MxFp8 | MxGemmKind::MxFp8Fp4 | MxGemmKind::MxFp8K256 | MxGemmKind::MxFp8Fp4K256 | MxGemmKind::MxFp8K512 => 8,
            MxGemmKind::MxFp4_16x16 | MxGemmKind::MxFp4K128 => 4,
            MxGemmKind::Bf16 => 16,
        }
    }
    pub fn b_bits(self) -> i32 {
        match self {
            MxGemmKind::MxFp8 | MxGemmKind::MxFp8K256 | MxGemmKind::MxFp8K512 => 8,
            MxGemmKind::MxFp8Fp4 | MxGemmKind::MxFp4_16x16 | MxGemmKind::MxFp4K128 | MxGemmKind::MxFp8Fp4K256 => 4,
            MxGemmKind::Bf16 => 16,
        }
    }
    /// Bytes of a row of A / B in one ring slot (without the LDS pad).
    pub fn a_bytes(self) -> i32 {
        self.k_slot() * self.a_bits() / 8
    }
    pub fn b_bytes(self) -> i32 {
        self.k_slot() * self.b_bits() / 8
    }
    /// Bytes of the scale tile row per slot (one dword per 128 K).
    pub fn s_bytes(self) -> i32 {
        4 * self.nsub()
    }
}

/// The workgroup tile: `wm x wn` waves of `tm x tn` 16 x 16 blocks each, and the optional `cx x cy` cluster of workgroups sharing operand tiles by multicast.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxTile {
    pub bm: i32,
    pub bn: i32,
    pub wm: i32,
    pub wn: i32,
    pub cx: i32,
    pub cy: i32,
}

impl MxTile {
    pub const T32X128: MxTile = MxTile { bm: 32, bn: 128, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T64X128: MxTile = MxTile { bm: 64, bn: 128, wm: 2, wn: 4, cx: 1, cy: 1 };
    pub const T128X128: MxTile = MxTile { bm: 128, bn: 128, wm: 4, wn: 2, cx: 1, cy: 1 };
    pub const T256X128: MxTile = MxTile { bm: 256, bn: 128, wm: 4, wn: 4, cx: 1, cy: 1 };
    pub const T256X256: MxTile = MxTile { bm: 256, bn: 256, wm: 4, wn: 4, cx: 1, cy: 1 };
    pub const T256X256_C4X4: MxTile = MxTile { bm: 256, bn: 256, wm: 4, wn: 4, cx: 4, cy: 4 };
    /// `256x256` over 8 waves (2 x 4, 256 threads: 512 VGPRs per wave, `8 x 4` accumulator blocks of 256 VGPRs, no LDS spill)
    pub const T256X256W8: MxTile = MxTile { bm: 256, bn: 256, wm: 2, wn: 4, cx: 1, cy: 1 };
    pub const T256X256W8_C4X4: MxTile = MxTile { bm: 256, bn: 256, wm: 2, wn: 4, cx: 4, cy: 4 };
    /// the 2 x 2-wave tiles (128 threads; `w4` in the kernel name except `32x128` / `64x64`): `tm x tn` blocks per wave up to `8 x 8` (512 accumulator VGPRs)
    pub const T64X64: MxTile = MxTile { bm: 64, bn: 64, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T64X128W4: MxTile = MxTile { bm: 64, bn: 128, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T64X256W4: MxTile = MxTile { bm: 64, bn: 256, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T128X128W4: MxTile = MxTile { bm: 128, bn: 128, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T128X256W4: MxTile = MxTile { bm: 128, bn: 256, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T256X128W4: MxTile = MxTile { bm: 256, bn: 128, wm: 2, wn: 2, cx: 1, cy: 1 };
    pub const T256X256W4: MxTile = MxTile { bm: 256, bn: 256, wm: 2, wn: 2, cx: 1, cy: 1 };
    /// the 2 x 2-wave `256x256` tile in a 4 x 4 workgroup cluster
    pub const T256X256W4_C4X4: MxTile = MxTile { bm: 256, bn: 256, wm: 2, wn: 2, cx: 4, cy: 4 };
    /// the 2 x 2-wave `256x256` tile in a 4 x 2 (`8`-WGP) workgroup cluster (`32` clusters = all `256` WGPs active)
    pub const T256X256W4_C4X2: MxTile = MxTile { bm: 256, bn: 256, wm: 2, wn: 2, cx: 4, cy: 2 };
    /// the 2 x 2-wave `128x128`, `128x256` and `256x128` tiles in a 4 x 4 (`16`-WGP) workgroup cluster (`<= 4`-WG multicast, finer wave quantization & `<= 512` VGPRs)
    pub const T128X128W4_C4X4: MxTile = MxTile { bm: 128, bn: 128, wm: 2, wn: 2, cx: 4, cy: 4 };
    pub const T128X256W4_C4X4: MxTile = MxTile { bm: 128, bn: 256, wm: 2, wn: 2, cx: 4, cy: 4 };
    pub const T256X128W4_C4X4: MxTile = MxTile { bm: 256, bn: 128, wm: 2, wn: 2, cx: 4, cy: 4 };
    /// 16 x 16 blocks per wave along M / N.
    pub fn tm(&self) -> i32 {
        self.bm / (16 * self.wm)
    }
    pub fn tn(&self) -> i32 {
        self.bn / (16 * self.wn)
    }
    pub fn waves(&self) -> i32 {
        self.wm * self.wn
    }
    pub fn threads(&self) -> u32 {
        32 * self.waves() as u32
    }
    pub fn clustered(&self) -> bool {
        self.cx * self.cy > 1
    }
    /// The 8-wave `256x256` tile (`w8` in the kernel name).
    pub fn w8(&self) -> bool {
        self.bm == 256 && self.bn == 256 && self.waves() == 8
    }
    /// the 2 x 2-wave tiles named `<bm>x<bn>w4` (`32x128` and `64x64` are 2 x 2 waves without the suffix: their names are the shipped ones / unambiguous)
    pub fn w4(&self) -> bool {
        self.waves() == 4 && self.bm >= 64 && self.bn >= 128
    }
    /// `32x128` ... `256x256w8_c4x4` (the kernel name fragment).
    pub fn name(&self) -> String {
        format!("{}x{}{}{}", self.bm, self.bn, if self.w8() { "w8" } else if self.w4() { "w4" } else { "" }, if self.clustered() { format!("_c{}x{}", self.cx, self.cy) } else { String::new() })
    }
    fn check(&self) {
        assert!(self.tm() >= 1 && self.tn() >= 1 && self.bm % (16 * self.wm) == 0 && self.bn % (16 * self.wn) == 0, "MxTile: {}x{} over {}x{} waves", self.bm, self.bn, self.wm, self.wn);
        assert!((self.wn as u32).is_power_of_two() && (self.tn() as u32).is_power_of_two() && self.tn() <= 16, "MxTile: wn and tn powers of two (tn <= 16)");
        assert!(self.bm % self.waves() == 0 && self.bn % self.waves() == 0, "MxTile: the operand tiles split evenly over the {} waves", self.waves());
    }
}

/// One GEMM configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxGemmCfg {
    pub kind: MxGemmKind,
    pub tile: MxTile,
    /// ring slots (2: the producer runs one K slot ahead)
    pub slots: u8,
    /// grid z = the split count S: each split reduces `K / S` and writes its FP32 partial (only with `G1250GemmEpi::Fp32SplitK`)
    pub split_k: bool,
    /// grid z = the batch: A / B / C (and the scales) of batch z at the batch-stride kernargs (dense `[B][rows][K]` batches)
    pub batch: bool,
    /// 16 bytes of LDS padding after every operand row (TDM pad): bank-conflict-free fragment reads
    pub pad: bool,
    /// cluster only: one cluster barrier per K slot (lockstep: the multicast rendezvous finds its peers together)
    pub lock: bool,
    /// relaxed tensor waits (`slots >= 3`): each window completes the stage issued two windows before and leaves the `slots - 2` newest stages in flight
    pub relax: bool,
    /// load every A fragment of an atom step before its first WMMA (the loads of the block rows overlap instead of one LDS round trip per row)
    pub ldahead: bool,
    /// cluster lockstep, split barrier (as `tdm_f4`): once every fragment of the slot is read the workgroup meets and one wave SIGNALS the cluster barrier; the wait is at the end of the window, so the
    /// rendezvous latency overlaps the last WMMAs (needs `lock`)
    pub split: bool,
    /// cooperative tensor loads (scaled kinds, >= 4 waves): instead of every wave loading a 1/nw row slice of A, B, SA and SB (4 small tensor operations per wave per K slot), one wave loads each whole
    /// operand tile: with >= 6 waves waves 0 / 1 the top / bottom half of A, waves 2 / 3 of B, wave 4 all of SA, wave 5 all of SB; with 4 waves waves 0 .. 3 A, B, SA, SB. At most one tensor load per wave per slot
    pub coop: bool,
    /// LDS segment separation (`_seg`): every 64 KB window of the LDS is a physical segment that serves one LDS pipe at a time (256 B / clk / WGP), so the A and the B tile of a K slot are placed in
    /// DIFFERENT 64 KB windows (A slots at `[0, 64K)`, `[64K, 128K)`, B slots at `[128K, 192K)`, `[192K, 256K)`, the scale tiles behind): the fragment reads of A and B run on two segments at once
    /// (2 slots only, and each A / B slot at most 64 KB: see `seg_sep_ok`)
    pub seg_sep: bool,
    /// `B` pre-shuffled (the vendor `shuffle_weight` layout, [`bpre_offset`]): `[N / 16][K bytes x 16]`, every 16 consecutive 16-byte K chunks of a 16-row block in lane order. One tensor row = one 16-row block
    /// of a K slot (`16 x b_bytes` contiguous bytes, no LDS pad: a lane's 16-byte fragment read is contiguous with its neighbours', conflict free), and the B ring is placed BEFORE the A ring in the LDS
    /// (planar: B slots at `[0, slots x B slot)`, then A, then the scales), so the A and B fragment reads of a K slot hit different 64 KB LDS segments (the B ring of a 256-wide tile is two segments)
    pub bpre: bool,
    /// persistent tile loop: the grid is `(N / BN, GYS)` workgroups (any `GYS` in `1 ..= TY`), every workgroup loops over the tile rows `y, y + GYS, ..` below `TY = ceil(M / BM)` (kernargs `ty`, `ystep`): any
    /// number of tiles, no divisibility of the tile count by the workgroup count (non-cluster, no split-K / batch)
    pub persist: bool,
    /// split-K with the reduction fused into the GEMM kernel (`_splitkf`, `Fp32SplitK` epilogue, grid z = `fused_splits`): every split stores its FP32 partial `[S, M, N]` (device-coherent stores), takes a ticket on its
    /// tile's counter (`cnt`, device-scope atomic), and the LAST split of a tile (ticket `S - 1`) sums the `S` partials of the tile in split order, rounds once to bf16 into `o` and resets the counter: no second
    /// launch. The counters are zeroed once by the host. 0 = the plain split-K partial kernel
    pub fused_splits: u32,
    /// `_ssh`: the E8M0 scales in the vendor's shuffled layout `[rows / 32][K / 128][32 rows][4 B]` (`shuffle_scale_f4`: one 128-byte run per 32 rows and 128 K): a scale tile is `rows / 32` contiguous 128-byte runs instead of `rows`
    /// strided 4-byte rows; the LDS tile is the same `[rows][4 B]`. One atom per slot (`nsub = 1`), the rows of a wave's slice a multiple of 32
    pub sshuf: bool,
    /// `_q4`: the 4-quadrant window (`MxGemmBody::window_q4`; the schedule of the vendor FlyDSL `_compute_stage_lean`): the `tm x tn` wave tile is four `tm/2 x tn/2` quadrants (A0 x B0, A0 x B1, A1 x B1, A1 x B0), the
    /// fragments of the NEXT window's first halves (`A0`, `B0` + scales) are loop-carried (loaded from the next ring slot behind a split workgroup barrier in the second half of the window), two windows per loop pass
    /// (two fragment sets): no LDS round trip is exposed at a window start and at most four fragment groups are live. The body owns the workgroup synchronisation (`Pipeline::body_sync`). One atom per slot (`nsub = 1`),
    /// a relaxed ring of >= 3 slots, even `tm` / `tn`, a cluster tile only WITHOUT the per-slot cluster barrier (`lock` off: the multicast rendezvous of identical requests is the only coupling, `Pipeline` windows run free), no split-K / batch; the K slot count is EVEN (host contract: `K` a multiple of 256)
    pub q4: bool,
    /// `_etdm`: the bf16 epilogue through `tensor_store_from_lds` (`epi_tdm_store_bf16_stage`, the vendor `pad272` recipe): the WMMAs take the operands SWAPPED (`D^T = B A^T`: a lane holds 8 consecutive output columns of one row, so the
    /// accumulators go to the LDS with `ds_store_b128` at a 272-byte row pitch, conflict free) and each wave stores its tile in halves of 4 block rows with one 2-D tensor store per half. FP8 x FP8 and FP8 x FP4 (issued as `ScaleF4F8_16x16x128`), `G1250GemmEpi::Bf16`
    pub etdm: bool,
    /// `_carry` (cross-tile persistent overlap; persistent `_q4` + `_etdm` + `_bps`, a 4-slot ring, the `256x256w4` tile): the epilogue's staging chunks lie over the dead slots 2 and 3 of the A ring (chunk 0) and of the B ring (chunk 1; the
    /// B slot is padded to [`MxGemmCfg::carry_slot_min`] bytes so that two slots hold one chunk), and the NEXT tile's first two K slots (0 and 1) are issued BEFORE the epilogue (`persistent_tile_carry_stages(2)`, the `vcarry_vlite`
    /// structure of the `tdm_f4` kernels): the tile's HBM -> LDS fill runs under this tile's LDS gather and tensor stores instead of after them. The prologue (`Pipeline::lazy_prologue`) issues only the K slots the previous tile did not carry
    pub carry: bool,
    /// `ROW0` + `ROW1` scale packing (`matrix_{a,b}_scale:MATRIX_SCALE_ROW1` on `_ssh` tiles with even block counts): one `ds_load_b32` across all 32 lanes loads two 16-row scale blocks (`lanes 0..15` = `ROW0`, `lanes 16..31` = `ROW1`), halving scale LDS loads and scale VGPRs
    pub scale_row1: bool,
    /// `_db`: lean 1-block loop-carried seed `(A[0], SA[0], B[0], SB[0])` + mid-window split barrier + next-slot seed prefetch (`Pipeline::body_sync`), hiding both LDS round-trip and barrier latency while keeping `vgpr <= 256` (`4` WGs/WGP)
    pub db: bool,
    /// `_u4`: unroll the 4-slot `_q4` ring by 4 static slots (`K` a multiple of `4 * k_slot`)
    pub u4: bool,
    /// `_f4`: issue `MxGemmKind::MxFp4K128` pairs of 16-row A blocks as the `gfx1250` `v_wmma_scale_f32_32x16x128_f4` atom (half the WMMA + `ld_scale` instructions, 8-cycle repeat, unpacked to `tm * tn` `Frag8`s at handover)
    pub f4_32x16: bool,
    /// `_rs`: `Cadence::RegStaged` register-pipelined mainloop (`slot t` already in registers at window start; `slot t+1` loaded in-place behind WMMAs as each fragment's last consumer retires: zero exposed `s_wait_dscnt`, `vgpr <= 256`)
    pub rs: bool,
    /// `_fcp`: flat 16-cluster persistent launch (`grid = (min(16, CX*CY) * 4, 4, 1)` = up to 256 workgroups = 100 % of MI450 WGPs, M-major cluster order `cy = cid % CY, cx = cid / CY`)
    pub fcp: bool,
    /// `_xcd`: XCD-aware column-major cluster swizzle on balanced persistent cluster grids
    pub xcd: bool,
    /// `_ph`: declarative `sched_pattern` hint on Quadrant 3 of `window_q4` so next-window seed `ds_load`s interleave across Q3 WMMAs instead of bunching at block end
    pub phase_q4: bool,
    /// `_ov`: overlap `etdm` `tensor_store_from_lds` across the persistent tile boundary (`[store_0, store_1]` followed by `[carry_0, carry_1]`, retired before `slot 2` via `s_wait_tensorcnt 2` + barrier)
    pub carry_ov: bool,
}

impl MxGemmCfg {
    pub fn new(kind: MxGemmKind, tile: MxTile) -> MxGemmCfg {
        MxGemmCfg { kind, tile, slots: 2, split_k: false, batch: false, pad: true, lock: tile.clustered(), relax: false, ldahead: false, split: false, coop: false, seg_sep: false, bpre: false, persist: false, fused_splits: 0, sshuf: false, q4: false, etdm: false, carry: false, scale_row1: false, db: false, u4: false, f4_32x16: false, rs: false, fcp: false, xcd: false, phase_q4: false, carry_ov: false }
    }
    /// The A / B slots of the configuration each fit one 64 KB LDS segment and the ring has the 2 slots of the segment layout.
    pub fn seg_sep_ok(&self) -> bool {
        let s = self.slot_bytes();
        self.slots == 2 && s[0] <= SEG_BYTES && s[1] <= SEG_BYTES
    }
    pub fn pad_bytes(&self) -> i32 {
        if self.pad {
            16
        } else {
            0
        }
    }
    /// LDS row pitch of A / B.
    pub fn a_pitch(&self) -> i32 {
        self.kind.a_bytes() + self.pad_bytes()
    }
    pub fn b_pitch(&self) -> i32 {
        self.kind.b_bytes() + if self.bpre { 0 } else { self.pad_bytes() }
    }
    /// Bytes of one ring slot of A, B, SA, SB.
    pub fn slot_bytes(&self) -> [i64; 4] {
        let (bm, bn) = (self.tile.bm as i64, self.tile.bn as i64);
        let s = if self.kind.scaled() { self.kind.s_bytes() as i64 } else { 0 };
        let (mut a, mut b) = (bm * self.a_pitch() as i64, bn * self.b_pitch() as i64);
        if self.carry {
            let m = self.carry_slot_min();
            a = a.max(m);
            b = b.max(m);
        }
        [a, b, bm * s, bn * s]
    }
    /// `carry`: the bytes an A / B ring slot must hold so that slots 2 and 3 of a ring hold the staging region of one epilogue chunk (`etdm_half_bytes` of every wave): half the region, 16-byte aligned.
    pub fn carry_slot_min(&self) -> i64 {
        ((self.etdm_half_bytes() * self.tile.waves() as i64 + 1) / 2 + 15) / 16 * 16
    }
    /// The WMMA form the window issues: `etdm` swaps the operands (`D^T = B A^T`), so the FP8 x FP4 atom is issued as the FP4 x FP8 atom (`matrix_a_fmt` FP4); every other form is the kind's own atom.
    pub fn issue_kind(&self) -> WmmaKind {
        match (self.etdm, self.kind.wmma()) {
            (true, WmmaKind::ScaleF8F4_16x16x128) => WmmaKind::ScaleF4F8_16x16x128,
            (_, k) => k,
        }
    }
    /// The LDS bytes of the ring (all slots; a scale tile of 0 bytes is not allocated).
    pub fn ring_bytes(&self) -> i64 {
        let al = |x: i64| (x + 15) / 16 * 16;
        let s = self.slot_bytes();
        if self.seg_sep {
            // two 64 KB windows per operand (one per slot), then the scale tiles
            return 4 * SEG_BYTES + self.slots as i64 * (al(s[2]) + al(s[3]));
        }
        self.slots as i64 * (al(s[0]) + al(s[1]) + al(s[2]) + al(s[3]))
    }
    /// Bytes of one wave's epilogue scratch: 16 rows of `16 tn` f32 + the 16-byte row pad.
    pub fn scratch_per_wave(&self) -> i64 {
        if self.etdm {
            return self.etdm_half_bytes();
        }
        16 * (64 * self.tile.tn() as i64 + 16)
    }
    /// `etdm`: block rows per staged chunk (4, or all of them) and the chunk count of a wave tile.
    pub fn etdm_chunk_blocks(&self) -> i32 {
        self.tile.tm().min(4)
    }
    pub fn etdm_chunks(&self) -> i32 {
        self.tile.tm() / self.etdm_chunk_blocks()
    }
    /// `etdm`: LDS row pitch of the staged bf16 rows (`2 x 16 tn` bytes + 16 of padding) and the bytes of one wave's chunk.
    pub fn etdm_pitch(&self) -> i32 {
        32 * self.tile.tn() + 16
    }
    pub fn etdm_half_bytes(&self) -> i64 {
        (self.etdm_chunk_blocks() * 16) as i64 * self.etdm_pitch() as i64
    }
    pub fn scratch_pitch(&self) -> i32 {
        64 * self.tile.tn() + 16
    }
    /// The LDS budget of the ring and the epilogue scratch holds (the non-panicking part of [`MxGemmCfg::check`], for the name parsers).
    pub fn lds_fits(&self) -> bool {
        self.ring_bytes() <= LDS_LIMIT && self.scratch_per_wave() * self.tile.waves() as i64 * if self.etdm { self.etdm_chunks() as i64 } else { 1 } <= self.ring_bytes()
    }
    pub fn check(&self) {
        self.tile.check();
        assert!(!self.sshuf || (self.kind.scaled() && self.kind.nsub() <= 2 && (!self.coop || self.q4 || self.tile.waves() >= 4) && (!self.tile.clustered() || self.q4) && self.tile.bm % 32 == 0 && self.tile.bn % 32 == 0
            && [self.tile.bm, self.tile.bn].iter().all(|&r| (r / self.tile.waves()) % 32 == 0 || (r / 32 <= self.tile.waves() && ((r / 32) as u32).is_power_of_two() && (self.tile.waves() as u32).is_power_of_two()))),
            "MxGemmCfg: shuffled scales need nsub <= 2, 32-row chunks (a wave slice of whole chunks, or at most one chunk per wave)");
        assert!(
            !self.q4 || (self.kind.scaled() && self.kind.nsub() == 1 && self.tile.tm() % 2 == 0 && self.tile.tn() % 2 == 0 && !self.lock && self.slots >= 3 && self.relax && !self.split_k && self.fused_splits == 0 && !self.db),
            "MxGemmCfg: the 4-quadrant window needs a scaled kind with one atom per slot, even tm / tn, a relaxed ring of >= 3 slots, no lock / split-K"
        );
        assert!(
            !self.db || (self.kind.scaled() && self.kind.nsub() == 1 && self.tile.tm() >= 4 && self.tile.tn() >= 2 && !self.lock && self.slots >= 3 && self.relax && !self.q4),
            "MxGemmCfg: db window needs a scaled kind with one atom per slot, tm >= 4, tn >= 2, and a relaxed ring of >= 3 slots"
        );
        assert!(self.slots >= 2, "MxGemmCfg: a ring of at least 2 slots");
        assert!(!self.seg_sep || self.seg_sep_ok(), "MxGemmCfg: segment separation needs a 2-slot ring with A / B slots of at most 64 KB");
        assert!(self.ring_bytes() <= LDS_LIMIT, "MxGemmCfg: the ring needs {} bytes of LDS (> 320 KiB)", self.ring_bytes());
        assert!(!self.etdm || (matches!(self.kind.wmma(), WmmaKind::ScaleF8F8_16x16x128 | WmmaKind::ScaleF8F4_16x16x128) && self.kind.scaled()), "MxGemmCfg: the swapped-operand tensor-store epilogue is the FP8 x FP8 / FP8 x FP4 form");
        assert!(
            !self.carry || (self.etdm && self.persist && self.q4 && self.bpre && self.slots == 4 && self.etdm_chunks() == 2 && !self.split_k && !self.batch && self.fused_splits == 0),
            "MxGemmCfg: the cross-tile carry is the persistent q4 etdm bps kernel with a 4-slot ring and two staging chunks"
        );
        assert!(!self.carry_ov || (self.carry && self.coop && self.tile.waves() == 4), "MxGemmCfg: carry_ov requires 4-wave cooperative carry");
        assert!(self.scratch_per_wave() * self.tile.waves() as i64 * if self.etdm { self.etdm_chunks() as i64 } else { 1 } <= self.ring_bytes(), "MxGemmCfg: the epilogue scratch ({} B) does not fit over the ring ({} B)", self.scratch_per_wave() * self.tile.waves() as i64, self.ring_bytes());
        assert!(!(self.split_k && self.batch), "MxGemmCfg: split-K and batch both use grid z");
        assert!(!self.bpre || (self.tile.bn % (16 * self.tile.waves()) == 0 && !self.seg_sep && (!self.coop || self.q4 || self.tile.waves() >= 4)), "MxGemmCfg: a pre-shuffled B tile splits into 16-row blocks over the waves (no `seg_sep`: the ring is already planar)");
        assert!(!self.persist || (!self.split_k && !self.batch), "MxGemmCfg: the persistent tile loop is the plain (no split-K / batch) launch");
        assert!(
            !self.fcp || (self.persist && matches!(self.tile, MxTile::T256X256W4_C4X4 | MxTile::T256X256W4_C4X2 | MxTile::T128X256W4_C4X4 | MxTile::T256X128W4_C4X4 | MxTile::T128X128W4_C4X4) && !self.split_k && !self.batch && self.fused_splits == 0),
            "MxGemmCfg: fcp requires persistent w4_c4x4 or c4x2"
        );
        assert!(self.fused_splits == 0 || (self.split_k && self.fused_splits >= 2 && !self.tile.clustered() && !self.persist && (self.tile.bm as u32).is_power_of_two() && (self.tile.bn as u32).is_power_of_two()
            && (self.tile.bm * self.tile.bn / 4) % (self.tile.waves() * 32) == 0), "MxGemmCfg: the fused split-K reduction is the plain split-K kernel (S >= 2, no cluster / persistent, power-of-two tile)");
        assert!(!((self.split_k || self.batch) && self.tile.clustered()), "MxGemmCfg: no grid z in a cluster launch (WorkgroupIdZ is not the workgroup position there)");
    }
}

/// Fused intranode Mori CCO communication epilogue modes for MI450 (`gfx1250`) TDM + WMMA GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G1250CommEpi {
    /// Zero-copy `GEMM + All-to-All`: writes each BF16 output tile directly into
    /// `win.lsa_ptr(dest, my_recv_slot)` (`dest = col0 / shard_n`, `stride = shard_n`) via
    /// `global_store_b128 ... scope:SCOPE_SYS`, then last-CTA `cu_all_to_all_barrier_w(..., wave32=true)`.
    A2aCu,
    /// Zero-copy `GEMM + All-Gather`: broadcasts each BF16 output tile directly to every peer's
    /// `win.lsa_ptr(p, my_recv_slot)` via `global_store_b128 ... scope:SCOPE_SYS` + last-CTA barrier.
    AgCu,
    /// Zero-copy `GEMM + All-Reduce` Stage 1: writes local BF16 partial directly into symmetric
    /// `win.lsa_ptr(rank, my_recv_slot)` with `scope:SCOPE_SYS` + inline last-CTA cross-GPU barrier
    /// so the subsequent `mori_g1250_ar_bf16_{1shot,2stage}` reduction needs zero copy & zero entry barrier.
    ArPartial,
}

/// The epilogue of a GEMM kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G1250GemmEpi {
    /// `C[M, N]` BF16 (`v_cvt_pk_bf16_f32` + 16-byte stores of row-contiguous chunks)
    Bf16,
    /// the FP32 partial `[S, M, N]` of a split-K launch
    Fp32SplitK,
    /// split-K without partials: every split adds its rounded bf16 tile into the ZEROED `C[M, N]` with `global_atomic_pk_add_bf16` (`_splitka`; the vendor split-K ASM scheme): no `[S, M, N]` f32 round trip
    /// and no reduce kernel; the host zeroes `C` before the launch (`gemm_zero_g1250_bf16` / a memset node). The sum order over the splits is the arrival order (not bit-reproducible)
    Bf16SplitKAtomic,
    /// `bf16(acc + bias[n] (+ res[m, n]))`, the sum in f32
    BiasAddBf16 { has_residual: bool },
    /// the block-32 MX quantization of the f32 result: `[M, N]` FP8 / `[M, N / 2]` FP4 + E8M0 `[M, N / 32]`
    MxQuant { out_dtype: MxDtype },
}

impl G1250GemmEpi {
    /// the epilogue forms of a split-K launch (grid z = the split count)
    pub fn is_split(&self) -> bool {
        matches!(self, G1250GemmEpi::Fp32SplitK | G1250GemmEpi::Bf16SplitKAtomic)
    }
    /// The element type code of the output (`.amdc_out_type`: 1 = f32, 2 = bf16; the MX-quantized forms declare none).
    pub fn out_type(&self) -> i64 {
        match self {
            G1250GemmEpi::Fp32SplitK => 1,
            _ => 2,
        }
    }
}

/// Kernarg layout: pointers `a, b, [sa, sb], out, [bias, [res]] | [qscale]`, then the i32 `m, n, k, [ksplit], [bsa, bsb, [bssa, bssb], bsc]` (batch strides, bytes), `[ty, ystep]` (persistent).
#[derive(Clone, Debug)]
pub struct MxAbi {
    pub a: u32,
    pub b: u32,
    pub sa: Option<u32>,
    pub sb: Option<u32>,
    pub out: u32,
    /// fused split-K reduction: the bf16 output `o` and the tile counters `cnt` (pointers after `out`)
    pub fo: Option<u32>,
    pub fcnt: Option<u32>,
    pub bias: Option<u32>,
    pub res: Option<u32>,
    pub qscale: Option<u32>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub ksplit: Option<u32>,
    pub bsa: Option<u32>,
    pub bsb: Option<u32>,
    pub bssa: Option<u32>,
    pub bssb: Option<u32>,
    pub bsc: Option<u32>,
    /// persistent tile loop: the tile rows `TY = ceil(M / BM)` and the row step `GYS` (the grid's y extent)
    pub ty: Option<u32>,
    pub ystep: Option<u32>,
    /// kernarg bytes
    pub size: u32,
}

impl MxAbi {
    pub fn new(cfg: &MxGemmCfg, epi: G1250GemmEpi) -> MxAbi {
        let mut at = 0u32;
        let mut p = || {
            at += 8;
            at - 8
        };
        let a = p();
        let b = p();
        let (sa, sb) = if cfg.kind.scaled() { (Some(p()), Some(p())) } else { (None, None) };
        let out = p();
        let (fo, fcnt) = if cfg.fused_splits > 0 { (Some(p()), Some(p())) } else { (None, None) };
        let (bias, res) = match epi {
            G1250GemmEpi::BiasAddBf16 { has_residual } => {
                let bi = p();
                (Some(bi), has_residual.then(&mut p))
            }
            _ => (None, None),
        };
        let qscale = matches!(epi, G1250GemmEpi::MxQuant { .. }).then(&mut p);
        let mut q = || {
            at += 4;
            at - 4
        };
        let (m, n, k) = (q(), q(), q());
        let ksplit = cfg.split_k.then(&mut q);
        let (bsa, bsb) = if cfg.batch { (Some(q()), Some(q())) } else { (None, None) };
        let (bssa, bssb) = if cfg.batch && cfg.kind.scaled() { (Some(q()), Some(q())) } else { (None, None) };
        let bsc = cfg.batch.then(&mut q);
        let (ty, ystep) = if cfg.persist { (Some(q()), Some(q())) } else { (None, None) };
        MxAbi { a, b, sa, sb, out, fo, fcnt, bias, res, qscale, m, n, k, ksplit, bsa, bsb, bssa, bssb, bsc, ty, ystep, size: at }
    }
}

/// Byte offset of K byte `kb` of row `n` in the pre-shuffled B (`MxGemmCfg::bpre`; the vendor `shuffle_weight(.., layout = (16, 16))`): `[N / 16][k_bytes / 16][16][16]`, i.e. the
/// 16-byte K chunk `kb / 16` of the 16 rows of a block are consecutive 256-byte runs. A lane (`h = lane / 16`, `m = lane % 16`) reading chunk `c` of atom `s` of a block therefore reads
/// the 16 bytes at `block + s x 16 x (atom row bytes) + 512 c + 256 h + 16 m`: the 32 lanes of a `ds_load_b128` cover one contiguous 512-byte run.
pub fn bpre_offset(n: i64, kb: i64, k_bytes: i64) -> i64 {
    (n / 16) * 16 * k_bytes + (kb / 16) * 256 + (n % 16) * 16 + kb % 16
}

pub fn lg2(x: i32) -> i32 {
    assert!(x > 0 && (x & (x - 1)) == 0, "lg2 of {x}");
    x.trailing_zeros() as i32
}

// ------------------------------------------------------------------------------------------------------------------------------ the main loop body

/// The WMMA window and the TDM ring stage of one wave.
#[derive(Clone)]
pub struct MxGemmBody {
    pub cfg: MxGemmCfg,
    pub a: Shared,
    pub b: Shared,
    pub sa: Option<Shared>,
    pub sb: Option<Shared>,
    /// kernarg pointers
    pub pa: ValueId,
    pub pb: ValueId,
    pub psa: Option<ValueId>,
    pub psb: Option<ValueId>,
    /// byte offsets of this wave's slice of the first row of A / B / SA / SB (row origin, split / batch offset included)
    pub a_org: ValueId,
    pub b_org: ValueId,
    pub sa_org: Option<ValueId>,
    pub sb_org: Option<ValueId>,
    /// group 1 of the four tensors
    pub g1: [Option<ValueId>; 4],
    /// the wave's LDS byte offset of its row slice of A / B / SA / SB inside a slot
    pub wl: [Option<ValueId>; 4],
    /// the lane's fragment bases inside a slot: A, B, SA, SB
    pub abase: ValueId,
    pub bbase: ValueId,
    pub sabase: Option<ValueId>,
    pub sbbase: Option<ValueId>,
    /// the accumulators `tm x tn` (i-major), bound by `bind_state`
    pub acc: Vec<VarId>,
    /// cluster lockstep
    pub lock: bool,
    /// grouped MoE stage 1: the B tile holds the gate rows then the up rows; `(first up block j0, byte offset of the up rows of B, of the up rows of SB)`: block `j >= j0` of the wave reads
    /// `(j - j0)` blocks into the up half (`None`: one contiguous B tile)
    pub b_up: Option<(i32, i32, i32)>,
    /// the pipeline's ring depth (set by the driver) and whether the loop is being emitted (the prologue's stages complete fully; `cfg.relax` only relaxes the steady ones)
    pub depth: u8,
    pub steady: bool,
    /// wave 0 of the workgroup (signals the cluster barrier in the split form)
    pub leader: Option<ValueId>,
    /// cooperative loads: the wave-uniform condition under which this wave issues the load of A / B / SA / SB (None: every wave issues it)
    pub act: [Option<ValueId>; 4],
    /// 4-wave cooperative branchless TDM selector (`wid in 0..=3` -> `[A, B, SA, SB]` via `tensor_load_by_wave` + `tdmsel` `s_cselect`)
    pub coop_wid: Option<ValueId>,
    /// `MxGemmCfg::q4`: the loop-carried first-half fragments of the next window (default / empty otherwise)
    pub q4: Q4Seeds,
    /// `MxGemmCfg::carry`: the wave-uniform condition `first output tile of this workgroup` (the prologue issues the K slots the previous tile carried only on the first tile); None otherwise
    pub first_cond: Option<ValueId>,
    /// precomputed per-slot LDS lane bases `[abase_s, bbase_s, sabase_s, sbbase_s]` (`s = 0 .. slots`): keeps every constant DS offset <= 16,224 B so `lower` emits zero `v_add_nc_u32` + `s_wait_alu va_vdst(0)` inside static-slot K-loops
    pub slot_bases: Vec<[Option<ValueId>; 4]>,
    /// `MxGemmCfg::db`: loop-carried 1-block seed `[fa0, sa0, fb0, sb0]`
    pub db: DbSeed,
}

/// Loop-carried 1-block seed of [`MxGemmCfg::db`]: `(A[0], SA[0], B[0], SB[0])`.
#[derive(Clone, Debug, Default)]
pub struct DbSeed {
    pub init: Vec<(DType, Opnd)>,
    pub vars: Vec<VarId>,
}

/// The loop-carried state of the 4-quadrant window: per fragment set `[A frag x tm/2, A scale x tm/2, B frag x tn/2, B scale x tn/2]` (two sets: the windows alternate, `Pipeline::pair`).
#[derive(Clone, Debug, Default)]
pub struct Q4Seeds {
    /// the initial values of set 0 (the prologue's loads of tile 0), set by `prologue_compute`
    pub init: Vec<(DType, Opnd)>,
    /// the loop variables of both sets (`2 x` the set size), bound by `bind_state`
    pub vars: Vec<VarId>,
    /// the window's parity (told by the pipeline)
    pub par: u8,
}

/// One ds_load of the 4-quadrant window: (block, 16-byte chunk) of A / B, or the scale word of a block.
#[derive(Clone, Copy, Debug)]
enum Q4Job {
    A(i32, i32),
    Sa(i32),
    B(i32, i32),
    Sb(i32),
}

/// The fragments (and scales) of one half of A and of B as they are loaded: `parts` of a block until its last chunk is issued, then the cached fragment.
struct Q4Set {
    /// block row / column of the set's first block
    a0: i32,
    b0: i32,
    a: Vec<Vec<Opnd>>,
    a_f: Vec<Option<ValueId>>,
    sa: Vec<Option<ValueId>>,
    b: Vec<Vec<Opnd>>,
    b_f: Vec<Option<ValueId>>,
    sb: Vec<Option<ValueId>>,
}

impl Q4Set {
    fn new(a0: i32, b0: i32, hm: i32, hn: i32) -> Q4Set {
        Q4Set { a0, b0, a: vec![Vec::new(); hm as usize], a_f: vec![None; hm as usize], sa: vec![None; hm as usize], b: vec![Vec::new(); hn as usize], b_f: vec![None; hn as usize], sb: vec![None; hn as usize] }
    }
    fn fa(&mut self, b: &mut FnBuilder, i: usize) -> ValueId {
        if self.a_f[i].is_none() {
            self.a_f[i] = Some(b.frag_cat(&self.a[i]));
        }
        self.a_f[i].expect("a frag")
    }
    fn fb(&mut self, b: &mut FnBuilder, j: usize) -> ValueId {
        if self.b_f[j].is_none() {
            self.b_f[j] = Some(b.frag_cat(&self.b[j]));
        }
        self.b_f[j].expect("b frag")
    }
}

impl MxGemmBody {
    /// Precompute per-slot LDS lane bases `[abase_s, bbase_s, sabase_s, sbbase_s]` once before the K-loop (for static-slot pipelines: `u4` or `static_nkv`).
    /// Materializes large constants (`>= 65536`) via `read_first_lane` so `addrfold` emits the `v_add_nc_u32` ONCE before the loop rather than deferring it into `self.lazy` and re-emitting it inside every loop block.
    pub fn bind_slot_bases(&mut self, b: &mut FnBuilder) {
        let mk = |b: &mut FnBuilder, off: i64, v: ValueId| -> ValueId {
            if off == 0 {
                return v;
            }
            let cv = b.c_i32(off as i32);
            let cs = b.read_first_lane(cv);
            b.bind_i32(ev(cs) + ev(v))
        };
        self.slot_bases = (0..self.cfg.slots as i64)
            .map(|s| {
                let ab = mk(b, self.a.base + s * self.a.slot_stride, self.abase);
                let bb = mk(b, self.b.base + s * self.b.slot_stride, self.bbase);
                let sab = self.sa.as_ref().zip(self.sabase).map(|(sh, v)| mk(b, sh.base + s * sh.slot_stride, v));
                let sbb = self.sb.as_ref().zip(self.sbbase).map(|(sh, v)| mk(b, sh.base + s * sh.slot_stride, v));
                [Some(ab), Some(bb), sab, sbb]
            })
            .collect();
    }

    fn slot_base(&self, slot: &SlotIdx, kind: usize) -> Option<ValueId> {
        if let Opnd::I32(sc) = slot.slot {
            self.slot_bases.get(sc as usize).and_then(|row| row[kind])
        } else {
            None
        }
    }

    /// One ds_load of the 4-quadrant window from ring slot `slot` (`nsub = 1`: atom step 0), appended to its set.
    fn q4_load(&self, b: &mut FnBuilder, set: &mut Q4Set, slot: &SlotIdx, job: Q4Job) {
        let cfg = self.cfg;
        let (apitch, bpitch) = (cfg.a_pitch(), cfg.b_pitch());
        let sb_ = cfg.kind.s_bytes();
        match job {
            Q4Job::A(i, c) => {
                let r = self.a.at(slot);
                let blk = set.a0 + i;
                let off = blk * 16 * apitch + 32 * c;
                let sb0 = self.slot_base(slot, 0);
                let v = r.read(b, |b| {
                    let addr = match sb0 {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(r.base() + ev(self.abase) + off),
                    };
                    b.load_lds_b128(addr)
                });
                set.a[i as usize].push(Opnd::Val(v));
            }
            Q4Job::Sa(i) => {
                let r = self.sa.as_ref().expect("sa").at(slot);
                let blk = set.a0 + i;
                let sab = self.sabase.expect("sabase");
                let off = blk * 16 * sb_;
                let sb2 = self.slot_base(slot, 2);
                let dst = if cfg.scale_row1 { (i / 2) as usize } else { i as usize };
                set.sa[dst] = Some(r.read(b, |b| {
                    let addr = match sb2 {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(r.base() + ev(sab) + off),
                    };
                    b.load_lds_b32(addr)
                }));
            }
            Q4Job::B(j, c) => {
                let r = self.b.at(slot);
                let blk = set.b0 + j;
                let off = blk * 16 * bpitch + if cfg.bpre { 512 * c } else { 32 * c };
                let sb1 = self.slot_base(slot, 1);
                let v = r.read(b, |b| {
                    let addr = match sb1 {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(r.base() + ev(self.bbase) + off),
                    };
                    b.load_lds_b128(addr)
                });
                set.b[j as usize].push(Opnd::Val(v));
            }
            Q4Job::Sb(j) => {
                let r = self.sb.as_ref().expect("sb").at(slot);
                let blk = set.b0 + j;
                let sbb = self.sbbase.expect("sbbase");
                let off = blk * 16 * sb_;
                let sb3 = self.slot_base(slot, 3);
                let dst = if cfg.scale_row1 { (j / 2) as usize } else { j as usize };
                set.sb[dst] = Some(r.read(b, |b| {
                    let addr = match sb3 {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(r.base() + ev(sbb) + off),
                    };
                    b.load_lds_b32(addr)
                }));
            }
        }
    }

    /// The loads of the first half of A / B (rows / columns `0 .. tm/2`, `0 .. tn/2`) of ring slot `slot`: A frags, A scales, B frags, B scales.
    fn q4_half_jobs(&self, a_half: Option<i32>, b_half: Option<i32>) -> Vec<Q4Job> {
        let kind = self.cfg.kind.wmma();
        let (ac, bc) = (kind.a_dwords() as i32 / 4, kind.b_dwords() as i32 / 4);
        let (hm, hn) = (self.cfg.tile.tm() / 2, self.cfg.tile.tn() / 2);
        let mut v = Vec::new();
        if a_half.is_some() {
            for i in 0..hm {
                if !self.cfg.scale_row1 || i % 2 == 0 {
                    v.push(Q4Job::Sa(i));
                }
            }
            for i in 0..hm {
                for c in 0..ac {
                    v.push(Q4Job::A(i, c));
                }
            }
        }
        if b_half.is_some() {
            for j in 0..hn {
                if !self.cfg.scale_row1 || j % 2 == 0 {
                    v.push(Q4Job::Sb(j));
                }
            }
            for j in 0..hn {
                for c in 0..bc {
                    v.push(Q4Job::B(j, c));
                }
            }
        }
        v
    }

    /// `jobs` spread evenly over the WMMA positions `from .. to` of a quadrant (`(position, set index, job)`).
    fn q4_spread(jobs: Vec<(usize, Q4Job)>, from: usize, to: usize) -> Vec<(usize, usize, Q4Job)> {
        let n = jobs.len().max(1);
        jobs.into_iter().enumerate().map(|(k, (s, j))| (from + k * (to - from) / n, s, j)).collect()
    }

    /// One quadrant of the 4-quadrant window: its `hm x hn` WMMAs (i-major) of block rows `i0 ..` x columns `j0 ..`; the A operand of block row `ii` is the loop-carried seed `ii` (`a_src = None`) or the loaded
    /// fragment of set `k`, likewise B; `queue` = the loads issued behind the WMMA at their position, `wait_at` the position after which the split workgroup barrier is waited for.
    #[allow(clippy::too_many_arguments)]
    fn q4_quad(&mut self, b: &mut FnBuilder, t: &TileIt, sets: &mut [Q4Set; 2], rd: &[VarId], i0: i32, j0: i32, a_src: Option<usize>, b_src: Option<usize>, queue: &[(usize, usize, Q4Job)], wait_at: Option<usize>) {
        let cfg = self.cfg;
        let (hm, hn) = (cfg.tile.tm() / 2, cfg.tile.tn() / 2);
        let (hm_s, _hn_s) = if cfg.scale_row1 { (hm / 2, hn / 2) } else { (hm, hn) };
        let (tn, kind) = (cfg.tile.tn(), cfg.issue_kind());
        if cfg.f4_32x16 {
            let hp = hm / 2;
            for pos in 0..(hp * hn) as usize {
                let (p_i, jj) = (pos as i32 / hn, pos as i32 % hn);
                let (i_lo, i_hi) = ((2 * p_i) as usize, (2 * p_i + 1) as usize);
                let (fa0, fa1, sa) = match a_src {
                    None => (Opnd::Var(rd[i_lo]), Opnd::Var(rd[i_hi]), Opnd::Var(rd[hm as usize + p_i as usize])),
                    Some(k) => (Opnd::Val(sets[k].fa(b, i_lo)), Opnd::Val(sets[k].fa(b, i_hi)), Opnd::Val(sets[k].sa[p_i as usize].expect("sa"))),
                };
                let fa32 = b.frag_cat(&[fa0, fa1]);
                let sbi = (jj / 2) as usize;
                let (fb, sb) = match b_src {
                    None => (Opnd::Var(rd[(hm + hm_s + jj) as usize]), Opnd::Var(rd[(hm + hm_s + hn) as usize + sbi])),
                    Some(k) => (Opnd::Val(sets[k].fb(b, jj as usize)), Opnd::Val(sets[k].sb[sbi].expect("sb"))),
                };
                let acc = self.acc[(((i0 / 2) + p_i) * tn + j0 + jj) as usize];
                let d = b.wmma_scaled_ex(WmmaKind::ScaleF4_32x16x128, Opnd::Val(fa32), fb, Some(Opnd::Var(acc)), sa, sb, false, (jj & 1) != 0, 0, 0);
                b.set_var(acc, Opnd::Val(d));
                for &(p, s, job) in queue {
                    if p == pos {
                        let slot = if s == 0 { &t.cur } else { &t.next };
                        self.q4_load(b, &mut sets[s], slot, job);
                    }
                }
                if wait_at == Some(pos) {
                    b.barrier_wait(-1);
                }
            }
            return;
        }
        for pos in 0..(hm * hn) as usize {
            let (ii, jj) = (pos as i32 / hn, pos as i32 % hn);
            let sai = if cfg.scale_row1 { (ii / 2) as usize } else { ii as usize };
            let sbi = if cfg.scale_row1 { (jj / 2) as usize } else { jj as usize };
            let (fa, sa) = match a_src {
                None => (Opnd::Var(rd[ii as usize]), Opnd::Var(rd[hm as usize + sai])),
                Some(k) => (Opnd::Val(sets[k].fa(b, ii as usize)), Opnd::Val(sets[k].sa[sai].expect("sa"))),
            };
            let (fb, sb) = match b_src {
                None => (Opnd::Var(rd[(hm + hm_s + jj) as usize]), Opnd::Var(rd[(hm + hm_s + hn) as usize + sbi])),
                Some(k) => (Opnd::Val(sets[k].fb(b, jj as usize)), Opnd::Val(sets[k].sb[sbi].expect("sb"))),
            };
            let (ar1, br1) = if cfg.scale_row1 { ((ii & 1) != 0, (jj & 1) != 0) } else { (false, false) };
            let acc = self.acc[((i0 + ii) * tn + j0 + jj) as usize];
            let d = if cfg.etdm { b.wmma_scaled_ex(kind, fb, fa, Some(Opnd::Var(acc)), sb, sa, br1, ar1, 0, 0) } else { b.wmma_scaled_ex(kind, fa, fb, Some(Opnd::Var(acc)), sa, sb, ar1, br1, 0, 0) };
            b.set_var(acc, Opnd::Val(d));
            for &(p, s, job) in queue {
                if p == pos {
                    let slot = if s == 0 { &t.cur } else { &t.next };
                    self.q4_load(b, &mut sets[s], slot, job);
                }
            }
            if wait_at == Some(pos) {
                b.barrier_wait(-1);
            }
        }
    }

    /// The 4-quadrant window (`MxGemmCfg::q4`, the FlyDSL `_compute_stage_lean` order `(A0, B0) -> (A0, B1) -> (A1, B1) -> (A1, B0)`): A0 / B0 are the carried seeds (loaded in the previous window from this slot); B1 is
    /// loaded behind the first quadrant, A1 behind the second, then the workgroup is synchronised (this wave's reads of the slot are done and the tensor load that completes the NEXT slot is waited for: split barrier),
    /// and the next window's seeds are loaded from the next slot behind the third / fourth quadrant. The peeled last window (`!t.staged`) loads no seeds and does not synchronise.
    fn window_q4(&mut self, b: &mut FnBuilder, t: &TileIt) {
        let cfg = self.cfg;
        let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
        let (hm, hn) = (tm / 2, tn / 2);
        let (hm_s, hn_s) = if cfg.scale_row1 { (hm / 2, hn / 2) } else { (hm, hn) };
        let ns = (hm + hm_s + hn + hn_s) as usize;
        let par = self.q4.par as usize;
        let rd: Vec<VarId> = self.q4.vars[par * ns..(par + 1) * ns].to_vec();
        let wr: Vec<VarId> = self.q4.vars[(1 - par) * ns..(2 - par) * ns].to_vec();
        // set 0: the second halves of this window (A1, B1) from the current slot; set 1: the next window's seeds (A0', B0') from the next slot
        let mut sets = [Q4Set::new(hm, hn, hm, hn), Q4Set::new(0, 0, hm, hn)];
        let npos = ((if cfg.f4_32x16 { hm / 2 } else { hm }) * hn) as usize;
        let early = npos / 2;
        let b1: Vec<(usize, Q4Job)> = self.q4_half_jobs(None, Some(1)).into_iter().map(|j| (0, j)).collect();
        let a1: Vec<(usize, Q4Job)> = self.q4_half_jobs(Some(1), None).into_iter().map(|j| (0, j)).collect();
        // quadrant 0: A0 x B0, loading B1; quadrant 1: A0 x B1, loading A1
        // quadrant 0: A0 x B0, loading B1; quadrant 1: A0 x B1, loading A1 (identical on `_ph` and default!)
        let q = Self::q4_spread(b1, 0, early);
        self.q4_quad(b, t, &mut sets, &rd, 0, 0, None, None, &q, None);
        let q = Self::q4_spread(a1, 0, early);
        self.q4_quad(b, t, &mut sets, &rd, 0, hn, None, Some(0), &q, None);
        let seeding = t.staged;
        let mut q2: Vec<(usize, usize, Q4Job)> = Vec::new();
        let mut q3: Vec<(usize, usize, Q4Job)> = Vec::new();
        if seeding {
            let per_stage = if cfg.coop { 1 } else { 4 };
            b.wait_tensor(per_stage * (self.depth - 2));
            b.wait_lds(0);
            b.barrier_signal(-1);
            if cfg.phase_q4 {
                let slack = (npos / 4).max(1);
                let early3 = (npos / 2).max(1);
                let jobs: Vec<(usize, Q4Job)> = self.q4_half_jobs(Some(0), Some(0)).into_iter().map(|j| (1, j)).collect();
                let nj = jobs.len();
                let n2 = nj * (npos - slack) / (npos - slack + early3);
                let (first, rest) = jobs.split_at(n2);
                q2 = Self::q4_spread(first.to_vec(), slack, npos);
                q3 = Self::q4_spread(rest.to_vec(), 0, early3);
                b.weave_region("q4_seed", |b| {
                    self.q4_quad(b, t, &mut sets, &rd, hm, hn, Some(0), Some(0), &q2, Some(slack - 1));
                    self.q4_quad(b, t, &mut sets, &rd, hm, 0, Some(0), None, &q3, None);
                    b.sched_pattern(&[(amdgpu_dsl::SCHED_MFMA, 1), (amdgpu_dsl::SCHED_DS_READ, 2)], (2 * npos) as u32);
                });
            } else {
                let jobs: Vec<(usize, Q4Job)> = self.q4_half_jobs(Some(0), Some(0)).into_iter().map(|j| (1, j)).collect();
                let slack = (npos / 4).max(1);
                let nj = jobs.len();
                let n2 = nj * (npos - slack) / (2 * npos - slack);
                let (first, rest) = jobs.split_at(n2);
                q2 = Self::q4_spread(first.to_vec(), slack, npos);
                q3 = Self::q4_spread(rest.to_vec(), 0, npos);
                self.q4_quad(b, t, &mut sets, &rd, hm, hn, Some(0), Some(0), &q2, Some(slack - 1));
                self.q4_quad(b, t, &mut sets, &rd, hm, 0, Some(0), None, &q3, None);
            }
        } else {
            self.q4_quad(b, t, &mut sets, &rd, hm, hn, Some(0), Some(0), &q2, None);
            self.q4_quad(b, t, &mut sets, &rd, hm, 0, Some(0), None, &q3, None);
        }
        if seeding {
            for i in 0..hm as usize {
                let f = sets[1].fa(b, i);
                b.set_var(wr[i], Opnd::Val(f));
            }
            for i in 0..hm_s as usize {
                b.set_var(wr[hm as usize + i], Opnd::Val(sets[1].sa[i].expect("sa seed")));
            }
            for j in 0..hn as usize {
                let f = sets[1].fb(b, j);
                b.set_var(wr[(hm + hm_s) as usize + j], Opnd::Val(f));
            }
            for j in 0..hn_s as usize {
                b.set_var(wr[(hm + hm_s + hn) as usize + j], Opnd::Val(sets[1].sb[j].expect("sb seed")));
            }
        }
    }

    /// Bytes of A / B of K element offset `koff` (a value).
    fn kbytes(b: &mut FnBuilder, koff: ValueId, bits: i32) -> ValueId {
        match bits {
            8 => koff,
            4 => b.bind_i32(ev(koff).lshr(1)),
            16 => b.bind_i32(ev(koff) << 1),
            _ => panic!("operand bits {bits}"),
        }
    }
}

impl MxGemmBody {
    /// `stage`, under `if first tile` in `carry` mode (the prologue stages the previous tile carried), unconditionally otherwise.
    fn stage_first_only(&mut self, b: &mut FnBuilder, role: Role, key: &amdgpu_dsl::I32, slot: &SlotIdx) {
        match (self.cfg.carry, self.first_cond) {
            (true, Some(f)) => {
                b.begin_if(Opnd::Val(f));
                self.stage(b, role, key, slot);
                b.end_if();
            }
            _ => self.stage(b, role, key, slot),
        }
    }

    /// The tensor loads of the K slot at element offset `key0` into ring slot `slot`: A / B / SA / SB at the byte origins `a_org` / `b_org` / `sa_org` / `sb_org`.
    #[allow(clippy::too_many_arguments)]
    pub fn issue_stage_ab(&self, b: &mut FnBuilder, key0: &amdgpu_dsl::I32, slot: &SlotIdx, a_org: ValueId, b_org: ValueId, sa_org: Option<ValueId>, sb_org: Option<ValueId>) {
        let k = self.cfg.kind;
        // `key0` is the K element offset of the slot (tile_rows = K per slot)
        let koff = b.bind_i32(key0.clone());
        let ka = Self::kbytes(b, koff, k.a_bits());
        let kb = Self::kbytes(b, koff, k.b_bits());
        // pre-shuffled B: a block row holds 16 rows of the K bytes, a slot is `16 x` as many bytes into it
        let kb = if self.cfg.bpre { b.bind_i32(ev(kb) << 4) } else { kb };
        // the K slot's offset into a scale row: K / 32 bytes (natural), or the slot's 128-byte run (`sshuf`: K bytes per 32-row chunk, 128 B per slot)
        let ks = if self.cfg.sshuf { koff } else { b.bind_i32(ev(koff).lshr(5)) };
        let mut cp = TdmCpol::default();
        cp.th = 0;
        // (ring, global pointer, origin, K byte offset, descriptor, LDS slice offset)
        let mut loads: Vec<(&Shared, ValueId, ValueId, ValueId, ValueId, ValueId)> = Vec::new();
        loads.push((&self.a, self.pa, a_org, ka, self.g1[0].expect("g1a"), self.wl[0].expect("wla")));
        loads.push((&self.b, self.pb, b_org, kb, self.g1[1].expect("g1b"), self.wl[1].expect("wlb")));
        if let (Some(sa), Some(sb)) = (&self.sa, &self.sb) {
            loads.push((sa, self.psa.expect("psa"), sa_org.expect("sa_org"), ks, self.g1[2].expect("g1sa"), self.wl[2].expect("wlsa")));
            loads.push((sb, self.psb.expect("psb"), sb_org.expect("sb_org"), ks, self.g1[3].expect("g1sb"), self.wl[3].expect("wlsb")));
        }
        if let (Some(cwid), 4) = (self.coop_wid, loads.len()) {
            let mut arms = Vec::with_capacity(4);
            for (ring, ptr, org, koff_b, g1, _wl) in loads {
                let r = ring.at(slot);
                let off = b.add_i32(org, koff_b);
                // Under `nw == 4` `coop`, each wave loads 1 whole tensor (`wl == 0`), and under `u4` `slot.slot` is a static constant `0..3`!
                let lds_op = if let Opnd::I32(c) = r.idx.slot {
                    Opnd::I32(c * r.sh.slot_stride as i32 + r.sh.base as i32)
                } else {
                    Opnd::Val(b.bind_i32(r.base()))
                };
                let g0 = tdm_group0(b, ptr, off, lds_op);
                arms.push(amdgpu_dsl::TdmArm {
                    tile: r.sh.name.clone(),
                    slot: r.idx.slot,
                    version: r.idx.gen,
                    g0: Opnd::Val(g0),
                    g1: Opnd::Val(g1),
                });
            }
            b.tensor_load_by_wave(Opnd::Val(cwid), &arms, cp);
            return;
        }
        for (i, (ring, ptr, org, koff_b, g1, wl)) in loads.into_iter().enumerate() {
            let r = ring.at(slot);
            // (cooperative loads: the descriptor words are computed only by the wave that issues the load)
            if let Some(c) = self.act[i] {
                b.begin_if(Opnd::Val(c));
            }
            let off = b.add_i32(org, koff_b);
            let l = b.bind_i32(r.base());
            let lds = b.add_i32(l, wl);
            let g0 = tdm_group0(b, ptr, off, Opnd::Val(lds));
            r.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0), Opnd::Val(g1), None, cp));
            if self.act[i].is_some() {
                b.end_if();
            }
        }
    }

}

impl PipeBody for MxGemmBody {
    fn stage(&mut self, b: &mut FnBuilder, _role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let (a_org, b_org, sa_org, sb_org) = (self.a_org, self.b_org, self.sa_org, self.sb_org);
        self.issue_stage_ab(b, key0, slot, a_org, b_org, sa_org, sb_org);
    }

    /// `carry`: the first K slot of the tile is issued on the workgroup's first tile only (every later tile finds it in flight: the previous tile carried it past its epilogue).
    fn stage_tile0(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx) {
        self.stage_first_only(b, role, &amdgpu_dsl::I32::c(0), slot);
    }

    /// `carry`: K slot 1 is carried as well (slot 2 is issued by every tile).
    fn stage_prologue_k(&mut self, b: &mut FnBuilder, role: Role, key: &amdgpu_dsl::I32, slot: &SlotIdx) {
        if self.cfg.carry && matches!(slot.slot, Opnd::I32(1)) {
            self.stage_first_only(b, role, key, slot);
        } else {
            if self.cfg.carry_ov && matches!(slot.slot, Opnd::I32(2)) {
                let per_stage = if self.cfg.coop { 1 } else if self.cfg.kind.scaled() { 4 } else { 2 };
                b.wait_tensor(2 * per_stage);
                b.barrier();
                if self.cfg.tile.clustered() {
                    b.cluster_barrier();
                }
            }
            self.stage(b, role, key, slot);
        }
    }

    /// `carry` (`Pipeline::lazy_prologue`): the prologue waits for K slot 0 only; the `keep` newer stages (slots 1 and 2) stay in flight, the first window's relaxed wait completes slot 1 behind its own stage.
    fn stage_complete_keep(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx, keep: u8) {
        if !(self.cfg.carry || (self.cfg.relax && self.depth > 2 && !self.lock)) {
            return self.stage_complete(b, role, slot);
        }
        let per_stage = if self.cfg.coop { 1 } else if self.cfg.kind.scaled() { 4 } else { 2 };
        b.wait_tensor(per_stage * keep);
    }

    fn finish(&mut self, b: &mut FnBuilder, _role: Role) {
        b.wait_tensor(0); // the last steady window's clamped stage is still in flight
    }

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        if self.cfg.relax && self.steady && self.depth > 2 {
            // the tensor loads this wave issues per stage (A, B and the two scale tiles): the `depth - 2` newest stages stay in flight
            let per_stage = if self.cfg.coop { 1 } else if self.cfg.kind.scaled() { 4 } else { 2 };
            b.wait_tensor(per_stage * (self.depth - 2));
        } else {
            b.wait_tensor(0);
        }
        if self.lock && self.cfg.split && self.steady {
            // the signal went out in the window (every wave had read its fragments); every wave done (the workgroup barrier), then the cluster wait
            b.wait_lds(0);
            b.barrier();
            b.barrier_wait(-3);
        } else if self.lock {
            // this workgroup's reads of the slot are complete before it tells its peers it is done (the multicast rendezvous writes a workgroup's LDS only after
            // that workgroup has requested the tile: the next stage)
            b.wait_lds(0);
            b.cluster_barrier();
        }
    }

    fn prologue_rs_wait(&mut self, b: &mut FnBuilder) {
        if self.cfg.rs {
            let per_stage = if self.cfg.coop { 1 } else if self.cfg.kind.scaled() { 4 } else { 2 };
            b.wait_tensor(per_stage * (self.depth - 1));
        }
    }

    fn post_wait(&mut self, b: &mut FnBuilder, _role: Role, _t: &TileIt) {
        if self.cfg.rs {
            let per_stage = if self.cfg.coop { 1 } else if self.cfg.kind.scaled() { 4 } else { 2 };
            b.wait_tensor(per_stage * (self.depth - 2));
        }
    }

    fn m_phase(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        if self.cfg.rs {
            self.window_rs(b, t);
        }
    }

    fn prologue_compute(&mut self, b: &mut FnBuilder, _role: Role, t0: &TileIt) {
        let (adt, bdt) = (if self.cfg.kind.wmma().a_dwords() == 16 { DType::Frag16 } else { DType::Frag8 }, if self.cfg.kind.wmma().b_dwords() == 16 { DType::Frag16 } else { DType::Frag8 });
        if self.cfg.rs {
            let (tm, tn) = (self.cfg.tile.tm(), self.cfg.tile.tn());
            let mut fa_init = Vec::new();
            let mut sa_init = Vec::new();
            if self.cfg.f4_32x16 {
                for p in 0..tm / 2 {
                    let (fa32, sap) = self.rs_load_a32(b, &t0.cur, p);
                    fa_init.push((DType::Frag16, Opnd::Val(fa32)));
                    sa_init.push((DType::I32, Opnd::Val(sap)));
                }
            } else {
                for i in 0..tm {
                    let (fai, sai) = self.db_load_a(b, &t0.cur, i);
                    fa_init.push((adt, Opnd::Val(fai)));
                    if let Some(sv) = sai {
                        sa_init.push((DType::I32, Opnd::Val(sv)));
                    }
                }
            }
            let mut fb_init = Vec::new();
            let mut sb_init = Vec::new();
            for j in 0..tn {
                let (fbj, sbj) = self.db_load_b(b, &t0.cur, j);
                fb_init.push((bdt, Opnd::Val(fbj)));
                if let Some(sv) = sbj {
                    sb_init.push((DType::I32, Opnd::Val(sv)));
                }
            }
            fa_init.extend(sa_init);
            fa_init.extend(fb_init);
            fa_init.extend(sb_init);
            self.db.init = fa_init;
            return;
        }
        if self.cfg.db {
            let (fa0, sa0) = self.db_load_a(b, &t0.cur, 0);
            let (fb0, sb0) = self.db_load_b(b, &t0.cur, 0);
            self.db.init = vec![(adt, Opnd::Val(fa0)), (DType::I32, Opnd::Val(sa0.expect("sa0"))), (bdt, Opnd::Val(fb0)), (DType::I32, Opnd::Val(sb0.expect("sb0")))];
            return;
        }
        if !self.cfg.q4 {
            return;
        }
        // the first halves (A0, B0 + scales) of tile 0 from slot 0: the seeds of the first window (the prologue's barrier has published the slot)
        let (hm, hn) = (self.cfg.tile.tm() / 2, self.cfg.tile.tn() / 2);
        let (hm_s, hn_s) = if self.cfg.scale_row1 { (hm / 2, hn / 2) } else { (hm, hn) };
        let mut set = Q4Set::new(0, 0, hm, hn);
        for job in self.q4_half_jobs(Some(0), Some(0)) {
            self.q4_load(b, &mut set, &t0.cur, job);
        }
        let mut init: Vec<(DType, Opnd)> = Vec::new();
        for i in 0..hm as usize {
            init.push((adt, Opnd::Val(set.fa(b, i))));
        }
        for i in 0..hm_s as usize {
            init.push((DType::I32, Opnd::Val(set.sa[i].expect("sa"))));
        }
        for j in 0..hn as usize {
            init.push((bdt, Opnd::Val(set.fb(b, j))));
        }
        for j in 0..hn_s as usize {
            init.push((DType::I32, Opnd::Val(set.sb[j].expect("sb"))));
        }
        self.q4.init = init;
    }

    fn set_window_parity(&mut self, p: u8) {
        self.q4.par = p;
    }

    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        if self.cfg.f4_32x16 {
            let n = ((self.cfg.tile.tm() / 2) * self.cfg.tile.tn()) as usize;
            let zero16 = b.frag_cat(&[Opnd::I32(0); 16]);
            let mut st: Vec<(DType, Opnd)> = (0..n).map(|_| (DType::Frag16, Opnd::Val(zero16))).collect();
            if self.cfg.q4 {
                let set1: Vec<(DType, Opnd)> = self.q4.init.iter().map(|&(ty, _)| (ty, Opnd::Val(b.undef(ty)))).collect();
                st.extend(self.q4.init.clone());
                st.extend(set1);
            } else if self.cfg.db || self.cfg.rs {
                st.extend(self.db.init.clone());
            }
            return st;
        }
        let n = (self.cfg.tile.tm() * self.cfg.tile.tn()) as usize;
        // the 8-wave `256x256` tile (32 accumulators): ONE zero fragment shared by every accumulator (a copy per variable at the loop entry). 32 separate zero tuples are kept apart by the
        // allocator (256 more VGPRs: 624 with `_la`, over the 512 of an 8-wave workgroup). The other tiles keep a tuple per accumulator (the prologue, so the loop's code address, of the shipped kernels is unchanged)
        let shared = (self.cfg.tile.w8() || n >= 32 || self.cfg.rs).then(|| b.frag_cat(&[Opnd::I32(0); 8]));
        let mut st: Vec<(DType, Opnd)> = (0..n)
            .map(|_| {
                let zero = shared.unwrap_or_else(|| b.frag_cat(&[Opnd::I32(0); 8]));
                (self.cfg.kind.wmma().acc_ty(), Opnd::Val(zero))
            })
            .collect();
        if self.cfg.q4 {
            // fragment set 0 = the prologue's seeds, set 1 = written by the first window before it is read
            let set1: Vec<(DType, Opnd)> = self.q4.init.iter().map(|&(ty, _)| (ty, Opnd::Val(b.undef(ty)))).collect();
            st.extend(self.q4.init.clone());
            st.extend(set1);
        } else if self.cfg.db || self.cfg.rs {
            st.extend(self.db.init.clone());
        }
        st
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        let n = ((if self.cfg.f4_32x16 { self.cfg.tile.tm() / 2 } else { self.cfg.tile.tm() }) * self.cfg.tile.tn()) as usize;
        self.acc = vars[..n].to_vec();
        if self.cfg.db || self.cfg.rs {
            self.db.vars = vars[n..].to_vec();
        } else {
            self.q4.vars = vars[n..].to_vec();
        }
        self.steady = true;
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        if self.cfg.q4 {
            return self.window_q4(b, t);
        }
        if self.cfg.db {
            return self.window_db(b, t);
        }
        let cfg = self.cfg;
        let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
        let kind = cfg.kind.wmma();
        let (adw, bdw) = (kind.a_dwords() as i32, kind.b_dwords() as i32);
        let (ac, bc) = (adw / 4, bdw / 4);
        // bytes of an atom's row slice: 8 B per dword (two lane halves)
        let (asub, bsub) = (adw * 8, bdw * 8);
        let (apitch, bpitch) = (cfg.a_pitch(), cfg.b_pitch());
        let sb_ = cfg.kind.s_bytes();
        // the byte offset of B block `j` (and of its scale rows) from the wave's base: contiguous, or (grouped stage 1) the gate blocks then the up blocks
        let up = self.b_up;
        let boff = move |j: i32| -> i32 {
            match up {
                Some((j0, ob, _)) if j >= j0 => (j - j0) * 16 * bpitch + ob,
                _ => j * 16 * bpitch,
            }
        };
        let soff = move |j: i32| -> i32 {
            match up {
                Some((j0, _, os)) if j >= j0 => (j - j0) * 16 * sb_ + os,
                _ => j * 16 * sb_,
            }
        };
        let (ra, rb) = (self.a.at(&t.cur), self.b.at(&t.cur));
        let rsa = self.sa.as_ref().map(|s| s.at(&t.cur));
        let rsb = self.sb.as_ref().map(|s| s.at(&t.cur));
        let (ab_s, bb_s, sab_s, sbb_s) = (self.slot_base(&t.cur, 0), self.slot_base(&t.cur, 1), self.slot_base(&t.cur, 2), self.slot_base(&t.cur, 3));
        for s in 0..cfg.kind.nsub() {
            // B fragments (and their scales) of the atom step
            let mut fb: Vec<ValueId> = Vec::new();
            let mut scb: Vec<ValueId> = Vec::new();
            let parts: Vec<Vec<Opnd>> = rb.read(b, |b| {
                (0..tn)
                    .map(|j| {
                        (0..bc)
                            .map(|c| {
                                let off = boff(j) + if cfg.bpre { s * 16 * bsub + 512 * c } else { s * bsub + 32 * c };
                                let addr = match bb_s {
                                    Some(bv) => b.bind_i32(ev(bv) + off),
                                    None => b.bind_i32(rb.base() + ev(self.bbase) + off),
                                };
                                Opnd::Val(b.load_lds_b128(addr))
                            })
                            .collect()
                    })
                    .collect()
            });
            for p in &parts {
                fb.push(b.frag_cat(p));
            }
            if let (Some(rsb), Some(sbb)) = (&rsb, self.sbbase) {
                let nb_s = if cfg.scale_row1 { tn / 2 } else { tn };
                let nsub = cfg.kind.nsub();
                scb = rsb.read(b, |b| {
                    (0..nb_s)
                        .map(|p| {
                            let j = if cfg.scale_row1 { 2 * p } else { p };
                            let off = if cfg.sshuf && nsub > 1 {
                                (j / 2) * (128 * nsub) + (j % 2) * 64 + 128 * s
                            } else {
                                soff(j) + 4 * s
                            };
                            let addr = match sbb_s {
                                Some(bv) => b.bind_i32(ev(bv) + off),
                                None => b.bind_i32(rsb.base() + ev(sbb) + off),
                            };
                            b.load_lds_b32(addr)
                        })
                        .collect()
                });
            }
            // A fragments (and their scales) of block row `i`
            let load_a = |b: &mut FnBuilder, i: i32| -> (ValueId, Option<ValueId>) {
                let pa: Vec<Opnd> = ra.read(b, |b| {
                    (0..ac)
                        .map(|c| {
                            let off = i * 16 * apitch + s * asub + 32 * c;
                            let addr = match ab_s {
                                Some(bv) => b.bind_i32(ev(bv) + off),
                                None => b.bind_i32(ra.base() + ev(self.abase) + off),
                            };
                            Opnd::Val(b.load_lds_b128(addr))
                        })
                        .collect()
                });
                let fa = b.frag_cat(&pa);
                let sca = match (&rsa, self.sabase) {
                    (Some(rsa), Some(sab)) if !cfg.scale_row1 || i % 2 == 0 => Some(rsa.read(b, |b| {
                        let nsub = cfg.kind.nsub();
                        let off = if cfg.sshuf && nsub > 1 {
                            (i / 2) * (128 * nsub) + (i % 2) * 64 + 128 * s
                        } else {
                            i * 16 * sb_ + 4 * s
                        };
                        let addr = match sab_s {
                            Some(bv) => b.bind_i32(ev(bv) + off),
                            None => b.bind_i32(rsa.base() + ev(sab) + off),
                        };
                        b.load_lds_b32(addr)
                    })),
                    _ => None,
                };
                (fa, sca)
            };
            if cfg.f4_32x16 {
                let load_a32 = |b: &mut FnBuilder, p: i32| -> (ValueId, ValueId) {
                    let pa: Vec<Opnd> = ra.read(b, |b| {
                        let mut v = Vec::with_capacity(4);
                        for sub in 0..2 {
                            let row = 2 * p + sub;
                            for c in 0..ac {
                                let off = row * 16 * apitch + s * asub + 32 * c;
                                let addr = match ab_s {
                                    Some(bv) => b.bind_i32(ev(bv) + off),
                                    None => b.bind_i32(ra.base() + ev(self.abase) + off),
                                };
                                v.push(Opnd::Val(b.load_lds_b128(addr)));
                            }
                        }
                        v
                    });
                    let fa32 = b.frag_cat(&pa);
                    let rsa_r = rsa.as_ref().expect("sa");
                    let sab = self.sabase.expect("sabase");
                    let off = (2 * p) * 16 * sb_ + 4 * s;
                    let sa_p = rsa_r.read(b, |b| {
                        let addr = match sab_s {
                            Some(bv) => b.bind_i32(ev(bv) + off),
                            None => b.bind_i32(rsa_r.base() + ev(sab) + off),
                        };
                        b.load_lds_b32(addr)
                    });
                    (fa32, sa_p)
                };
                let np = tm / 2;
                let mut ahead32: Option<(ValueId, ValueId)> = if cfg.ldahead { Some(load_a32(b, 0)) } else { None };
                for p in 0..np {
                    let (fa32, sa_p) = match ahead32.take() {
                        Some(cur) => {
                            if p + 1 < np {
                                ahead32 = Some(load_a32(b, p + 1));
                            }
                            cur
                        }
                        None => load_a32(b, p),
                    };
                    for j in 0..tn {
                        let acc = self.acc[(p * tn + j) as usize];
                        let sbi = (j / 2) as usize;
                        let d = b.wmma_scaled_ex(WmmaKind::ScaleF4_32x16x128, Opnd::Val(fa32), Opnd::Val(fb[j as usize]), Some(Opnd::Var(acc)), Opnd::Val(sa_p), Opnd::Val(scb[sbi]), false, (j & 1) != 0, 0, 0);
                        b.set_var(acc, Opnd::Val(d));
                    }
                }
                continue;
            }
            // `ldahead`: the A fragments of block row `i + 1` are loaded before the WMMAs of row `i` (two register sets: the LDS round trip of a row overlaps the WMMAs of the previous one; a
            // 512-thread workgroup has 256 VGPRs per wave, so a deeper look-ahead does not fit)
            let mut ahead: Option<(ValueId, Option<ValueId>)> = if cfg.ldahead { Some(load_a(b, 0)) } else { None };
            let mut sa_even: Option<ValueId> = None;
            for i in 0..tm {
                if self.lock && cfg.split && self.steady && t.staged && s + 1 == cfg.kind.nsub() && i + 1 == tm {
                    // every fragment of the slot is read (this row's were issued, the earlier rows' WMMAs are in flight): complete this wave's reads, meet the workgroup, and one wave
                    // signals the cluster barrier (waited for in `stage_complete`)
                    b.wait_lds(0);
                    b.barrier();
                    b.begin_if(Opnd::Val(self.leader.expect("split barrier: the leader wave")));
                    b.barrier_signal(-3);
                    b.end_if();
                }
                let (fa, sca_loaded) = match ahead.take() {
                    Some(cur) => {
                        if i + 1 < tm {
                            ahead = Some(load_a(b, i + 1));
                        }
                        cur
                    }
                    None => load_a(b, i),
                };
                if sca_loaded.is_some() {
                    sa_even = sca_loaded;
                }
                let sca = if cfg.scale_row1 { sa_even } else { sca_loaded };
                let ar1 = cfg.scale_row1 && (i & 1) != 0;
                for j in 0..tn {
                    let acc = self.acc[(i * tn + j) as usize];
                    let sbi = if cfg.scale_row1 { (j / 2) as usize } else { j as usize };
                    let br1 = cfg.scale_row1 && (j & 1) != 0;
                    let d = match sca {
                        Some(sa) if cfg.etdm => b.wmma_scaled_ex(cfg.issue_kind(), fb[j as usize], fa, Some(Opnd::Var(acc)), Opnd::Val(scb[sbi]), Opnd::Val(sa), br1, ar1, 0, 0),
                        Some(sa) => b.wmma_scaled_ex(kind, fa, fb[j as usize], Some(Opnd::Var(acc)), Opnd::Val(sa), Opnd::Val(scb[sbi]), ar1, br1, 0, 0),
                        None => b.wmma(kind, fa, fb[j as usize], Some(Opnd::Var(acc))),
                    };
                    b.set_var(acc, Opnd::Val(d));
                }
            }
        }
    }
}

impl MxGemmBody {
    fn db_load_a(&self, b: &mut FnBuilder, slot: &SlotIdx, i: i32) -> (ValueId, Option<ValueId>) {
        let cfg = self.cfg;
        let kind = cfg.kind.wmma();
        let ac = kind.a_dwords() as i32 / 4;
        let apitch = cfg.a_pitch();
        let sb_ = cfg.kind.s_bytes();
        let ra = self.a.at(slot);
        let ab_s = self.slot_base(slot, 0);
        let pa: Vec<Opnd> = ra.read(b, |b| {
            (0..ac)
                .map(|c| {
                    let off = i * 16 * apitch + 32 * c;
                    let addr = match ab_s {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(ra.base() + ev(self.abase) + off),
                    };
                    Opnd::Val(b.load_lds_b128(addr))
                })
                .collect()
        });
        let fa = b.frag_cat(&pa);
        let sca = if !cfg.scale_row1 || i % 2 == 0 {
            let rsa = self.sa.as_ref().expect("sa").at(slot);
            let sab = self.sabase.expect("sabase");
            let sab_s = self.slot_base(slot, 2);
            let off = i * 16 * sb_;
            Some(rsa.read(b, |b| {
                let addr = match sab_s {
                    Some(bv) => b.bind_i32(ev(bv) + off),
                    None => b.bind_i32(rsa.base() + ev(sab) + off),
                };
                b.load_lds_b32(addr)
            }))
        } else {
            None
        };
        (fa, sca)
    }

    fn db_load_b(&self, b: &mut FnBuilder, slot: &SlotIdx, j: i32) -> (ValueId, Option<ValueId>) {
        let cfg = self.cfg;
        let kind = cfg.kind.wmma();
        let bc = kind.b_dwords() as i32 / 4;
        let bpitch = cfg.b_pitch();
        let sb_ = cfg.kind.s_bytes();
        let up = self.b_up;
        let boff = match up {
            Some((j0, ob, _)) if j >= j0 => (j - j0) * 16 * bpitch + ob,
            _ => j * 16 * bpitch,
        };
        let soff = match up {
            Some((j0, _, os)) if j >= j0 => (j - j0) * 16 * sb_ + os,
            _ => j * 16 * sb_,
        };
        let rb = self.b.at(slot);
        let bb_s = self.slot_base(slot, 1);
        let pb: Vec<Opnd> = rb.read(b, |b| {
            (0..bc)
                .map(|c| {
                    let off = boff + if cfg.bpre { 512 * c } else { 32 * c };
                    let addr = match bb_s {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(rb.base() + ev(self.bbase) + off),
                    };
                    Opnd::Val(b.load_lds_b128(addr))
                })
                .collect()
        });
        let fb = b.frag_cat(&pb);
        let scb = if !cfg.scale_row1 || j % 2 == 0 {
            let rsb = self.sb.as_ref().expect("sb").at(slot);
            let sbb = self.sbbase.expect("sbbase");
            let sbb_s = self.slot_base(slot, 3);
            Some(rsb.read(b, |b| {
                let addr = match sbb_s {
                    Some(bv) => b.bind_i32(ev(bv) + soff),
                    None => b.bind_i32(rsb.base() + ev(sbb) + soff),
                };
                b.load_lds_b32(addr)
            }))
        } else {
            None
        };
        (fb, scb)
    }

    fn window_db(&mut self, b: &mut FnBuilder, t: &TileIt) {
        let cfg = self.cfg;
        let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
        let kind = cfg.issue_kind();
        let (v_fa0, v_sa0, v_fb0, v_sb0) = (self.db.vars[0], self.db.vars[1], self.db.vars[2], self.db.vars[3]);
        let emit_mma = |b: &mut FnBuilder, acc: VarId, fa: Opnd, sa: Opnd, fb: Opnd, sb: Opnd, ar1: bool, br1: bool| {
            let d = if cfg.etdm { b.wmma_scaled_ex(kind, fb, fa, Some(Opnd::Var(acc)), sb, sa, br1, ar1, 0, 0) } else { b.wmma_scaled_ex(kind, fa, fb, Some(Opnd::Var(acc)), sa, sb, ar1, br1, 0, 0) };
            b.set_var(acc, Opnd::Val(d));
        };
        // i = 0, j = 0: immediate WMMA from carried seeds; behind it issue B[1..tn] and A[1]
        emit_mma(b, self.acc[0], Opnd::Var(v_fa0), Opnd::Var(v_sa0), Opnd::Var(v_fb0), Opnd::Var(v_sb0), false, false);
        let mut fb_rest: Vec<ValueId> = Vec::with_capacity((tn - 1) as usize);
        let mut sb_all: Vec<Opnd> = Vec::with_capacity(tn as usize);
        sb_all.push(Opnd::Var(v_sb0));
        let mut sb_even = Opnd::Var(v_sb0);
        for j in 1..tn {
            let (fbj, sbj) = self.db_load_b(b, &t.cur, j);
            fb_rest.push(fbj);
            if let Some(sv) = sbj {
                sb_even = Opnd::Val(sv);
            }
            sb_all.push(sb_even);
        }
        let (mut fa_cur, mut sa_cur_opt) = self.db_load_a(b, &t.cur, 1);
        for j in 1..tn {
            let br1 = cfg.scale_row1 && (j & 1) != 0;
            emit_mma(b, self.acc[j as usize], Opnd::Var(v_fa0), Opnd::Var(v_sa0), Opnd::Val(fb_rest[(j - 1) as usize]), sb_all[j as usize], false, br1);
        }
        let (mut fa_nxt, mut sa_nxt_opt) = self.db_load_a(b, &t.cur, 2);
        let mut sa_even = Opnd::Var(v_sa0);
        for i in 1..tm - 2 {
            if let Some(sv) = sa_cur_opt {
                sa_even = Opnd::Val(sv);
            }
            let ar1 = cfg.scale_row1 && (i & 1) != 0;
            for j in 0..tn {
                let fb_op = if j == 0 { Opnd::Var(v_fb0) } else { Opnd::Val(fb_rest[(j - 1) as usize]) };
                let br1 = cfg.scale_row1 && (j & 1) != 0;
                emit_mma(b, self.acc[(i * tn + j) as usize], Opnd::Val(fa_cur), sa_even, fb_op, sb_all[j as usize], ar1, br1);
            }
            let (fa2, sa2) = self.db_load_a(b, &t.cur, i + 2);
            (fa_cur, sa_cur_opt) = (fa_nxt, sa_nxt_opt);
            (fa_nxt, sa_nxt_opt) = (fa2, sa2);
        }
        // i = tm - 2: all `t.cur` LDS reads are issued (`fa_nxt` already holds `tm - 1`); signal split barrier, then hide it behind row `tm - 2`
        if t.staged {
            let per_stage = if cfg.coop { 1 } else if cfg.kind.scaled() { 4 } else { 2 };
            b.wait_tensor(per_stage * (self.depth - 2));
            b.wait_lds(0);
            b.barrier_signal(-1);
        }
        let i_m2 = tm - 2;
        if let Some(sv) = sa_cur_opt {
            sa_even = Opnd::Val(sv);
        }
        let ar1_m2 = cfg.scale_row1 && (i_m2 & 1) != 0;
        for j in 0..tn {
            let fb_op = if j == 0 { Opnd::Var(v_fb0) } else { Opnd::Val(fb_rest[(j - 1) as usize]) };
            let br1 = cfg.scale_row1 && (j & 1) != 0;
            emit_mma(b, self.acc[(i_m2 * tn + j) as usize], Opnd::Val(fa_cur), sa_even, fb_op, sb_all[j as usize], ar1_m2, br1);
        }
        // i = tm - 1: wait for split barrier, prefetch `(A'[0], SA'[0])` (`v_fa0/v_sa0` dead), emit `(tm - 1, 0)` (last consumer of `v_fb0/v_sb0`), prefetch `(B'[0], SB'[0])`, emit `(tm - 1, 1..tn)`
        let i_m1 = tm - 1;
        if let Some(sv) = sa_nxt_opt {
            sa_even = Opnd::Val(sv);
        }
        let ar1_m1 = cfg.scale_row1 && (i_m1 & 1) != 0;
        if t.staged {
            b.barrier_wait(-1);
            let (fa0_n, sa0_n) = self.db_load_a(b, &t.next, 0);
            emit_mma(b, self.acc[(i_m1 * tn) as usize], Opnd::Val(fa_nxt), sa_even, Opnd::Var(v_fb0), sb_all[0], ar1_m1, false);
            let (fb0_n, sb0_n) = self.db_load_b(b, &t.next, 0);
            for j in 1..tn {
                let br1 = cfg.scale_row1 && (j & 1) != 0;
                emit_mma(b, self.acc[(i_m1 * tn + j) as usize], Opnd::Val(fa_nxt), sa_even, Opnd::Val(fb_rest[(j - 1) as usize]), sb_all[j as usize], ar1_m1, br1);
            }
            b.set_var(v_fa0, Opnd::Val(fa0_n));
            b.set_var(v_sa0, Opnd::Val(sa0_n.expect("sa0_n")));
            b.set_var(v_fb0, Opnd::Val(fb0_n));
            b.set_var(v_sb0, Opnd::Val(sb0_n.expect("sb0_n")));
        } else {
            for j in 0..tn {
                let fb_op = if j == 0 { Opnd::Var(v_fb0) } else { Opnd::Val(fb_rest[(j - 1) as usize]) };
                let br1 = cfg.scale_row1 && (j & 1) != 0;
                emit_mma(b, self.acc[(i_m1 * tn + j) as usize], Opnd::Val(fa_nxt), sa_even, fb_op, sb_all[j as usize], ar1_m1, br1);
            }
        }
    }

    fn rs_load_a32(&self, b: &mut FnBuilder, slot: &SlotIdx, p: i32) -> (ValueId, ValueId) {
        let cfg = self.cfg;
        let ac = cfg.kind.wmma().a_dwords() as i32 / 4;
        let apitch = cfg.a_pitch();
        let sb_ = cfg.kind.s_bytes();
        let ra = self.a.at(slot);
        let ab_s = self.slot_base(slot, 0);
        let pa: Vec<Opnd> = ra.read(b, |b| {
            let mut v = Vec::with_capacity(4);
            for sub in 0..2 {
                let row = 2 * p + sub;
                for c in 0..ac {
                    let off = row * 16 * apitch + 32 * c;
                    let addr = match ab_s {
                        Some(bv) => b.bind_i32(ev(bv) + off),
                        None => b.bind_i32(ra.base() + ev(self.abase) + off),
                    };
                    v.push(Opnd::Val(b.load_lds_b128(addr)));
                }
            }
            v
        });
        let fa32 = b.frag_cat(&pa);
        let rsa = self.sa.as_ref().expect("sa").at(slot);
        let sab = self.sabase.expect("sabase");
        let sab_s = self.slot_base(slot, 2);
        let off = (2 * p) * 16 * sb_;
        let sap = rsa.read(b, |b| {
            let addr = match sab_s {
                Some(bv) => b.bind_i32(ev(bv) + off),
                None => b.bind_i32(rsa.base() + ev(sab) + off),
            };
            b.load_lds_b32(addr)
        });
        (fa32, sap)
    }

    fn window_rs(&mut self, b: &mut FnBuilder, t: &TileIt) {
        let cfg = self.cfg;
        let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
        let na = (if cfg.f4_32x16 { tm / 2 } else { tm }) as usize;
        let nsa = (if cfg.scale_row1 { tm / 2 } else { tm }) as usize;
        let tn_u = tn as usize;
        let nsb = (if cfg.scale_row1 { tn / 2 } else { tn }) as usize;
        let fa_vars = self.db.vars[0..na].to_vec();
        let sa_vars = self.db.vars[na..na + nsa].to_vec();
        let fb_vars = self.db.vars[na + nsa..na + nsa + tn_u].to_vec();
        let sb_vars = self.db.vars[na + nsa + tn_u..na + nsa + tn_u + nsb].to_vec();
        let kind = if cfg.f4_32x16 { WmmaKind::ScaleF4_32x16x128 } else { cfg.issue_kind() };
        let mut fa_nxt: Vec<ValueId> = Vec::with_capacity(na);
        let mut sa_nxt: Vec<ValueId> = Vec::with_capacity(nsa);
        let mut fb_nxt: Vec<ValueId> = Vec::with_capacity(tn_u);
        let mut sb_nxt: Vec<ValueId> = Vec::with_capacity(nsb);
        for r in 0..na {
            let sai = if cfg.f4_32x16 { r } else if cfg.scale_row1 { r / 2 } else { r };
            let ar1 = !cfg.f4_32x16 && cfg.scale_row1 && (r & 1) != 0;
            for j in 0..tn_u {
                let sbi = if cfg.scale_row1 { j / 2 } else { j };
                let br1 = cfg.scale_row1 && (j & 1) != 0;
                let acc = self.acc[r * tn_u + j];
                let d = b.wmma_scaled_ex(kind, Opnd::Var(fa_vars[r]), Opnd::Var(fb_vars[j]), Some(Opnd::Var(acc)), Opnd::Var(sa_vars[sai]), Opnd::Var(sb_vars[sbi]), ar1, br1, 0, 0);
                b.set_var(acc, Opnd::Val(d));
                if t.staged && r + 1 == na {
                    let (fbn, sbn) = self.db_load_b(b, &t.next, j as i32);
                    fb_nxt.push(fbn);
                    if let Some(sv) = sbn {
                        sb_nxt.push(sv);
                    }
                }
            }
            if t.staged {
                if cfg.f4_32x16 {
                    let (fan, san) = self.rs_load_a32(b, &t.next, r as i32);
                    fa_nxt.push(fan);
                    sa_nxt.push(san);
                } else {
                    let (fan, san) = self.db_load_a(b, &t.next, r as i32);
                    fa_nxt.push(fan);
                    if let Some(sv) = san {
                        sa_nxt.push(sv);
                    }
                }
            }
        }
        if t.staged {
            for (v, x) in fa_vars.into_iter().zip(fa_nxt) {
                b.set_var(v, Opnd::Val(x));
            }
            for (v, x) in sa_vars.into_iter().zip(sa_nxt) {
                b.set_var(v, Opnd::Val(x));
            }
            for (v, x) in fb_vars.into_iter().zip(fb_nxt) {
                b.set_var(v, Opnd::Val(x));
            }
            for (v, x) in sb_vars.into_iter().zip(sb_nxt) {
                b.set_var(v, Opnd::Val(x));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ stage hand-over tables

pub fn table_acc(cfg: &MxGemmCfg) -> Vec<i64> {
    let (tm, tn) = (cfg.tile.tm() as i64, cfg.tile.tn() as i64);
    let threads = cfg.tile.threads() as i64;
    let mut t = Vec::with_capacity((threads * tm * tn) as usize);
    for v in 0..tm * tn {
        let (i, j) = (v / tn, v % tn);
        for th in 0..threads {
            let (w, l) = (th / 32, th % 32);
            let (wi, wj) = (w / cfg.tile.wn as i64, w % cfg.tile.wn as i64);
            let row = wi * 16 * tm + i * 16 + 8 * (l / 16);
            let col = wj * 16 * tn + j * 16 + l % 16;
            t.push(row * cfg.tile.bn as i64 + col);
        }
    }
    t
}

pub fn table_rows(cfg: &MxGemmCfg, vals: usize) -> Vec<i64> {
    let (tm, tn) = (cfg.tile.tm() as i64, cfg.tile.tn() as i64);
    let threads = cfg.tile.threads() as i64;
    let steps = tm * tn;
    let rpp = 16 / tn;
    let mut t = Vec::with_capacity((threads * steps) as usize * vals);
    for v in 0..steps as usize * vals {
        let (st, k) = ((v / vals) as i64, (v % vals) as i64);
        let (i, p) = (st / tn, st % tn);
        for th in 0..threads {
            let (w, l) = (th / 32, th % 32);
            let (wi, wj) = (w / cfg.tile.wn as i64, w % cfg.tile.wn as i64);
            let row = wi * 16 * tm + i * 16 + p * rpp + l / (2 * tn);
            let col = wj * 16 * tn + (l % (2 * tn)) * 8 + k * 8 / vals as i64;
            t.push(row * cfg.tile.bn as i64 + col);
        }
    }
    t
}

pub fn sval(name: &str, values: Vec<ValueId>, bits: u32, table: Vec<i64>) -> StageVal {
    StageVal { name: name.into(), values, table, elem_bits: bits, storage: "vgpr".into(), layout: String::new() }
}

/// The boundary contract of a stage: `live_in` when the stage is emitted sequentially (`seq`, GV-STAGE checks the hand-overs), empty when its units are `compose`d into a phase.
pub fn contract(seq: bool, live_in: Vec<StageVal>) -> StageContract {
    StageContract { live_in: if seq { live_in } else { Vec::new() }, barrier_phase: StageContract::ANY_PHASE, roles: vec!["all".to_string()], ..Default::default() }
}

// ------------------------------------------------------------------------------------------------------------------------------ main loop stage

/// The mainloop stage (`Prim::A`, `mma.tdm_mx_tile`): the pipeline over the K slots of the workgroup's (split's) range around `body`; it hands the accumulators over as `acc`
/// (one `Frag8` per 16 x 16 block, i-major).
pub fn mainloop_stage(b: &mut FnBuilder, mut body: MxGemmBody, pipe: Pipeline) -> (StageInst<'static>, StageVal) {
    let cfg = body.cfg;
    let atom_mn = if cfg.f4_32x16 { WmmaKind::ScaleF4_32x16x128.mnemonic() } else { cfg.kind.wmma().mnemonic() };
    let mut u = Units::new();
    let (_, accs) = u.capture(b, "mainloop", |b| {
        if cfg.slots == 2 && cfg.batch && !cfg.q4 && !cfg.db && !cfg.rs && !cfg.carry {
            let st_decls = body.loop_state(b);
            let acc_vars = b.declare_vars(&st_decls);
            body.bind_state(&acc_vars);
            body.set_ring_depth(2);
            let per_stage = if cfg.coop { 1u8 } else if cfg.kind.scaled() { 4u8 } else { 2u8 };
            let n_u = pipe.nkv;
            let s0 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
            body.stage(b, Role::All, &amdgpu_dsl::I32::c(0), &s0);
            let only_one = b.cmp(amdgpu_dsl::CmpPred::Eq, amdgpu_dsl::CmpTy::I32, n_u, Opnd::I32(1));
            b.begin_if(only_one);
            {
                b.wait_tensor(0);
                b.barrier();
                let t0 = TileIt {
                    it: Opnd::I32(0),
                    cur: s0,
                    next: SlotIdx::new(Opnd::I32(1), Opnd::I32(1)),
                    n2: None,
                    masked: false,
                    staged: false,
                    tile_rows: pipe.tile_rows,
                };
                body.window(b, Role::All, &t0);
            }
            b.else_();
            {
                let lg = pipe.tile_rows.trailing_zeros() as i32;
                let s1 = SlotIdx::new(Opnd::I32(1), Opnd::I32(1));
                let key1 = b.let_i32((ev(n_u) - 1).min(1).max(0) << lg);
                body.stage(b, Role::All, &key1, &s1);
                b.wait_tensor(per_stage);
                b.barrier();

                let z0 = b.c_i32(0);
                let lv = b.begin_loop(&[(DType::I32, Opnd::Val(z0)), (DType::I32, Opnd::Val(z0))]);
                let (it, cur_s) = (lv[0], lv[1]);
                b.assume_trusted(it, Ext::c(0), pipe.nkv_bound.clone(), "2-slot parallel BMM tile counter");
                b.assume(Opnd::Var(cur_s), Ext::c(0), Ext::c(1));
                let nm2_v = b.bind_i32(ev(n_u) - 2);
                let nm2_u = b.read_first_lane(nm2_v);
                let stop = b.bind_cond(!amdgpu_dsl::varx(it).lt(ev(nm2_u)));
                b.break_if(stop);

                let nxt_s = b.bind_i32(amdgpu_dsl::varx(cur_s).lt(1).select_i32(amdgpu_dsl::varx(cur_s) + 1, 0));
                let it_p1 = b.bind_i32(amdgpu_dsl::varx(it) + 1);
                let t_cur = TileIt {
                    it: Opnd::Var(it),
                    cur: SlotIdx::new(Opnd::Var(cur_s), Opnd::Var(it)),
                    next: SlotIdx::new(Opnd::Val(nxt_s), Opnd::Val(it_p1)),
                    n2: None,
                    masked: false,
                    staged: false,
                    tile_rows: pipe.tile_rows,
                };
                body.window(b, Role::All, &t_cur);
                b.wait_lds(0);
                b.barrier();

                let it_p2 = b.bind_i32(amdgpu_dsl::varx(it) + 2);
                let key2 = b.let_i32(ev(it_p2).min(ev(n_u) - 1).max(0) << lg);
                let s_re = SlotIdx::new(Opnd::Var(cur_s), Opnd::Val(it_p2));
                body.stage(b, Role::All, &key2, &s_re);
                b.wait_tensor(per_stage);
                b.barrier();

                b.set_var(cur_s, Opnd::Val(nxt_s));
                b.set_var(it, Opnd::Val(it_p1));
                b.end_loop();

                let nxt_pen = b.bind_i32(amdgpu_dsl::varx(cur_s).lt(1).select_i32(amdgpu_dsl::varx(cur_s) + 1, 0));
                let it_pen1 = b.bind_i32(amdgpu_dsl::varx(it) + 1);
                let t_pen = TileIt {
                    it: Opnd::Var(it),
                    cur: SlotIdx::new(Opnd::Var(cur_s), Opnd::Var(it)),
                    next: SlotIdx::new(Opnd::Val(nxt_pen), Opnd::Val(it_pen1)),
                    n2: None,
                    masked: false,
                    staged: false,
                    tile_rows: pipe.tile_rows,
                };
                body.window(b, Role::All, &t_pen);
                b.wait_lds(0);
                b.wait_tensor(0);
                b.barrier();

                let t_last = TileIt {
                    it: Opnd::Val(it_pen1),
                    cur: SlotIdx::new(Opnd::Val(nxt_pen), Opnd::Val(it_pen1)),
                    next: SlotIdx::new(Opnd::Var(cur_s), Opnd::Var(it)),
                    n2: None,
                    masked: false,
                    staged: false,
                    tile_rows: pipe.tile_rows,
                };
                body.window(b, Role::All, &t_last);
            }
            b.end_if();
        } else {
            pipe.run(b, Role::All, &mut body);
        }
        if cfg.f4_32x16 {
            let (np, tn) = ((cfg.tile.tm() / 2) as usize, cfg.tile.tn() as usize);
            let mut out = Vec::with_capacity(2 * np * tn);
            for p in 0..np {
                for j in 0..tn {
                    out.push(b.frag_slice(Opnd::Var(body.acc[p * tn + j]), 0, 8));
                }
                for j in 0..tn {
                    out.push(b.frag_slice(Opnd::Var(body.acc[p * tn + j]), 8, 8));
                }
            }
            out
        } else {
            // the loop variables as values (a stage hands over values): a whole-fragment slice of each accumulator
            body.acc.iter().map(|&v| b.frag_slice(Opnd::Var(v), 0, 8)).collect::<Vec<ValueId>>()
        }
    });
    let sv = sval("acc", accs, 256, table_acc(&cfg));
    let inst = StageInst::new("mma.tdm_mx_tile", Prim::A, "gemm.mainloop", contract(true, Vec::new()), u)
        .param("atom", atom_mn)
        .param("tile", cfg.tile.name())
        .param("slots", cfg.slots)
        .param("producer", "move.tdm_mx_ring")
        .param("split_k", cfg.split_k)
        .handover({
            let sv = sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
    (inst, sv)
}

// ------------------------------------------------------------------------------------------------------------------------------ epilogue stages

/// The gathered rows: 8 f32 per wave step (`vals[8 st + k]`), the lane's row chunk of step `st = i tn + p`.
#[derive(Clone, Debug)]
pub struct GemmRows {
    pub vals: Vec<ValueId>,
    pub sv: StageVal,
}

/// The per-lane coordinates of the gathered rows (kernel glue: computed before the stages).
#[derive(Clone, Copy, Debug)]
pub struct EpiLanes {
    pub lane: ValueId,
    /// the output row of step (0, 0) of this lane / its first column
    pub row0: ValueId,
    pub col0: ValueId,
}

/// The row offset of step `st` from `EpiLanes::row0`.
pub fn row_delta(cfg: &MxGemmCfg, st: usize) -> i32 {
    let tn = cfg.tile.tn();
    let (i, p) = (st as i32 / tn, st as i32 % tn);
    i * 16 + p * (16 / tn)
}

pub fn row_of(b: &mut FnBuilder, lanes: &EpiLanes, cfg: &MxGemmCfg, st: usize) -> ValueId {
    let d = row_delta(cfg, st);
    if d == 0 {
        lanes.row0
    } else {
        b.bind_i32(ev(lanes.row0) + d)
    }
}

/// `epi_gather_stage` (E): the accumulators of each block row through the wave's LDS scratch (a private region over the dead operand rings): the lane stores its column of each
/// block (8 dword stores), then reads back a row-contiguous chunk of 8 columns per step (two 16-byte reads). Output: `tm tn` steps of 8 f32 (step `i tn + p`: the row
/// `row0 + 16 i + (16 / tn) p + l / (2 tn)`, the columns `col0 + 8 (l % (2 tn))` ..); the quads of 4 consecutive lanes hold one 32-column MX block.
pub fn epi_gather_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, scratch: &Shared, wid: ValueId, lane_m: ValueId, lane_g: ValueId, lane: ValueId, acc: &StageVal) -> (StageInst<'static>, GemmRows) {
    let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
    let rs = cfg.scratch_pitch();
    let mut u = Units::new();
    let (_, (rd_off, wr_off)) = u.capture(b, "gather.setup", |b| {
        let wbase = b.bind_i32(scratch.mine(wid).base());
        let lg2tn = lg2(2 * tn);
        let rr = b.bind_i32(ev(lane).lshr(lg2tn));
        let c8 = b.bind_i32(ev(lane) & (2 * tn - 1));
        let rd = b.bind_i32(ev(wbase) + ev(rr) * rs + ev(c8) * 32);
        // the lane's column of a block in the write phase: wbase + 4 m + 8 g rows
        let wr = b.bind_i32(ev(wbase) + ev(lane_m) * 4 + ev(lane_g) * (8 * rs));
        (rd, wr)
    });
    let mut vals: Vec<ValueId> = Vec::with_capacity((8 * tm * tn) as usize);
    for i in 0..tm {
        u.capture(b, format!("gather.write.{i}"), |b| {
            scratch.mine(wid).write(b, i, |b| {
                for j in 0..tn {
                    let a = acc.values[(i * tn + j) as usize];
                    for r in 0..8 {
                        let x = b.frag_slice(Opnd::Val(a), r as u8, 1);
                        let addr = b.bind_i32(ev(wr_off) + j * 64 + r * rs);
                        b.store_lds_b32(addr, x);
                    }
                }
            });
            b.wait_lds(0);
        });
        let (_, rows) = u.capture(b, format!("gather.read.{i}"), |b| {
            let rows: Vec<ValueId> = scratch.mine(wid).read_back(b, i, |b| {
                let mut out = Vec::new();
                for p in 0..tn {
                    let a0 = b.bind_i32(ev(rd_off) + p * (16 / tn) * rs);
                    let lo = b.load_lds_b128(a0);
                    let a1 = b.bind_i32(ev(a0) + 16);
                    let hi = b.load_lds_b128(a1);
                    for f in [lo, hi] {
                        for d in 0..4u8 {
                            let x = b.frag_slice(Opnd::Val(f), d, 1);
                            out.push(b.bitcast_f32(x));
                        }
                    }
                }
                out
            });
            b.wait_lds(0);
            rows
        });
        vals.extend(rows);
    }
    let sv = sval("rows", vals.clone(), 32, table_rows(cfg, 8));
    let inst = StageInst::new("map.tdm_mx_gather", Prim::E, "gemm.gather", contract(true, vec![acc.clone()]), u).param("scratch", scratch.name.clone()).handover({
        let sv = sv.clone();
        move |_b| (vec![sv.clone()], Vec::new())
    });
    (inst, GemmRows { vals, sv })
}

/// `epi_gather_store_bf16_stage` (M): the gather of [`epi_gather_stage`] fused with [`store_bf16_stage`] per block row, for the plain bf16 epilogue (`G1250GemmEpi::Bf16`). Block row `i` of the accumulators
/// goes through the wave's LDS scratch, its `tn` steps of 8 f32 (not the `tm tn` steps of the whole tile) are read back, packed to bf16 and stored before row `i + 1` is written: at most `8 tn` gathered f32
/// are live next to the accumulators that are still to be written, instead of all `8 tm tn` (on `256x256` over 8 waves 256 more VGPRs on top of the 256 accumulator VGPRs: the 512-VGPR budget and the
/// LDS spill of the 16-wave tile). The per-row protocol (write generation `i`, `wait_lds`, read back, `wait_lds`) and the lane / row mapping are those of the two stages; `out`: a descriptor over `M x N` bf16
/// (rows past `M` are dropped).
#[allow(clippy::too_many_arguments)]
pub fn epi_gather_store_bf16_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, scratch: &Shared, wid: ValueId, lane_m: ValueId, lane_g: ValueId, lanes: &EpiLanes, n: ValueId, out: ValueId, acc: &StageVal, seq: bool) -> StageInst<'static> {
    epi_gather_store_bf16_stage_c(b, cfg, scratch, wid, lane_m, lane_g, lanes, n, out, acc, seq, CachePolicy::NONE)
}

#[allow(clippy::too_many_arguments)]
pub fn epi_gather_store_bf16_stage_c(b: &mut FnBuilder, cfg: &MxGemmCfg, scratch: &Shared, wid: ValueId, lane_m: ValueId, lane_g: ValueId, lanes: &EpiLanes, n: ValueId, out: ValueId, acc: &StageVal, seq: bool, pol: CachePolicy) -> StageInst<'static> {
    let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
    let rs = cfg.scratch_pitch();
    let lane = lanes.lane;
    let mut u = Units::new();
    let (_, (rd_off, wr_off, boff, nb2)) = u.capture(b, "gather.store.setup", |b| {
        let wbase = b.bind_i32(scratch.mine(wid).base());
        let lg2tn = lg2(2 * tn);
        let rr = b.bind_i32(ev(lane).lshr(lg2tn));
        let c8 = b.bind_i32(ev(lane) & (2 * tn - 1));
        let rd = b.bind_i32(ev(wbase) + ev(rr) * rs + ev(c8) * 32);
        // the lane's column of a block in the write phase: wbase + 4 m + 8 g rows
        let wr = b.bind_i32(ev(wbase) + ev(lane_m) * 4 + ev(lane_g) * (8 * rs));
        (rd, wr, b.bind_i32(ev(lanes.col0) << 1), b.bind_i32(ev(n) << 1))
    });
    for i in 0..tm {
        u.capture(b, format!("gather.write.{i}"), |b| {
            scratch.mine(wid).write(b, i, |b| {
                for j in 0..tn {
                    let a = acc.values[(i * tn + j) as usize];
                    for r in 0..8 {
                        let x = b.frag_slice(Opnd::Val(a), r as u8, 1);
                        let addr = b.bind_i32(ev(wr_off) + j * 64 + r * rs);
                        b.store_lds_b32(addr, x);
                    }
                }
            });
            b.wait_lds(0);
        });
        let (_, rows) = u.capture(b, format!("gather.read.{i}"), |b| {
            let rows: Vec<ValueId> = scratch.mine(wid).read_back(b, i, |b| {
                let mut out = Vec::new();
                for p in 0..tn {
                    let a0 = b.bind_i32(ev(rd_off) + p * (16 / tn) * rs);
                    let lo = b.load_lds_b128(a0);
                    let a1 = b.bind_i32(ev(a0) + 16);
                    let hi = b.load_lds_b128(a1);
                    for f in [lo, hi] {
                        for d in 0..4u8 {
                            let x = b.frag_slice(Opnd::Val(f), d, 1);
                            out.push(b.bitcast_f32(x));
                        }
                    }
                }
                out
            });
            b.wait_lds(0);
            rows
        });
        for p in 0..tn as usize {
            let st = (i * tn) as usize + p;
            u.capture(b, format!("store.bf16.{st}"), |b| {
                let f = pack_bf16x8(b, &rows[8 * p..8 * p + 8]);
                let row = row_of(b, lanes, cfg, st);
                let off = b.bind_i32(ev(row) * ev(nb2) + ev(boff));
                b.buffer_store_c(out, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, pol);
            });
        }
    }
    StageInst::new("move.tdm_mx_gather_store", Prim::M, "gemm.gather_store.bf16", contract(seq, vec![acc.clone()]), u).param("scratch", scratch.name.clone()).param("dtype", "bf16")
}

/// `epi_tdm_store_bf16_stage` (M, `MxGemmCfg::etdm`): the plain bf16 epilogue through the tensor data mover (the vendor `pad272` recipe). The accumulators are TRANSPOSED (the window took the operands swapped): the lane (`m = lane % 16`,
/// `h = lane / 16`) of block (`i`, `j`) holds output row `16 i + m`, columns `16 j + 8 h ..` + 8: eight values = ONE 16-byte `ds_store_b128` of packed bf16 (`v_cvt_pk_bf16_f32`) into the wave's staging region at the row
/// pitch `32 tn + 16` bytes (272 for `tn = 8`: the 16 rows of a block start on different 16-byte bank groups, no conflict). The wave tile is staged in chunks of 4 block rows (two for `tm = 8`), every chunk in its own region
/// over dead ring slots (`regions`), stored with ONE `tensor_store_from_lds` (tile dim 0 = the LDS pitch, tensor dim 0 = the `32 tn` data bytes: the 16 padding bytes of a row are clipped, the
/// host contract `M % BM == 0`: every row of a tile exists); the first chunk's store drains while the next is staged. `rbase` / `cbase`: the wave tile's first output row / column (wave-uniform values), `out`: the output pointer.
#[allow(clippy::too_many_arguments)]
pub fn epi_tdm_store_bf16_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, regions: &[Shared], wid: ValueId, lane_m: ValueId, lane_g: ValueId, rbase: ValueId, cbase: ValueId, m: ValueId, n: ValueId, out: ValueId, acc: &StageVal, seq: bool, overlap_tail_store: bool) -> StageInst<'static> {
    let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
    let (cb, nch, pitch) = (cfg.etdm_chunk_blocks(), cfg.etdm_chunks(), cfg.etdm_pitch());
    assert_eq!(regions.len() as i32, nch, "etdm: one staging region per chunk");
    let mut u = Units::new();
    let (_, (lane_off, nn2)) = u.capture(b, "tdm.store.setup", |b| (b.bind_i32(ev(lane_m) * pitch + (ev(lane_g) << 4)), b.bind_i32(ev(n) << 1)));
    for c in 0..nch {
        if overlap_tail_store && c > 0 {
            u.capture(b, format!("tdm.store.drain_prev.{c}"), |b| b.wait_tensor(0));
        }
        let reg = &regions[c as usize];
        let wbase = u.capture(b, format!("tdm.stage.{c}"), |b| {
            let wbase = b.bind_i32(reg.mine(wid).base());
            let l0 = b.bind_i32(ev(wbase) + ev(lane_off));
            reg.mine(wid).write(b, 0i32, |b| {
                for ii in 0..cb {
                    let i = c * cb + ii;
                    for j in 0..tn {
                        let a = acc.values[(i * tn + j) as usize];
                        let mut parts: Vec<Opnd> = Vec::new();
                        for q in 0..4u8 {
                            let x0 = b.frag_slice(Opnd::Val(a), 2 * q, 1);
                            let x1 = b.frag_slice(Opnd::Val(a), 2 * q + 1, 1);
                            let f0 = b.bitcast_f32(x0);
                            let f1 = b.bitcast_f32(x1);
                            parts.push(Opnd::Val(b.cvt_pk_bf16_f32(f0, f1)));
                        }
                        let v4 = b.frag_cat(&parts);
                        let addr = b.bind_i32(ev(l0) + (ii * 16 * pitch + 32 * j));
                        b.store_lds_b128(addr, v4);
                    }
                }
            });
            b.wait_lds(0);
            wbase
        }).1;
        u.capture(b, format!("tdm.store.{c}"), |b| {
            let r0 = b.bind_i32(ev(rbase) + c * cb * 16);
            let org = b.bind_i32((ev(r0) * ev(n) + ev(cbase)) << 1);
            let org_s = b.read_first_lane(org);
            let lw_s = b.read_first_lane(wbase);
            let nn2_s = b.read_first_lane(nn2);
            let tile = TensorTile { data_size: 1, tensor_dim: [Opnd::I32(32 * tn), Opnd::I32(cb * 16)], stride0: Opnd::Val(nn2_s), tile: [pitch as u16, (cb * 16) as u16], pad: None, wg_mask: 0 };
            let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(out), Opnd::Val(org_s), Opnd::Val(lw_s));
            let cp_st = TdmCpol { th: 1, scope: 0, nv: false };
            reg.mine(wid).read_back(b, 0i32, |b| b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, cp_st));
        });
    }
    if !overlap_tail_store {
        u.capture(b, "tdm.store.drain", |b| b.wait_tensor(0));
    }
    let _ = (tm, m);
    StageInst::new("move.tdm_mx_tdm_store", Prim::M, "gemm.tdm_store.bf16", contract(seq, vec![acc.clone()]), u).param("dtype", "bf16").param("pitch", pitch)
}

/// `bias_add_stage` (E): `y = x + bias[n] (+ res[m, n])` per step in f32. `bias`: a descriptor over `N` bf16; `res`: a descriptor over `M x N` bf16 (rows past `M` read zeros).
pub fn bias_add_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, x: &GemmRows, lanes: &EpiLanes, n: ValueId, bias: ValueId, res: Option<ValueId>, seq: bool) -> (StageInst<'static>, GemmRows) {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, (boff, nb2)) = u.capture(b, "bias.setup", |b| (b.bind_i32(ev(lanes.col0) << 1), b.bind_i32(ev(n) << 1)));
    let mut vals = Vec::with_capacity(8 * steps);
    // the columns of a lane do not depend on the step: ONE bias chunk load
    let (_, bf) = u.capture(b, "bias.load", |b| {
        let w = b.buffer_load_c(bias, Some(Opnd::Val(boff)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        bf16x8_to_f32(b, w)
    });
    for st in 0..steps {
        let (_, y) = u.capture(b, format!("bias.add.{st}"), |b| {
            let mut v: Vec<ValueId> = (0..8).map(|k| b.add_f32(x.vals[8 * st + k], bf[k])).collect();
            if let Some(r) = res {
                let row = row_of(b, lanes, cfg, st);
                let roff = b.bind_i32(ev(row) * ev(nb2) + ev(boff));
                let w = b.buffer_load_c(r, Some(Opnd::Val(roff)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
                let rf = bf16x8_to_f32(b, w);
                v = (0..8).map(|k| b.add_f32(v[k], rf[k])).collect();
            }
            v
        });
        vals.extend(y);
    }
    let sv = sval("y", vals.clone(), 32, table_rows(cfg, 8));
    let mut inst = StageInst::new("map.tdm_mx_bias_add", Prim::E, "gemm.bias_add", contract(seq, vec![x.sv.clone()]), u).param("residual", res.is_some());
    if seq {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, GemmRows { vals, sv })
}

/// `store_bf16_stage` (M): the rows packed to bf16, one 16-byte store per step; `out`: a descriptor over `M x N` bf16 (rows past `M` are dropped).
pub fn store_bf16_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, lanes: &EpiLanes, n: ValueId, out: ValueId, seq: bool) -> StageInst<'static> {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, (boff, nb2)) = u.capture(b, "store.bf16.setup", |b| (b.bind_i32(ev(lanes.col0) << 1), b.bind_i32(ev(n) << 1)));
    for st in 0..steps {
        u.capture(b, format!("store.bf16.{st}"), |b| {
            let f = pack_bf16x8(b, &y.vals[8 * st..8 * st + 8]);
            let row = row_of(b, lanes, cfg, st);
            let off = b.bind_i32(ev(row) * ev(nb2) + ev(boff));
            b.buffer_store_c(out, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, CachePolicy::NONE);
        });
    }
    StageInst::new("move.tdm_mx_store", Prim::M, "gemm.store.bf16", contract(seq, vec![y.sv.clone()]), u).param("dtype", "bf16")
}

/// `store_bf16_atomic_stage` (M): the split-K epilogue of the vendor ASM: the rows packed to bf16 pairs and ADDED into `C [M, N]` (bf16, zeroed by the host) with four `global_atomic_pk_add_bf16` per step (one
/// 4-byte atomic per packed pair; every split of a tile adds, the sum is in arrival order, each add rounds to bf16). Rows past `M` add zeros to the clamped row `M - 1` (the atomics are not range checked:
/// the row is `min(row, M - 1)`). `c`: the kernarg pointer of `C`, `m` / `m_off`: the kernarg value and offset of `M`. Host contract: `C` zero-initialised, `M N 2 < 2^31`.
#[allow(clippy::too_many_arguments)]
pub fn store_bf16_atomic_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, lanes: &EpiLanes, n: ValueId, m: ValueId, m_off: u32, c: ValueId, seq: bool) -> StageInst<'static> {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, (coff, nb2, mlast)) = u.capture(b, "store.atomic.setup", |b| (b.bind_i32(ev(lanes.col0) << 1), b.bind_i32(ev(n) << 1), b.bind_i32(ev(m) - 1)));
    for st in 0..steps {
        u.capture(b, format!("store.atomic.{st}"), |b| {
            let row = row_of(b, lanes, cfg, st);
            let ok = b.cmp(CmpPred::Lt, CmpTy::I32, row, m);
            let rowc = b.let_(Op::MinI32(Opnd::Val(row), Opnd::Val(mlast)));
            b.assume_trusted(rowc, Ext::c(0), Ext::ka(m_off) - Ext::c(1), "the row is min(row, M - 1): inside the M rows of C (the verifier does not relate a symbolic min)");
            let off = b.bind_i32(ev(rowc) * ev(nb2) + ev(coff));
            let p = b.ptr_add(c, off);
            let zero = b.c_f32(0.0);
            let v: Vec<ValueId> = (0..8).map(|k| fsel(b, ok, y.vals[8 * st + k], zero)).collect();
            for q in 0..4usize {
                let pair = b.cvt_pk_bf16_f32(v[2 * q], v[2 * q + 1]);
                b.atomic_global(AtomicOp::PkAddBf16, p, 4 * q as u32, pair, false);
            }
        });
    }
    StageInst::new("move.tdm_mx_store", Prim::M, "gemm.store.bf16_atomic", contract(seq, vec![y.sv.clone()]), u).param("dtype", "bf16").param("op", "global_atomic_pk_add_bf16")
}

/// `store_f32_stage` (M): the rows as f32, two 16-byte stores per step; `out`: a descriptor over one split's `M x N` f32.
pub fn store_f32_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, lanes: &EpiLanes, n: ValueId, out: ValueId, seq: bool) -> StageInst<'static> {
    store_f32_stage_c(b, cfg, y, lanes, n, out, seq, CachePolicy::NONE, None)
}

/// [`store_f32_stage`] with the cache policy of the stores and, for the fused split-K partials (device-coherent `sc1`), the generation `produce` (the split index) of the cross-workgroup region `ws` they publish.
#[allow(clippy::too_many_arguments)]
pub fn store_f32_stage_c(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, lanes: &EpiLanes, n: ValueId, out: ValueId, seq: bool, pol: CachePolicy, produce: Option<ValueId>) -> StageInst<'static> {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (_, (boff, nb4)) = u.capture(b, "store.f32.setup", |b| (b.bind_i32(ev(lanes.col0) << 2), b.bind_i32(ev(n) << 2)));
    for st in 0..steps {
        u.capture(b, format!("store.f32.{st}"), |b| {
            let row = row_of(b, lanes, cfg, st);
            let off = b.bind_i32(ev(row) * ev(nb4) + ev(boff));
            if let Some(z) = produce {
                b.buf_produce("ws", z);
            }
            for h in 0..2usize {
                let parts: Vec<Opnd> = (0..4).map(|k| Opnd::Val(b.bitcast_i32(y.vals[8 * st + 4 * h + k]))).collect();
                let f = b.frag_cat(&parts);
                b.buffer_store_c(out, Some(Opnd::Val(off)), 0i32, 16 * h as u32, f, MemTy::B128, false, pol);
            }
            if produce.is_some() {
                b.tile_end();
            }
        });
    }
    StageInst::new("move.tdm_mx_store", Prim::M, "gemm.store.f32", contract(seq, vec![y.sv.clone()]), u).param("dtype", "f32")
}

/// The quantized rows: per step the quantized dwords and the E8M0 byte of the lane's block.
#[derive(Clone, Debug)]
pub struct GemmMx {
    pub q: Vec<ValueId>,
    pub e: Vec<ValueId>,
    pub sv_q: StageVal,
    pub sv_e: StageVal,
}

/// `mx_quant_stage` (Q): the block-32 quantizer of `g1250_rows` (`block32_e8m0` + `v_cvt_scalef32_pk8_*`) on the quads of the gathered rows (a lane holds 8 consecutive
/// columns, the 4 lanes of a quad one 32-column block): no bf16 round trip.
pub fn mx_quant_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, y: &GemmRows, mx: MxCfg, seq: bool) -> (StageInst<'static>, GemmMx) {
    assert!(cfg.tile.tn() % 2 == 0, "MxQuant: an even number of 16-column blocks per wave (a 32-column block spans two)");
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let mut u = Units::new();
    let (mut q, mut e) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
    for st in 0..steps {
        let (_, (qi, ei)) = u.capture(b, format!("quant.{st}"), |b| {
            let y8 = &y.vals[8 * st..8 * st + 8];
            let (fwd, e8) = block32_e8m0(b, y8, mx.dtype, mx.mode);
            let qv = match mx.dtype {
                MxDtype::Fp8E4m3 => b.cvt_scale_pk8_fp8_f32(y8, fwd),
                MxDtype::Fp4E2m1 => b.cvt_scale_pk8_fp4_f32(y8, fwd),
            };
            (qv, e8)
        });
        q.push(qi);
        e.push(ei);
    }
    let qbits = (mx.q_bytes() * 8) as u32;
    let sv_q = sval("q", q.clone(), qbits, table_rows(cfg, 1));
    let sv_e = sval("e8m0", e.clone(), 32, table_rows(cfg, 1));
    let mut inst = StageInst::new("quant.mx_block32", Prim::Q, "gemm.quant", contract(seq, vec![y.sv.clone()]), u)
        .param("format", if mx.dtype == MxDtype::Fp4E2m1 { "mxfp4" } else { "mxfp8" })
        .param("mode", format!("{:?}", mx.mode))
        .param("layout", format!("{:?}", mx.layout))
        .param("input", "f32");
    if seq {
        let (a, c) = (sv_q.clone(), sv_e.clone());
        inst = inst.handover(move |_b| (vec![a.clone(), c.clone()], Vec::new()));
    }
    (inst, GemmMx { q, e, sv_q, sv_e })
}

/// `mx_store_stage` (M): the quantized rows (b64 FP8 / b32 FP4 per step) and the E8M0 bytes (one per quad, written by the quad leader) in the natural `[M, N / 32]` layout.
/// `qd` / `sd`: descriptors over the `M x N` (`M x N / 2`) data bytes and the `M x N / 32` scale bytes (rows past `M` are dropped).
pub fn mx_store_stage(b: &mut FnBuilder, cfg: &MxGemmCfg, mx: &GemmMx, lanes: &EpiLanes, n: ValueId, qd: ValueId, sd: ValueId, mxc: MxCfg, seq: bool) -> StageInst<'static> {
    let steps = (cfg.tile.tm() * cfg.tile.tn()) as usize;
    let fp4 = mxc.dtype == MxDtype::Fp4E2m1;
    let mut u = Units::new();
    let (_, (qcol, qrow, scol, srow, leader)) = u.capture(b, "store.mx.setup", |b| {
        let qcol = if fp4 { b.bind_i32(ev(lanes.col0).lshr(1)) } else { lanes.col0 };
        let qrow = if fp4 { b.bind_i32(ev(n).lshr(1)) } else { n };
        let scol = b.bind_i32(ev(lanes.col0).lshr(5));
        let srow = b.bind_i32(ev(n).lshr(5));
        let q3 = b.let_(Op::AndI32(Opnd::Val(lanes.lane), Opnd::I32(3)));
        (qcol, qrow, scol, srow, b.cmp(CmpPred::Eq, CmpTy::I32, q3, 0))
    });
    for st in 0..steps {
        u.capture(b, format!("store.mx.{st}"), |b| {
            let row = row_of(b, lanes, cfg, st);
            let off = b.bind_i32(ev(row) * ev(qrow) + ev(qcol));
            if fp4 {
                b.buffer_store_c(qd, Some(Opnd::Val(off)), 0i32, 0, mx.q[st], MemTy::B32, false, CachePolicy::NONE);
            } else {
                b.buffer_store_c(qd, Some(Opnd::Val(off)), 0i32, 0, mx.q[st], MemTy::B64, false, CachePolicy::NONE);
            }
            let so = if mxc.layout == ScaleLayout::KShuffled {
                // `[rows / 32][k_scales / 4][32 rows][4 B]` (the tile's rows are whole 32-row chunks: the host contract of `sshuf`)
                b.bind_i32(ev(row).lshr(5) * (ev(srow) << 5) + (ev(scol).lshr(2) << 7) + ((ev(row) & 31) << 2) + (ev(scol) & 3))
            } else {
                b.bind_i32(ev(row) * ev(srow) + ev(scol))
            };
            let so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(leader), a: Opnd::Val(so), b: Opnd::I32(OOB) });
            b.buffer_store_c(sd, Some(Opnd::Val(so)), 0i32, 0, mx.e[st], MemTy::U8, false, CachePolicy::NONE);
        });
    }
    StageInst::new("move.mx_store", Prim::M, "gemm.store.mx", contract(seq, vec![mx.sv_q.clone(), mx.sv_e.clone()]), u).param("layout", format!("{:?}", mxc.layout))
}

// ------------------------------------------------------------------------------------------------------------------------------ the kernel

/// Launch-range limits of a configuration (the products stay inside the 32-bit byte offsets of the descriptors): (max rows M, max K slots per row, max batches).
fn limits(cfg: &MxGemmCfg) -> (i64, i64, i64) {
    if cfg.batch {
        (2048, 32, 128)
    } else if cfg.split_k {
        // (split-K is the decode form: z * M * N * 4 stays inside 32 bits at S <= 16, N <= 16384)
        (256, 64, 16)
    } else {
        (16384, 256, 1)
    }
}

/// The values the fused split-K tail needs.
pub struct FusedCtx {
    pub pc: ValueId,
    pub po: ValueId,
    pub pcnt: ValueId,
    pub mm: ValueId,
    pub nn: ValueId,
    pub gx: ValueId,
    pub gy: ValueId,
    pub wid: ValueId,
    pub lane: ValueId,
    pub lanes: EpiLanes,
}

/// The fused split-K reduction (`MxGemmCfg::fused_splits`), per WAVE (the pattern of the `tdm_f4` split-K kernels): the wave's partial rows are stored (device-coherent), released, and the wave takes a ticket on its own
/// counter (one dword per (tile, wave); every lane adds 1, so the last of the `S` waves of a (tile, wave) sees `>= 32 S - 1`); the wave holding the last ticket acquires, resets the counter, reloads the SAME rows of
/// every split (the lane's two 16-byte chunks per step, all the loads of a step in flight), sums them in split order, rounds once to bf16 and stores the row chunks into `o` (rows past `M` fall past the descriptors).
pub fn splitk_fused_tail(b: &mut FnBuilder, cfg: &MxGemmCfg, cx: &FusedCtx) {
    let t = cfg.tile;
    let s = cfg.fused_splits as i32;
    let sc1 = CachePolicy { sc0: false, sc1: true, nt: false };
    let (mm, nn) = (cx.mm, cx.nn);
    let mn4 = b.bind_i32((ev(mm) * ev(nn)) << 2);
    let pbytes = b.bind_i32(ev(mn4) * s);
    let r_part = desc(b, cx.pc, pbytes);
    let o_bytes = b.bind_i32((ev(mm) * ev(nn)) << 1);
    let r_o = desc(b, cx.po, o_bytes);
    let gridx = b.bind_i32(ev(nn).lshr(lg2(t.bn)));
    let nw = t.waves();
    let co = b.bind_i32(((ev(cx.gy) * ev(gridx) + ev(cx.gx)) * nw + ev(cx.wid)) << 2);
    let gridy = b.bind_i32((ev(mm) + (t.bm - 1)).lshr(lg2(t.bm)));
    let cbytes = b.bind_i32((ev(gridx) * ev(gridy) * nw) << 2);
    let r_cnt = desc(b, cx.pcnt, cbytes);
    b.fence_release_lite();
    // ONE lane takes the wave's ticket (the other lanes' offsets are out of range: dropped, 0), every lane reads it back
    let lane0 = b.cmp(CmpPred::Eq, CmpTy::I32, cx.lane, 0);
    let voff = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(lane0), a: Opnd::Val(co), b: Opnd::I32(OOB) });
    let one = b.c_i32(1);
    let ticket = b.buffer_atomic_add_ret_dev(r_cnt, voff, 0i32, 0, one);
    let ticket = b.read_first_lane(ticket);
    let is_last = b.cmp(CmpPred::Eq, CmpTy::I32, ticket, s - 1);
    b.begin_if(Opnd::Val(is_last));
    b.fence_acquire_lite();
    let zr = b.c_i32(0);
    b.buffer_store_c(r_cnt, Some(Opnd::Val(voff)), 0i32, 0, zr, MemTy::B32, false, sc1);
    let steps = (t.tm() * t.tn()) as usize;
    let boff = b.bind_i32(ev(cx.lanes.col0) << 2);
    let nb4 = b.bind_i32(ev(nn) << 2);
    let boff2 = b.bind_i32(ev(cx.lanes.col0) << 1);
    let nb2 = b.bind_i32(ev(nn) << 1);
    for st in 0..steps {
        let row = row_of(b, &cx.lanes, cfg, st);
        let off = b.bind_i32(ev(row) * ev(nb4) + ev(boff));
        let mut sum: Vec<Option<ValueId>> = vec![None; 8];
        for z in 0..s {
            let oz = if z == 0 { off } else { b.bind_i32(ev(off) + ev(mn4) * z) };
            let zc = b.c_i32(z);
            b.buf_consume("ws", zc);
            let lo = b.buffer_load_c(r_part, Some(Opnd::Val(oz)), 0i32, 0, MemTy::B128, sc1);
            let hi = b.buffer_load_c(r_part, Some(Opnd::Val(oz)), 0i32, 16, MemTy::B128, sc1);
            b.tile_end();
            for (h, v) in [lo, hi].into_iter().enumerate() {
                for k in 0..4u8 {
                    let d = b.frag_slice(Opnd::Val(v), k, 1);
                    let f = b.bitcast_f32(d);
                    let idx = 4 * h + k as usize;
                    sum[idx] = Some(match sum[idx] {
                        None => f,
                        Some(a) => b.add_f32(a, f),
                    });
                }
            }
        }
        let sv: Vec<ValueId> = sum.into_iter().map(|x| x.expect("S >= 2")).collect();
        let f = pack_bf16x8(b, &sv);
        let o2 = b.bind_i32(ev(row) * ev(nb2) + ev(boff2));
        b.buffer_store_c(r_o, Some(Opnd::Val(o2)), 0i32, 0, f, MemTy::B128, false, CachePolicy::NONE);
    }
    b.end_if();
}

pub fn desc(b: &mut FnBuilder, ptr: ValueId, bytes: ValueId) -> ValueId {
    let v = b.read_first_lane(bytes);
    b.buffer_desc_dyn(ptr, v)
}

/// Fused gather + direct LSA xGMI `scope:SCOPE_SYS` BF16 store stage for MI450 (`gfx1250`) GEMM+Comm.
#[allow(clippy::too_many_arguments)]
fn epi_gather_store_bf16_comm_stage(
    b: &mut FnBuilder,
    cfg: &MxGemmCfg,
    scratch: &Shared,
    wid: ValueId,
    lane_m: ValueId,
    lane_g: ValueId,
    lanes: &EpiLanes,
    col0: ValueId,
    n: ValueId,
    win: &crate::mori_cco::Window,
    rank: ValueId,
    world_size: ValueId,
    my_recv_slot: ValueId,
    shard_n: ValueId,
    comm: G1250CommEpi,
    acc: &StageVal,
) {
    let (tm, tn) = (cfg.tile.tm(), cfg.tile.tn());
    let rs = cfg.scratch_pitch();
    let lane = lanes.lane;
    let mut u = Units::new();
    let (_, (rd_off, wr_off, single_dst_base, col_byte_off, row_stride_bytes)) =
        u.capture(b, "gather.comm.setup", |b| {
            let wbase = b.bind_i32(scratch.mine(wid).base());
            let lg2tn = lg2(2 * tn);
            let rr = b.bind_i32(ev(lane).lshr(lg2tn));
            let c8 = b.bind_i32(ev(lane) & (2 * tn - 1));
            let rd = b.bind_i32(ev(wbase) + ev(rr) * rs + ev(c8) * 32);
            let wr = b.bind_i32(ev(wbase) + ev(lane_m) * 4 + ev(lane_g) * (8 * rs));
            let col_in_cta = b.bind_i32(ev(lanes.col0) - ev(col0));
            let boff_local = b.bind_i32(ev(col_in_cta) << 1);
            let nb2_full = b.bind_i32(ev(n) << 1);

            let (single_dst_base, col_byte_off, row_stride_bytes) = match comm {
                G1250CommEpi::A2aCu => {
                    let dv = b.begin_loop(&[(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::Val(col0))]);
                    let (vd, vc) = (dv[0], dv[1]);
                    let lt = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::Var(vc), shard_n);
                    b.break_if(lt);
                    let nd = b.add_i32(Opnd::Var(vd), 1i32);
                    let nc = b.bin(amdgpu_dsl::BinOp::SubU32, Opnd::Var(vc), shard_n);
                    b.set_var(vd, nd);
                    b.set_var(vc, nc);
                    b.end_loop();
                    let dest = {
                        let v = b.add_i32(Opnd::Var(vd), 0i32);
                        let u0 = b.read_first_lane(v);
                        b.bitcast_i32(u0)
                    };
                    let cis = {
                        let v = b.add_i32(Opnd::Var(vc), 0i32);
                        let u0 = b.read_first_lane(v);
                        b.bitcast_i32(u0)
                    };
                    let peer_base = win.lsa_ptr(b, dest, my_recv_slot);
                    let c_off = b.bind_i32((ev(cis) << 1) + ev(boff_local));
                    let s_bytes = b.bind_i32(ev(shard_n) << 1);
                    (Some(peer_base), c_off, s_bytes)
                }
                G1250CommEpi::ArPartial => {
                    let local_base = win.lsa_ptr(b, rank, my_recv_slot);
                    let c_off = b.bind_i32(ev(lanes.col0) << 1);
                    (Some(local_base), c_off, nb2_full)
                }
                G1250CommEpi::AgCu => {
                    let c_off = b.bind_i32(ev(lanes.col0) << 1);
                    (None, c_off, nb2_full)
                }
            };
            (rd, wr, single_dst_base, col_byte_off, row_stride_bytes)
        });

    for i in 0..tm {
        u.capture(b, format!("gather.write.{i}"), |b| {
            scratch.mine(wid).write(b, i, |b| {
                for j in 0..tn {
                    let a = acc.values[(i * tn + j) as usize];
                    for r in 0..8 {
                        let x = b.frag_slice(Opnd::Val(a), r as u8, 1);
                        let addr = b.bind_i32(ev(wr_off) + j * 64 + r * rs);
                        b.store_lds_b32(addr, x);
                    }
                }
            });
            b.wait_lds(0);
        });
        let (_, rows) = u.capture(b, format!("gather.read.{i}"), |b| {
            let rows: Vec<ValueId> = scratch.mine(wid).read_back(b, i, |b| {
                let mut out = Vec::new();
                for p in 0..tn {
                    let a0 = b.bind_i32(ev(rd_off) + p * (16 / tn) * rs);
                    let lo = b.load_lds_b128(a0);
                    let a1 = b.bind_i32(ev(a0) + 16);
                    let hi = b.load_lds_b128(a1);
                    for f in [lo, hi] {
                        for d in 0..4u8 {
                            let x = b.frag_slice(Opnd::Val(f), d, 1);
                            out.push(b.bitcast_f32(x));
                        }
                    }
                }
                out
            });
            b.wait_lds(0);
            rows
        });
        for p in 0..tn as usize {
            let st = (i * tn) as usize + p;
            u.capture(b, format!("store.comm.bf16.{st}"), |b| {
                let f = pack_bf16x8(b, &rows[8 * p..8 * p + 8]);
                let row = row_of(b, lanes, cfg, st);
                let off = b.bind_i32(ev(row) * ev(row_stride_bytes) + ev(col_byte_off));
                if let Some(base) = single_dst_base {
                    let dp = b.ptr_add(base, off);
                    let dp = b.remote_ptr(dp, "mori g1250 gemm comm peer store");
                    b.store_global_c(dp, 0, f, MemTy::B128, false, CachePolicy::SYSTEM);
                } else {
                    // AgCu: direct broadcast to every rank `0..world_size-1`
                    let pv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
                    let vp = pv[0];
                    let done = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vp), world_size);
                    b.break_if(done);
                    let p_cur = b.add_i32(Opnd::Var(vp), 0i32);
                    let base = win.lsa_ptr(b, p_cur, my_recv_slot);
                    let dp = b.ptr_add(base, off);
                    let dp = b.remote_ptr(dp, "mori g1250 gemm ag peer store");
                    b.store_global_c(dp, 0, f, MemTy::B128, false, CachePolicy::SYSTEM);
                    let p_next = b.add_i32(p_cur, 1i32);
                    b.set_var(vp, p_next);
                    b.end_loop();
                }
            });
        }
    }
    StageInst::new("move.tdm_mx_gather_comm", Prim::M, "gemm.gather_store.bf16_comm", contract(true, vec![acc.clone()]), u)
        .param("scratch", scratch.name.clone())
        .param("dtype", "bf16")
        .emit(b);
}

/// Fused MI450 (`gfx1250`) hardware TDM (`tensor_store_from_lds ... th:TH_STORE_NT scope:SCOPE_SYS`)
/// direct peer LSA store epilogue for `build_mx_gemm_comm` (`cfg.etdm == true`).
///
/// Packs transposed WMMA accumulators into bank-conflict-free LDS staging (`pad272`) once per chunk
/// and drives the hardware Tensor Data Mover directly into remote peer flat-VA LSA windows:
/// - `A2aCu`: 1 TDM store per chunk directly to `dest`'s recv slab (`stride0 = shard_n * 2`).
/// - `AgCu`: `world_size` concurrent TDM stores per chunk from the SAME LDS staging buffer directly
///   to every rank `0..world_size-1` (`stride0 = n * 2`).
/// - `ArPartial`: 1 TDM store per chunk directly to local symmetric LSA `win[rank][my_recv_slot]`.
#[allow(clippy::too_many_arguments)]
fn epi_tdm_store_bf16_comm_stage(
    b: &mut FnBuilder,
    cfg: &MxGemmCfg,
    regions: &[Shared],
    wid: ValueId,
    lane_m: ValueId,
    lane_g: ValueId,
    row0: ValueId,
    col0: ValueId,
    n: ValueId,
    win: &crate::mori_cco::Window,
    rank: ValueId,
    world_size: ValueId,
    my_recv_slot: ValueId,
    shard_n: ValueId,
    comm: G1250CommEpi,
    acc: &StageVal,
) {
    let t = cfg.tile;
    let (tm, tn) = (t.tm(), t.tn());
    let (cb, nch, pitch) = (cfg.etdm_chunk_blocks(), cfg.etdm_chunks(), cfg.etdm_pitch());
    assert_eq!(regions.len() as i32, nch, "etdm comm: one staging region per chunk");
    let mut u = Units::new();
    let (_, (lane_off, rbase, cbase_eff, stride_elems, stride_bytes_s, single_dst_base)) =
        u.capture(b, "tdm.comm.setup", |b| {
            let lane_off = b.bind_i32(ev(lane_m) * pitch + (ev(lane_g) << 4));
            let wi_s = b.bind_i32(ev(wid).lshr(lg2(t.wn)));
            let wj_s = b.bind_i32(ev(wid) & (t.wn - 1));
            let rbase = b.bind_i32(ev(row0) + ev(wi_s) * (16 * tm));
            let wj_col = b.bind_i32(ev(wj_s) * (16 * tn));
            let (single_dst_base, cbase_eff, stride_elems) = match comm {
                G1250CommEpi::A2aCu => {
                    let dv = b.begin_loop(&[(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::Val(col0))]);
                    let (vd, vc) = (dv[0], dv[1]);
                    let lt = b.cmp(CmpPred::Lt, CmpTy::I32, Opnd::Var(vc), shard_n);
                    b.break_if(lt);
                    let nd = b.add_i32(Opnd::Var(vd), 1i32);
                    let nc = b.bin(amdgpu_dsl::BinOp::SubU32, Opnd::Var(vc), shard_n);
                    b.set_var(vd, nd);
                    b.set_var(vc, nc);
                    b.end_loop();
                    let dest = {
                        let v = b.add_i32(Opnd::Var(vd), 0i32);
                        let u0 = b.read_first_lane(v);
                        b.bitcast_i32(u0)
                    };
                    let cis = {
                        let v = b.add_i32(Opnd::Var(vc), 0i32);
                        let u0 = b.read_first_lane(v);
                        b.bitcast_i32(u0)
                    };
                    let peer_base = win.lsa_ptr_uniform(b, dest, my_recv_slot);
                    let cb_eff = b.bind_i32(ev(cis) + ev(wj_col));
                    (Some(peer_base), cb_eff, shard_n)
                }
                G1250CommEpi::ArPartial => {
                    let local_base = win.lsa_ptr_uniform(b, rank, my_recv_slot);
                    let cb_eff = b.bind_i32(ev(col0) + ev(wj_col));
                    (Some(local_base), cb_eff, n)
                }
                G1250CommEpi::AgCu => {
                    let cb_eff = b.bind_i32(ev(col0) + ev(wj_col));
                    (None, cb_eff, n)
                }
            };
            let stride_b = b.bind_i32(ev(stride_elems) << 1);
            let stride_bytes_s = b.read_first_lane(stride_b);
            (lane_off, rbase, cbase_eff, stride_elems, stride_bytes_s, single_dst_base)
        });

    let cp_sys = TdmCpol { th: 1, scope: 3, nv: false }; // th:TH_STORE_NT scope:SCOPE_SYS
    for c in 0..nch {
        let reg = &regions[c as usize];
        let wbase = u
            .capture(b, format!("tdm.comm.stage.{c}"), |b| {
                let wbase = b.bind_i32(reg.mine(wid).base());
                let l0 = b.bind_i32(ev(wbase) + ev(lane_off));
                reg.mine(wid).write(b, 0i32, |b| {
                    for ii in 0..cb {
                        let i = c * cb + ii;
                        for j in 0..tn {
                            let a = acc.values[(i * tn + j) as usize];
                            let mut parts: Vec<Opnd> = Vec::new();
                            for q in 0..4u8 {
                                let x0 = b.frag_slice(Opnd::Val(a), 2 * q, 1);
                                let x1 = b.frag_slice(Opnd::Val(a), 2 * q + 1, 1);
                                let f0 = b.bitcast_f32(x0);
                                let f1 = b.bitcast_f32(x1);
                                parts.push(Opnd::Val(b.cvt_pk_bf16_f32(f0, f1)));
                            }
                            let v4 = b.frag_cat(&parts);
                            let addr = b.bind_i32(ev(l0) + (ii * 16 * pitch + 32 * j));
                            b.store_lds_b128(addr, v4);
                        }
                    }
                });
                b.wait_lds(0);
                wbase
            })
            .1;
        u.capture(b, format!("tdm.comm.store.{c}"), |b| {
            let r0 = b.bind_i32(ev(rbase) + c * cb * 16);
            let org = b.bind_i32((ev(r0) * ev(stride_elems) + ev(cbase_eff)) << 1);
            let org_s = b.read_first_lane(org);
            let lw_s = b.read_first_lane(wbase);
            let tile = TensorTile {
                data_size: 1,
                tensor_dim: [Opnd::I32(32 * tn), Opnd::I32(cb * 16)],
                stride0: Opnd::Val(stride_bytes_s),
                tile: [pitch as u16, (cb * 16) as u16],
                pad: None,
                wg_mask: 0,
            };
            reg.mine(wid).read_back(b, 0i32, |b| {
                if let Some(dst_base) = single_dst_base {
                    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(dst_base), Opnd::Val(org_s), Opnd::Val(lw_s));
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, cp_sys);
                } else {
                    // AgCu: broadcast the staged LDS chunk via concurrent TDM stores to all `0..world_size-1`
                    let pv = b.begin_loop(&[(DType::I32, Opnd::I32(0))]);
                    let vp = pv[0];
                    let done = b.cmp(CmpPred::Ge, CmpTy::I32, Opnd::Var(vp), world_size);
                    b.break_if(done);
                    let p_cur = b.add_i32(Opnd::Var(vp), 0i32);
                    let dst_base = win.lsa_ptr_uniform(b, p_cur, my_recv_slot);
                    let (g0, g1) = b.tensor_desc_2d(&tile, Opnd::Val(dst_base), Opnd::Val(org_s), Opnd::Val(lw_s));
                    b.tensor_store_from_lds(Opnd::Val(g0), Opnd::Val(g1), None, cp_sys);
                    let p_next = b.add_i32(p_cur, 1i32);
                    b.set_var(vp, p_next);
                    b.end_loop();
                }
            });
        });
    }
    u.capture(b, "tdm.comm.drain", |b| b.wait_tensor(0));
    StageInst::new("move.tdm_mx_tdm_comm", Prim::M, "gemm.tdm_store.bf16_comm", contract(true, vec![acc.clone()]), u)
        .param("pitch", pitch)
        .emit(b);
}

/// The GEMM kernel `name`: kernarg ABI `MxAbi`, the host contract of the module doc. The stages are emitted in sequence (GV-STAGE checks their hand-overs).
pub fn build_mx_gemm(name: &str, cfg: MxGemmCfg, epi: G1250GemmEpi) -> Function {
    build_mx_gemm_inner(name, cfg, epi, None)
}

/// Fused MI450 (`gfx1250`) TDM + WMMA GEMM + Mori CCO Intranode Communication kernel.
///
/// Reuses 100% of [`build_mx_gemm`]'s TDM+WMMA mainloop (`MxFp8`, `Bf16`, `MxFp8Fp4`, `MxFp4_16x16`),
/// appending 32 bytes of Mori CCO kernargs at 8-byte-aligned `comm_base = (MxAbi::size + 7) & !7`:
/// `win (+0, Ptr)`, `rank (+8, I32)`, `world_size (+12, I32)`, `my_recv_slot (+16, I32)`,
/// `shard_n (+20, I32)`, `bar_off (+24, I32)`, `epoch_off (+28, I32)`.
/// Host contract: `M` is a multiple of `tile.bm`, `N = grid_x * tile.bn`.
/// When `cfg.etdm == true` (FP8 x FP8 / FP8 x FP4), uses hardware TDM (`tensor_store_from_lds ...
/// th:TH_STORE_NT scope:SCOPE_SYS`) directly from LDS to peer LSA flat-VA!
pub fn build_mx_gemm_comm(name: &str, cfg: MxGemmCfg, comm: G1250CommEpi) -> Function {
    assert!(!cfg.persist && !cfg.split_k && !cfg.batch, "build_mx_gemm_comm requires non-persistent, non-splitK, non-batch cfg");
    build_mx_gemm_inner(name, cfg, G1250GemmEpi::Bf16, Some(comm))
}

fn build_mx_gemm_inner(name: &str, cfg: MxGemmCfg, epi: G1250GemmEpi, comm: Option<G1250CommEpi>) -> Function {
    let mut cfg = cfg;
    if cfg.sshuf && cfg.kind.nsub() <= 2 && (if cfg.q4 { (cfg.tile.tm() / 2) % 2 == 0 && (cfg.tile.tn() / 2) % 2 == 0 } else { cfg.tile.tm() % 2 == 0 && cfg.tile.tn() % 2 == 0 }) {
        cfg.scale_row1 = true;
    }
    cfg.check();
    assert_eq!(cfg.split_k, epi.is_split(), "build_mx_gemm: split-K launches write FP32 partials (Fp32SplitK) or add into C (Bf16SplitKAtomic) and only they");
    assert!(!(cfg.batch && epi.is_split()), "build_mx_gemm: no split-K batch");
    assert!(cfg.fused_splits == 0 || epi == G1250GemmEpi::Fp32SplitK, "build_mx_gemm: the fused reduction is the Fp32SplitK form");
    assert!(!cfg.carry_ov || epi == G1250GemmEpi::Bf16, "build_mx_gemm: carry_ov requires plain Bf16 epilogue");
    let abi = MxAbi::new(&cfg, epi);
    let (t, k) = (cfg.tile, cfg.kind);
    let (tm, tn, nw) = (t.tm(), t.tn(), t.waves());
    let (mmax, ktmax, btmax) = limits(&cfg);
    let nsub = k.nsub();
    let (a_by, b_by, s_by) = (k.a_bytes(), k.b_bytes(), k.s_bytes());
    let mut b = FnBuilder::new(name, t.threads());
    // ---- ABI
    b.arg("a", DType::Ptr, abi.a, 8);
    b.arg("b", DType::Ptr, abi.b, 8);
    if let (Some(sa), Some(sb)) = (abi.sa, abi.sb) {
        b.arg("sa", DType::Ptr, sa, 8);
        b.arg("sb", DType::Ptr, sb, 8);
    }
    b.arg("c", DType::Ptr, abi.out, 8);
    if let (Some(o), Some(c)) = (abi.fo, abi.fcnt) {
        b.arg("o", DType::Ptr, o, 8);
        b.arg("cnt", DType::Ptr, c, 8);
    }
    if let Some(o) = abi.bias {
        b.arg("bias", DType::Ptr, o, 8);
    }
    if let Some(o) = abi.res {
        b.arg("res", DType::Ptr, o, 8);
    }
    if let Some(o) = abi.qscale {
        b.arg("qscale", DType::Ptr, o, 8);
    }
    for (n, o) in [("m", Some(abi.m)), ("n", Some(abi.n)), ("k", Some(abi.k)), ("ksplit", abi.ksplit), ("bsa", abi.bsa), ("bsb", abi.bsb), ("bssa", abi.bssa), ("bssb", abi.bssb), ("bsc", abi.bsc), ("ty", abi.ty), ("ystep", abi.ystep)] {
        if let Some(o) = o {
            b.arg(n, DType::I32, o, 4);
        }
    }
    let comm_base = (abi.size + 7) & !7;
    if comm.is_some() {
        b.arg("win", DType::Ptr, comm_base, 8);
        b.arg("rank", DType::I32, comm_base + 8, 4);
        b.arg("world_size", DType::I32, comm_base + 12, 4);
        b.arg("my_recv_slot", DType::I32, comm_base + 16, 4);
        b.arg("shard_n", DType::I32, comm_base + 20, 4);
        b.arg("bar_off", DType::I32, comm_base + 24, 4);
        b.arg("epoch_off", DType::I32, comm_base + 28, 4);
    }
    // ---- host contract
    b.ka_range(abi.m, 1, mmax);
    if cfg.split_k {
        b.ka_range(abi.n, t.bn as i64, 16384);
    }
    if cfg.fcp {
        let ty = abi.ty.expect("ty");
        let ystep = abi.ystep.expect("ystep");
        let c_bn = (t.cx * t.bn) as i64;
        let c_bm = (t.cy * t.bm) as i64;
        let max_cl = 256 / (t.cx * t.cy) as i64;
        b.sym_range("CX", 1, mmax / c_bn);
        b.sym_range("CY", 1, mmax / c_bm);
        b.ka_is(abi.n, Ext::sym("CX") * Ext::c(c_bn));
        b.ka_is(abi.m, Ext::sym("CY") * Ext::c(c_bm));
        b.ka_range(ty, 1, (mmax / c_bn) * (mmax / c_bm));
        b.ka_is(ty, Ext::sym("CX") * Ext::sym("CY"));
        b.ka_range(ystep, 1, max_cl);
        b.grid_is(0, Ext::ka(ystep) * Ext::c(t.cx as i64));
        b.grid_is(1, Ext::c(t.cy as i64));
    } else {
        b.ka_is(abi.n, Ext::grid_x() * Ext::c(t.bn as i64));
        if let Some(ty) = abi.ty {
            // persistent: the grid's y extent is the row step (any 1 ..= TY, a host contract); the tile rows are the kernarg `ty`
            b.ka_range(ty, 1, mmax / t.bm as i64);
            b.ka_is(ty, Ext::ka(abi.m).ceil_div(t.bm as i64));
            if cfg.etdm {
                b.ka_is(abi.m, Ext::ka(ty) * Ext::c(t.bm as i64)); // the tensor-store epilogue writes whole tiles: M a multiple of BM
            }
            if t.clustered() {
                // a cluster runs the same number of tiles in lockstep (a cluster barrier per tile): TY = GYS x NR, the row step = GYS = the grid's y extent (a multiple of the cluster's y dimension)
                b.sym_range("NR", 1, mmax / t.bm as i64);
                b.ka_is(ty, Ext::grid_y() * Ext::sym("NR"));
                b.ka_is(abi.ystep.expect("ystep"), Ext::grid_y());
            }
        } else if cfg.batch && cfg.xcd && !t.clustered() {
            let yg: i64 = if t.bm >= 256 { 4 } else { 8 };
            b.sym_range("MYG", 1, (mmax / t.bm as i64) / yg);
            let gy_xcd = Ext::sym("MYG") * Ext::c(yg);
            b.grid_is(1, gy_xcd.clone());
            b.ka_is(abi.m, gy_xcd * Ext::c(t.bm as i64));
        } else {
            b.grid_is(1, Ext::ka(abi.m).ceil_div(t.bm as i64));
            if cfg.etdm || comm.is_some() {
                b.ka_is(abi.m, Ext::grid_y() * Ext::c(t.bm as i64)); // whole-tile epilogue: M a multiple of BM
            }
        }
    }
    let kt_total: Ext = if cfg.split_k {
        b.sym_range("KS", if cfg.slots > 2 { cfg.slots as i64 } else { 1 }, ktmax);
        if cfg.fused_splits > 0 {
            b.sym_range("SPL", cfg.fused_splits as i64, cfg.fused_splits as i64);
        } else {
            b.sym_range("SPL", 1, btmax);
        }
        b.grid_is(2, Ext::sym("SPL"));
        b.ka_is(abi.ksplit.expect("ksplit"), Ext::sym("KS") * Ext::c(k.k_slot() as i64));
        b.ka_is(abi.k, Ext::sym("SPL") * Ext::sym("KS") * Ext::c(k.k_slot() as i64));
        Ext::sym("SPL") * Ext::sym("KS")
    } else {
        if cfg.u4 {
            // a MULTIPLE OF 4 K slots (the 4-slot static ring): KT = 4 KT4
            b.sym_range("KT4", 1, ktmax / 4);
            b.ka_is(abi.k, Ext::sym("KT4") * Ext::c(4 * k.k_slot() as i64));
            Ext::sym("KT4") * Ext::c(4)
        } else if cfg.q4 {
            // an EVEN number of K slots (the pair loop): KT = 2 KT2
            b.sym_range("KT2", (cfg.slots as i64 + 1) / 2, ktmax / 2);
            b.ka_is(abi.k, Ext::sym("KT2") * Ext::c(2 * k.k_slot() as i64));
            Ext::sym("KT2") * Ext::c(2)
        } else {
            b.sym_range("KT", if cfg.slots > 2 { cfg.slots as i64 } else { 1 }, ktmax);
            b.ka_is(abi.k, Ext::sym("KT") * Ext::c(k.k_slot() as i64));
            if cfg.batch {
                if cfg.xcd && !t.clustered() {
                    b.sym_range("BT8", 1, btmax / 8);
                    b.grid_is(2, Ext::sym("BT8") * Ext::c(8));
                } else {
                    b.sym_range("BT", 1, btmax);
                    b.grid_is(2, Ext::sym("BT"));
                }
            }
            Ext::sym("KT")
        }
    };
    let bz: Ext = if cfg.batch {
        if cfg.xcd && !t.clustered() {
            Ext::sym("BT8") * Ext::c(8)
        } else {
            Ext::sym("BT")
        }
    } else {
        Ext::c(1)
    };
    let gy_ext: Ext = if cfg.batch && cfg.xcd && abi.ty.is_none() && !t.clustered() {
        Ext::sym("MYG") * Ext::c(if t.bm >= 256 { 4 } else { 8 })
    } else {
        Ext::grid_y()
    };
    let (m_rows, n_cols) = if cfg.fcp {
        (Ext::ka(abi.m), Ext::ka(abi.n))
    } else {
        let mr = match abi.ty {
            Some(ty) => Ext::ka(ty) * Ext::c(t.bm as i64),
            None => gy_ext.clone() * Ext::c(t.bm as i64),
        };
        (mr, Ext::grid_x() * Ext::c(t.bn as i64))
    };
    if cfg.batch {
        b.ka_is(abi.bsa.expect("bsa"), m_rows.clone() * kt_total.clone() * Ext::c(a_by as i64));
        b.ka_is(abi.bsb.expect("bsb"), n_cols.clone() * kt_total.clone() * Ext::c(b_by as i64));
        if k.scaled() {
            b.ka_is(abi.bssa.expect("bssa"), m_rows.clone() * kt_total.clone() * Ext::c(s_by as i64));
            b.ka_is(abi.bssb.expect("bssb"), n_cols.clone() * kt_total.clone() * Ext::c(s_by as i64));
        }
        b.ka_is(abi.bsc.expect("bsc"), Ext::ka(abi.m) * Ext::ka(abi.n) * Ext::c(2));
    }
    b.arg_tensor("a", bz.clone() * m_rows.clone() * kt_total.clone() * Ext::c(a_by as i64));
    b.arg_tensor("b", bz.clone() * n_cols.clone() * kt_total.clone() * Ext::c(b_by as i64));
    if k.scaled() {
        b.arg_tensor("sa", bz.clone() * m_rows.clone() * kt_total.clone() * Ext::c(s_by as i64));
        b.arg_tensor("sb", bz.clone() * n_cols.clone() * kt_total.clone() * Ext::c(s_by as i64));
    }
    let mn = Ext::ka(abi.m) * Ext::ka(abi.n);
    match epi {
        G1250GemmEpi::Bf16 | G1250GemmEpi::BiasAddBf16 { .. } => b.arg_tensor("c", bz.clone() * mn.clone() * Ext::c(2)),
        G1250GemmEpi::Bf16SplitKAtomic => b.arg_tensor("c", mn.clone() * Ext::c(2)),
        G1250GemmEpi::Fp32SplitK => b.arg_tensor("c", Ext::sym("SPL") * mn.clone() * Ext::c(4)),
        G1250GemmEpi::MxQuant { out_dtype } => {
            // (N = grid x * BN: the extents are exact polynomials, no divisions)
            let mgx = Ext::ka(abi.m) * Ext::grid_x();
            b.arg_tensor("c", mgx.clone() * Ext::c(if out_dtype == MxDtype::Fp4E2m1 { t.bn as i64 / 2 } else { t.bn as i64 }));
            b.arg_tensor("qscale", mgx * Ext::c(t.bn as i64 / 32));
        }
    }
    if abi.fo.is_some() {
        b.arg_tensor("o", mn.clone() * Ext::c(2));
        b.arg_tensor("cnt", Ext::grid_x() * Ext::grid_y() * Ext::c(4 * t.waves() as i64));
        // the S slices of FP32 partials: written by the S split workgroups of a tile (generation = the split id), read in full by the tile's last arriver
        b.buf_region("ws", "c", Ext::c(0), Ext::c(4 * cfg.fused_splits as i64) * mn.clone());
        b.buf_last_arriver("ws", "cnt", Ext::c(cfg.fused_splits as i64));
    }
    if abi.bias.is_some() {
        b.arg_tensor("bias", n_cols.clone() * Ext::c(2));
    }
    if abi.res.is_some() {
        b.arg_tensor("res", mn.clone() * Ext::c(2));
    }
    // ---- LDS
    let mut lds = LdsPlan::new();
    let sbytes = cfg.slot_bytes();
    let (ra, rb, rsa, rsb): (Shared, Shared, Option<Shared>, Option<Shared>) = if cfg.seg_sep {
        // A slots in `[0, 64K)` / `[64K, 128K)`, B slots in `[128K, 192K)` / `[192K, 256K)`: every (A slot, B slot) pair is in two different 64 KB LDS segments; the scale tiles behind
        let ra = lds.ring("A", SEG_BYTES, cfg.slots as u32, Layout::Linear);
        let rb = lds.ring("B", SEG_BYTES, cfg.slots as u32, Layout::Linear);
        if k.scaled() {
            let [rsa, rsb] = lds.ring_group(cfg.slots as u32, [("SA", sbytes[2], Layout::Linear), ("SB", sbytes[3], Layout::Linear)]);
            (ra, rb, Some(rsa), Some(rsb))
        } else {
            (ra, rb, None, None)
        }
    } else if cfg.bpre {
        // planar, B FIRST (`bpre`): the B slots at `[0, slots x B slot)`, then the A slots, then the scale tiles: a K slot's A and B tiles are in different 64 KB segments
        let rb = lds.ring("B", sbytes[1], cfg.slots as u32, Layout::Linear);
        let ra = lds.ring("A", sbytes[0], cfg.slots as u32, Layout::Linear);
        if k.scaled() {
            let [rsa, rsb] = lds.ring_group(cfg.slots as u32, [("SA", sbytes[2], Layout::Linear), ("SB", sbytes[3], Layout::Linear)]);
            (ra, rb, Some(rsa), Some(rsb))
        } else {
            (ra, rb, None, None)
        }
    } else if k.scaled() {
        let [ra, rb, rsa, rsb] = lds.ring_group(cfg.slots as u32, [("A", sbytes[0], Layout::Linear), ("B", sbytes[1], Layout::Linear), ("SA", sbytes[2], Layout::Linear), ("SB", sbytes[3], Layout::Linear)]);
        (ra, rb, Some(rsa), Some(rsb))
    } else {
        let [ra, rb] = lds.ring_group(cfg.slots as u32, [("A", sbytes[0], Layout::Linear), ("B", sbytes[1], Layout::Linear)]);
        (ra, rb, None, None)
    };
    let mut etdm_regions: Vec<Shared> = Vec::new();
    if cfg.carry {
        // the staging chunks over the dead slots 2 and 3: chunk 0 over the A ring's, chunk 1 over the B ring's (padded slots: two of them hold one chunk); slots 0 and 1 are the next tile's carried K slots
        etdm_regions.push(lds.private_over_slots("EPIW0", cfg.etdm_half_bytes(), nw as u32, &[(&ra, 2), (&ra, 3)]));
        etdm_regions.push(lds.private_over_slots("EPIW1", cfg.etdm_half_bytes(), nw as u32, &[(&rb, 2), (&rb, 3)]));
    } else if cfg.etdm {
        // one staging region (a slice per wave) per chunk, each over dead ring slots in LDS order (the rings are contiguous)
        let mut all: Vec<(i64, &Shared, u32)> = Vec::new();
        for r in [Some(&ra), Some(&rb), rsa.as_ref(), rsb.as_ref()].into_iter().flatten() {
            for s in 0..r.slots {
                all.push((r.base + r.slot_stride * s as i64, r, s));
            }
        }
        all.sort_by_key(|x| x.0);
        let need = cfg.etdm_half_bytes() * nw as i64;
        let mut at = 0usize;
        for c in 0..cfg.etdm_chunks() {
            let mut group: Vec<(&Shared, u32)> = Vec::new();
            let mut covered = 0i64;
            while covered < need {
                let (_, r, s) = all[at];
                group.push((r, s));
                covered += r.bytes;
                at += 1;
            }
            etdm_regions.push(lds.private_over_slots(&format!("EPIW{c}"), cfg.etdm_half_bytes(), nw as u32, &group));
        }
    }
    let scratch = if cfg.etdm {
        etdm_regions[0].clone()
    } else {
        let mut ov: Vec<&Shared> = vec![&ra, &rb];
        if let (Some(a), Some(c)) = (&rsa, &rsb) {
            ov.push(a);
            ov.push(c);
        }
        lds.private("EPIW", cfg.scratch_per_wave(), nw as u32, &ov)
    };
    lds.commit(&mut b);
    // ---- scalars and coordinates
    let ptr = |b: &mut FnBuilder, off: u32| b.let_(Op::KernargPtr { offset: off });
    let (pa, pb) = (ptr(&mut b, abi.a), ptr(&mut b, abi.b));
    let (psa, psb) = (abi.sa.map(|o| ptr(&mut b, o)), abi.sb.map(|o| ptr(&mut b, o)));
    let pc = ptr(&mut b, abi.out);
    let mm = b.let_(Op::KernargI32 { offset: abi.m });
    let nn = b.let_(Op::KernargI32 { offset: abi.n });
    let kk = b.let_(Op::KernargI32 { offset: abi.k });
    let tid = b.let_(Op::WorkitemId);
    let lane = b.let_(Op::AndI32(Opnd::Val(tid), Opnd::I32(31)));
    let w = b.let_(Op::LshrI32(Opnd::Val(tid), Opnd::I32(5)));
    let wi = b.let_(Op::LshrI32(Opnd::Val(w), Opnd::I32(lg2(t.wn))));
    let wj = b.let_(Op::AndI32(Opnd::Val(w), Opnd::I32(t.wn - 1)));
    let mlane = b.let_(Op::AndI32(Opnd::Val(lane), Opnd::I32(15)));
    let g = b.let_(Op::LshrI32(Opnd::Val(lane), Opnd::I32(4)));
    let wid = b.let_(Op::ReadFirstLane(Opnd::Val(w)));
    let clustered = t.clustered();
    let mut tile_var: Option<VarId> = None;
    // `carry`: the loop variable `first` (1 on the workgroup's first tile, then 0)
    let mut first_var: Option<VarId> = None;
    let fcp_invs: Option<(ValueId, ValueId, ValueId, ValueId, ValueId, ValueId)> = cfg.fcp.then(|| {
        // Precompute loop-invariant cluster grid geometry + 12-bit floor-reciprocal `floor(4096 / ncy)` ONCE at kernel entry
        // (`13` steps -> IR DAG depth `< 30 < 40` for `GV-1250-MCAST-REQ`, and 1 remainder-fix step makes `divmod` 100% exact for all `0 <= g <= 4096`)!
        let ncx = b.let_(Op::LshrI32(Opnd::Val(nn), Opnd::I32(lg2(t.cx * t.bn))));
        let ncy = b.let_(Op::LshrI32(Opnd::Val(mm), Opnd::I32(lg2(t.cy * t.bm))));
        let cx4 = b.bind_i32((ev(ncx).lshr(2)) << 2);
        let main_tiles = b.mul_i32(cx4, ncy);
        let rem_x = b.bind_i32((ev(ncx) - ev(cx4)).max(1));
        let den_c = b.bind_i32(ev(ncy).max(1).min(16384));
        let mut q = b.c_i32(0);
        let mut r = b.c_i32(16384);
        for sh in (0..=13i32).rev() {
            let d_sh = if sh == 0 { den_c } else { b.let_(Op::ShlI32(Opnd::Val(den_c), Opnd::I32(sh))) };
            let ge = b.cmp(CmpPred::Ge, CmpTy::I32, r, Opnd::Val(d_sh));
            let r_sub = b.bind_i32(ev(r) - ev(d_sh));
            let q_add = b.add_i32(q, Opnd::I32(1 << sh));
            r = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(r_sub), b: Opnd::Val(r) });
            q = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(q_add), b: Opnd::Val(q) });
        }
        (ncx, ncy, cx4, main_tiles, rem_x, q)
    });
    let fcp_coord = |b: &mut FnBuilder, cid: ValueId, wx: ValueId, wy: ValueId| -> (ValueId, ValueId) {
        // Column-major cluster swizzle `(cx = cid / ncy, cy = cid % ncy)`:
        // `ncy` consecutive clusters share one `B` column in L2,
        // and across rounds (`cid += 16`, a multiple of `4`), every cluster keeps its exact same `cy` (`A` row pinned to local XCD)!
        let (ncx, ncy, _cx4, _main_tiles, _rem_x, magic_ncy) = fcp_invs.expect("fcp invariants");
        let cm = b.mul_i32(cid, magic_ncy);
        let q0 = b.let_(Op::LshrI32(Opnd::Val(cm), Opnd::I32(14)));
        let r0 = b.bind_i32(ev(cid) - ev(q0) * ev(ncy));
        let fix = b.cmp(CmpPred::Ge, CmpTy::I32, r0, Opnd::Val(ncy));
        let q1 = b.add_i32(q0, Opnd::I32(1));
        let r1 = b.bind_i32(ev(r0) - ev(ncy));
        let cx_raw = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(fix), a: Opnd::Val(q1), b: Opnd::Val(q0) });
        let cy_raw = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(fix), a: Opnd::Val(r1), b: Opnd::Val(r0) });
        let cx_c = b.bind_i32(ev(cx_raw).max(0).min(ev(ncx) - 1));
        let cy_c = b.bind_i32(ev(cy_raw).max(0).min(ev(ncy) - 1));
        let gx_u = b.bind_i32(ev(cx_c) * t.cx + ev(wx));
        let gy_u = b.bind_i32(ev(cy_c) * t.cy + ev(wy));
        let gx_r = b.read_first_lane(gx_u);
        let gy_r = b.read_first_lane(gy_u);
        b.assume_trusted(gx_r, Ext::c(0), Ext::sym("CX") * Ext::c(t.cx as i64) - Ext::c(1), "fcp gx = cx_c * cx + wx < CX * cx");
        b.assume_trusted(gy_r, Ext::c(0), Ext::sym("CY") * Ext::c(t.cy as i64) - Ext::c(1), "fcp gy = cy_c * cy + wy < CY * cy");
        (gx_r, gy_r)
    };
    let (gx, gy, wg_x, wg_y) = if cfg.fcp {
        let bfe = |b: &mut FnBuilder, v: ValueId, off: i32, wd: i32| {
            let sh = if off == 0 { v } else { b.let_(Op::LshrI32(Opnd::Val(v), Opnd::I32(off))) };
            b.let_(Op::AndI32(Opnd::Val(sh), Opnd::I32((1 << wd) - 1)))
        };
        let t6 = b.let_(Op::ReadTtmp { idx: 6 });
        let t9 = b.let_(Op::ReadTtmp { idx: 9 });
        let (wx, wy) = (bfe(&mut b, t6, 0, 4), bfe(&mut b, t6, 4, 4));
        b.assume_trusted(wx, Ext::c(0), Ext::c(t.cx as i64 - 1), "cluster position x < cx (TTMP6[3:0])");
        b.assume_trusted(wy, Ext::c(0), Ext::c(t.cy as i64 - 1), "cluster position y < cy (TTMP6[7:4])");
        b.assume_trusted(t9, Ext::c(0), Ext::ka(abi.ystep.expect("ystep")) - Ext::c(1), "cluster id x < ystep (TTMP9)");
        let ystep_init = b.let_(Op::KernargI32 { offset: abi.ystep.expect("ystep") });
        let cid0_clamped = b.bind_i32(ev(t9).max(0).min(ev(ystep_init) - 1));
        let cid0_u = b.read_first_lane(cid0_clamped);
        let mut inits = vec![(DType::I32, Opnd::Val(cid0_u))];
        if cfg.carry {
            let one = b.c_i32(1);
            inits.push((DType::I32, Opnd::Val(one)));
        }
        let lv = b.begin_loop(&inits);
        tile_var = Some(lv[0]);
        first_var = cfg.carry.then(|| lv[1]);
        let tyk = b.let_(Op::KernargI32 { offset: abi.ty.expect("ty") });
        let tym1 = b.add_i32(tyk, Opnd::I32(-1));
        let cid_l = b.bind_i32(amdgpu_dsl::varx(lv[0]).min(ev(tym1)).max(0));
        let (gx_r, gy_r) = fcp_coord(&mut b, cid_l, wx, wy);
        (gx_r, gy_r, wx, wy)
    } else if clustered {
        let bfe = |b: &mut FnBuilder, v: ValueId, off: i32, wd: i32| {
            let sh = if off == 0 { v } else { b.let_(Op::LshrI32(Opnd::Val(v), Opnd::I32(off))) };
            b.let_(Op::AndI32(Opnd::Val(sh), Opnd::I32((1 << wd) - 1)))
        };
        let t6 = b.let_(Op::ReadTtmp { idx: 6 });
        let t7 = b.let_(Op::ReadTtmp { idx: 7 });
        let t9 = b.let_(Op::ReadTtmp { idx: 9 });
        let (wx, wy) = (bfe(&mut b, t6, 0, 4), bfe(&mut b, t6, 4, 4));
        let cyid = b.let_(Op::AndI32(Opnd::Val(t7), Opnd::I32(0xffff)));
        b.assume_trusted(wx, Ext::c(0), Ext::c(t.cx as i64 - 1), "cluster position x < cluster dim x (TTMP6[3:0])");
        b.assume_trusted(wy, Ext::c(0), Ext::c(t.cy as i64 - 1), "cluster position y < cluster dim y (TTMP6[7:4])");
        let (gx, gy) = if cfg.xcd && abi.ty.is_some() {
            let ncx = b.let_(Op::LshrI32(Opnd::Val(nn), Opnd::I32(lg2(t.cx * t.bn))));
            let ystep_v = b.let_(Op::KernargI32 { offset: abi.ystep.expect("ystep") });
            let gcs0 = b.let_(Op::LshrI32(Opnd::Val(ystep_v), Opnd::I32(lg2(t.cy))));
            let gcs = b.bind_i32(ev(gcs0).max(1));
            let row_off = b.mul_i32(cyid, ncx);
            let lin = b.add_i32(row_off, t9);
            let lf = b.un(amdgpu_dsl::UnOp::CvtF32I32, lin);
            let df = b.un(amdgpu_dsl::UnOp::CvtF32I32, gcs);
            let rf = b.rcp_f32(df);
            let qf = b.mul_f32(lf, rf);
            let q0 = b.un(amdgpu_dsl::UnOp::CvtI32F32, qf);
            let p0 = b.mul_i32(q0, gcs);
            let r0 = b.bind_i32(ev(lin) - ev(p0));
            let neg = b.cmp(CmpPred::Lt, CmpTy::I32, r0, Opnd::I32(0));
            let q0m1 = b.add_i32(q0, Opnd::I32(-1));
            let r0pd = b.add_i32(r0, gcs);
            let q1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(neg), a: Opnd::Val(q0m1), b: Opnd::Val(q0) });
            let r1 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(neg), a: Opnd::Val(r0pd), b: Opnd::Val(r0) });
            let ge = b.cmp(CmpPred::Ge, CmpTy::I32, r1, gcs);
            let q1p1 = b.add_i32(q1, Opnd::I32(1));
            let r1md = b.bind_i32(ev(r1) - ev(gcs));
            let q2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(q1p1), b: Opnd::Val(q1) });
            let r2 = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ge), a: Opnd::Val(r1md), b: Opnd::Val(r1) });
            let gx_hi = b.let_(Op::LshrI32(Opnd::Val(nn), Opnd::I32(lg2(t.bn))));
            let gx_u = b.bind_i32((ev(q2) * t.cx + ev(wx)).max(0).min(ev(gx_hi) - 1));
            let gy_u = b.bind_i32((ev(r2) * t.cy + ev(wy)).max(0).min(ev(ystep_v) - 1));
            (b.read_first_lane(gx_u), b.read_first_lane(gy_u))
        } else {
            let gx0 = b.mul_i32(t9, Opnd::I32(t.cx));
            let gx = b.add_i32(gx0, wx);
            let gy0 = b.mul_i32(cyid, Opnd::I32(t.cy));
            let gy = b.add_i32(gy0, wy);
            b.assume_trusted(gx, Ext::c(0), Ext::grid_x() - Ext::c(1), "tile x = cluster id x * cx + position < grid x (grid divisible by the cluster)");
            b.assume_trusted(gy, Ext::c(0), Ext::grid_y() - Ext::c(1), "tile y = cluster id y * cy + position < grid y (grid divisible by the cluster)");
            (gx, gy)
        };
        if let Some(ty) = abi.ty {
            // the persistent cluster loop: this workgroup's tile rows `gy, gy + ystep, ..` below `ty` = GYS x NR (the contract: every workgroup of the cluster runs the same NR tiles); the row is clamped as in the plain loop
            let mut inits = vec![(DType::I32, Opnd::Val(gy))];
            if cfg.carry {
                let one = b.c_i32(1);
                inits.push((DType::I32, Opnd::Val(one)));
            }
            let lv = b.begin_loop(&inits);
            tile_var = Some(lv[0]);
            first_var = cfg.carry.then(|| lv[1]);
            let tyk = b.let_(Op::KernargI32 { offset: ty });
            let tym1 = b.add_i32(tyk, Opnd::I32(-1));
            let gyl = b.bind_i32(amdgpu_dsl::varx(lv[0]).min(ev(tym1)).max(0));
            (gx, gyl, wx, wy)
        } else {
            (gx, gy, wx, wy)
        }
    } else if let Some(ty) = abi.ty {
        // the persistent tile loop: this workgroup's tile rows `y, y + ystep, ..` below `ty` (the loop variable is CLAMPED to the last row: proved, not claimed; the exit test keeps it there anyway)
        let gx = b.let_(Op::WorkgroupIdX);
        let gy0 = b.let_(Op::WorkgroupIdY);
        let mut inits = vec![(DType::I32, Opnd::Val(gy0))];
        if cfg.carry {
            let one = b.c_i32(1);
            inits.push((DType::I32, Opnd::Val(one)));
        }
        let lv = b.begin_loop(&inits);
        tile_var = Some(lv[0]);
        first_var = cfg.carry.then(|| lv[1]);
        let tyk = b.let_(Op::KernargI32 { offset: ty });
        let tym1 = b.add_i32(tyk, Opnd::I32(-1));
        let gy = b.bind_i32(amdgpu_dsl::varx(lv[0]).min(ev(tym1)).max(0));
        (gx, gy, gx, gy)
    } else {
        let gx = b.let_(Op::WorkgroupIdX);
        let gy = b.let_(Op::WorkgroupIdY);
        (gx, gy, gx, gy)
    };
    let (gx, gy, wg_x, wg_y, z) = if cfg.batch && cfg.xcd && abi.ty.is_none() && !clustered {
        let gx = b.let_(Op::WorkgroupIdX);
        let gy_raw = b.let_(Op::WorkgroupIdY);
        let z_raw = b.let_(Op::WorkgroupIdZ);
        let (gy, z) = if t.bm >= 256 {
            let flat32 = b.bind_i32((ev(z_raw) & 7) * 4 + (ev(gy_raw) & 3));
            let gy = b.bind_i32(((ev(gy_raw).lshr(2)) << 2) + ev(flat32).lshr(3));
            let z = b.bind_i32(((ev(z_raw).lshr(3)) << 3) + (ev(flat32) & 7));
            (gy, z)
        } else {
            let gy = b.bind_i32(((ev(gy_raw).lshr(3)) << 3) + (ev(z_raw) & 7));
            let z = b.bind_i32(((ev(z_raw).lshr(3)) << 3) + (ev(gy_raw) & 7));
            (gy, z)
        };
        b.assume_trusted(gy, Ext::c(0), gy_ext.clone() - Ext::c(1), "host contract (_xcd batch): grid_y = MYG * G");
        b.assume_trusted(z, Ext::c(0), bz.clone() - Ext::c(1), "host contract (_xcd batch): grid_z = BT8 * 8");
        (gx, gy, gx, gy, z)
    } else {
        let z = if cfg.split_k || cfg.batch { b.let_(Op::WorkgroupIdZ) } else { b.c_i32(0) };
        (gx, gy, wg_x, wg_y, z)
    };
    let row0 = b.mul_i32(gy, Opnd::I32(t.bm));
    let col0 = b.mul_i32(gx, Opnd::I32(t.bn));
    // bytes per row of A / B, and of the scales (K / 32)
    let bytes_of = |b: &mut FnBuilder, v: ValueId, bits: i32| -> ValueId {
        match bits {
            8 => v,
            4 => b.bind_i32(ev(v).lshr(1)),
            16 => b.bind_i32(ev(v) << 1),
            _ => panic!("bits {bits}"),
        }
    };
    let kb_a = bytes_of(&mut b, kk, k.a_bits());
    let kb_b = bytes_of(&mut b, kk, k.b_bits());
    let kb_s = b.bind_i32(ev(kk).lshr(5));
    let ksd = b.bind_i32(ev(kk).lshr(7));
    // each wave loads a row slice of every tile
    let coop = cfg.coop && k.scaled() && nw >= 4;
    // cooperative loads: `ra_n` waves share A (waves 0 ..), `rb_n` share B, then one wave each for SA and SB; the indices are clamped so that the (never executed) addresses of the other waves stay inside the tensor
    let (ra_n, rb_n) = if nw >= 6 { (2, 2) } else { (1, 1) };
    let (rpa, rpb) = if coop { (t.bm / ra_n, t.bn / rb_n) } else { (t.bm / nw, t.bn / nw) };
    // shuffled scales (`sshuf`): a wave whose row slice is below one 32-row chunk loads ONE chunk (wave `w` chunk `w % chunks`: the waves above the chunk count repeat a chunk, identical bytes to the same LDS
    // place, so every wave issues the same number of tensor loads per slot)
    let (ssh_a_chunk, ssh_b_chunk) = (cfg.sshuf && rpa % 32 != 0, cfg.sshuf && rpb % 32 != 0);
    let (rows_sa, rows_sb) = if coop { (t.bm, t.bn) } else { (if ssh_a_chunk { 32 } else { rpa }, if ssh_b_chunk { 32 } else { rpb }) };
    let widi = if coop { Some(b.bind_i32(ev(wid) + 0)) } else { None };
    let (a_idx, b_idx, bsel) = if coop {
        let widi = widi.expect("widi");
        let bsel = b.bind_i32(ev(widi).lt(ra_n).select_i32(rb_n, ev(widi) - ra_n));
        let a_idx = b.bind_i32(ev(widi).min(ra_n - 1));
        let b_idx = b.bind_i32((ev(widi) - ra_n).max(0).min(rb_n - 1));
        (a_idx, b_idx, Some(bsel))
    } else {
        (wid, wid, None)
    };
    let rowa_w = b.bind_i32(ev(row0) + ev(a_idx) * rpa);
    let rowb_w = b.bind_i32(ev(col0) + ev(b_idx) * rpb);
    let a_org = b.mul_i32(rowa_w, kb_a);
    let b_org = b.mul_i32(rowb_w, kb_b);
    let (ssh_ca, ssh_cb) = if cfg.sshuf { (b.bind_i32(ev(wid) & (t.bm / 32 - 1)), b.bind_i32(ev(wid) & (t.bn / 32 - 1))) } else { (wid, wid) };
    let rowsa_w = if coop { b.bind_i32(ev(row0) + 0) } else if ssh_a_chunk { b.bind_i32(ev(row0) + ev(ssh_ca) * 32) } else { rowa_w };
    let rowsb_w = if coop { b.bind_i32(ev(col0) + 0) } else if ssh_b_chunk { b.bind_i32(ev(col0) + ev(ssh_cb) * 32) } else { rowb_w };
    let sa_org = b.mul_i32(rowsa_w, kb_s);
    let sb_org = b.mul_i32(rowsb_w, kb_s);
    let (mut a_org, mut b_org, mut sa_org, mut sb_org) = (a_org, b_org, sa_org, sb_org);
    let ksplit = abi.ksplit.map(|o| b.let_(Op::KernargI32 { offset: o }));
    if let Some(ks) = ksplit {
        // split z starts at K element z * ksplit
        let off_a = bytes_of(&mut b, ks, k.a_bits());
        let off_b = bytes_of(&mut b, ks, k.b_bits());
        let off_b = if cfg.bpre { b.bind_i32(ev(off_b) << 4) } else { off_b };
        let off_s = if cfg.sshuf { ks } else { b.bind_i32(ev(ks).lshr(5)) };
        let (da, db, ds) = (b.mul_i32(z, off_a), b.mul_i32(z, off_b), b.mul_i32(z, off_s));
        a_org = b.add_i32(a_org, da);
        b_org = b.add_i32(b_org, db);
        if k.scaled() {
            sa_org = b.add_i32(sa_org, ds);
            sb_org = b.add_i32(sb_org, ds);
        }
    }
    let kern_i32 = |b: &mut FnBuilder, o: Option<u32>| o.map(|o| b.let_(Op::KernargI32 { offset: o }));
    let (bsa, bsb, bssa, bssb, bsc) = (kern_i32(&mut b, abi.bsa), kern_i32(&mut b, abi.bsb), kern_i32(&mut b, abi.bssa), kern_i32(&mut b, abi.bssb), kern_i32(&mut b, abi.bsc));
    if cfg.batch {
        let (da, db) = (b.mul_i32(z, bsa.expect("bsa")), b.mul_i32(z, bsb.expect("bsb")));
        a_org = b.add_i32(a_org, da);
        b_org = b.add_i32(b_org, db);
        if k.scaled() {
            let (dsa, dsb) = (b.mul_i32(z, bssa.expect("bssa")), b.mul_i32(z, bssb.expect("bssb")));
            sa_org = b.add_i32(sa_org, dsa);
            sb_org = b.add_i32(sb_org, dsb);
        }
    }
    // LDS slice offsets of a wave, and the lane's fragment bases
    let (apitch, bpitch) = (cfg.a_pitch(), cfg.b_pitch());
    let wl_a = b.bind_i32(ev(a_idx) * (rpa * apitch));
    let wl_b = b.bind_i32(ev(b_idx) * (rpb * bpitch));
    let (wl_sa, wl_sb) = if coop {
        (b.bind_i32(ev(wid) * 0), b.bind_i32(ev(wid) * 0))
    } else {
        (if ssh_a_chunk { b.bind_i32(ev(ssh_ca) * (32 * s_by)) } else { b.bind_i32(ev(wid) * (rpa * s_by)) }, if ssh_b_chunk { b.bind_i32(ev(ssh_cb) * (32 * s_by)) } else { b.bind_i32(ev(wid) * (rpb * s_by)) })
    };
    let act: [Option<ValueId>; 4] = if coop {
        [
            Some(b.bind_cond(ev(widi.expect("widi")).lt(ra_n))),
            Some(b.bind_cond(ev(bsel.expect("bsel")).lt(rb_n))),
            Some(b.bind_cond(ev(widi.expect("widi")).eq(ra_n + rb_n))),
            Some(b.bind_cond(ev(widi.expect("widi")).eq(ra_n + rb_n + 1))),
        ]
    } else {
        [None; 4]
    };
    let abase = b.bind_i32((ev(wi) * (tm * 16) + ev(mlane)) * apitch + (ev(g) << 4));
    let bbase = if cfg.bpre {
        // pre-shuffled: the wave's first block, then the lane's 16 bytes of the 512-byte run (`bpre_offset`)
        b.bind_i32(ev(wj) * (tn * 16 * b_by) + (ev(g) << 8) + (ev(mlane) << 4))
    } else {
        b.bind_i32((ev(wj) * (tn * 16) + ev(mlane)) * bpitch + (ev(g) << 4))
    };
    let slane = if cfg.scale_row1 { lane } else { mlane };
    let (sabase, sbbase) = if cfg.sshuf && nsub > 1 {
        let sa_b = b.bind_i32(((ev(wi) * tm) >> 1) * (128 * nsub) + ((ev(wi) * tm) & 1) * 64 + ev(slane) * 4);
        let sb_b = b.bind_i32(((ev(wj) * tn) >> 1) * (128 * nsub) + ((ev(wj) * tn) & 1) * 64 + ev(slane) * 4);
        (sa_b, sb_b)
    } else {
        (b.bind_i32((ev(wi) * (tm * 16) + ev(slane)) * s_by), b.bind_i32((ev(wj) * (tn * 16) + ev(slane)) * s_by))
    };
    // multicast masks (bit = the flat cluster-local workgroup index, x fastest): A (+ its scales) to the cluster row, B (+ scales) to the column
    let (mask_row, mask_col) = if clustered {
        let ysh = b.mul_i32(wg_y, Opnd::I32(t.cx));
        let rowbits = b.let_(Op::ShlI32(Opnd::I32((1 << t.cx) - 1), Opnd::Val(ysh)));
        let colpat: i32 = (0..t.cy).map(|j| 1 << (j * t.cx)).sum();
        let colbits = b.let_(Op::ShlI32(Opnd::I32(colpat), Opnd::Val(wg_x)));
        let ra_ = b.let_(Op::AndI32(Opnd::Val(rowbits), Opnd::I32(0xffff)));
        let rb_ = b.let_(Op::AndI32(Opnd::Val(colbits), Opnd::I32(0xffff)));
        (Some(Opnd::Val(ra_)), Some(Opnd::Val(rb_)))
    } else {
        (None, None)
    };
    // descriptor group 1 of the four tensors: [rows][K bytes] (tile = the slot's bytes x the wave's rows, the LDS pad per row), scales [rows][K / 128 dwords] (tile `nsub` dwords)
    let g1 = |b: &mut FnBuilder, base: ValueId, org: ValueId, esz: u8, dim0: i32, rows: i32, stride: ValueId, mask: Option<Opnd>, pad: Option<(u16, u16)>| -> ValueId {
        let tile = TensorTile { data_size: esz, tensor_dim: [Opnd::I32(dim0), Opnd::I32(rows)], stride0: Opnd::Val(stride), tile: [dim0 as u16, rows as u16], pad, wg_mask: 0 };
        let zz = b.add_i32(org, Opnd::I32(0));
        b.tensor_desc_2d_m(&tile, Opnd::Val(base), Opnd::Val(zz), Opnd::I32(0), mask).1
    };
    let pad_a = cfg.pad.then(|| ((a_by / 4) as u16, 4u16));
    let pad_b = (cfg.pad && !cfg.bpre).then(|| ((b_by / 4) as u16, 4u16));
    let g1a = g1(&mut b, pa, a_org, 1, a_by, rpa, kb_a, mask_row, pad_a);
    let g1b = if cfg.bpre {
        // one tensor row = a 16-row block of a K slot (`16 b_by` contiguous bytes), the wave's `rpb / 16` blocks
        let kb_b16 = b.bind_i32(ev(kb_b) << 4);
        g1(&mut b, pb, b_org, 1, 16 * b_by, rpb / 16, kb_b16, mask_col, None)
    } else {
        g1(&mut b, pb, b_org, 1, b_by, rpb, kb_b, mask_col, pad_b)
    };
    let (g1sa, g1sb) = if k.scaled() {
        if cfg.sshuf {
            // shuffled scales: a tile row = one 32-row chunk of the slot = `128 * nsub` contiguous bytes, `rows / 32` chunk rows `K` bytes apart
            (Some(g1(&mut b, psa.expect("psa"), sa_org, 1, 128 * nsub, rows_sa / 32, kk, mask_row, None)), Some(g1(&mut b, psb.expect("psb"), sb_org, 1, 128 * nsub, rows_sb / 32, kk, mask_col, None)))
        } else {
            (Some(g1(&mut b, psa.expect("psa"), sa_org, 4, nsub, rows_sa, ksd, mask_row, None)), Some(g1(&mut b, psb.expect("psb"), sb_org, 4, nsub, rows_sb, ksd, mask_col, None)))
        }
    } else {
        (None, None)
    };
    // the K range of the workgroup: the whole K, or one split's `ksplit`
    let kr = ksplit.unwrap_or(kk);
    let nkv = b.bind_i32(ev(kr).lshr(lg2(k.k_slot())));
    // a deeper ring stages tiles 1 .. slots - 2 in its prologue: the host contract is then K >= `slots` K slots
    let use_lazy_prologue = cfg.carry || (cfg.relax && cfg.slots > 2 && !(cfg.lock && clustered) && !cfg.u4);
    let nkv_lo = if cfg.slots > 2 && !use_lazy_prologue { cfg.slots as i64 } else { 1 };
    b.assume_trusted(nkv, Ext::c(nkv_lo), Ext::ka(abi.k).ceil_div(k.k_slot() as i64), "nkv = K / (K per slot) >= 1 (>= the ring depth for a deeper non-lazy ring; a K that is a multiple of the slot's K)");
    let mut pipe = Pipeline::new(Cadence::OneWindow, nkv, kr, k.k_slot(), Ext::ka(abi.k).ceil_div(k.k_slot() as i64));
    pipe.slots = cfg.slots;
    if cfg.q4 {
        // the 4-quadrant window: two windows per pass (two fragment sets), the body synchronises the workgroup itself
        pipe.pair = true;
        pipe.body_sync = true;
        if cfg.u4 {
            pipe.unroll_r = true;
        }
    } else if cfg.db {
        pipe.body_sync = true;
    }
    if use_lazy_prologue {
        // Issue prologue K-slots back-to-back and wait only for slot 0 so cold HBM fills overlap!
        pipe.lazy_prologue = true;
    }
    if clustered {
        b.cluster_barrier(); // every workgroup of the cluster is resident before anyone multicasts into its LDS
    }
    let first_cond = first_var.map(|fv| b.bind_cond(amdgpu_dsl::varx(fv).eq(1)));
    let mut body = MxGemmBody {
        cfg,
        a: ra,
        b: rb,
        sa: rsa,
        sb: rsb,
        pa,
        pb,
        psa,
        psb,
        a_org,
        b_org,
        sa_org: k.scaled().then_some(sa_org),
        sb_org: k.scaled().then_some(sb_org),
        g1: [Some(g1a), Some(g1b), g1sa, g1sb],
        wl: [Some(wl_a), Some(wl_b), k.scaled().then_some(wl_sa), k.scaled().then_some(wl_sb)],
        abase,
        bbase,
        sabase: k.scaled().then_some(sabase),
        sbbase: k.scaled().then_some(sbbase),
        acc: Vec::new(),
        lock: cfg.lock && clustered,
        b_up: None,
        depth: cfg.slots,
        steady: false,
        leader: Some(b.bind_cond(ev(wid).eq(0))),
        act,
        coop_wid: (coop && nw == 4).then_some(wid),
        q4: Q4Seeds::default(),
        first_cond,
        slot_bases: Vec::new(),
        db: DbSeed::default(),
    };
    if cfg.u4 {
        body.bind_slot_bases(&mut b);
    }
    // ---- the epilogue's lane coordinates (kernel glue: values used by several stages)
    let lg2tn = lg2(2 * tn);
    let rr = b.bind_i32(ev(lane).lshr(lg2tn));
    let c8 = b.bind_i32(ev(lane) & (2 * tn - 1));
    let erow0 = b.bind_i32(ev(row0) + ev(wi) * (16 * tm) + ev(rr));
    let ecol0 = b.bind_i32(ev(col0) + ev(wj) * (16 * tn) + ev(c8) * 8);
    let lanes = EpiLanes { lane, row0: erow0, col0: ecol0 };
    // output descriptors (the epilogue's own, built before the stages: glue values)
    let out_bytes = |b: &mut FnBuilder, elem: i32| b.bind_i32(ev(mm) * ev(nn) * elem);
    let pc_z = |b: &mut FnBuilder, elem: i32| -> ValueId {
        if cfg.split_k {
            let sz = b.bind_i32(ev(mm) * ev(nn) * elem);
            let off = b.mul_i32(z, sz);
            b.ptr_add(pc, off)
        } else if cfg.batch {
            let off = b.mul_i32(z, bsc.expect("bsc"));
            b.ptr_add(pc, off)
        } else {
            pc
        }
    };
    // ---- stages
    let carry_body = cfg.carry.then(|| body.clone());
    let (main, acc) = mainloop_stage(&mut b, body, pipe);
    main.emit(&mut b);
    let overlap_etdm_carry = cfg.carry_ov;
    // the dead rings become the epilogue scratch: every wave has left the last window (barrier) and the tensor ops drained (the pipeline's finish)
    b.wait_lds(0);
    b.barrier();
    if clustered {
        b.cluster_barrier(); // no peer multicast can still land in this workgroup's LDS
    }
    let emit_carry = |b: &mut FnBuilder, cb: &MxGemmBody, vy: VarId, unconditional: bool| {
        let ystep = b.let_(Op::KernargI32 { offset: abi.ystep.expect("ystep") });
        let tyk = b.let_(Op::KernargI32 { offset: abi.ty.expect("ty") });
        let nyv = if unconditional {
            // `vy` was already advanced by `ystep` and checked `< tyk` by `break_if(done)` right above!
            b.add_i32(Opnd::Var(vy), Opnd::I32(0))
        } else {
            b.bind_i32(amdgpu_dsl::varx(vy) + ev(ystep))
        };
        let has_next = if unconditional {
            let z0 = b.c_i32(0);
            b.cmp(CmpPred::Eq, CmpTy::I32, z0, Opnd::I32(0))
        } else {
            b.bind_cond(ev(nyv).lt(ev(tyk)))
        };
        let tym1 = b.add_i32(tyk, Opnd::I32(-1));
        let nyc = b.bind_i32(ev(nyv).min(ev(tym1)).max(0));
        let (a_org_n, b_org_n, sa_org_n, sb_org_n) = if cfg.fcp {
            let (gxn, gyn) = fcp_coord(b, nyc, wg_x, wg_y);
            let row0n = b.mul_i32(gyn, Opnd::I32(t.bm));
            let col0n = b.mul_i32(gxn, Opnd::I32(t.bn));
            let rowa_n = b.bind_i32(ev(row0n) + ev(a_idx) * rpa);
            let rowb_n = b.bind_i32(ev(col0n) + ev(b_idx) * rpb);
            let rowsa_n = if coop { b.bind_i32(ev(row0n) + 0) } else if ssh_a_chunk { b.bind_i32(ev(row0n) + ev(ssh_ca) * 32) } else { rowa_n };
            let rowsb_n = if coop { b.bind_i32(ev(col0n) + 0) } else if ssh_b_chunk { b.bind_i32(ev(col0n) + ev(ssh_cb) * 32) } else { rowb_n };
            (b.mul_i32(rowa_n, kb_a), b.mul_i32(rowb_n, kb_b), Some(b.mul_i32(rowsa_n, kb_s)), Some(b.mul_i32(rowsb_n, kb_s)))
        } else {
            let row0n = b.mul_i32(nyc, Opnd::I32(t.bm));
            let rowa_n = b.bind_i32(ev(row0n) + ev(a_idx) * rpa);
            let rowsa_n = if coop { b.bind_i32(ev(row0n) + 0) } else if ssh_a_chunk { b.bind_i32(ev(row0n) + ev(ssh_ca) * 32) } else { rowa_n };
            (b.mul_i32(rowa_n, kb_a), cb.b_org, Some(b.mul_i32(rowsa_n, kb_s)), cb.sb_org)
        };
        for j in 0..2i32 {
            b.begin_if(Opnd::Val(has_next));
            cb.issue_stage_ab(b, &amdgpu_dsl::I32::c(j * k.k_slot()), &SlotIdx::new(j, Opnd::I32(CARRY_GEN + j)), a_org_n, b_org_n, sa_org_n, sb_org_n);
            b.end_if();
        }
    };
    if !overlap_etdm_carry {
        if let (Some(cb), Some(vy)) = (carry_body.as_ref(), tile_var) {
            emit_carry(&mut b, cb, vy, false);
        }
    }
    // the plain bf16 epilogue is the low-register fused gather + store (per block row); the other forms keep the hand-over of the gathered rows between their stages
    let rows = if let Some(cm) = comm {
        let cabi = crate::mori_cco::MoriCcoAbi::default();
        let win_ptr = b.let_(Op::KernargPtr { offset: comm_base });
        let rank_v = b.let_(Op::KernargI32 { offset: comm_base + 8 });
        let ws_v = b.let_(Op::KernargI32 { offset: comm_base + 12 });
        let recv_slot_v = b.let_(Op::KernargI32 { offset: comm_base + 16 });
        let shard_n_v = b.let_(Op::KernargI32 { offset: comm_base + 20 });
        let bar_off_v = b.let_(Op::KernargI32 { offset: comm_base + 24 });
        let ep_off_v = b.let_(Op::KernargI32 { offset: comm_base + 28 });
        let w = crate::mori_cco::Window::load(&mut b, win_ptr, &cabi);
        if cfg.etdm {
            epi_tdm_store_bf16_comm_stage(
                &mut b, &cfg, &etdm_regions, wid, mlane, g, row0, col0, nn, &w, rank_v, ws_v, recv_slot_v, shard_n_v, cm, &acc,
            );
        } else {
            epi_gather_store_bf16_comm_stage(
                &mut b, &cfg, &scratch, wid, mlane, g, &lanes, col0, nn, &w, rank_v, ws_v, recv_slot_v, shard_n_v, cm, &acc,
            );
        }
        // Single-kernel last-CTA cross-GPU LSA barrier + epoch bump (wave32).
        // Every CTA MUST issue `fence_system_release` (`global_wb scope:SCOPE_SYS` + wait) BEFORE
        // incrementing `done_cnt` so remote xGMI writes from EVERY SE/L2 slice commit before the
        // last CTA signals peers!
        b.wait_vm(0);
        b.barrier();
        let tiles_tot = b.bind_i32((ev(mm).lshr(lg2(t.bm))) * (ev(nn).lshr(lg2(t.bn))));
        let wid_u = b.read_first_lane(wid);
        let is_w0 = b.cmp(CmpPred::Eq, CmpTy::I32, wid_u, 0i32);
        b.begin_if(is_w0);
        crate::mori_cco::with_lane0(&mut b, |b| {
            b.fence_system_release();
            let done_off = b.add_i32(bar_off_v, 64i32);
            let done_ptr = w.lsa_ptr(b, rank_v, done_off);
            let done_old = b.atomic_global(amdgpu_dsl::AtomicOp::AddU32, done_ptr, 0, 1i32, true).unwrap();
            let done_old = b.read_first_lane(done_old);
            let done_seq = b.add_i32(done_old, 1i32);
            let all_done = b.cmp(CmpPred::Eq, CmpTy::I32, done_seq, tiles_tot);
            b.begin_if(all_done);
            {
                let neg_t = b.bin(amdgpu_dsl::BinOp::SubU32, 0i32, tiles_tot);
                b.atomic_global(amdgpu_dsl::AtomicOp::AddU32, done_ptr, 0, neg_t, false);
                b.exec_all();
                let w_b = crate::mori_cco::Window::load(b, win_ptr, &cabi);
                let (ep_b, ep_ptr) = crate::mori_cco::call_epoch(b, &w_b, rank_v, ep_off_v);
                crate::mori_cco::cu_all_to_all_barrier_w(b, &w_b, rank_v, ws_v, bar_off_v, ep_b, tid, true, true);
                crate::mori_cco::with_lane0(b, |b| {
                    crate::mori_cco::local_store_u32(b, ep_ptr, ep_b);
                });
                b.exec_set(1);
            }
            b.end_if();
        });
        b.end_if();
        b.barrier();
        None
    } else if epi == G1250GemmEpi::Bf16 && cfg.etdm {
        let p = pc_z(&mut b, 2);
        let wi_s = b.bind_i32(ev(wid).lshr(lg2(t.wn)));
        let wj_s = b.bind_i32(ev(wid) & (t.wn - 1));
        let rbase = b.bind_i32(ev(row0) + ev(wi_s) * (16 * tm));
        let cbase = b.bind_i32(ev(col0) + ev(wj_s) * (16 * tn));
        epi_tdm_store_bf16_stage(&mut b, &cfg, &etdm_regions, wid, mlane, g, rbase, cbase, mm, nn, p, &acc, true, overlap_etdm_carry).emit(&mut b);
        None
    } else if epi == G1250GemmEpi::Bf16 {
        let p = pc_z(&mut b, 2);
        let by = out_bytes(&mut b, 2);
        let od = desc(&mut b, p, by);
        epi_gather_store_bf16_stage(&mut b, &cfg, &scratch, wid, mlane, g, &lanes, nn, od, &acc, true).emit(&mut b);
        None
    } else {
        let (gather, rows) = epi_gather_stage(&mut b, &cfg, &scratch, wid, mlane, g, lane, &acc);
        gather.emit(&mut b);
        Some(rows)
    };
    match epi {
        G1250GemmEpi::Bf16 => {}
        G1250GemmEpi::Bf16SplitKAtomic => {
            store_bf16_atomic_stage(&mut b, &cfg, rows.as_ref().expect("gathered rows"), &lanes, nn, mm, abi.m, pc, true).emit(&mut b);
        }
        G1250GemmEpi::Fp32SplitK => {
            let p = pc_z(&mut b, 4);
            let by = out_bytes(&mut b, 4);
            let od = desc(&mut b, p, by);
            if cfg.fused_splits > 0 {
                let sc1 = CachePolicy { sc0: false, sc1: true, nt: false };
                store_f32_stage_c(&mut b, &cfg, rows.as_ref().expect("gathered rows"), &lanes, nn, od, true, sc1, Some(z)).emit(&mut b);
                let (po, pcnt) = (ptr(&mut b, abi.fo.expect("o")), ptr(&mut b, abi.fcnt.expect("cnt")));
                splitk_fused_tail(&mut b, &cfg, &FusedCtx { pc, po, pcnt, mm, nn, gx, gy, wid, lane, lanes });
            } else {
                store_f32_stage(&mut b, &cfg, rows.as_ref().expect("gathered rows"), &lanes, nn, od, true).emit(&mut b);
            }
        }
        G1250GemmEpi::BiasAddBf16 { has_residual } => {
            let p = pc_z(&mut b, 2);
            let by = out_bytes(&mut b, 2);
            let od = desc(&mut b, p, by);
            let pbias = ptr(&mut b, abi.bias.expect("bias"));
            let nb = b.bind_i32(ev(nn) << 1);
            let bd = desc(&mut b, pbias, nb);
            let rd = if has_residual {
                let pres = ptr(&mut b, abi.res.expect("res"));
                let rb2 = out_bytes(&mut b, 2);
                Some(desc(&mut b, pres, rb2))
            } else {
                None
            };
            let (bias, y) = bias_add_stage(&mut b, &cfg, rows.as_ref().expect("gathered rows"), &lanes, nn, bd, rd, true);
            bias.emit(&mut b);
            store_bf16_stage(&mut b, &cfg, &y, &lanes, nn, od, true).emit(&mut b);
        }
        G1250GemmEpi::MxQuant { out_dtype } => {
            let mxc = MxCfg::new(out_dtype, ScaleLayout::Natural);
            let qbytes = if out_dtype == MxDtype::Fp4E2m1 { b.bind_i32((ev(mm) * ev(nn)).lshr(1)) } else { out_bytes(&mut b, 1) };
            let qd = desc(&mut b, pc, qbytes);
            let pq = ptr(&mut b, abi.qscale.expect("qscale"));
            let sbytes = b.bind_i32((ev(mm) * ev(nn)).lshr(5));
            let sd = desc(&mut b, pq, sbytes);
            let (q, mx) = mx_quant_stage(&mut b, &cfg, rows.as_ref().expect("gathered rows"), mxc, true);
            q.emit(&mut b);
            mx_store_stage(&mut b, &cfg, &mx, &lanes, nn, qd, sd, mxc, true).emit(&mut b);
        }
    }
    if let Some(vy) = tile_var {
        // the next tile rewrites the ring: every wave's reads of the epilogue scratch (over the ring) are done; the next row of this workgroup, `ystep` further, ends the loop past `ty`
        b.wait_lds(0);
        b.barrier();
        let ystep = b.let_(Op::KernargI32 { offset: abi.ystep.expect("ystep") });
        let tyk = b.let_(Op::KernargI32 { offset: abi.ty.expect("ty") });
        let ny = b.bind_i32(amdgpu_dsl::varx(vy) + ev(ystep));
        b.set_var(vy, Opnd::Val(ny));
        if let Some(fv) = first_var {
            let zero = b.c_i32(0);
            b.set_var(fv, Opnd::Val(zero));
        }
        let done = b.bind_cond(ev(ny).ge(ev(tyk)));
        b.break_if(done);
        if overlap_etdm_carry {
            // Only continuing tiles reach here: issue `[carry_0, carry_1]` (`slots 0..1` of `vy == ny`) BEHIND `[store_0, store_1]`
            // so `younger_prev == 2` holds unconditionally and `s_wait_tensorcnt 2` before `slot 2` retires `[store_0, store_1]`!
            if let Some(cb) = carry_body.as_ref() {
                emit_carry(&mut b, cb, vy, true);
            }
        }
        b.end_loop();
        if overlap_etdm_carry {
            b.wait_tensor(0);
        }
    }
    if cfg.phase_q4 {
        let qs = "reorder,limit=1000,wmmawar=32,msbtie";
        b.declare_region("q4_seed", false, qs);
    }
    let mut f = b.finish();
    if clustered {
        f.kd.push(("cluster_dims".into(), (t.cx * t.cy) as i64)); // the launch must declare the cluster (and divide the grid by it)
    }
    if cfg.persist {
        f.kd.push(("g5:persistent_tile_loop".into(), 1)); // the outermost loop is the tile loop: the protocol verifier simulates one tile body ending quiescent
    }
    if cfg.carry {
        f.kd.push(("g5:persistent_tile_carry".into(), 2)); // the next tile's K slots 0 and 1 are issued by the last two top-level stage `if`s of the body, the first tile's by the first two (GV-TILE-CARRY)
        if overlap_etdm_carry {
            f.kd.push(("g5:persistent_tile_overlap_stores".into(), 1));
        }
    }
    if cfg.bpre {
        f.kd.push(("b_preshuffle".into(), 7)); // 7 = B in the vendor `shuffle_weight` layout `[N / 16][K bytes / 16][16][16]` (`bpre_offset`; the same bytes for FP8, FP4 and BF16 B)
    }
    if !matches!(epi, G1250GemmEpi::MxQuant { .. }) {
        f.kd.push(("out_type".into(), epi.out_type()));
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The B fragment address the window computes (`block j + 16 s (atom row bytes) + 512 c + 256 h + 16 m` inside the slot's tile, the slot's K offset `16 koff` bytes into the tensor row of 16 rows) is the
    /// pre-shuffle offset of the K byte the lane holds (`16 h + 32 c + s (atom row bytes)` of row `16 j + m`): the TDM copy of a slot is a plain contiguous copy.
    #[test]
    fn the_window_b_addresses_are_the_preshuffle_offsets() {
        for kind in [MxGemmKind::MxFp8, MxGemmKind::MxFp8Fp4, MxGemmKind::MxFp4_16x16, MxGemmKind::MxFp4K128, MxGemmKind::MxFp8K256, MxGemmKind::MxFp8Fp4K256, MxGemmKind::MxFp8K512, MxGemmKind::Bf16] {
            let (bdw, b_by, nsub) = (kind.wmma().b_dwords() as i64, kind.b_bytes() as i64, kind.nsub() as i64);
            let (bsub, bc) = (bdw * 8, bdw / 4);
            assert_eq!(bsub * nsub, b_by, "{kind:?}: the atoms of a slot cover its row bytes");
            let slots = 3i64;
            let k_bytes = slots * b_by;
            for (t, s, j, h, m, c) in itertools_product(slots, nsub, 3, 2, 16, bc) {
                // global byte of the lane's chunk: row 16 j + m (j counts blocks of the whole tile), K byte t b_by + s bsub + 16 h + 32 c
                let want = bpre_offset(16 * j + m, t * b_by + s * bsub + 16 * h + 32 * c, k_bytes);
                // the kernel: tensor row j (stride 16 k_bytes), + the slot's K offset 16 t b_by, + the tile address of the window
                let got = j * 16 * k_bytes + 16 * t * b_by + s * 16 * bsub + 512 * c + 256 * h + 16 * m;
                assert_eq!(got, want, "{kind:?} t{t} s{s} j{j} h{h} m{m} c{c}");
            }
        }
    }

    fn itertools_product(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> Vec<(i64, i64, i64, i64, i64, i64)> {
        let mut v = Vec::new();
        for t in 0..a {
            for s in 0..b {
                for j in 0..c {
                    for h in 0..d {
                        for m in 0..e {
                            for k in 0..f {
                                v.push((t, s, j, h, m, k));
                            }
                        }
                    }
                }
            }
        }
        v
    }

    /// The 4-quadrant window and the tensor-store epilogue of the `256x256w4` cluster tile: the staging chunks (two halves of 64 rows x 272 bytes per wave) fit over the dead 4-slot ring.
    #[test]
    fn the_q4_etdm_config_checks() {
        let mut cfg = MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T256X256W4_C4X4);
        cfg.slots = 4;
        cfg.relax = true;
        cfg.bpre = true;
        cfg.coop = true;
        cfg.sshuf = true;
        cfg.persist = true;
        cfg.q4 = true;
        cfg.lock = false;
        cfg.etdm = true;
        cfg.check();
        assert_eq!((cfg.etdm_chunk_blocks(), cfg.etdm_chunks(), cfg.etdm_pitch(), cfg.etdm_half_bytes()), (4, 2, 272, 64 * 272));
        assert!(cfg.lds_fits());
        // the 4 waves x 2 chunks of 17,408 bytes are the two (B slot + A slot) pairs of the planar ring
        assert_eq!(4 * 2 * cfg.etdm_half_bytes(), 2 * (cfg.slot_bytes()[0] + cfg.slot_bytes()[1]));
    }

    #[test]
    fn the_w4_tiles_are_named_and_sized() {
        for (t, name, tm, tn) in [(MxTile::T256X256W4, "256x256w4", 8, 8), (MxTile::T128X256W4, "128x256w4", 4, 8), (MxTile::T64X128W4, "64x128w4", 2, 4), (MxTile::T64X64, "64x64", 2, 2), (MxTile::T32X128, "32x128", 1, 4)] {
            assert_eq!((t.name().as_str(), t.tm(), t.tn(), t.threads()), (name, tm, tn, 128));
        }
        // 64 blocks of 8 accumulator VGPRs: the 512-VGPR quadrant of a wave
        assert_eq!(MxTile::T256X256W4.tm() * MxTile::T256X256W4.tn() * 8, 512);
        // the planar B-first ring of the 4-slot `256x256w4` tile (FP8): 4 x (36,864 + 32,768 + 1 KiB + 1 KiB)
        let mut cfg = MxGemmCfg::new(MxGemmKind::MxFp8, MxTile::T256X256W4);
        cfg.slots = 4;
        cfg.bpre = true;
        cfg.relax = true;
        cfg.check();
        assert_eq!(cfg.ring_bytes(), 4 * (36_864 + 32_768 + 1024 + 1024));
        assert_eq!(cfg.slot_bytes()[1], 32_768);
    }
}
