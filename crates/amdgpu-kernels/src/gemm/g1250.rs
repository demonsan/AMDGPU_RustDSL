//! The gfx1250 GEMM families (docs/g1250-gemm-compose.md), instantiated from the composable TDM + WMMA stage library `amdgpu_stage::gemm::tdm_mx`:
//!
//! * `gemm_a8w8_mxfp8_g1250_<tile>[_splitk|_bias|_bias_add|_qfp8|_qfp4]`   FP8 x FP8, E8M0 1x32 scales (`MxGemmKind::MxFp8`)
//! * `gemm_a8w4_mxfp_g1250_<tile>[_splitk|_bias|_bias_add]`                FP8 activations x FP4 weights (`MxFp8Fp4`)
//! * `gemm_a4w4_mxfp4_g1250_{32x128,64x128,128x128}[_splitk|_bias|_bias_add]`   FP4 x FP4 on the 16 x 16 x 128 atom: `K % 256 == 0` (K = 1280, 2304), skinny `M = 16, 32`
//! * `gemm_a16w16_bf16_g1250_<tile>[_splitk|_bias|_bias_add]`              BF16 x BF16 (`Bf16`)
//! * `router_gemv_bf16_g1250_n<N>_k<K>[_bf16]`                             the MoE router logits for `M <= 16`: one wave32 per (row, expert), a fixed-order K reduction
//!   (`N` in 128 / 256 / 384, `K` a multiple of 256), f32 logits (`_bf16`: bf16)
//! * `bmm_a8w8_mxfp8_g1250_<tile>`, `bmm_a16w16_bf16_g1250_<tile>`         batched GEMM (grid z = the batch), tiles `32x128` / `64x128` / `128x128`
//! * `gemm_splitk_reduce_g1250_s<S>`                                       `S` in 2 ..= 16: the FP32 partials `[S, M, N]` summed in order into bf16 `[M, N]`
//!
//! Opt-in forms (never chosen by the shipped dispatch rules; `dispatch::g1250_mx_gemm_ps_plan` / `g1250_bmm_fast_plan`): the 2 x 2-wave (128-thread) tiles `<bm>x<bn>w4` (`64x128w4`, `64x256w4`, `128x128w4`, `128x256w4`,
//! `256x128w4`, `256x256w4`: up to `8 x 8` blocks = 512 accumulator VGPRs per wave) and `64x64`; the last suffixes `_bps` (B pre-shuffled in the vendor `shuffle_weight` layout, B ring first in the LDS:
//! `MxGemmCfg::bpre`) and `_ps` (persistent tile loop over any number of tiles, grid `(N / BN, GYS)` + kernargs `ty`, `ystep`: `MxGemmCfg::persist`), e.g. `gemm_a8w8_mxfp8_g1250_256x256w4_r4_la_bps_ps`.
//!
//! `<tile>` is `32x128`, `64x128`, `128x128`, `256x128`, `256x256_c4x4` (a 4 x 4 workgroup cluster sharing the operand tiles by multicast, lockstep) or `256x256w8[_c4x4]` (the same
//! `256x256` tile over 8 waves, 2 x 4: 512 VGPRs per wave; `_seg` places the A and B ring slots in different 64 KB LDS segments: 2-slot rings only, A / B slots of at most 64 KB, so no `_k2`). Suffixes: `_splitk` the FP32
//! partial of a split-K launch (grid z = S), `_bias` bf16 output with a per-column bf16 bias, `_bias_add` the same plus an `[M, N]` bf16 residual, `_qfp8` / `_qfp4` the output
//! quantized to MXFP8 / MXFP4 + E8M0 scales in the epilogue.
//!
//! ABI (`amdgpu_stage::gemm::tdm_mx::MxAbi`; kernarg byte offsets): pointers `a @0, b @8, [sa @16, sb @24], c`, then `[bias, [res]] | [qscale]`, then the i32 `m, n, k, [ksplit],
//! [bsa, bsb, bssa, bssb, bsc]`. Host contract: `N = grid x * BN`, `grid y = ceil(M / BM)`, A / SA hold `grid y * BM` rows, K a multiple of the slot's K (128 / 128 / 256 / 64).
//! Batched kernels: dense `[B][rows][K]` batches with every batch padded to `grid y * BM` rows (the batch strides in bytes are kernargs the contract ties to that size).

use amdgpu_dsl::{ev, CachePolicy, CmpPred, CmpTy, DType, DppAluOp, Ext, FnBuilder, Function, MemTy, Op, Opnd, ValueId};
use amdgpu_stage::gemm::tdm_mx::{build_mx_gemm, G1250GemmEpi, MxGemmCfg, MxGemmKind, MxTile};
use amdgpu_stage::g1250_rows::OOB;
use amdgpu_tile::mx::MxDtype;
use amdgpu_tile::prims::bf16x8_to_f32;
use amdgpu_tile::tileop::wave_allreduce_w;
use amdgpu_tile::Lane;

/// The family of a GEMM kernel name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    A8w8,
    A8w4,
    A4w4,
    A16w16,
}

impl Family {
    pub fn kind(self) -> MxGemmKind {
        match self {
            Family::A8w8 => MxGemmKind::MxFp8,
            Family::A8w4 => MxGemmKind::MxFp8Fp4,
            Family::A4w4 => MxGemmKind::MxFp4_16x16,
            Family::A16w16 => MxGemmKind::Bf16,
        }
    }
}

/// One parsed GEMM kernel name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmSpec {
    pub family: Family,
    pub tile: MxTile,
    pub epi: G1250GemmEpi,
    pub batch: bool,
    /// deeper ring with relaxed tensor waits (`_r<slots>` suffix, `slots >= 3`); 0 = the 2-slot ring
    pub ring: u8,
    /// every A fragment of an atom step loaded before its first WMMA (`_la` suffix, before `_r<slots>`)
    pub ldahead: bool,
    /// cluster tiles: the split cluster barrier (`_sp` suffix, before `_la`; needs the lockstep cluster barrier)
    pub split: bool,
    /// `_m2`: the relaxed scheduling mode 2 (`mode2`, verified `s_wait_alu` waits); `_xb`: `SCHED_MODE.DISABLE_XDL_ARB_STALL` (back-to-back WMMA issue) - the last suffixes of the name
    pub mode2: bool,
    pub xdl_nostall: bool,
    /// `_co`: cooperative whole-tile tensor loads (one tensor load per wave per K slot)
    pub coop: bool,
    /// `_k2`: 256 K per ring slot for the FP8 families (`MxFp8K256` / `MxFp8Fp4K256`)
    pub k256: bool,
    /// `_k4`: 512 K per ring slot, `bmm_a8w8` only (`MxFp8K512`): the whole `K = 512` range of a batch item is ONE slot (one tensor load per operand, no K loop)
    pub k512: bool,
    /// `_ssh` (after `_opt`'s position: the last suffix but `_opt`): the E8M0 scales in the vendor's shuffled `[rows / 32][K / 128][32][4]` layout, contiguous 128-byte scale tiles (`MxGemmCfg::sshuf`)
    pub sshuf: bool,
    /// `_q4` (between `_ps` and `_ssh` in the name): the 4-quadrant window with loop-carried next-window seeds (`MxGemmCfg::q4`)
    pub q4: bool,
    /// `_etdm` (the last suffix, or before `_carry`): the bf16 epilogue through `tensor_store_from_lds` with swapped WMMA operands (`MxGemmCfg::etdm`; FP8 x FP8 and FP8 x FP4 (issued as `ScaleF4F8_16x16x128`), `M % BM == 0`)
    pub etdm: bool,
    /// `_carry` (the very last suffix, after `_etdm`): the cross-tile persistent prologue / epilogue overlap (`MxGemmCfg::carry`; the persistent `256x256w4` `_q4` `_etdm` `_bps` kernel with the 4-slot ring)
    pub carry: bool,
    /// `_seg`: the A and the B ring slots in different 64 KB LDS segments (`MxGemmCfg::seg_sep`; 2-slot rings with A / B slots of at most 64 KB)
    pub seg: bool,
    /// `_bps`: B pre-shuffled (`MxGemmCfg::bpre`)
    pub bpre: bool,
    /// `_ps`: the persistent tile loop (`MxGemmCfg::persist`)
    pub persist: bool,
    /// `_splitkf<S>`: split-K with the reduction fused into the kernel (the last of `S` splits of a tile sums the partials; `MxGemmCfg::fused_splits`), 0 = not fused
    pub fused: u32,
    /// `_opt` (the very last suffix): the compiler pipeline of the `tdm_f4` loops (`mode2`, `SCHED_MODE` bit 2, `zeroc`, `msbgroup`, `phicoalesce` + the scheduler recipe, `wmma_reuse 2`)
    pub opt: bool,
    /// `_u4` (before `_a14`): 4-slot static ring unroll (`K` a multiple of `4 * k_slot`)
    pub u4: bool,
    /// `_fcp` (before `_u4` / `_a14`): flat 16-cluster persistent launch (`256` workgroups = 100 % of MI450 WGPs)
    pub fcp: bool,
    /// `_xcd` (before `_u4` / `_a14`): XCD-aware column-major cluster swizzle on balanced persistent cluster grids
    pub xcd: bool,
    /// `_ph`: declarative `sched_pattern` hint on Quadrant 3 of `window_q4`
    pub phase_q4: bool,
    /// `_ov`: overlap `etdm` `tensor_store_from_lds` across the persistent tile boundary
    pub carry_ov: bool,
    /// `_a14` (trailing): `.p2align 14` (`16 KiB` `.text` / kernel-entry alignment)
    pub a14: bool,
}

fn tile_of(s: &str) -> Option<MxTile> {
    Some(match s {
        "32x128" => MxTile::T32X128,
        "64x128" => MxTile::T64X128,
        "128x128" => MxTile::T128X128,
        "256x128" => MxTile::T256X128,
        "256x256_c4x4" => MxTile::T256X256_C4X4,
        "256x256w8" => MxTile::T256X256W8,
        "256x256w8_c4x4" => MxTile::T256X256W8_C4X4,
        "64x64" => MxTile::T64X64,
        "64x128w4" => MxTile::T64X128W4,
        "64x256w4" => MxTile::T64X256W4,
        "128x128w4_c4x4" => MxTile::T128X128W4_C4X4,
        "128x128w4" => MxTile::T128X128W4,
        "128x256w4" => MxTile::T128X256W4,
        "128x256w4_c4x4" => MxTile::T128X256W4_C4X4,
        "256x128w4" => MxTile::T256X128W4,
        "256x128w4_c4x4" => MxTile::T256X128W4_C4X4,
        "256x256w4" => MxTile::T256X256W4,
        "256x256w4_c4x4" => MxTile::T256X256W4_C4X4,
        "256x256w4_c4x2" => MxTile::T256X256W4_C4X2,
        _ => return None,
    })
}

/// The GEMM spec a name denotes (None: not a name of the GEMM families or outside their set).
pub fn gemm_spec_of(name: &str) -> Option<GemmSpec> {
    let (family, tail) = name.split_once("_g1250_")?;
    let (family, batch) = match family {
        "gemm_a8w8_mxfp8" => (Family::A8w8, false),
        "gemm_a8w4_mxfp" => (Family::A8w4, false),
        "gemm_a4w4_mxfp4" => (Family::A4w4, false),
        "gemm_a16w16_bf16" => (Family::A16w16, false),
        "bmm_a8w8_mxfp8" => (Family::A8w8, true),
        "bmm_a16w16_bf16" => (Family::A16w16, true),
        _ => return None,
    };
    // the tile is `<bm>x<bn>[_c<cx>x<cy>]`, the epilogue suffix follows
    let mut best: Option<(MxTile, &str)> = None;
    for t in ["256x256w8_c4x4", "256x256w8", "256x256w4_c4x4", "256x256w4_c4x2", "256x256w4", "256x256_c4x4", "256x128w4_c4x4", "256x128w4", "256x128", "128x256w4_c4x4", "128x256w4", "128x128w4_c4x4", "128x128w4", "128x128", "64x256w4", "64x128w4", "64x128", "64x64", "32x128"] {
        if let Some(rest) = tail.strip_prefix(t) {
            best = Some((tile_of(t)?, rest));
            break;
        }
    }
    let (tile, sfx) = best?;
    let (sfx, a14) = match sfx.strip_suffix("_a14") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, carry_ov) = match sfx.strip_suffix("_ov") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, phase_q4) = match sfx.strip_suffix("_ph") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, u4) = match sfx.strip_suffix("_u4") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, fcp) = match sfx.strip_suffix("_fcp") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, xcd) = match sfx.strip_suffix("_xcd") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, carry) = match sfx.strip_suffix("_carry") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, etdm) = match sfx.strip_suffix("_etdm") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, opt) = match sfx.strip_suffix("_opt") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, sshuf) = match sfx.strip_suffix("_ssh") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, q4) = match sfx.strip_suffix("_q4") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, persist) = match sfx.strip_suffix("_ps") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, bpre) = match sfx.strip_suffix("_bps") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, seg) = match sfx.strip_suffix("_seg") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, k256) = match sfx.strip_suffix("_k2") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, k512) = match sfx.strip_suffix("_k4") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, coop) = match sfx.strip_suffix("_co") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, xdl_nostall) = match sfx.strip_suffix("_xb") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, mode2) = match sfx.strip_suffix("_m2") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    // a trailing `_r<slots>`: the deeper ring with relaxed tensor waits
    let (sfx, ldahead) = match sfx.strip_suffix("_la") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, split) = match sfx.strip_suffix("_sp") {
        Some(s) => (s, true),
        None => (sfx, false),
    };
    let (sfx, ring) = match sfx.rsplit_once("_r") {
        Some((s, d)) if d.len() == 1 && d.as_bytes()[0] >= b'3' && d.as_bytes()[0] <= b'6' => (s, d.as_bytes()[0] - b'0'),
        _ => (sfx, 0),
    };
    let mut fused = 0u32;
    let epi = match sfx {
        s if s.starts_with("_splitkf") => {
            fused = s["_splitkf".len()..].parse::<u32>().ok().filter(|f| (2..=16).contains(f))?;
            G1250GemmEpi::Fp32SplitK
        }
        "" => G1250GemmEpi::Bf16,
        "_splitk" => G1250GemmEpi::Fp32SplitK,
        "_splitka" => G1250GemmEpi::Bf16SplitKAtomic,
        "_bias" => G1250GemmEpi::BiasAddBf16 { has_residual: false },
        "_bias_add" => G1250GemmEpi::BiasAddBf16 { has_residual: true },
        "_qfp8" => G1250GemmEpi::MxQuant { out_dtype: MxDtype::Fp8E4m3 },
        "_qfp4" => G1250GemmEpi::MxQuant { out_dtype: MxDtype::Fp4E2m1 },
        _ => return None,
    };
    let small = (matches!(tile.bm, 32 | 64 | 128) && tile.bn == 128) || tile == MxTile::T64X64;
    // grid z (split-K, batch) cannot be read in a cluster launch
    if tile.clustered() && epi.is_split() {
        return None;
    }
    // the supported set of each family
    match (family, batch) {
        (_, true) => {
            // the batched FP8 GEMM also takes the larger non-cluster tiles (`256x128`, the `w4` tiles: the `L2` shape of #5)
            if !(small || (family == Family::A8w8 && !tile.clustered())) || epi != G1250GemmEpi::Bf16 {
                return None;
            }
        }
        (Family::A4w4, false) => {
            if !(small || tile.w4()) || matches!(epi, G1250GemmEpi::MxQuant { .. }) {
                return None;
            }
        }
        (Family::A8w4 | Family::A16w16, false) => {
            if matches!(epi, G1250GemmEpi::MxQuant { .. }) {
                return None;
            }
        }
        (Family::A8w8, false) => {}
    }
    if k256 && (!matches!(family, Family::A8w8 | Family::A8w4) || (batch && family != Family::A8w8)) {
        return None;
    }
    // `_k4` (512 K per slot): the batched FP8 x FP8 GEMM only
    if k512 && (!batch || family != Family::A8w8 || k256) {
        return None;
    }
    // the 8-wave `256x256` tile (the 512-VGPR budget of a 256-thread workgroup): the unbatched FP8 x FP8 / BF16 forms (the a8w4 form measures 576 VGPRs, the a4w4 form has no large tile)
    if tile.w8() && (batch || epi.is_split() || !matches!(family, Family::A8w8 | Family::A16w16)) {
        return None;
    }
    // `_bps` (pre-shuffled B: 16-row blocks split over the waves, planar B-first ring) and `_ps` (the persistent tile loop): the plain non-cluster launches
    if bpre && ((tile.clustered() && !tile.w4()) || seg || (coop && !q4) || tile.bn % (16 * tile.waves()) != 0) {
        return None;
    }
    // `_opt` is not valid on the batched kernels: silicon (MI450): `bmm_..._64x64_r4_bps_opt` and the other `_opt` bmm forms miss the tolerance (the `zeroc` / scheduler recipe is validated on the plain GEMM loops only)
    if opt && batch {
        return None;
    }
    // `_etdm`: the tensor-store bf16 epilogue (swapped operands): the plain FP8 x FP8 / FP8 x FP4 GEMM (FP8 x FP4 only batch-free, one atom per slot) / batched FP8 x FP8 GEMM with the bf16 epilogue
    if etdm && (!matches!(family, Family::A8w8 | Family::A8w4) || epi != G1250GemmEpi::Bf16 || (family == Family::A8w4 && (batch || k256))) {
        return None;
    }
    // `_carry`: the persistent 4-quadrant `256x256w4` tensor-store kernel with the 4-slot ring and pre-shuffled B
    if carry && !(etdm && persist && q4 && bpre && ring == 4 && tile.bm == 256 && tile.bn >= 128 && tile.waves() == 4 && !batch && !k256 && !k512) {
        return None;
    }
    if phase_q4 && !q4 {
        return None;
    }
    if carry_ov && !(carry && coop && tile.waves() == 4) {
        return None;
    }
    if q4 && (ring < 3 || batch || epi.is_split() || k256 || k512 || matches!(family, Family::A16w16 | Family::A4w4) || tile.tm() % 2 != 0 || tile.tn() % 2 != 0) {
        return None;
    }
    if persist && ((tile.clustered() && !tile.w4()) || batch || epi.is_split()) {
        return None;
    }
    if u4 && !(q4 && ring == 4) {
        return None;
    }
    if fcp && !(persist && matches!(tile, MxTile::T256X256W4_C4X4 | MxTile::T256X256W4_C4X2 | MxTile::T128X256W4_C4X4 | MxTile::T256X128W4_C4X4 | MxTile::T128X128W4_C4X4) && !batch && !epi.is_split()) {
        return None;
    }
    if xcd && !((persist && tile.clustered() && !fcp && !batch && !epi.is_split()) || (batch && !persist && !tile.clustered())) {
        return None;
    }
    let spec = GemmSpec { family, tile, epi, batch, ring, ldahead, split, mode2, xdl_nostall, coop, k256, k512, sshuf, q4, etdm, carry, seg, bpre, persist, fused, opt, u4, fcp, xcd, phase_q4, carry_ov, a14 };
    if batch && !small {
        // the larger batched tiles: the ring (2 slots of the slot's K) and the epilogue scratch must fit the 320 KiB of LDS
        let mut cfg = MxGemmCfg::new(gemm_kind(&spec), tile);
        cfg.slots = if ring >= 3 { ring } else { 2 };
        cfg.bpre = bpre;
        if !cfg.lds_fits() {
            return None;
        }
    }
    if sshuf {
        // 128-byte (or 256-byte on `_k2`) scale slices per 32 rows of every wave: no `_k4`, no cluster / cooperative loads unless `q4`, the wave's row slices whole 32-row chunks or at most one chunk per wave
        let waves = tile.waves();
        let chunks_ok = |r: i32| (r / waves) % 32 == 0 || (r / 32 <= waves && ((r / 32) as u32).is_power_of_two());
        if k512 || (tile.clustered() && !q4) || (coop && !q4) || family == Family::A16w16 || !chunks_ok(tile.bm) || !chunks_ok(tile.bn) {
            return None;
        }
    }
    if k512 {
        let mut cfg = MxGemmCfg::new(gemm_kind(&spec), tile);
        cfg.slots = if ring >= 3 { ring } else { 2 };
        cfg.bpre = bpre;
        if !cfg.lds_fits() {
            return None;
        }
    }
    if seg {
        // the segment layout needs the 2-slot ring and A / B slots of at most 64 KB
        let mut cfg = MxGemmCfg::new(gemm_kind(&spec), tile);
        cfg.slots = if ring >= 3 { ring } else { 2 };
        cfg.seg_sep = true;
        if !cfg.seg_sep_ok() {
            return None;
        }
    }
    Some(spec)
}

/// The kernel `name` of the GEMM, router, batched-GEMM and split-K reduce families.
pub fn by_name(name: &str) -> Option<Function> {
    if let Some(s) = gemm_spec_of(name) {
        return Some(build_gemm(name, s));
    }
    if let Some((n, k, bf16)) = router_spec_of(name) {
        return Some(router_gemv(name, n, k, bf16));
    }
    if let Some(s) = reduce_spec_of(name) {
        return Some(splitk_reduce(name, s));
    }
    if name == "gemm_zero_g1250_bf16" {
        return Some(zero_bf16(name));
    }
    // `gemm_splitk_reduce_g1250_s<S>_w8`: 8 elements per lane, every split's loads in flight before the first add, one 16-byte store per lane
    if let Some(s) = name.strip_suffix("_w8").and_then(reduce_spec_of) {
        return Some(splitk_reduce_w8(name, s));
    }
    None
}

fn finish(mut f: Function) -> Function {
    f.lower_opts.extend(["dce"].iter().map(|s| s.to_string()).chain(amdgpu_codegen::DEFAULT_SCALAR.iter().map(|s| s.to_string())));
    f
}

/// The matrix kind of a spec (`_k2`: 256 K per ring slot).
fn gemm_kind(s: &GemmSpec) -> MxGemmKind {
    match (s.family.kind(), s.k256) {
        (MxGemmKind::MxFp8, _) if s.k512 => MxGemmKind::MxFp8K512,
        (MxGemmKind::MxFp8, true) => MxGemmKind::MxFp8K256,
        (MxGemmKind::MxFp8Fp4, true) => MxGemmKind::MxFp8Fp4K256,
        (k, _) => k,
    }
}

/// The GEMM kernel of a spec.
pub fn build_gemm(name: &str, s: GemmSpec) -> Function {
    let mut cfg = MxGemmCfg::new(gemm_kind(&s), s.tile);
    cfg.split_k = s.epi.is_split();
    cfg.batch = s.batch;
    if s.ring >= 3 {
        cfg.slots = s.ring;
        cfg.relax = true;
    }
    cfg.ldahead = s.ldahead;
    cfg.split = s.split && s.tile.clustered();
    cfg.coop = s.coop;
    cfg.seg_sep = s.seg;
    cfg.bpre = s.bpre;
    cfg.persist = s.persist;
    cfg.sshuf = s.sshuf;
    cfg.q4 = s.q4;
    if s.q4 {
        cfg.lock = false; // no per-slot cluster barrier: the multicast rendezvous couples the workgroups
    }
    cfg.etdm = s.etdm;
    cfg.carry = s.carry;
    cfg.u4 = s.u4;
    cfg.fcp = s.fcp;
    cfg.xcd = s.xcd;
    cfg.phase_q4 = s.phase_q4;
    cfg.carry_ov = s.carry_ov;
    cfg.fused_splits = s.fused;
    let mut f = finish(build_mx_gemm(name, cfg, s.epi));
    if s.persist {
        f.lower_opts.push("zeroinit".to_string()); // the loop-carried accumulators are zeroed in their own registers (no zero tuple kept live across the tile loop)
    }
    if s.mode2 {
        f.lower_opts.push("mode2".to_string());
        if s.batch && s.xdl_nostall {
            for o in ["msbgroup", "phicoalesce", "ifskip", "cfclean"] {
                if !f.lower_opts.iter().any(|x| x == o) {
                    f.lower_opts.push(o.to_string());
                }
            }
            let lim = if s.tile.bm <= 128 && s.tile.bn <= 128 && !s.k256 { 256 } else { 1000 };
            f.sched_opts = Some(format!("reorder,ldshoist,limit={lim},wmmawar=32,msbtie"));
            f.kd.push(("wmma_reuse".into(), 2));
            f.kd.push(("text_align".into(), 14));
            f.kd.push(("inst_pref_size".into(), -1));
        }
    }
    if s.xdl_nostall {
        f.kd.push(("sched_xdl_nostall".into(), 1));
    }
    if s.opt {
        // the pipeline of the vendor-parity `tdm_f4` loops (probes::g1250_gemm: `_mode2_msbg_vsch_msbtie_xb2_zc_rwide_tdmsel_mulshl`)
        for o in ["mode2", "zeroc", "msbgroup", "phicoalesce", "tdmsel", "mulshl"] {
            if !f.lower_opts.iter().any(|x| x == o) {
                f.lower_opts.push(o.to_string());
            }
        }
        f.sched_opts = Some("reorder,ldshoist,limit=1000,wmmawar=32,msbtie".into());
        f.kd.push(("sched_xdl_nostall".into(), 1));
        f.kd.push(("wmma_reuse".into(), 2));
        if s.u4 || s.fcp {
            f.kd.push(("inst_pref_size".into(), -1));
            for o in ["ifskip", "cfclean"] {
                if !f.lower_opts.iter().any(|x| x == o) {
                    f.lower_opts.push(o.to_string());
                }
            }
        }
    }
    if s.a14 {
        f.kd.push(("text_align".into(), 14));
    }
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ router GEMV

/// `router_gemv_bf16_g1250_n<N>_k<K>[_bf16]`: (N, K, bf16 output).
pub fn router_spec_of(name: &str) -> Option<(u32, u32, bool)> {
    let rest = name.strip_prefix("router_gemv_bf16_g1250_n")?;
    let (rest, bf16) = match rest.strip_suffix("_bf16") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (n, k) = rest.split_once("_k")?;
    let (n, k) = (n.parse::<u32>().ok()?, k.parse::<u32>().ok()?);
    ([128, 256, 384].contains(&n) && [2560, 5120, 7168].contains(&k)).then_some((n, k, bf16))
}

/// The router logits `out[m, e] = sum_k x[m, k] w[e, k]` for `M <= 16` rows (decode): one wave32 per (row, expert), the lane's 16-byte chunks of the row summed in a fixed order
/// (`fma` chain over the steps, then the fixed DPP all-reduce tree of `wave_allreduce_w`): the result is bit-identical run to run, whatever the launch shape. A CTA is 8 waves = 8
/// experts of one row (grid x = N / 8, grid y = M). Kernargs: x @0 (`[M, K]` bf16), w @8 (`[N, K]` bf16), out @16 (`[M, N]` f32, or bf16), m @24 (i32, 1 ..= 16).
pub fn router_gemv(name: &str, n: u32, k: u32, bf16_out: bool) -> Function {
    assert!(k % 256 == 0 && n % 8 == 0);
    let mut b = FnBuilder::new(name, 256);
    b.arg("x", DType::Ptr, 0, 8);
    b.arg("w", DType::Ptr, 8, 8);
    b.arg("out", DType::Ptr, 16, 8);
    b.arg("m", DType::I32, 24, 4);
    b.ka_range(24, 1, 16);
    b.grid_is(0, Ext::c((n / 8) as i64));
    b.grid_is(1, Ext::ka(24));
    let kb = 2 * k as i64;
    let ob = if bf16_out { 2 } else { 4 };
    b.arg_tensor("x", Ext::ka(24) * Ext::c(kb));
    b.arg_tensor("w", Ext::c(n as i64 * kb));
    b.arg_tensor("out", Ext::ka(24) * Ext::c(n as i64 * ob));
    let (px, pw, po) = (b.let_(Op::KernargPtr { offset: 0 }), b.let_(Op::KernargPtr { offset: 8 }), b.let_(Op::KernargPtr { offset: 16 }));
    let m = b.let_(Op::KernargI32 { offset: 24 });
    let lane = Lane::new_w(&mut b, 32);
    let bx = b.let_(Op::WorkgroupIdX);
    let row = b.let_(Op::WorkgroupIdY);
    let expert = b.bind_i32((ev(bx) << 3) + lane.wave());
    let xb = b.bind_i32(ev(m) * kb as i32);
    let xb = b.read_first_lane(xb);
    let rx = b.buffer_desc_dyn(px, xb);
    let rw = b.buffer_desc(pw, (n as i64 * kb) as u32);
    let ob_ = b.bind_i32(ev(m) * (n as i64 * ob) as i32);
    let ob_ = b.read_first_lane(ob_);
    let ro = b.buffer_desc_dyn(po, ob_);
    let xoff = b.bind_i32(ev(row) * kb as i32 + (lane.lane() << 4));
    let woff = b.bind_i32(ev(expert) * kb as i32 + (lane.lane() << 4));
    let steps = k / 256;
    let mut acc: Option<ValueId> = None;
    // the buffer immediate offset is 12 bits: groups of 8 steps (4096 bytes) share a base
    let (mut xg, mut wg) = (xoff, woff);
    for s in 0..steps {
        let imm = (s % 8) * 512;
        if s > 0 && s % 8 == 0 {
            xg = b.bind_i32(ev(xoff) + (s * 512) as i32);
            wg = b.bind_i32(ev(woff) + (s * 512) as i32);
        }
        let xv = b.buffer_load_c(rx, Some(Opnd::Val(xg)), 0i32, imm, MemTy::B128, CachePolicy::NONE);
        let wv = b.buffer_load_c(rw, Some(Opnd::Val(wg)), 0i32, imm, MemTy::B128, CachePolicy::NONE);
        let (xf, wf) = (bf16x8_to_f32(&mut b, xv), bf16x8_to_f32(&mut b, wv));
        for i in 0..8 {
            acc = Some(match acc {
                None => b.mul_f32(xf[i], wf[i]),
                Some(a) => b.let_(Op::FmaF32(Opnd::Val(xf[i]), Opnd::Val(wf[i]), Opnd::Val(a))),
            });
        }
    }
    let total = wave_allreduce_w(&mut b, 32, DppAluOp::AddF32, acc.expect("K >= 256"));
    // lane 0 stores the logit of (row, expert)
    let l0 = b.cmp(CmpPred::Eq, CmpTy::I32, lane.lane, 0);
    let off = b.bind_i32((ev(row) * n as i32 + ev(expert)) * ob as i32);
    let off = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(l0), a: Opnd::Val(off), b: Opnd::I32(OOB) });
    if bf16_out {
        let v = b.cvt_pk_bf16_f32(total, total);
        b.buffer_store_c(ro, Some(Opnd::Val(off)), 0i32, 0, v, MemTy::U16, false, CachePolicy::NONE);
    } else {
        let v = b.bitcast_i32(total);
        b.buffer_store_c(ro, Some(Opnd::Val(off)), 0i32, 0, v, MemTy::B32, false, CachePolicy::NONE);
    }
    let mut f = finish(b.finish());
    f.kd.push(("out_type".into(), if bf16_out { 2 } else { 1 }));
    f
}

// ------------------------------------------------------------------------------------------------------------------------------ split-K reduce

/// `gemm_splitk_reduce_g1250_s<S>`: S.
pub fn reduce_spec_of(name: &str) -> Option<u32> {
    let s = name.strip_prefix("gemm_splitk_reduce_g1250_s")?.parse::<u32>().ok()?;
    (2..=16).contains(&s).then_some(s)
}

/// The sum of the `S` FP32 partials `part[S, M, N]` (the outputs of the `_splitk` GEMM kernels) in split order, rounded to bf16 `out[M, N]`: a lane owns 4 consecutive elements (S
/// 16-byte loads, one 8-byte store), 256 lanes per CTA = 1024 elements. Kernargs: part @0, out @8, m @16, n @20 (i32; `M N` a multiple of 4, `M <= 256`, `N <= 16384`).
pub fn splitk_reduce(name: &str, splits: u32) -> Function {
    let mut b = FnBuilder::new(name, 256);
    b.arg("part", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("m", DType::I32, 16, 4);
    b.arg("n", DType::I32, 20, 4);
    b.ka_range(16, 1, 256);
    b.ka_range(20, 4, 16384);
    let mn = Ext::ka(16) * Ext::ka(20);
    b.grid_is(0, mn.clone().ceil_div(1024));
    b.arg_tensor("part", mn.clone() * Ext::c(4 * splits as i64));
    b.arg_tensor("out", mn.clone() * Ext::c(2));
    let (pp, po) = (b.let_(Op::KernargPtr { offset: 0 }), b.let_(Op::KernargPtr { offset: 8 }));
    let (m, n) = (b.let_(Op::KernargI32 { offset: 16 }), b.let_(Op::KernargI32 { offset: 20 }));
    let total = b.bind_i32(ev(m) * ev(n));
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let idx = b.bind_i32(((ev(bx) << 8) + ev(tid)) << 2);
    let t4 = b.bind_i32(ev(total) << 2);
    let pbytes = b.bind_i32(ev(t4) * splits as i32);
    let pbytes = b.read_first_lane(pbytes);
    let rp = b.buffer_desc_dyn(pp, pbytes);
    let t2 = b.bind_i32(ev(total) << 1);
    let t2 = b.read_first_lane(t2);
    let ro = b.buffer_desc_dyn(po, t2);
    let off0 = b.bind_i32(ev(idx) << 2);
    let mut sum: Vec<Option<ValueId>> = vec![None; 4];
    for s in 0..splits as i32 {
        let off = if s == 0 { off0 } else { b.bind_i32(ev(off0) + ev(t4) * s) };
        let v = b.buffer_load_c(rp, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        for i in 0..4u8 {
            let d = b.frag_slice(Opnd::Val(v), i, 1);
            let f = b.bitcast_f32(d);
            sum[i as usize] = Some(match sum[i as usize] {
                None => f,
                Some(a) => b.add_f32(a, f),
            });
        }
    }
    let s: Vec<ValueId> = sum.into_iter().map(|x| x.expect("S >= 2")).collect();
    let w0 = b.cvt_pk_bf16_f32(s[0], s[1]);
    let w1 = b.cvt_pk_bf16_f32(s[2], s[3]);
    let f2 = b.frag2(w0, w1);
    let ooff = b.bind_i32(ev(idx) << 1);
    b.buffer_store_c(ro, Some(Opnd::Val(ooff)), 0i32, 0, f2, MemTy::B64, false, CachePolicy::NONE);
    let mut f = finish(b.finish());
    f.kd.push(("out_type".into(), 2));
    f
}

/// `gemm_zero_g1250_bf16`: zeroes `nbytes` bytes of `c` (the `C [M, N]` bf16 of the `_splitka` split-K GEMMs, which add into it with packed atomics): a lane stores 16 zero bytes, 4096 bytes per CTA of 256 lanes
/// (the buffer descriptor drops the lanes past `nbytes`). Kernargs: c @0, nbytes @8 (i32, a multiple of 16).
pub fn zero_bf16(name: &str) -> Function {
    let mut b = FnBuilder::new(name, 256);
    b.arg("c", DType::Ptr, 0, 8);
    b.arg("nbytes", DType::I32, 8, 4);
    b.ka_range(8, 16, 1 << 28);
    b.grid_is(0, Ext::ka(8).ceil_div(4096));
    b.arg_tensor("c", Ext::ka(8));
    let pc = b.let_(Op::KernargPtr { offset: 0 });
    let nbytes = b.let_(Op::KernargI32 { offset: 8 });
    let nb = b.read_first_lane(nbytes);
    let rc = b.buffer_desc_dyn(pc, nb);
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let off = b.bind_i32(((ev(bx) << 8) + ev(tid)) << 4);
    let z = b.c_i32(0);
    let f4 = b.frag4(z, z, z, z);
    b.buffer_store_c(rc, Some(Opnd::Val(off)), 0i32, 0, f4, MemTy::B128, false, CachePolicy::NONE);
    let mut f = finish(b.finish());
    f.kd.push(("out_type".into(), 2));
    f
}

/// `gemm_splitk_reduce_g1250_s<S>_w8`: [`splitk_reduce`] with 8 consecutive elements per lane (2048 per CTA of 256 lanes): the `2 S` 16-byte loads of the lane are ALL issued before the first add (one wait for the whole
/// batch instead of a load -> wait -> add chain per split), the 8 sums in split order (bit-identical to the 4-element form) are packed and stored with ONE 16-byte store. Kernargs as `splitk_reduce`
/// (`M N` a multiple of 8, `M <= 256`, `N <= 16384`).
pub fn splitk_reduce_w8(name: &str, splits: u32) -> Function {
    let mut b = FnBuilder::new(name, 256);
    b.arg("part", DType::Ptr, 0, 8);
    b.arg("out", DType::Ptr, 8, 8);
    b.arg("m", DType::I32, 16, 4);
    b.arg("n", DType::I32, 20, 4);
    b.ka_range(16, 1, 256);
    b.ka_range(20, 8, 16384);
    let mn = Ext::ka(16) * Ext::ka(20);
    b.grid_is(0, mn.clone().ceil_div(2048));
    b.arg_tensor("part", mn.clone() * Ext::c(4 * splits as i64));
    b.arg_tensor("out", mn.clone() * Ext::c(2));
    let (pp, po) = (b.let_(Op::KernargPtr { offset: 0 }), b.let_(Op::KernargPtr { offset: 8 }));
    let (m, n) = (b.let_(Op::KernargI32 { offset: 16 }), b.let_(Op::KernargI32 { offset: 20 }));
    let total = b.bind_i32(ev(m) * ev(n));
    let tid = b.let_(Op::WorkitemId);
    let bx = b.let_(Op::WorkgroupIdX);
    let idx = b.bind_i32(((ev(bx) << 8) + ev(tid)) << 3);
    let t4 = b.bind_i32(ev(total) << 2);
    let pbytes = b.bind_i32(ev(t4) * splits as i32);
    let pbytes = b.read_first_lane(pbytes);
    let rp = b.buffer_desc_dyn(pp, pbytes);
    let t2 = b.bind_i32(ev(total) << 1);
    let t2 = b.read_first_lane(t2);
    let ro = b.buffer_desc_dyn(po, t2);
    let off0 = b.bind_i32(ev(idx) << 2);
    // all the loads first
    let mut loads: Vec<[ValueId; 2]> = Vec::new();
    for s in 0..splits as i32 {
        let off = if s == 0 { off0 } else { b.bind_i32(ev(off0) + ev(t4) * s) };
        let lo = b.buffer_load_c(rp, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
        let hi = b.buffer_load_c(rp, Some(Opnd::Val(off)), 0i32, 16, MemTy::B128, CachePolicy::NONE);
        loads.push([lo, hi]);
    }
    let mut sum: Vec<Option<ValueId>> = vec![None; 8];
    for l in &loads {
        for (h, &v) in l.iter().enumerate() {
            for i in 0..4u8 {
                let d = b.frag_slice(Opnd::Val(v), i, 1);
                let f = b.bitcast_f32(d);
                let k = 4 * h + i as usize;
                sum[k] = Some(match sum[k] {
                    None => f,
                    Some(a) => b.add_f32(a, f),
                });
            }
        }
    }
    let sv: Vec<ValueId> = sum.into_iter().map(|x| x.expect("S >= 2")).collect();
    let w: Vec<ValueId> = (0..4).map(|k| b.cvt_pk_bf16_f32(sv[2 * k], sv[2 * k + 1])).collect();
    let f4 = b.frag4(w[0], w[1], w[2], w[3]);
    let ooff = b.bind_i32(ev(idx) << 1);
    b.buffer_store_c(ro, Some(Opnd::Val(ooff)), 0i32, 0, f4, MemTy::B128, false, CachePolicy::NONE);
    let mut f = finish(b.finish());
    f.kd.push(("out_type".into(), 2));
    f
}
