//! Kernel selection for the gfx1250 MXFP4 GEMM (C[M][N] f32 = A[M][K] x B[N][K]^T, fp4 operands with E8M0 block-32 scales) from the output / K shape.
//! The rules are the measured dispatch table of docs/mxfp4-gemm-gfx1250-plan.md (MI450 node, 2026-11-20 .. 22, paired against the vendor f4gemm); every choice
//! names a kernel that satisfies its own launch contract for the shape (tile divisibility, the cluster grid, K slots), so a host following `choose` never
//! trips a LAUNCH-REFUSED.
//!
//! SAFETY: the vendor `f4gemm` 256 x 256 persistent kernel is never an acceptable answer at K <= 512 (`vendor_ps_safe`): backend's path-sensitive barrier-count proof shows that with a single K iteration it
//! leaves a cluster barrier waiting for workgroups that never signal it (a cluster hang). The dispatch functions keep one of OUR kernels there even where the vendor would be faster (tested for every skinny shape
//! and the tile-divisible general shapes); a `None` means "no kernel of ours accepts the shape": refuse the launch, do not fall back to the vendor kernel.

/// One dispatch decision: the kernel, its workgroup tile (the host's `BM BN` arguments), the cluster launch shape and the host options it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F4Choice {
    pub kernel: &'static str,
    /// the workgroup tile (rows of A, rows of B) and threads per workgroup: the host arguments `BM BN THREADS`
    pub block: (i32, i32, i32),
    /// work-groups per cluster (x, y) the launch must use (`CLUSTER=cx,cy`), None = no cluster
    pub cluster: Option<(i32, i32)>,
    /// persistent grid (host `PERSIST` default = min(256, tiles); the carried first stage needs K = an even number of 512-K slots)
    pub persistent: bool,
    /// the output is bf16 (host `OUT_BF16=1`) and B is pre-shuffled (host `BPRESHUF=<b_preshuffle>`, 0 = natural layout)
    pub out_bf16: bool,
    pub b_preshuffle: u8,
    /// the E8M0 scales of A and B in the aiter layout [rows / 32][K / 128][32 rows][4 bytes] (host `SCALE_SHUF=1`; metadata `.amdc_scale_preshuffle: 1`)
    pub scale_shuffle: bool,
}

const D: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles";
const M4: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock";
const PCC: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry";
const T128: &str = "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles";
const T256X128: &str = "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock";

const PCC_S: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1";
const T256X128_S: &str = "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_sshuf_row1";
const M4_S: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_sshuf_row1";
const M4_BF16_S: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_sshuf_row1";
const M4_BF16: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64";
/// the bf16-output persistent kernels (swap, B pre-shuffled, 128-column staging chunks with the diagonal lane rotation): the multi-tile shapes, natural / aiter `shuffle_scale_f4` scale layout
const PCC_BF16: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag";
const PCC_BF16_S: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1";
/// the same with the epilogue staged and stored in two pipelined 64-row halves: K = 2048 (4 windows per tile, the epilogue is the larger part of the tile): MI450 node quiet, min of 10: 8192^2 31.98 vs 33.32 us (-4.0 %), 16384^2 125.74 vs 127.74 (-1.6 %), 8192 x 16384 62.44 vs 64.85 (-3.7 %), 16384 x 8192 62.26 vs 65.08 (-4.3 %); at K >= 3072 it is 1 - 3 % SLOWER
/// K >= 4096: the vendor-pattern window (loads interleaved with the WMMAs, per-slot address registers, split cluster barrier, VGPR-window grouping) in the relaxed scheduling mode 2 (backend's verified plan):
/// MI450 node quiet, 2026-11-23, min of 8 alternating reps, bit-exact: f32 8192^2 x 4096 58.54 -> 56.06 us (-4.2 %), 8192^3 100.71 -> 97.23 (-3.5 %), 16384^2 x 4096 228.82 -> 218.73 (-4.4 %), x 8192 438.15 -> 415.32 (-5.2 %); bf16 8192^2 x 4096 52.13 -> 50.96 (-2.2 %), 8192^3 95.00 -> 93.32 (-1.8 %), 16384^2 x 4096 207.80 -> 199.62 (-3.9 %), x 8192 409.83 -> 391.29 (-4.5 %). At K = 2048 it is neutral (f32 -0 .. -1.4 %, bf16 -0.4 .. -1.6 %: the shipped kernels stay), K in (2048, 4096) is not measured.
const PCC_S_V2: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg";
const PCC_BF16_S_V2: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg";
/// The vendor's bf16 staging (decoded from its epilogue): rows of 272 bytes (256 + 16 of padding: conflict-free `ds_store_b128` with one base register, no rotation VALU), the wave tile staged and stored in two 64-row halves, each
/// stored by a tensor store whose TILE is 272 bytes wide over a TENSOR extent of 256 bytes (the store reads the LDS rows at the 272-byte pitch, the hardware drops the 16 bytes beyond the extent), on top of the window kernel: MI450 node quiet, min of 8,
/// bit-exact: 8192^2 x 2048 32.27 -> 31.74 us, x 4096 51.27 -> 49.68, 8192^3 93.87 -> 92.25, 16384^2 x 2048 126.10 -> 122.46, x 4096 200.28 -> 197.09, x 8192 392.42 -> 387.41 (-1.3 .. -3.1 % against the shipped hv / window kernels).
const PCC_BF16_P_S: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg";
/// the same with three live fragment sets in the spread window (`sp3`: no `s_wait_alu` WAR waits), the wave order transposed (`wo2`) and the A ring starting at 30,720 (`sega`: the offset measured to lower the LDS stall): LDS 325,632 B.
/// At the power cap (2.5 kW, sustained >= 6 s: tools/mi450/energy_ab.sh) the kernel is energy bound and wins 7 - 9 % over `PCC_BF16_P_S` everywhere in the persistent bf16 domain (us, shipped -> this (vendor B)): 8192^2 x K 2048 35.4 -> 33.0 (34.1), 3072 46.8 -> 43.5 (44.0), 4096 58.0 -> 53.4 (52.1), 6144 80.9 -> 74.4 (73.2), 8192 104.2 -> 94.4 (90.4); 16384 x 8192 x 8192 210.2 -> 194.0 (174.4); 16384^2 x 2048 141.1 -> 130.1 (131.5), 3072 186.3 -> 171.8 (163.0), 4096 232.4 -> 213.2 (195.4), 6144 325.5 -> 302.2 (274.6), 8192 422 -> 394.9 (346.4), 12288 613.7 -> 572.9 (528.9), 16384 814.2 -> 757.8 (678.6); bit-exact on 17 shapes. 12-launch bursts hide it (and show +3 % at 8192^2 x 4096 / 16384^2 x 4096): the shipped kernel loses 8 - 17 % to throttling sustained, the vendor 1 - 2 %.
const PCC_BF16_P_S3: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega";
const PCC_BF16_P_S3_ZC: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_zc_xb2";
/// `PCC_BF16_P_S3` with the activation ring loaded by two HALF-ROW TDMs (128-byte requests: the vendor's A-operand request shape; `hreqb`): sustained (MI450 node / MI450 node docker, >= 5 s, 2 rounds, us plain -> this): 4096^2 x 8192 26.3 -> 23.6
/// (-10 %), x 4096 14.4 -> 13.7 (-4.7 %); 2048 x 8192 x 8192 26.2 -> 23.8 (-9 %); 8192 x 2048 x 8192 26.3 -> 23.6 (-10 %), x 4096 14.4 -> 13.7 (-4.5 %); 4096 x 8192 x 8192 47.95 -> 46.6 (-2.9 %); 8192^3 99.5 -> 94.2 (-5 %);
/// it loses at many tiles per CU and long K (16384 x 8192 x 8192 +1.2 %, 16384^2 x 8192 +3.5 %, x 12288 +5 %, 8192^2 x 16384 +8.4 %) and is neutral at K <= 6144: used only where it wins; bit-exact on 9 shapes.
#[allow(dead_code)]   // OUT of the dispatch (a PMC pass hung it at 16384^2 x 8192 on MI450 node; root cause open): exp-only as `exp_<name>`
const PCC_BF16_P_S3H: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega_hreqb";
/// The 4-slot (256-K stages) persistent loops for callers holding BOTH operands in aiter's ABpreShuffle layout (`BPRESHUF=3`, metadata `.amdc_b_preshuffle: 3`) or weights-only in aiter's BpreShuffle layout
/// (`BPRESHUF=6`, metadata `.amdc_b_preshuffle: 6`): 2-stage carry (`_vcarry_vlite`) with the 2-half `64 x 272` `pad272` epilogue in dead ring slots 2 & 3 (34 KiB A-slot stride), transposed wave order (`_wo2`),
/// zero-C peeled first step (`_zc` at `K >= 3072`), `SCHED_MODE` bit 2 (`_xb2`), and column-first 16 x 16 block raster walk (`_rastc`) when `M / 256` is a power of two.
const PCC_BF16_AB_V4: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_persist_static_vloop_pre3_vchunk_vfour_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg";
const PCC_BF16_AB_VL: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2_cfe_mulshl_tdmh_whold8_msbtie";
const PCC_BF16_AB_VL_ZC: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie";
const PCC_BF16_AB_RASTC: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold8_msbtie";
const PCC_BF16_AB_RASTC_S4: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide";
const PCC_BF16_BNAT_VL: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_xb2_cfe_mulshl_tdmh_whold8_msbtie";
const PCC_BF16_BNAT_VL_ZC: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie";
const PCC_BF16_BNAT_RASTC: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold8_msbtie";
const PCC_BF16_BNAT_RASTC_S4: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_persist_static_vloop_pre3_vcarry_vlite_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_rastc_cfe_mulshl_tdmh_whold12_msbtie_sbg_ord4_rwide";
const M4_BF16_AB_1T: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie";
const M4_BF16_BNAT_1T: &str = "gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_pad272_static_vloop_pre3_vnocarry_vnocarry2_brm_wo2_mode2_msbg_sshuf_row1_vrow1_nat_vsch_vrg_zc_xb2_cfe_mulshl_tdmh_whold8_msbtie";
const M4_BF16_AB: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const M4_BF16_BNAT: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const T256X128_BF16_AB: &str = "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const T256X128_BF16_BNAT: &str = "gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const T128_BF16_AB: &str = "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const T128_BF16_BNAT: &str = "gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const D_BF16_AB: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_bf16_cw64_pre3_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const D_BF16_BNAT: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl";
const PCC_BF16_HV_S: &str = "gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_hv_sshuf_row1";

/// The same table for scales in aiter's `shuffle_scale_f4` layout (host `SCALE_SHUF=1`): the persistent and the 256 x 128 cluster kernels read the scales from 128-byte lines instead of 16-byte rows and run 5 - 17 % faster
/// (8192^3 107.5 -> 100.9 us, 4096 x 2048 x 4096 11.8 -> 9.6 us); the other rows have no shuffled-scale kernel and keep their natural-layout choice.
pub fn choose_shuffled(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    let c = choose(m, n, k)?;
    let kernel = if c.kernel == PCC {
        if k >= 4096 { PCC_S_V2 } else { PCC_S }
    } else if c.kernel == T256X128 {
        T256X128_S
    } else if c.kernel == M4 {
        M4_S
    } else if c.kernel == D && k >= 4096 && m % 1024 == 0 && n % 1024 == 0 && (144..=256).contains(&((m / 256) * (n / 256))) {
        // 144 .. 256 tiles on a 4 x 4 grid with many K iterations: the one-tile multicast kernel on shuffled scales beats the non-cluster kernel by 3 - 4 % (MI450 node 3072^2: K 4096 13.1 vs 13.7 us, K 8192 21.5 vs 22.1)
        M4_S
    } else {
        return Some(c);
    };
    Some(F4Choice { kernel, scale_shuffle: true, ..c })
}

/// bf16 output with B / SB in OUR OWN pre-shuffled layout (`BPRESHUF=1`: B rows with bits 3 / 4 exchanged per 32-row block, SB rows permuted the same way, then aiter's `shuffle_scale_f4`; NOT aiter's
/// `shuffle_weight_f4` 16 x 16 tiles) and A / SA aiter-compatible (row-major A, `shuffle_scale_f4` SA) (host `OUT_BF16=1 BPRESHUF=1 SCALE_SHUF=1 CLUSTER=4,4`): the bf16 single-tile kernel with shuffled scales (4096^2 x 2048 9.38 -> 8.83 us, 3072^2 x 2048 8.55 -> 8.11), else `choose_shuffled`.
pub fn choose_bf16_shuffled(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    // exactly one 256 x 256 tile per CU (256 tiles) on the persistent grid the carry kernel accepts (K a multiple of 1024, >= 2048, 256 workgroups = TX x GYS): the energy-lean persistent kernel beats the
    // single-tile kernel SUSTAINED (MI450 node docker, >= 5 s per run, 2.5 kW cap, us M4-S -> P_S3 (vendor): 4096^2 x K 2048 9.55 -> 9.0 (8.8), 3072 12.5 -> 11.5 (11.1), 4096 15.4 -> 14.0 (12.8), 6144 21.6 -> 19.1 (17.7),
    // 2048 x 8192 x 4096 15.3 -> 13.9, 8192 x 2048 x 4096 15.5 -> 13.9, 2048 x 8192 x 8192 27.5 -> 24.0 (21.9): -6 .. -13 %)
    if m > 0 && n > 0 && m % 256 == 0 && n % 256 == 0 && (m / 256) % 4 == 0 && (n / 256) % 4 == 0 && (m / 256) * (n / 256) == 256 && k % 1024 == 0 && k >= 2048 && k <= 8192 {
        let tx = n / 256;
        if 256 % tx == 0 && (256 / tx) % 4 == 0 && (m / 256) % (256 / tx) == 0 {
            return Some(F4Choice { kernel: PCC_BF16_P_S3_ZC, block: (256, 256, 128), cluster: Some((4, 4)), persistent: true, out_bf16: true, b_preshuffle: 1, scale_shuffle: true });
        }
    }
    let c = choose_bf16(m, n, k)?;
    if c.kernel == M4_BF16 {
        Some(F4Choice { kernel: M4_BF16_S, scale_shuffle: true, ..c })
    } else if c.kernel == PCC_BF16 {
        // every persistent bf16 shape: the energy-lean window kernel + zero-C + SCHED_MODE bit 2 (sustained -1.8 .. -2.9 % over PCC_BF16_P_S3 across 4096^3 .. 16384^3)
        Some(F4Choice { kernel: PCC_BF16_P_S3_ZC, scale_shuffle: true, ..c })
    } else {
        choose_shuffled(m, n, k)
    }
}

fn pick_aiter(
    m: i64,
    n: i64,
    k: i64,
    mode: u8,
    k_1t: &'static str,
    k_vl: &'static str,
    k_zc: &'static str,
    k_rastc: &'static str,
    k_m4: &'static str,
    k_t256x128: &'static str,
    k_t128: &'static str,
    k_d: &'static str,
) -> Option<F4Choice> {
    if m <= 0 || n <= 0 || k <= 0 || k % 512 != 0 {
        return None;
    }
    // 256 tiles of 256 x 128 on a 4 x 4 cluster (`4096 x 2048`, `2048 x 4096`): fills all 256 CUs with 1 tile per CU
    if m % 256 == 0 && n % 128 == 0 && (m / 256) * (n / 128) == 256 && (m / 256) % 4 == 0 && (n / 128) % 4 == 0 {
        return Some(F4Choice { kernel: k_t256x128, block: (256, 128, 128), cluster: Some((4, 4)), persistent: false, out_bf16: true, b_preshuffle: mode, scale_shuffle: true });
    }
    // 128 x 128 non-cluster (`ks4_s2`, `K >= 512`) for 256-tile `128x128` outputs (`2048^3`, `1024x4096`, `4096x1024`) and 128-aligned shapes not 256-aligned (`16000x16384`)
    if m % 128 == 0 && n % 128 == 0 && ((m / 128) * (n / 128) == 256 || m % 256 != 0 || n % 256 != 0) {
        return Some(F4Choice { kernel: k_t128, block: (128, 128, 128), cluster: None, persistent: false, out_bf16: true, b_preshuffle: mode, scale_shuffle: true });
    }
    if m % 256 != 0 || n % 256 != 0 {
        return None;
    }
    let (tx, ty) = (n / 256, m / 256);
    let tiles = tx * ty;
    let grid4 = tx % 4 == 0 && ty % 4 == 0;
    if grid4 && k % 1024 == 0 && k >= 2048 {
        // 257 .. 512 tiles (two waves of workgroups): the non-persistent 1-tile `vloop` beats every other kernel of the table on the BpreShuffle layout when the persistent kernel does not apply (`256 % tx != 0`:
        // `4096x7168` = 28 x 16 tiles, 224 persistent workgroups would idle 32 CUs) and from `K >= 5120` also where it does (MI450 `e08`, hipGraph cold, us 1-tile `vloop` / persistent / old `M4_BF16_BNAT` / aiter ASM, bit-exact:
        // `4096x7168x7168` 38.9 / 40.4 / 50.4 / 40.0 (1.03x), `4096x8192x7168` 39.0 / 44.4 / 52.0 / 44.2 (1.13x), `2048x14336x7168` 39.1 / 41.5 / 50.8 / 40.4 (1.03x), `3072x7168x7168` 36.6 / - / 46.3 / 32.4 (0.89x),
        // `4096x7168x3072` 20.0 / - / 29.0 / 22.0 (1.10x), `4096x7168x4096` 25.5 / - / 34.5 / 25.6 (1.00x); at `K = 4096` the persistent kernel is 4 % faster where it applies)
        let one_tile_2w = mode == 6 && tiles > 256 && tiles <= 512 && k >= 3072 && (k >= 5120 || !(256 % tx == 0 && (256 / tx) % 4 == 0 && ty % (256 / tx) == 0));
        if (tiles == 256 && k >= 3072) || one_tile_2w {
            // 1 tile per WGP (`4096^3`, `2048x8192`, `8192x2048`): non-persistent 1-tile `vloop` eliminates the carried dummy next-tile TDM loads (`12.49` vs vendor B `12.71 us` at `4096^3`)
            return Some(F4Choice { kernel: k_1t, block: (256, 256, 128), cluster: Some((4, 4)), persistent: false, out_bf16: true, b_preshuffle: mode, scale_shuffle: true });
        }
        if tiles >= 256 && 256 % tx == 0 && (256 / tx) % 4 == 0 && ty % (256 / tx) == 0 {
            let bw = tx.min(16);
            let bh = 256 / bw;
            let rastc_ok = ty & (ty - 1) == 0 && tx % bw == 0 && ty % bh == 0;
            let kernel = if k == 2048 { k_vl } else if rastc_ok { k_rastc } else { k_zc };
            return Some(F4Choice { kernel, block: (256, 256, 128), cluster: Some((4, 4)), persistent: true, out_bf16: true, b_preshuffle: mode, scale_shuffle: true });
        }
    }
    // Non-persistent `ks4_s2` (`K >= 512, K % 512 == 0`, safely covering `K = 512` where `vendor_ps` hangs, `K = 1024, 1536`, `< 256` tiles like `3072^2` / `4096x2048`, and non-persistent grids)
    if grid4 {
        Some(F4Choice { kernel: k_m4, block: (256, 256, 128), cluster: Some((4, 4)), persistent: false, out_bf16: true, b_preshuffle: mode, scale_shuffle: true })
    } else if m % 128 == 0 && n % 128 == 0 && tiles < 128 {
        Some(F4Choice { kernel: k_t128, block: (128, 128, 128), cluster: None, persistent: false, out_bf16: true, b_preshuffle: mode, scale_shuffle: true })
    } else {
        Some(F4Choice { kernel: k_d, block: (256, 256, 128), cluster: None, persistent: false, out_bf16: true, b_preshuffle: mode, scale_shuffle: true })
    }
}

/// The dispatch for callers holding BOTH operands in the vendor's ABpreShuffle layout (aiter): A and B in 16 x 16-byte tiles `[row / 16][byte / 16][row % 16][byte % 16]` in natural row order, both scale matrices
/// in aiter's `shuffle_scale_f4` layout; host `OUT_BF16=1 BPRESHUF=3 SCALE_SHUF=1`; metadata `.amdc_b_preshuffle: 3`. Covers persistent multi-tile (`>= 256` tiles, `K >= 2048`), 1-tile/WGP (`4096^3`), and non-persistent
/// `< 256` tiles / `K < 2048` (`K >= 512, K % 512 == 0`, safely covering `K = 512`).
pub fn choose_bf16_ab_shuffled(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    pick_aiter(m, n, k, 3, M4_BF16_AB_1T, PCC_BF16_AB_VL, PCC_BF16_AB_VL_ZC, PCC_BF16_AB_RASTC_S4, M4_BF16_AB, T256X128_BF16_AB, T128_BF16_AB, D_BF16_AB)
}

/// The dispatch for callers holding weights in the vendor's BpreShuffle layout (aiter `shuffle_weight_f4`: B in 16 x 16-byte tiles in natural row order, row-major A activations, plain `shuffle_scale_f4` SA and SB);
/// host `OUT_BF16=1 BPRESHUF=6 SCALE_SHUF=1`; metadata `.amdc_b_preshuffle: 6`. Sustained on MI450 (gfx1250) (2.5 kW cap): `4096^3` `12.49` vs vendor B `12.71 us` (`-1.7 %`), `8192^3` `85.0` vs `89.3 us` (`-4.8 %`),
/// `16384^2 x 4096` `190.1` vs `191.4` (`-0.7 %`), `16384^2 x 8192` `344.2` vs `343.6` (`+0.2 %`), `16384^3` `666.9` vs `673.9` (`-1.0 %`), plus non-persistent `< 256` tiles / `K < 2048` (`K >= 512`).
pub fn choose_bf16_aiter_b_shuffled(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    pick_aiter(m, n, k, 6, M4_BF16_BNAT_1T, PCC_BF16_BNAT_VL, PCC_BF16_BNAT_VL_ZC, PCC_BF16_BNAT_RASTC_S4, M4_BF16_BNAT, T256X128_BF16_BNAT, T128_BF16_BNAT, D_BF16_BNAT)
}

/// bf16 output (the vendor`s output type; the host passes `OUT_BF16=1` and B pre-shuffled, `BPRESHUF=1`, `CLUSTER=4,4`): where it wins over every f32 kernel. The drain of a tile`s f32 C is HBM-write bound when all
/// CUs finish together (one tile per CU), so halving the bytes pays for the longer staging: 256 x 256 tiles in 144 .. 256 on a 4 x 4 grid, K <= 8192 (MI450 node: 4096^2 x 1024 6.35 us = 0.97 x the vendor, f32 8.7 - 9.4; MI450 node: 4096^2 x K4096 13.2 vs f32 PCC-S 14.6 - 15.1, K 8192 22.4 vs 23.6;
/// 3072^2 x 2048 8.5 vs 9.2); everything else falls back to the f32 table (`choose`), whose kernels stay faster at more tiles per CU (the drain overlaps the next tile there).
pub fn choose_bf16(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    if k % 512 != 0 || m <= 0 || n <= 0 {
        return None;
    }
    if m % 256 == 0 && n % 256 == 0 && (m / 256) % 4 == 0 && (n / 256) % 4 == 0 {
        let t = (m / 256) * (n / 256);
        if (144..=256).contains(&t) && k <= 8192 {
            return Some(F4Choice { kernel: M4_BF16, block: (256, 256, 128), cluster: Some((4, 4)), persistent: false, out_bf16: true, b_preshuffle: 1, scale_shuffle: false });
        }
    }
    let c = choose(m, n, k)?;
    if c.kernel == PCC {
        // multi-tile shapes: the persistent bf16 kernel with the conflict-free (diagonal) staging (MI450 node, quiet GPU, 2026-11-23, min of 10: 8192^2 x 4096 55.3 us natural scales / 51.6 on the vendor scale layout vs the
        // f32 PCC-S 58.7 and the vendor 51.6; 8192^3 101.8 / 95.2 vs 100.7 f32 and 88.6 vendor): the output bytes are the vendor`s and the staging no longer costs more than the f32 drain
        return Some(F4Choice { kernel: PCC_BF16, out_bf16: true, b_preshuffle: 1, ..c });
    }
    Some(c)
}

/// The kernel for an M x N x K GEMM, or None when no kernel of the family accepts the shape (M, N multiples of 128 / 256, K a multiple of 512).
pub fn choose(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    if m <= 0 || n <= 0 || k <= 0 || k % 512 != 0 {
        return None;
    }
    let tiles = |bm: i64, bn: i64| if m % bm == 0 && n % bn == 0 { Some((m / bm) * (n / bn)) } else { None };
    // exactly one tile per CU of a smaller tile shape: the fixed cost (prologue / epilogue) dominates and a tile that fills the 256 CUs wins
    if tiles(128, 128) == Some(256) {
        return Some(F4Choice { kernel: T128, block: (128, 128, 128), cluster: None, persistent: false, out_bf16: false, b_preshuffle: 0, scale_shuffle: false });
    }
    if tiles(256, 128) == Some(256) && (m / 256) % 4 == 0 && (n / 128) % 4 == 0 {
        return Some(F4Choice { kernel: T256X128, block: (256, 128, 128), cluster: Some((4, 4)), persistent: false, out_bf16: false, b_preshuffle: 0, scale_shuffle: false });
    }
    if let Some(t) = tiles(256, 256) {
        let grid4 = (m / 256) % 4 == 0 && (n / 256) % 4 == 0;
        // many tiles: the persistent 4 x 4 multicast kernel with the carried first stage
        // the host`s default persistent grid is 256 workgroups = TX x GYS: GYS = 256 / TX must be a multiple of the cluster rows (4) and divide the tile rows
        let tx = n / 256;
        let gys_ok = 256 % tx == 0 && (256 / tx) % 4 == 0 && (m / 256) % (256 / tx) == 0;
        if t >= 256 && grid4 && gys_ok && k % 1024 == 0 && k >= 2048 {
            return Some(F4Choice { kernel: PCC, block: (256, 256, 128), cluster: Some((4, 4)), persistent: true, out_bf16: false, b_preshuffle: 0, scale_shuffle: false });
        }
        // one 256 x 256 tile per CU with a K the carry does not accept: the multicast kernel without it
        if t == 256 && grid4 && k % 1024 != 0 {
            return Some(F4Choice { kernel: M4, block: (256, 256, 128), cluster: Some((4, 4)), persistent: false, out_bf16: false, b_preshuffle: 0, scale_shuffle: false });
        }
        return Some(F4Choice { kernel: D, block: (256, 256, 128), cluster: None, persistent: false, out_bf16: false, b_preshuffle: 0, scale_shuffle: false });
    }
    None
}

/// The skinny-M (decode) kernels: the activation rows M (<= 128) are padded to a multiple of 64 (`skinny_m_pad`: the A and A-scale buffers hold that many rows, rows >= M of C are undefined), the
/// weights N x K (K a multiple of 512) are streamed once by tiles of 32 / 64 weight rows, bf16 output, natural layouts, no cluster, no persistent grid. `None` = the vendor kernel is as good or better
/// (MI450 node, 2026-11-22, paired, bit-exact; the table is in docs/mxfp4-gemm-gfx1250-plan.md): M <= 64 wins everywhere measured except N >= 24576 with K > 2048 (36864 x 7168: 1.6 x); 64 < M <= 128 wins
/// only for N <= 8192 (N = 16384 squares: 1.5 x, N >= 24576: 1.0 - 2.7 x).
/// SAFETY: the vendor `f4gemm` 256 x 256 persistent kernel must NEVER be used at K <= 512 (backend's path-sensitive barrier-count proof: with a single K iteration the vendor kernel leaves a cluster barrier
/// waiting for workgroups that never signal it: a cluster hang). Every dispatch function therefore keeps our own kernel as the answer at K <= 512 even where the vendor would be faster (a `None` from a
/// dispatch function at K <= 512 means "no kernel of ours accepts the shape" and the caller must refuse the launch, never fall back to the vendor kernel).
pub fn vendor_ps_safe(k: i64) -> bool {
    k > 512
}

pub fn choose_skinny(m: i64, n: i64, k: i64) -> Option<F4Choice> {
    if m < 1 || m > 128 || n < 32 || n % 32 != 0 || k % 512 != 0 || k < 512 {
        return None;
    }
    // the vendor-preference rules apply only where the vendor kernel may run at all
    if vendor_ps_safe(k) && ((m > 64 && n > 8192) || (k > 2048 && n >= 24576)) {
        return None;
    }
    // K <= 2048 and N a multiple of 64: 64 weight rows per workgroup, 2 slots (the small-K / large-N shapes: fewer workgroups, less fixed work); else 32 rows with a 4-slot lazy ring (needs K >= 1536)
    let (kernel, bn) = if k <= 2048 && n % 64 == 0 {
        ("gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7", 64)
    } else if k >= 1536 {
        ("gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7", 32)
    } else {
        // K < 1536 with N not a multiple of 64 (K = 512 / 1024): the 32-row tile with a 2-slot ring (K >= 512)
        ("gemm_g1250_tdm_stage_f4_64x32_ks4_s2_epit_roles_bf16_e7", 32)
    };
    Some(F4Choice { kernel, block: (64, bn, 128), cluster: None, persistent: false, out_bf16: true, b_preshuffle: 0, scale_shuffle: false })
}

/// Every kernel the gfx1250 GEMM dispatch can choose (the shipped GEMM kernels: their loop placement is tracked by `amdc loop-heads --shipped`).
pub fn shipped_kernel_names() -> Vec<&'static str> {
    vec![
        D, M4, PCC, T128, T256X128, PCC_S, PCC_S_V2, PCC_BF16_S_V2, PCC_BF16_P_S, PCC_BF16_P_S3, PCC_BF16_P_S3_ZC, PCC_BF16_HV_S,
        PCC_BF16_AB_V4, PCC_BF16_AB_VL, PCC_BF16_AB_VL_ZC, PCC_BF16_AB_RASTC, PCC_BF16_AB_RASTC_S4,
        PCC_BF16_BNAT_VL, PCC_BF16_BNAT_VL_ZC, PCC_BF16_BNAT_RASTC, PCC_BF16_BNAT_RASTC_S4,
        M4_BF16_AB_1T, M4_BF16_BNAT_1T, M4_BF16_AB, M4_BF16_BNAT, T256X128_BF16_AB, T256X128_BF16_BNAT, T128_BF16_AB, T128_BF16_BNAT, D_BF16_AB, D_BF16_BNAT,
        T256X128_S, M4_S, M4_BF16_S, M4_BF16, PCC_BF16, PCC_BF16_S,
        "gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7", "gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7", "gemm_g1250_tdm_stage_f4_64x32_ks4_s2_epit_roles_bf16_e7",
    ]
}

/// M padded to the skinny tile's 64 rows (the host `M` argument).
pub fn skinny_m_pad(m: i64) -> i64 {
    (m + 63) / 64 * 64
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ab_and_aiter_b_shuffled_dispatches() {
        for k in [4096, 8192, 12288, 16384] {
            let cab = choose_bf16_ab_shuffled(16384, 16384, k).unwrap();
            assert_eq!((cab.kernel, cab.b_preshuffle, cab.out_bf16, cab.scale_shuffle, cab.persistent, cab.cluster), (PCC_BF16_AB_RASTC_S4, 3, true, true, true, Some((4, 4))));
            let cb = choose_bf16_aiter_b_shuffled(16384, 16384, k).unwrap();
            assert_eq!((cb.kernel, cb.b_preshuffle, cb.out_bf16, cb.scale_shuffle, cb.persistent, cb.cluster), (PCC_BF16_BNAT_RASTC_S4, 6, true, true, true, Some((4, 4))));
        }
        assert_eq!(choose_bf16_ab_shuffled(8192, 8192, 8192).unwrap().kernel, PCC_BF16_AB_RASTC_S4);
        assert_eq!(choose_bf16_aiter_b_shuffled(8192, 8192, 8192).unwrap().kernel, PCC_BF16_BNAT_RASTC_S4);
        // 1-tile/WGP (`4096^3`): non-persistent 1-tile `vloop` (`persistent == false`, `4x4` cluster)
        let c4_ab = choose_bf16_ab_shuffled(4096, 4096, 4096).unwrap();
        assert_eq!((c4_ab.kernel, c4_ab.persistent, c4_ab.cluster), (M4_BF16_AB_1T, false, Some((4, 4))));
        let c4_b = choose_bf16_aiter_b_shuffled(4096, 4096, 4096).unwrap();
        assert_eq!((c4_b.kernel, c4_b.persistent, c4_b.cluster), (M4_BF16_BNAT_1T, false, Some((4, 4))));
        // non-power-of-two tile rows (M = 12288: ty = 48) use the non-rastc _zc kernel; K = 2048 uses the non-_zc kernel
        assert_eq!(choose_bf16_ab_shuffled(12288, 8192, 4096).unwrap().kernel, PCC_BF16_AB_VL_ZC);
        assert_eq!(choose_bf16_aiter_b_shuffled(12288, 8192, 4096).unwrap().kernel, PCC_BF16_BNAT_VL_ZC);
        assert_eq!(choose_bf16_ab_shuffled(8192, 8192, 2048).unwrap().kernel, PCC_BF16_AB_VL);
        assert_eq!(choose_bf16_aiter_b_shuffled(8192, 8192, 2048).unwrap().kernel, PCC_BF16_BNAT_VL);
        // non-persistent `< 256` tiles & `K < 2048` (including `K = 512` safe non-persistent and 256-tile `256x128`)
        let c256x128_ab = choose_bf16_ab_shuffled(4096, 2048, 4096).unwrap();
        assert_eq!((c256x128_ab.kernel, c256x128_ab.block, c256x128_ab.cluster), (T256X128_BF16_AB, (256, 128, 128), Some((4, 4))));
        let c256x128_b = choose_bf16_aiter_b_shuffled(2048, 4096, 4096).unwrap();
        assert_eq!((c256x128_b.kernel, c256x128_b.block, c256x128_b.cluster), (T256X128_BF16_BNAT, (256, 128, 128), Some((4, 4))));
        assert_eq!(choose_bf16_ab_shuffled(2048, 2048, 8192).unwrap().kernel, T128_BF16_AB);
        assert_eq!(choose_bf16_aiter_b_shuffled(2048, 2048, 8192).unwrap().kernel, T128_BF16_BNAT);
        assert_eq!(choose_bf16_ab_shuffled(16384, 16384, 1536).unwrap().kernel, M4_BF16_AB);
        // 257 .. 512 tiles on BpreShuffle: the 1-tile `vloop` (silicon: pick_aiter) where the persistent grid does not apply, or `K >= 5120`; the persistent kernel at `K = 4096` where it applies
        for (m, n, k) in [(4096, 7168, 7168), (4096, 8192, 7168), (2048, 14336, 7168), (3072, 7168, 7168), (4096, 7168, 3072), (4096, 7168, 4096)] {
            let c = choose_bf16_aiter_b_shuffled(m, n, k).unwrap();
            assert_eq!((c.kernel, c.persistent, c.cluster, c.b_preshuffle), (M4_BF16_BNAT_1T, false, Some((4, 4)), 6), "{m}x{n}x{k}");
        }
        assert_eq!(choose_bf16_aiter_b_shuffled(4096, 8192, 4096).unwrap().kernel, PCC_BF16_BNAT_RASTC_S4);
        assert_eq!(choose_bf16_ab_shuffled(4096, 7168, 7168).unwrap().kernel, M4_BF16_AB);   // (the ABpreShuffle table is unchanged: no silicon run of the 1-tile form there)
        assert_eq!(choose_bf16_aiter_b_shuffled(16384, 16384, 1536).unwrap().kernel, M4_BF16_BNAT);
        let c512 = choose_bf16_aiter_b_shuffled(16384, 16384, 512).unwrap();
        assert_eq!((c512.kernel, c512.persistent), (M4_BF16_BNAT, false));
        assert_eq!(choose_bf16_ab_shuffled(3072, 3072, 4096).unwrap().kernel, M4_BF16_AB);
        assert_eq!(choose_bf16_ab_shuffled(16000, 16384, 8192).unwrap().kernel, T128_BF16_AB);
        assert_eq!(choose_bf16_aiter_b_shuffled(3584, 3584, 2048).unwrap().kernel, D_BF16_BNAT);
        // unaligned (< 128 or K % 512 != 0): None
        assert!(choose_bf16_ab_shuffled(16100, 16384, 8192).is_none());
        assert!(choose_bf16_aiter_b_shuffled(4096, 4096, 256).is_none());
        for k in [
            PCC_BF16_AB_VL, PCC_BF16_AB_VL_ZC, PCC_BF16_AB_RASTC, PCC_BF16_AB_RASTC_S4,
            PCC_BF16_BNAT_VL, PCC_BF16_BNAT_VL_ZC, PCC_BF16_BNAT_RASTC, PCC_BF16_BNAT_RASTC_S4,
            M4_BF16_AB_1T, M4_BF16_BNAT_1T, M4_BF16_AB, M4_BF16_BNAT, T256X128_BF16_AB, T256X128_BF16_BNAT, T128_BF16_AB, T128_BF16_BNAT, D_BF16_AB, D_BF16_BNAT,
        ] {
            assert!(shipped_kernel_names().contains(&k), "{k}");
        }
    }

    #[test]
    fn the_dispatch_table() {
        // 256 tiles of 128 x 128
        assert_eq!(choose(2048, 2048, 2048).unwrap().kernel, T128);
        assert_eq!(choose(1024, 4096, 1024).unwrap().kernel, T128);
        assert_eq!(choose(4096, 1024, 8192).unwrap().kernel, T128);
        // 256 tiles of 256 x 128
        let c = choose(4096, 2048, 2048).unwrap();
        assert_eq!((c.kernel, c.cluster), (T256X128, Some((4, 4))));
        assert_eq!(choose(2048, 4096, 4096).unwrap().kernel, T256X128);
        // 256 or more 256 x 256 tiles on a 4 x 4 grid: PCC
        assert_eq!(choose(4096, 4096, 4096).unwrap().kernel, PCC);
        assert_eq!(choose(8192, 8192, 8192).unwrap().kernel, PCC);
        assert_eq!(choose(16384, 16384, 2048).unwrap().kernel, PCC);
        assert!(choose(8192, 8192, 8192).unwrap().persistent);
        // one tile per CU, K not a multiple of 1024: the multicast kernel without the carry; K = 1024 / 1536: likewise
        assert_eq!(choose(4096, 4096, 1536).unwrap().kernel, M4);
        assert_eq!(choose(4096, 4096, 1024).unwrap().kernel, D);   // (a multiple of 1024 below 2048: the carry needs >= 4 slots)
        // everything else
        assert_eq!(choose(3072, 3072, 2048).unwrap().kernel, D);
        assert_eq!(choose(5120, 5120, 2048).unwrap().kernel, D);
        // shuffled scales
        let s = choose_shuffled(8192, 8192, 8192).unwrap();
        assert_eq!((s.kernel, s.scale_shuffle, s.persistent), (PCC_S_V2, true, true));   // K >= 4096: the vendor-pattern window in mode 2
        assert_eq!(choose_shuffled(8192, 8192, 4096).unwrap().kernel, PCC_S_V2);
        assert_eq!(choose_shuffled(16384, 16384, 8192).unwrap().kernel, PCC_S_V2);
        assert_eq!(choose_shuffled(8192, 8192, 2048).unwrap().kernel, PCC_S);   // K = 2048 and K in (2048, 4096): the shipped kernel (the new window is neutral / unmeasured there)
        assert_eq!(choose_shuffled(8192, 8192, 3072).unwrap().kernel, PCC_S);
        assert_eq!(choose_shuffled(4096, 2048, 4096).unwrap().kernel, T256X128_S);
        assert!(!choose_shuffled(3072, 3072, 2048).unwrap().scale_shuffle);   // K 2048: the non-cluster kernel (equal)
        assert_eq!(choose_shuffled(3072, 3072, 4096).unwrap().kernel, M4_S);
        assert!(choose_shuffled(3072, 3072, 4096).unwrap().scale_shuffle);
        assert_eq!(choose_shuffled(4096, 4096, 1536).unwrap().kernel, M4_S);
        let bs = choose_bf16_shuffled(4096, 4096, 1024).unwrap();
        assert_eq!((bs.kernel, bs.out_bf16, bs.scale_shuffle), (M4_BF16_S, true, true));
        assert_eq!(choose_bf16_shuffled(8192, 8192, 2048).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(4096, 4096, 4096).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(4096, 4096, 8192).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(4096, 4096, 6144).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(8192, 8192, 8192).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(16384, 8192, 8192).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(8192, 8192, 4096).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(4096, 4096, 2048).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(2048, 8192, 8192).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(8192, 2048, 4096).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(4096, 4096, 1536).unwrap().kernel, M4_BF16_S);   // K the carry does not accept
        assert_eq!(choose_bf16_shuffled(3072, 3072, 4096).unwrap().kernel, M4_BF16_S);   // 144 tiles: TX = 12 is not a persistent grid
        assert_eq!(choose_bf16_shuffled(16384, 8192, 4096).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(16384, 16384, 8192).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(16384, 16384, 6144).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(16384, 16384, 4096).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(16384, 8192, 8192).unwrap().kernel, PCC_BF16_P_S3_ZC);
        assert_eq!(choose_bf16_shuffled(8192, 8192, 3072).unwrap().kernel, PCC_BF16_P_S3_ZC);
        {
            let c = choose_bf16_shuffled(8192, 8192, 8192).unwrap();
            assert!(c.out_bf16 && c.b_preshuffle == 1 && c.scale_shuffle && c.persistent && c.cluster == Some((4, 4)));
        }
        // bf16 output
        let b = choose_bf16(4096, 4096, 1024).unwrap();
        assert_eq!((b.kernel, b.out_bf16, b.b_preshuffle), (M4_BF16, true, 1));
        assert_eq!(choose_bf16(3072, 3072, 2048).unwrap().kernel, M4_BF16);
        assert_eq!(choose_bf16(4096, 4096, 4096).unwrap().kernel, M4_BF16);   // one tile per CU: bf16 wins up to K 8192 (the f32 drain is HBM bound)
        assert_eq!(choose_bf16(8192, 8192, 8192).unwrap().kernel, PCC_BF16);   // 1,024 tiles: the persistent bf16 kernel (diagonal staging)
        assert_eq!(choose_bf16(2048, 2048, 2048).unwrap().kernel, T128);
        // contracts: K a multiple of 512, tile divisibility
        assert!(choose(4096, 4096, 1000).is_none());
        assert!(choose(1000, 4096, 2048).is_none());
    }

    #[test]
    fn no_dispatch_path_selects_the_vendor_ps_kernel_at_k_512() {
        // K <= 512: the vendor persistent kernel hangs a cluster (single K iteration): every skinny shape keeps one of OUR kernels, whatever the vendor-preference rules say at larger K
        assert!(!vendor_ps_safe(512) && !vendor_ps_safe(256) && vendor_ps_safe(1024));
        for &m in &[1i64, 8, 16, 32, 64, 65, 100, 128] {
            for &n in &[32i64, 64, 96, 160, 2112, 4096, 8192, 16384, 24576, 32768, 36864] {
                let c = choose_skinny(m, n, 512).unwrap_or_else(|| panic!("no own kernel for {m} x {n} x 512 (the vendor kernel would be the fallback)"));
                assert!(c.kernel.starts_with("gemm_g1250_tdm_stage_f4_64x") && c.cluster.is_none() && !c.persistent, "{m} {n}: {}", c.kernel);
                assert!(shipped_kernel_names().contains(&c.kernel), "{} is not a registered shipped kernel", c.kernel);
                // the 64-row-weights kernel needs N % 64 == 0, the 32-row one N % 32 == 0
                assert_eq!(n % c.block.1 as i64, 0);
            }
        }
        // the same shapes at K = 1024 .. 2048 still get our kernel where the vendor is not preferred, and the vendor preference exists only above K = 512
        assert!(choose_skinny(128, 32768, 1024).is_none());   // vendor preferred and safe (K > 512)
        assert!(choose_skinny(128, 32768, 512).is_some());    // never at K = 512
        assert!(choose_skinny(64, 36864, 4096).is_none() && choose_skinny(64, 36864, 512).is_some());
        // the general (non-skinny) dispatch never answers "vendor" either: it returns one of our kernels at K = 512 for every tile-divisible shape
        for &(m, n) in &[(256i64, 256i64), (1024, 1024), (4096, 4096), (8192, 8192), (4096, 2048), (2048, 2048)] {
            assert!(choose(m, n, 512).is_some(), "{m} x {n} x 512");
            assert!(choose_shuffled(m, n, 512).is_some() && choose_bf16(m, n, 512).is_some() && choose_bf16_shuffled(m, n, 512).is_some(), "{m} x {n} x 512 (shuffled / bf16)");
        }
    }

    #[test]
    fn skinny_rows_follow_the_paired_measurements() {
        // M <= 64, the decode list
        for &(nn, kk, want) in &[(7168i64, 2048i64, "64x64"), (2112, 7168, "64x32"), (24576, 1536, "64x64"), (32768, 512, "64x64"), (7168, 16384, "64x32"), (4096, 7168, "64x32"), (7168, 18432, "64x32"), (4096, 4096, "64x32"), (8192, 8192, "64x32"), (16384, 16384, "64x32")] {
            for &m in &[1i64, 8, 16, 32, 64] {
                let c = choose_skinny(m, nn, kk).unwrap_or_else(|| panic!("{m} {nn} {kk}"));
                assert!(c.kernel.contains(&format!("_{want}_")), "{m} {nn} {kk}: {}", c.kernel);
                assert!(c.out_bf16 && c.cluster.is_none() && !c.persistent && c.b_preshuffle == 0 && !c.scale_shuffle);
                assert_eq!(c.block.0, 64);
            }
        }
        // the vendor kernel keeps the huge-N / large-K shape and the M = 128 shapes it wins or ties
        assert!(choose_skinny(1, 36864, 7168).is_none());
        assert!(choose_skinny(128, 36864, 7168).is_none());
        assert!(choose_skinny(128, 16384, 16384).is_none());
        assert!(choose_skinny(128, 24576, 1536).is_none());
        assert!(choose_skinny(128, 32768, 1024).is_none());   // the vendor ties there (K > 512: allowed); at K = 512 our kernel is kept (the vendor kernel hangs a cluster at K <= 512)
        assert!(choose_skinny(128, 8192, 8192).is_some());
        assert!(choose_skinny(128, 7168, 18432).is_some());
        // outside the kernels' contract
        assert!(choose_skinny(129, 4096, 4096).is_none());
        assert!(choose_skinny(16, 4100, 4096).is_none());
        assert!(choose_skinny(16, 4096, 4000).is_none());
        // M padding
        assert_eq!(skinny_m_pad(1), 64);
        assert_eq!(skinny_m_pad(64), 64);
        assert_eq!(skinny_m_pad(65), 128);
    }}
