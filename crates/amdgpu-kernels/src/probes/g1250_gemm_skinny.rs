//! Skinny-M (decode) MXFP4 GEMM on the TDM stage template (`g1250_gemm::gemm_tdm_stage_f4_ring`): the operand swap puts the weights
//! (N rows) on the WMMA's 32-row A side and the activations (M rows) on its 16-row B side, so the smallest tile is 32 activation rows.
use super::g1250_gemm::{gemm_tdm_stage_f4_ring, RingOpts};
use amdgpu_dsl::Function;
use amdgpu_stage::gemm::tdm_f4::F4Shape;

/// 32 (M) x 256 (N) tile: 2 x 2 waves, each 4 x 32 weight rows x 1 x 16 activation rows; K slots of 512 in a 2-slot ring; wave roles;
/// bf16 output through the swap-mode LDS staging; B pre-shuffled (host BPRESHUF=1, OUT_BF16=1)
pub fn exp_gemm_g1250_tdm_stage_f4_32x256_ks4_s2_skinny() -> Function {
    gemm_tdm_stage_f4_ring(
        "exp_gemm_g1250_tdm_stage_f4_32x256_ks4_s2_skinny",
        F4Shape { wm: 2, wn: 2, tm: 4, tn: 1, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false },
        true,
        false,
        false,
        true,
        RingOpts { slots: 2, roles: true, swap: true, preshuf: true, epilogue_lds: 0, ..RingOpts::default() },
    )
}

/// 64 (M) x 256 (N): tn = 2
pub fn exp_gemm_g1250_tdm_stage_f4_64x256_ks4_s2_skinny() -> Function {
    gemm_tdm_stage_f4_ring(
        "exp_gemm_g1250_tdm_stage_f4_64x256_ks4_s2_skinny",
        F4Shape { wm: 2, wn: 2, tm: 4, tn: 2, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false },
        true,
        false,
        false,
        true,
        RingOpts { slots: 2, roles: true, swap: true, preshuf: true, epilogue_lds: 0, ..RingOpts::default() },
    )
}

/// 32 x 256 without the B pre-shuffle (plain B, direct swap bf16 epilogue)
pub fn exp_gemm_g1250_tdm_stage_f4_32x256_ks4_s2_skinny_np() -> Function {
    gemm_tdm_stage_f4_ring(
        "exp_gemm_g1250_tdm_stage_f4_32x256_ks4_s2_skinny_np",
        F4Shape { wm: 2, wn: 2, tm: 4, tn: 1, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false },
        true,
        false,
        false,
        true,
        RingOpts { slots: 2, roles: true, swap: true, ..RingOpts::default() },
    )
}
/// 64 x 256 without the B pre-shuffle
pub fn exp_gemm_g1250_tdm_stage_f4_64x256_ks4_s2_skinny_np() -> Function {
    gemm_tdm_stage_f4_ring(
        "exp_gemm_g1250_tdm_stage_f4_64x256_ks4_s2_skinny_np",
        F4Shape { wm: 2, wn: 2, tm: 4, tn: 2, ks: 4, relax: false, cx: 1, cy: 1, bf16: true, lock: false, split: false },
        true,
        false,
        false,
        true,
        RingOpts { slots: 2, roles: true, swap: true, ..RingOpts::default() },
    )
}