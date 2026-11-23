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
/// sched's skinny family (BM activation rows x 32 weight rows, D-slot ring, f32 output) with split-K: `..._sk<S>` = the K range over S
/// work-groups (grid z = S), the last-arriver reduce (`RingOpts::splitk`). Name: `exp_gemm_g1250_tdm_stage_f4_<BM>x32_ks4_s<D>_epit_roles[_lazy]_sk<S>`.
pub fn gemm_skinny_splitk(name: &str) -> Function {
    let d: u8 = name.split("_ks4_s").nth(1).and_then(|r| r.split('_').next()).and_then(|r| r.parse().ok()).unwrap_or(4);
    let bm: i32 = name.strip_prefix("exp_gemm_g1250_tdm_stage_f4_").and_then(|r| r.split('x').next()).and_then(|r| r.parse().ok()).unwrap_or(64);
    let s: u8 = name.split("_sk").last().and_then(|r| r.parse().ok()).unwrap_or(2);
    let mut f = gemm_tdm_stage_f4_ring(
        name,
        F4Shape { wm: 2, wn: 2, tm: bm / 64, tn: 1, ks: 4, relax: true, cx: 1, cy: 1, bf16: false, lock: false, split: false },
        true,
        false,
        false,
        true,
        RingOpts { slots: d, epilogue_lds: 2, roles: true, lazy: name.contains("_lazy"), splitk: s, ..RingOpts::default() },
    );
    // the launch contract (host SPLITS=S): ABI class 4 = GEMM split-K (grid z = S, the workspace @80 of S M N f32, the zeroed counters @88 of
    // 16 bytes per output tile); a launch with another split count, or without the buffers, is refused
    f.kd.push(("launch_abi".into(), 4));
    f.kd.push(("split_k".into(), s as i64));
    f
}
/// The bf16 PCC / c4x4 kernels with the `_diagsel` staging rotation and backend's `selvcc` / `vopdcnd` lowering tokens (A/B against the
/// `v_bfi` rotation of `_diag`)
pub fn gemm_diag_tokens(name: &str) -> Function {
    let mut f = super::g1250_gemm::gemm_tdm_stage_f4_256x256_ks4_s2_cluster(name, 4, 4);
    if name.contains("_svepi") {
        f.lower_opts.push("selvcc@epi".into());
        f.lower_opts.push("vopdcnd@epi".into());
    } else if name.contains("_sv") {
        f.lower_opts.push("selvcc".into());
        f.lower_opts.push("vopdcnd".into());
    }
    f
}