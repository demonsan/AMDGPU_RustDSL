//! Composable wave32 MX (OCP microscaling) 1x32 block-scale primitives: the amax of a 32-element block, its E8M0 scale in the four rounding
//! modes of the OCP / Quark / torchao reference quantizers, and the byte offset of a scale in the natural or the aiter pre-shuffled layout.
//! Everything is an ordinary builder over DSL values: a row / epilogue stage composes `block32_amax_f32` -> `e8m0_from_amax` ->
//! (`cvt_scale_pk8_*`) -> `scale_offset` and stores the scale wherever its layout wants it.
//!
//! The scale convention: the block's E8M0 byte `e` stands for `2^(e - 127)`; the dequantized element is `element * 2^(e - 127)`.
//! `e8m0_from_amax` returns that factor as an f32 (`(e << 23)` reinterpreted; `e8m0_inverse_scale_f32` is its reciprocal, the factor an
//! encoder multiplies by).
use crate::tileop::group_allreduce_w;
use amdgpu_dsl::{ev, BinOp, DppAluOp, FnBuilder, Op, Opnd, TriOp, ValueId, I32};

/// The element format of a block-scaled tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxDtype {
    /// FP4 E2M1: largest magnitude 6.0, exponent of the largest power of two 2, one mantissa bit
    Fp4E2m1,
    /// FP8 E4M3: largest magnitude 448.0, exponent of the largest power of two 8, three mantissa bits
    Fp8E4m3,
}

impl MxDtype {
    /// The largest finite magnitude.
    pub const fn max_pos(self) -> f32 {
        match self {
            MxDtype::Fp4E2m1 => 6.0,
            MxDtype::Fp8E4m3 => 448.0,
        }
    }
    /// `1 / max_pos` as f32 bits (what the `Ceil` mode multiplies the amax by).
    pub const fn inv_max_pos_bits(self) -> u32 {
        match self {
            MxDtype::Fp4E2m1 => 0x3E2A_AAAB,
            MxDtype::Fp8E4m3 => 0x3B12_4925,
        }
    }
    /// `floor(log2(max_pos))`: the unbiased exponent the largest element is scaled to.
    pub const fn target_max_pow2(self) -> i32 {
        match self {
            MxDtype::Fp4E2m1 => 2,
            MxDtype::Fp8E4m3 => 8,
        }
    }
    /// Explicit mantissa bits of the element format.
    pub const fn mbits(self) -> u32 {
        match self {
            MxDtype::Fp4E2m1 => 1,
            MxDtype::Fp8E4m3 => 3,
        }
    }
}

/// How the E8M0 exponent is derived from the block's amax (`e` = the biased exponent field of the f32 it is applied to).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxRoundMode {
    /// `ceil(log2(amax / max_pos))` (OCP / Quark `RoundUp` / torchao `rceil`): the smallest power-of-two scale that keeps every element within
    /// `[-max_pos, max_pos]` without clipping (industry default for MXFP4 and MXFP8).
    RoundUp,
    /// `floor(log2(round(amax))) - target_max_pow2` with the amax mantissa first rounded to the element's mantissa width (add half an element ulp, truncate):
    /// the `even` mode of the AMD Quark / aiter quantizers.
    Even,
    /// `floor(log2(amax)) - target_max_pow2`: the OCP MX floor reference (torchao `floor`).
    RoundDown,
    /// `ceil(log2(amax)) - target_max_pow2`: torchao `ceil` (coarser than `RoundUp` on `[2^k, max_pos_mant * 2^k)`).
    Ceil,
}

/// `max_i |vals[i]|` over per-lane f32 values, as a ternary `v_max3_f32` tree (depth `ceil(log3(n))`): the sign bits are cleared first.
pub fn amax_tree_f32(b: &mut FnBuilder, vals: &[ValueId]) -> ValueId {
    assert!(!vals.is_empty(), "amax_tree_f32: no values");
    let mut cur: Vec<ValueId> = vals
        .iter()
        .map(|v| {
            let i = b.bitcast_i32(*v);
            let m = b.let_(Op::AndI32(Opnd::Val(i), Opnd::I32(0x7fff_ffff)));
            b.bitcast_f32(m)
        })
        .collect();
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(3));
        for c in cur.chunks(3) {
            next.push(match c {
                [x, y, z] => b.max3_f32(*x, *y, *z),
                [x, y] => b.max_f32(*x, *y),
                [x] => *x,
                _ => unreachable!("chunks(3)"),
            });
        }
        cur = next;
    }
    cur[0]
}

/// The biased exponent of a NON-NEGATIVE f32 bit pattern (`bits >> 23`: the sign bit is clear, so the shift IS the exponent field).
fn exp_field(b: &mut FnBuilder, bits: ValueId) -> ValueId {
    b.bind_i32(ev(bits).lshr(23))
}

/// The biased exponent of `ceil_pow2(x)` for a non-negative finite f32 `x`: `(bits + 0x7fffff) >> 23` (a non-zero mantissa carries into the exponent, a zero one does not; overflow-free below the
/// infinity / NaN patterns, which the caller clamps to 254).
fn ceil_exp_field(b: &mut FnBuilder, bits: ValueId) -> ValueId {
    b.bind_i32((ev(bits) + 0x7f_ffff).lshr(23))
}

/// The E8M0 scale of a block from its amax (`amax_f32 >= 0`): `(forward scale as f32 for v_cvt_scalef32_*, E8M0 byte as an i32 in [0, 254])`.
/// `v_cvt_scalef32_*` divides its source by the scale operand internally (`q = cvt(x / scale)`), so the forward scale `2^(max(e, 1) - 127)`
/// avoids `0.0 / 0.0` when `amax == 0` (`e = 0`) while keeping the stored E8M0 byte `0` (`255` is E8M0 NaN, so `e` is clamped to `[0, 254]`).
pub fn e8m0_from_amax(b: &mut FnBuilder, amax_f32: ValueId, dtype: MxDtype, mode: MxRoundMode) -> (ValueId, ValueId) {
    let bits = b.bitcast_i32(amax_f32);
    let target = dtype.target_max_pow2();
    let e = match mode {
        MxRoundMode::RoundDown => {
            let e = exp_field(b, bits);
            b.add_i32(e, -target)
        }
        MxRoundMode::Even => {
            // (round the mantissa to `mbits` bits: the carry moves into the exponent; no mask: the shift drops the mantissa)
            b.bind_i32((ev(bits) + (1i32 << (22 - dtype.mbits()))).lshr(23) - target)
        }
        MxRoundMode::RoundUp => {
            let inv = b.c_f32(f32::from_bits(dtype.inv_max_pos_bits()));
            let sc = b.mul_f32(amax_f32, inv);
            let sb = b.bitcast_i32(sc);
            ceil_exp_field(b, sb)
        }
        MxRoundMode::Ceil => {
            let e = ceil_exp_field(b, bits);
            b.add_i32(e, -target)
        }
    };
    // clamp to [0, 254] (one `v_med3_i32`), then the forward scale's exponent `max(e, 1)`
    let e = b.tri(TriOp::Med3I32, e, 0i32, 254i32);
    let e_div = b.let_(Op::Bin(BinOp::MaxI32, Opnd::Val(e), Opnd::I32(1)));
    let sh = b.shl_i32(e_div, 23);
    (b.bitcast_f32(sh), e)
}

/// The reciprocal of the E8M0 scale `e8m0` (an i32 in [1, 254]) as an f32, `2^(127 - e)`: the factor a quantizer multiplies by.
pub fn e8m0_inverse_scale_f32(b: &mut FnBuilder, e8m0: ValueId) -> ValueId {
    let k = b.bind_i32(I32::c(254) - ev(e8m0));
    let sh = b.shl_i32(k, 23);
    b.bitcast_f32(sh)
}

/// The amax of one 32-element block held `vals.len()` = `elems_per_lane` (1, 2, 4, 8, 16 or 32) elements per lane across `32 / elems_per_lane`
/// consecutive lanes of a wave32: the lane-local `amax_tree_f32`, then (for fewer than 32 elements per lane) a max all-reduce over the
/// block's lanes. Every lane of the block gets the block's amax.
pub fn block32_amax_f32(b: &mut FnBuilder, vals: &[ValueId]) -> ValueId {
    let epl = vals.len() as u32;
    assert!([1, 2, 4, 8, 16, 32].contains(&epl), "block32_amax_f32: {epl} elements per lane (1, 2, 4, 8, 16 or 32)");
    let local = amax_tree_f32(b, vals);
    if epl == 32 {
        local
    } else {
        group_allreduce_w(b, 32, 32 / epl, DppAluOp::MaxF32, local)
    }
}

/// `block32_amax_f32` then `e8m0_from_amax`.
pub fn block32_e8m0(b: &mut FnBuilder, vals: &[ValueId], dtype: MxDtype, mode: MxRoundMode) -> (ValueId, ValueId) {
    let amax = block32_amax_f32(b, vals);
    e8m0_from_amax(b, amax, dtype, mode)
}

/// The memory layout of a `[rows, k_scales]` E8M0 tensor (`k_scales = K / 32`; one byte per scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleLayout {
    /// row-major `[rows, k_scales]`
    Natural,
    /// aiter's `e8m0_shuffle` (MXFP4 / MXFP8): `[rows / 32, k_scales / 8]` blocks of 256 scales
    AiterPreshuffle,
    /// the tensor-data-mover shuffled layout of the vendor grouped GEMMs (`shuffle_scale_f4`, `MxGemmCfg::sshuf`): `[rows / 32][k_scales / 4][32 rows][4 B]`: one 128-byte run per 32 rows and 128 K,
    /// so a scale tile of a K slot is `rows / 32` contiguous 128-byte runs
    KShuffled,
}

/// The host index of scale `(row, ks)` of the aiter pre-shuffled layout: `view(rows/32, 2, 16, k_scales/8, 2, 4)` permuted to
/// `(0, 3, 5, 2, 4, 1)`, so that a block `(row >> 5, ks >> 3)` holds its 256 scales at `(ks & 3) * 64 + (row & 15) * 4 + ((ks >> 2) & 1) * 2 + ((row >> 4) & 1)`.
pub fn aiter_scale_preshuffle_index(row: usize, ks: usize, k_scales: usize) -> usize {
    assert!(k_scales % 8 == 0, "aiter_scale_preshuffle_index: k_scales {k_scales} is not a multiple of 8");
    ((row >> 5) * (k_scales >> 3) + (ks >> 3)) * 256 + (ks & 3) * 64 + (row & 15) * 4 + ((ks >> 2) & 1) * 2 + ((row >> 4) & 1)
}

fn preshuffle_expr(row: I32, ks: I32, k_scales: u32) -> I32 {
    assert!(k_scales % 8 == 0, "aiter_scale_preshuffle_offset: k_scales {k_scales} is not a multiple of 8");
    let block = (row.clone().lshr(5) * ((k_scales >> 3) as i32)) + ks.clone().lshr(3);
    (block << 8) + ((ks.clone() & 3) << 6) + ((row.clone() & 15) << 2) + ((ks.lshr(2) & 1) << 1) + (row.lshr(4) & 1)
}

/// The byte offset of scale `(row, kscale)` in the aiter pre-shuffled layout (`rows` a multiple of 32, `k_scales` a multiple of 8): the
/// address a row / epilogue stage stores its E8M0 byte at to produce the layout the aiter MX GEMMs read directly.
pub fn aiter_scale_preshuffle_offset(b: &mut FnBuilder, row: ValueId, kscale: ValueId, k_scales: u32) -> ValueId {
    b.bind_i32(preshuffle_expr(ev(row), ev(kscale), k_scales))
}

/// The byte offset of scale `(row, kscale)` in the natural `[rows, k_scales]` layout: `row * k_scales + kscale`.
pub fn natural_scale_offset(b: &mut FnBuilder, row: ValueId, kscale: ValueId, k_scales: u32) -> ValueId {
    // (a power-of-two `k_scales` is a shift: `v_mul_lo_u32` is quarter rate)
    let r = if k_scales.is_power_of_two() { ev(row) << k_scales.trailing_zeros() as i32 } else { ev(row) * (k_scales as i32) };
    b.bind_i32(r + ev(kscale))
}

/// The host index of scale `(row, ks)` of the K-shuffled layout `[rows / 32][k_scales / 4][32][4]`.
pub fn kshuffled_scale_index(row: usize, ks: usize, k_scales: usize) -> usize {
    assert!(k_scales % 4 == 0, "kshuffled_scale_index: k_scales {k_scales} is not a multiple of 4");
    (row >> 5) * (32 * k_scales) + (ks >> 2) * 128 + (row & 31) * 4 + (ks & 3)
}

/// The byte offset of scale `(row, kscale)` in the K-shuffled layout (`rows` a multiple of 32, `k_scales` a multiple of 4).
pub fn kshuffled_scale_offset(b: &mut FnBuilder, row: ValueId, kscale: ValueId, k_scales: u32) -> ValueId {
    assert!(k_scales % 4 == 0, "kshuffled_scale_offset: k_scales {k_scales} is not a multiple of 4");
    b.bind_i32(ev(row).lshr(5) * (32 * k_scales as i32) + (ev(kscale).lshr(2) << 7) + ((ev(row) & 31) << 2) + (ev(kscale) & 3))
}

/// The byte offset of scale `(row, kscale)` in `layout`.
pub fn scale_offset(b: &mut FnBuilder, layout: ScaleLayout, row: ValueId, kscale: ValueId, k_scales: u32) -> ValueId {
    match layout {
        ScaleLayout::Natural => natural_scale_offset(b, row, kscale, k_scales),
        ScaleLayout::AiterPreshuffle => aiter_scale_preshuffle_offset(b, row, kscale, k_scales),
        ScaleLayout::KShuffled => kshuffled_scale_offset(b, row, kscale, k_scales),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The K-shuffled scale layout `[rows / 32][k_scales / 4][32][4]` is a permutation, and one 128-byte run holds the 32 rows x 4 K-blocks of one 128-K slot (the tensor-mover scale tile of `MxGemmCfg::sshuf`).
    #[test]
    fn the_kshuffled_scale_layout_is_a_permutation_of_128_byte_slot_runs() {
        let (rows, ks) = (96usize, 20usize);
        let mut seen = vec![false; rows * ks];
        for r in 0..rows {
            for k in 0..ks {
                let i = kshuffled_scale_index(r, k, ks);
                assert!(!seen[i], "({r}, {k}) collides");
                seen[i] = true;
                // the run of (row block, K slot of 4 scales) is 128 bytes: 32 rows x 4 bytes
                assert_eq!(i / 128, (r / 32) * (ks / 4) + k / 4);
            }
        }
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn the_dtype_constants() {
        assert_eq!(f32::from_bits(MxDtype::Fp4E2m1.inv_max_pos_bits()), 1.0 / 6.0);
        assert_eq!(f32::from_bits(MxDtype::Fp8E4m3.inv_max_pos_bits()), 1.0 / 448.0);
        assert_eq!(2f32.powi(MxDtype::Fp4E2m1.target_max_pow2()) * 1.5, MxDtype::Fp4E2m1.max_pos());
        assert_eq!(2f32.powi(MxDtype::Fp8E4m3.target_max_pow2()) * 1.75, MxDtype::Fp8E4m3.max_pos());
        // the largest value times the reciprocal rounds to exactly 1.0: the Ceil mode keeps a block whose amax is max_pos at scale 2^0
        for d in [MxDtype::Fp4E2m1, MxDtype::Fp8E4m3] {
            assert_eq!(d.max_pos() * f32::from_bits(d.inv_max_pos_bits()), 1.0);
        }
    }

    /// The preshuffled index against a direct transcription of aiter's `e8m0_shuffle`
    /// (`view(sm/32, 2, 16, sn/8, 2, 4, 1).permute(0, 3, 5, 2, 4, 1, 6)`, row-major in the permuted shape).
    #[test]
    fn the_preshuffle_index_is_aiters_permutation() {
        let (sm, sn) = (64usize, 16usize);
        let dims = [sm / 32, 2, 16, sn / 8, 2, 4, 1];
        let perm = [0usize, 3, 5, 2, 4, 1, 6];
        let mut seen = vec![false; sm * sn];
        for row in 0..sm {
            for ks in 0..sn {
                // the source coordinates of (row, ks)
                let idx = [row / 32, (row / 16) % 2, row % 16, ks / 8, (ks / 4) % 2, ks % 4, 0];
                let mut lin = 0usize;
                for p in perm {
                    lin = lin * dims[p] + idx[p];
                }
                assert_eq!(aiter_scale_preshuffle_index(row, ks, sn), lin, "({row}, {ks})");
                seen[lin] = true;
            }
        }
        assert!(seen.iter().all(|s| *s), "a permutation");
    }

    #[test]
    fn the_preshuffle_expression_matches_the_host_index() {
        let sn = 24u32;
        for row in [0i32, 1, 15, 16, 17, 31, 32, 63, 100, 255] {
            for ks in 0..sn as i32 {
                let e = preshuffle_expr(I32::c(row), I32::c(ks), sn);
                assert_eq!(e.eval(&|_| 0) as usize, aiter_scale_preshuffle_index(row as usize, ks as usize, sn as usize), "({row}, {ks})");
            }
        }
    }
}
