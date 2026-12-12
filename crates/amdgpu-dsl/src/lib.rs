//! Typed, structured IR and builder for AMDGPU kernels.
//!
//! Design notes
//! ------------
//! * Pure values are SSA (`ValueId`); values defined inside a loop or an `if`
//!   body are scoped to that region.
//! * Loop-carried state uses explicit mutable variables (`VarId`) rather than
//!   phi nodes. Lowering maps each variable to a virtual register, which keeps
//!   the backend free of phi elimination and makes the ownership rules
//!   ("a variable is written only through `SetVar`") checkable.
//! * Every operation is typed and target independent: no physical register
//!   numbers or machine encodings appear at this level.
//! * Effects are explicit: only `Load*`/`Store*`/`Kernarg*` touch memory.

#![forbid(unsafe_code)]

use std::collections::HashSet;

pub type ValueId = u32;

/// Loop-carried mutable variable. A distinct type so it cannot be confused
/// with an SSA value id.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct VarId(pub u32);

impl std::fmt::Display for VarId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Element types understood by the IR.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DType {
    /// 16-bit float bit pattern held in a 32-bit register's low half.
    F16,
    F32,
    I32,
    U32,
    /// Predicate, materialised as 0/1 in a 32-bit register.
    I1,
    /// 64-bit global pointer.
    Ptr,
    /// Two-dword opaque fragment (an MFMA A/B operand).
    Frag2,
    /// Four-dword opaque fragment (an MFMA 16x16x16 accumulator).
    Frag4,
    /// Eight-dword opaque fragment (an MFMA 32x32x64 A/B operand).
    Frag8,
    /// Sixteen-dword opaque fragment (an MFMA 32x32 accumulator).
    Frag16,
    /// MUBUF buffer resource descriptor: 4 consecutive SGPRs (base, size, flags). Only exists in scalar registers; built by `Op::BufferRsrc`.
    Rsrc,
    /// Eight consecutive SGPRs (gfx1250: group 1 of a tensor descriptor). Only exists in scalar registers; built by `Op::SgprCat8`.
    Sgpr8,
}

impl DType {
    pub fn is_int(self) -> bool {
        matches!(self, DType::I32 | DType::U32 | DType::I1)
    }

    pub fn is_float(self) -> bool {
        matches!(self, DType::F32)
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F16 => "f16",
            DType::F32 => "f32",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::I1 => "i1",
            DType::Ptr => "ptr",
            DType::Frag2 => "frag2",
            DType::Frag4 => "frag4",
            DType::Frag8 => "frag8",
            DType::Frag16 => "frag16",
            DType::Rsrc => "rsrc",
            DType::Sgpr8 => "sgpr8",
        }
    }

    pub fn dwords(self) -> u32 {
        match self {
            DType::Ptr | DType::Frag2 => 2,
            DType::Frag4 => 4,
            DType::Frag8 => 8,
            DType::Frag16 => 16,
            DType::Rsrc => 4,
            DType::Sgpr8 => 8,
            _ => 1,
        }
    }
}

/// Operand of an operation or statement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opnd {
    Val(ValueId),
    Var(VarId),
    I32(i32),
    F32(f32),
}

impl From<ValueId> for Opnd {
    fn from(v: ValueId) -> Self {
        Opnd::Val(v)
    }
}

impl From<VarId> for Opnd {
    fn from(v: VarId) -> Self {
        Opnd::Var(v)
    }
}

impl From<i32> for Opnd {
    fn from(v: i32) -> Self {
        Opnd::I32(v)
    }
}

impl From<f32> for Opnd {
    fn from(v: f32) -> Self {
        Opnd::F32(v)
    }
}

/// Pure operations. All operands are consumed by value.

/// Unary VALU ops (P1, docs/op-coverage-tileops.md). `SinF32` / `CosF32` take the angle in REVOLUTIONS (sin(2 pi x)), as the hardware does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnOp { FloorF32, CeilF32, TruncF32, RndneF32, FractF32, RsqF32, SqrtF32, SinF32, CosF32, CvtI32F32, CvtU32F32, CvtF32I32, CvtF32U32, CvtF32Ubyte0, CvtF32Ubyte1, CvtF32Ubyte2, CvtF32Ubyte3, Ffbl, Ffbh, RcpIflagF32 }

/// Binary VALU ops. `AshrI32(a, b)` = a >> b (arithmetic); `MulHi*` = high 32 bits of the 64-bit product; `MulU32U24` = low 24 bits x low 24 bits;
/// `MulI32I24` = the SIGNED low 24 bits of both operands multiplied (low 32 bits of the product; operands must fit in 24 signed bits);
/// `Pk*F16` operate on two f16 halves of a dword (a `U32` container).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp { MinF32, MaxI32, MaxU32, MinU32, SubU32, MulU32U24, MulI32I24, AshrI32, MulHiU32, MulHiI32, OrB32, PkAddF16, PkMulF16, PkMaxF16, PkMinF16, MbcntLo, MbcntHi, BcntAdd, AddNcI32, SubrevU32 }

/// Ternary VALU ops. `MadU32U24(a, b, c)` = a[23:0] * b[23:0] + c; `LshlAddU32(a, s, c)` = (a << s) + c; `Add3U32` = a + b + c;
/// `BfeU32 / BfeI32(x, off, width)` = bit-field extract; `BfiB32(mask, a, b)` = (mask & a) | (!mask & b); `PkFmaF16` on f16 pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TriOp { Min3F32, Med3F32, Min3I32, Max3I32, Med3I32, Min3U32, Max3U32, Med3U32, MadU32U24, LshlAddU32, Add3U32, BfeU32, BfeI32, BfiB32, PkFmaF16 }

/// Comparison predicates. Float: `Lt/Le/Gt/Ge/Eq/Lg` are ORDERED (false when either is NaN), `Ne` is unordered-or-not-equal (IEEE `!=`, true for NaN),
/// `Uno` = either is NaN, `Ord` = neither is NaN. `Lg`, `Uno`, `Ord` are float-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpPred { Lt, Le, Gt, Ge, Eq, Ne, Lg, Uno, Ord }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpTy { F32, I32, U32 }

/// Width / type of a memory access (P1 A3). Loads: `U8` / `I8` / `U16` / `I16` zero- / sign-extend into an `I32`; `B32` -> `I32`; `B64` -> `Frag2`;
/// `B96` -> `Frag4` (lane 3 unspecified); `B128` -> `Frag4`. Stores write the low 8 / 16 bits (`U8` / `U16`; `I8` / `I16` are the same store).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemTy { U8, I8, U16, I16, B32, B64, B96, B128,
    /// gfx1250 `global_load_tr8_b64` (global loads only): 8 bytes per lane, transposed across the wave as `ds_load_tr8_b64` transposes
    /// (the lane layout is measured by `probe_g1250_gtr8`)
    TrB8,
    /// gfx1250 `global_load_tr4_b64` (global loads only): 8 bytes per lane of 4-bit elements, transposed across the wave
    Tr4B64,
    /// gfx1250 `global_load_tr16_b128` (global loads only): 16 bytes per lane of 16-bit elements, transposed across the wave
    Tr16B128 }

/// The data of a `d16` load: one byte (zero- or sign-extended to 16 bits) or a 16-bit half, placed in the low (`hi: false`) or high half of
/// the result dword. The other half is ZERO: on gfx950 (SRAM-ECC enabled) the d16 loads do not preserve the unused half (hardware probe).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum D16Ty { U8, I8, B16 }

/// MFMA block shape M x N x K (gfx950).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MmaShape { M16N16K32, M32N32K16, M16N16K64, M32N32K32, M16N16K128, M32N32K64 }

/// MFMA operand element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MmaTy { F16, Bf16, I8, Fp8, Bf8, Fp6, Bf6, Fp4 }

/// One MFMA instruction family member: shape, A / B element types (f8f6f4 families may mix them), block-scaled or not
/// (docs/op-coverage-tileops.md). Supported combinations: `MmaKind::lowerable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MmaKind {
    pub shape: MmaShape,
    pub a: MmaTy,
    pub b: MmaTy,
    pub scaled: bool,
}

/// E8M0 scales of a block-scaled MFMA: one dword per lane each; `opsel` bits 0..1 = byte of `sa`, bits 4..5 = byte of `sb`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MmaScale {
    pub sa: Opnd,
    pub sb: Opnd,
    pub opsel: u8,
}

/// gfx1250 (wave32) WMMA forms (`amdgpu_isa::gfx1250` atoms, CDNA5 ISA 7.12). Not lowerable for gfx950.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WmmaKind {
    /// `v_wmma_f32_16x16x64_fp8_fp8`: A / B 8 dwords, C / D 8 dwords per lane
    Fp8_16x16x64,
    /// `v_wmma_f32_16x16x128_fp8_fp8`: A / B 16 dwords, C / D 8 dwords
    Fp8_16x16x128,
    /// `v_wmma_scale_f32_32x16x128_f4` (VOP3PX2; block 32, E8M0 scales in one VGPR each): A 16 dwords, B 8 dwords, C / D 16 dwords
    ScaleF4_32x16x128,
    /// `v_wmma_f32_16x16x32_bf16`: A / B 8 dwords (16 bf16 per lane), C / D 8 dwords
    Bf16_16x16x32,
    /// `v_wmma_scale_f32_16x16x128_f8f6f4` with FP8 A and FP8 B (VOP3PX2; block 32, E8M0 scales in one VGPR each, below v256): A / B 16 dwords, C / D 8
    ScaleF8F8_16x16x128,
    /// ... FP8 A, FP4 B (`matrix_b_fmt:MATRIX_FMT_FP4`): A 16 dwords, B 8 dwords, C / D 8
    ScaleF8F4_16x16x128,
    /// ... FP4 A (`matrix_a_fmt:MATRIX_FMT_FP4`), FP8 B: A 8 dwords, B 16 dwords, C / D 8 (the operand-swapped form of `ScaleF8F4_16x16x128`: `D^T = B A^T`)
    ScaleF4F8_16x16x128,
    /// ... FP4 A and B (`matrix_a_fmt` / `matrix_b_fmt:MATRIX_FMT_FP4`): A / B 8 dwords, C / D 8
    ScaleF4F4_16x16x128,
    /// `v_wmma_scale16_f32_16x16x128_f8f6f4` (VOP3PX2; block 16, 2-VGPR scale pairs `Frag2` below v256): FP8 x FP8, FP8 x FP4, FP4 x FP8, FP4 x FP4
    Scale16F8F8_16x16x128,
    Scale16F8F4_16x16x128,
    Scale16F4F8_16x16x128,
    Scale16F4F4_16x16x128,
}

impl WmmaKind {
    pub const fn a_dwords(self) -> u32 {
        match self {
            WmmaKind::Fp8_16x16x64
            | WmmaKind::Bf16_16x16x32
            | WmmaKind::ScaleF4F4_16x16x128
            | WmmaKind::ScaleF4F8_16x16x128
            | WmmaKind::Scale16F4F4_16x16x128
            | WmmaKind::Scale16F4F8_16x16x128 => 8,
            WmmaKind::Fp8_16x16x128
            | WmmaKind::ScaleF4_32x16x128
            | WmmaKind::ScaleF8F8_16x16x128
            | WmmaKind::ScaleF8F4_16x16x128
            | WmmaKind::Scale16F8F8_16x16x128
            | WmmaKind::Scale16F8F4_16x16x128 => 16,
        }
    }
    pub const fn b_dwords(self) -> u32 {
        match self {
            WmmaKind::Fp8_16x16x64
            | WmmaKind::ScaleF4_32x16x128
            | WmmaKind::Bf16_16x16x32
            | WmmaKind::ScaleF8F4_16x16x128
            | WmmaKind::ScaleF4F4_16x16x128
            | WmmaKind::Scale16F8F4_16x16x128
            | WmmaKind::Scale16F4F4_16x16x128 => 8,
            WmmaKind::Fp8_16x16x128
            | WmmaKind::ScaleF8F8_16x16x128
            | WmmaKind::ScaleF4F8_16x16x128
            | WmmaKind::Scale16F8F8_16x16x128
            | WmmaKind::Scale16F4F8_16x16x128 => 16,
        }
    }
    pub const fn c_dwords(self) -> u32 {
        match self {
            WmmaKind::ScaleF4_32x16x128 => 16,
            _ => 8,
        }
    }
    pub const fn scale_dwords(self) -> u32 {
        match self {
            WmmaKind::Scale16F8F8_16x16x128
            | WmmaKind::Scale16F8F4_16x16x128
            | WmmaKind::Scale16F4F8_16x16x128
            | WmmaKind::Scale16F4F4_16x16x128 => 2,
            WmmaKind::ScaleF4_32x16x128
            | WmmaKind::ScaleF8F8_16x16x128
            | WmmaKind::ScaleF8F4_16x16x128
            | WmmaKind::ScaleF4F8_16x16x128
            | WmmaKind::ScaleF4F4_16x16x128 => 1,
            _ => 0,
        }
    }
    pub const fn scaled(self) -> bool {
        self.scale_dwords() > 0
    }
    /// issue repeat (MI450 rates: fp8 16x16x64 = 4, 16x16x128 = 8, f4 32x16x128 = 8, bf16 16x16x32 = 8, scaled f8f6f4 16x16x128 = 8, F4 x F4 = 4)
    pub const fn passes(self) -> u8 {
        match self {
            WmmaKind::Fp8_16x16x64 | WmmaKind::ScaleF4F4_16x16x128 | WmmaKind::Scale16F4F4_16x16x128 => 4,
            _ => 8,
        }
    }
    pub const fn mnemonic(self) -> &'static str {
        match self {
            WmmaKind::Fp8_16x16x64 => "v_wmma_f32_16x16x64_fp8_fp8",
            WmmaKind::Fp8_16x16x128 => "v_wmma_f32_16x16x128_fp8_fp8",
            WmmaKind::ScaleF4_32x16x128 => "v_wmma_scale_f32_32x16x128_f4",
            WmmaKind::Bf16_16x16x32 => "v_wmma_f32_16x16x32_bf16",
            WmmaKind::ScaleF8F8_16x16x128
            | WmmaKind::ScaleF8F4_16x16x128
            | WmmaKind::ScaleF4F8_16x16x128
            | WmmaKind::ScaleF4F4_16x16x128 => "v_wmma_scale_f32_16x16x128_f8f6f4",
            WmmaKind::Scale16F8F8_16x16x128
            | WmmaKind::Scale16F8F4_16x16x128
            | WmmaKind::Scale16F4F8_16x16x128
            | WmmaKind::Scale16F4F4_16x16x128 => "v_wmma_scale16_f32_16x16x128_f8f6f4",
        }
    }
    /// the fragment type of an operand of `n` dwords
    pub const fn frag(n: u32) -> DType {
        if n == 16 {
            DType::Frag16
        } else {
            DType::Frag8
        }
    }
    pub const fn acc_ty(self) -> DType {
        WmmaKind::frag(self.c_dwords())
    }
}

/// Scale format codes of `v_wmma_scale*` (`smod` bits 2:1 for A, 4:3 for B; `smod` bit 0 = `matrix_a_scale:MATRIX_SCALE_ROW1`).
pub const WMMA_SCALE_E8: u8 = 0;
pub const WMMA_SCALE_E5M3: u8 = 1;
pub const WMMA_SCALE_E4M3: u8 = 2;

/// The E8M0 block scales of a block-scaled WMMA: one VGPR each (or `Frag2` for `Scale16*`). `b_row1`: B's scales come from lanes 16..31
/// (`matrix_b_scale:MATRIX_SCALE_ROW1`; A's 32 x 128 scales use all 32 lanes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WmmaScale {
    pub sa: Opnd,
    pub sb: Opnd,
    pub b_row1: bool,
}

/// The gfx1250 block-scale conversions of eight values at once (`v_cvt_scalef32_pk8_*`): source element type and result format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CvtPk8Kind {
    /// eight f32 (`Frag8`) -> eight FP4 E2M1 (`I32`)
    Fp4F32,
    /// eight bf16 (four packed dwords, `Frag4`) -> eight FP4 E2M1 (`I32`)
    Fp4Bf16,
    /// eight f32 (`Frag8`) -> eight FP8 E4M3 (`Frag2`)
    Fp8F32,
    /// eight bf16 (four packed dwords, `Frag4`) -> eight FP8 E4M3 (`Frag2`)
    Fp8Bf16,
}

impl CvtPk8Kind {
    /// dwords of the source fragment (8 f32 or 4 packed bf16 pairs)
    pub const fn src_dwords(self) -> u32 {
        match self {
            CvtPk8Kind::Fp4F32 | CvtPk8Kind::Fp8F32 => 8,
            CvtPk8Kind::Fp4Bf16 | CvtPk8Kind::Fp8Bf16 => 4,
        }
    }
    pub const fn result_ty(self) -> DType {
        match self {
            CvtPk8Kind::Fp4F32 | CvtPk8Kind::Fp4Bf16 => DType::I32,
            CvtPk8Kind::Fp8F32 | CvtPk8Kind::Fp8Bf16 => DType::Frag2,
        }
    }
    pub const fn mnemonic(self) -> &'static str {
        match self {
            CvtPk8Kind::Fp4F32 => "v_cvt_scalef32_pk8_fp4_f32",
            CvtPk8Kind::Fp4Bf16 => "v_cvt_scalef32_pk8_fp4_bf16",
            CvtPk8Kind::Fp8F32 => "v_cvt_scalef32_pk8_fp8_f32",
            CvtPk8Kind::Fp8Bf16 => "v_cvt_scalef32_pk8_fp8_bf16",
        }
    }
}

impl MmaKind {
    pub const fn new(shape: MmaShape, ty: MmaTy) -> MmaKind {
        MmaKind { shape, a: ty, b: ty, scaled: false }
    }
    /// A block-scaled f8f6f4 kind (`M16N16K128` / `M32N32K64`) with A / B formats `a` / `b` (fp8, bf8, fp6, bf6, fp4; may differ).
    pub const fn scaled_f8f6f4(shape: MmaShape, a: MmaTy, b: MmaTy) -> MmaKind {
        MmaKind { shape, a, b, scaled: true }
    }
    /// An unscaled f8f6f4 kind (`v_mfma_f32_{16x16x128,32x32x64}_f8f6f4`): no scale operands.
    pub const fn f8f6f4(shape: MmaShape, a: MmaTy, b: MmaTy) -> MmaKind {
        MmaKind { shape, a, b, scaled: false }
    }
    /// Accumulator / result dwords per lane (16x16: 4, 32x32: 16).
    pub fn acc_dwords(self) -> u32 {
        match self.shape {
            MmaShape::M16N16K32 | MmaShape::M16N16K64 | MmaShape::M16N16K128 => 4,
            _ => 16,
        }
    }
    /// A (or B) operand dwords per lane.
    pub fn operand_dwords(self, t: MmaTy) -> u32 {
        match t {
            MmaTy::F16 | MmaTy::Bf16 | MmaTy::I8 | MmaTy::Fp4 => 4,
            MmaTy::Fp6 | MmaTy::Bf6 => 6,
            MmaTy::Fp8 | MmaTy::Bf8 => 8,
        }
    }
    pub fn acc_ty(self) -> DType {
        if self.acc_dwords() == 4 { DType::Frag4 } else { DType::Frag16 }
    }
    pub fn operand_ty(self, t: MmaTy) -> DType {
        match self.operand_dwords(t) {
            4 => DType::Frag4,
            _ => DType::Frag8,
        }
    }
    /// The combinations lowering supports today (others are rejected by the IR verifier).
    pub fn lowerable(self) -> bool {
        use MmaShape as S;
        use MmaTy as T;
        let f8f6f4 = |t: MmaTy| matches!(t, T::Fp8 | T::Bf8 | T::Fp6 | T::Bf6 | T::Fp4);
        if matches!(self.shape, S::M16N16K128 | S::M32N32K64) {
            // f8f6f4 with A / B format select (mixed formats allowed), block-scaled or not (unscaled: no scale operands, no unit-scale constants)
            return f8f6f4(self.a) && f8f6f4(self.b);
        }
        if self.scaled {
            return false;
        }
        self.a == self.b && matches!((self.shape, self.a), (S::M16N16K32 | S::M32N32K16, T::Bf16 | T::F16) | (S::M16N16K64 | S::M32N32K32, T::I8))
    }
    /// The f8f6f4 format code (`cbsz` for A, `blgp` for B): fp8 0, bf8 1, fp6 2, bf6 3, fp4 4.
    pub fn f8f6f4_code(t: MmaTy) -> Option<u8> {
        Some(match t {
            MmaTy::Fp8 => 0,
            MmaTy::Bf8 => 1,
            MmaTy::Fp6 => 2,
            MmaTy::Bf6 => 3,
            MmaTy::Fp4 => 4,
            _ => return None,
        })
    }
    /// XDL passes (cost model; issue cycles = 4 x passes).
    pub fn passes(self) -> u8 {
        if self.acc_dwords() == 4 { 8 } else { 16 }
    }
}

/// Cache policy of a global / buffer access (gfx950 `sc0`, `sc1`, `nt` modifiers). Default: none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct CachePolicy {
    pub sc0: bool,
    pub sc1: bool,
    pub nt: bool,
}

impl CachePolicy {
    pub const NONE: CachePolicy = CachePolicy { sc0: false, sc1: false, nt: false };
    /// Non-temporal (streaming) access.
    pub const NT: CachePolicy = CachePolicy { sc0: false, sc1: false, nt: true };
    /// Agent/device-scope coherent access (`sc1` on gfx950).
    pub const AGENT: CachePolicy = CachePolicy { sc0: false, sc1: true, nt: false };
    /// System-scope coherent access (`sc0 sc1` on gfx950, visible across xGMI / SDMA / host).
    pub const SYSTEM: CachePolicy = CachePolicy { sc0: true, sc1: true, nt: false };
    /// LLVM CPol bits (1 = sc0, 2 = nt, 16 = sc1).
    pub fn bits(self) -> u8 {
        (self.sc0 as u8) | ((self.nt as u8) << 1) | ((self.sc1 as u8) << 4)
    }
    /// True when `sc0` or `sc1` requests coherent/atomic visibility (must not be DCE'd or reordered across coherent ops).
    pub fn is_coherent(self) -> bool {
        self.sc0 || self.sc1
    }
}

/// Conversions (P1 A2; `Op::Cvt { op, srcs, sel }`). Operands per op (unused slots: anything, conventionally `Opnd::I32(0)`).
///
/// SCALE operands (`ScalePk*`) are f32 values of which the hardware uses ONLY THE EXPONENT (E8M0 semantics, measured: a scale of 1.63 acts as
/// 1.0, 3.0 as 2.0): the effective scale is 2^floor(log2 |scale|). Pass powers of two (e.g. an E8M0 byte shifted into an f32 exponent); a
/// constant scale that is not a power of two is rejected by the IR verifier.
/// * `PkF32Fp8` / `PkF32Bf8`: srcs[0] packed bytes, `sel` = word (0 / 1) -> the two values as a Frag2 of f32.
/// * `F32Fp8` / `F32Bf8`: srcs[0], `sel` = byte (0..3) -> F32.
/// * `PkBf8F32`: srcs[0], srcs[1] f32, srcs[2] old dword; the two bf8 bytes replace word `sel` of the old dword -> I32.
/// * `ScalePk{Bf16,F16}{Fp8,Bf8}`: srcs[0] packed bytes, srcs[1] f32 scale (exponent only); word `sel` -> two 16-bit values in a U32 (value Â· 2^e).
/// * `ScalePkF32{Fp8,Bf8}`: as above -> Frag2 of f32.
/// * `ScalePk{F32,Bf16,F16}Fp4`: srcs[0] packed fp4, srcs[1] scale; byte `sel` (two fp4 values) -> Frag2 f32 / U32.
/// * `ScalePk{Fp8,Bf8}F32`: srcs[0], srcs[1] f32, srcs[2] scale (exponent only), srcs[3] old; word `sel` replaced -> I32 (value / 2^e).
/// * `ScalePkFp4F32`: srcs[0], srcs[1] f32, srcs[2] scale, srcs[3] old; byte `sel` replaced by the two fp4 values -> I32.
/// * `PkU8F32`: srcs[0] f32, srcs[1] old; byte `sel` replaced by the value rounded and clamped to u8 -> I32.
/// * `PkI16I32` / `PkU16U32`: srcs[0], srcs[1] -> two saturated 16-bit values -> U32.
/// * `Scale2xPk16{Fp6,Bf6}F32`: srcs[0], srcs[1] Frag16 of f32, srcs[2] scale -> Frag8 whose dwords 0..5 hold 32 6-bit codes, code j at
///   bits [6 j, 6 j + 6) of the 192 bits; the sources INTERLEAVE (measured, probe_fp6): code 2 k = srcs[0][k], code 2 k + 1 = srcs[1][k].
///   Dwords 6, 7 unspecified. fp6 = e2m3, bf6 = e3m2 (OCP MX); the value stored is x / 2^e (scale exponent e).
/// * `ScalePk32{Fp6,Bf6}{F16,Bf16}`: srcs[0] Frag16 of 32 16-bit values (element i = half i % 2 of dword i / 2), srcs[1] scale -> as above.
/// * `ScalePk32{F16,Bf16}{Fp6,Bf6}`: srcs[0] a Frag8 holding 32 codes in dwords 0..5, srcs[1] scale -> Frag16 of 32 16-bit values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CvtOp {
    PkF32Fp8, PkF32Bf8, F32Fp8, F32Bf8, PkBf8F32,
    ScalePkBf16Fp8, ScalePkF16Fp8, ScalePkBf16Bf8, ScalePkF16Bf8, ScalePkF32Fp8, ScalePkF32Bf8,
    ScalePkF32Fp4, ScalePkBf16Fp4, ScalePkF16Fp4,
    ScalePkFp8F32, ScalePkBf8F32, ScalePkFp4F32,
    PkU8F32, PkI16I32, PkU16U32,
    Scale2xPk16Fp6F32, Scale2xPk16Bf6F32, ScalePk32Fp6F16, ScalePk32Fp6Bf16, ScalePk32Bf6F16, ScalePk32Bf6Bf16, ScalePk32F16Fp6, ScalePk32Bf16Fp6, ScalePk32F16Bf6, ScalePk32Bf16Bf6,
}

impl CvtOp {
    /// (number of operands used, result type, largest `sel`)
    pub fn sig(self) -> (usize, DType, u8) {
        use CvtOp::*;
        match self {
            PkF32Fp8 | PkF32Bf8 => (1, DType::Frag2, 1),
            F32Fp8 | F32Bf8 => (1, DType::F32, 3),
            PkBf8F32 => (3, DType::I32, 1),
            ScalePkBf16Fp8 | ScalePkF16Fp8 | ScalePkBf16Bf8 | ScalePkF16Bf8 => (2, DType::U32, 1),
            ScalePkF32Fp8 | ScalePkF32Bf8 => (2, DType::Frag2, 1),
            ScalePkF32Fp4 => (2, DType::Frag2, 3),
            ScalePkBf16Fp4 | ScalePkF16Fp4 => (2, DType::U32, 3),
            ScalePkFp8F32 | ScalePkBf8F32 => (4, DType::I32, 1),
            ScalePkFp4F32 => (4, DType::I32, 3),
            PkU8F32 => (2, DType::I32, 3),
            PkI16I32 | PkU16U32 => (2, DType::U32, 0),
            Scale2xPk16Fp6F32 | Scale2xPk16Bf6F32 => (3, DType::Frag8, 0),
            ScalePk32Fp6F16 | ScalePk32Fp6Bf16 | ScalePk32Bf6F16 | ScalePk32Bf6Bf16 => (2, DType::Frag8, 0),
            ScalePk32F16Fp6 | ScalePk32Bf16Fp6 | ScalePk32F16Bf6 | ScalePk32Bf16Bf6 => (2, DType::Frag16, 0),
        }
    }
}

/// DPP lane control (gfx9). Rows are 16 lanes. `QuadPerm(p)`: lane i reads lane 4 (i / 4) + p[i % 4]; `RowShl(n)` / `RowShr(n)` / `RowRor(n)`
/// (1..=15): within the row, read lane + n / lane - n / (lane - n) mod 16; `WaveShl1` / `WaveShr1` / `WaveRol1` / `WaveRor1`: whole-wave shift /
/// rotate by one; `RowMirror` (15 - i), `RowHalfMirror` (7 - i within 8); `RowBcast15` (lane 15 of the previous row), `RowBcast31` (lane 31, for
/// lanes 32..63; the rows a broadcast does not target read their own lane â€” measured). Out-of-range sources are INVALID: with `bound_zero` they\n/// read 0, else the lane keeps `old`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DppCtrl {
    QuadPerm([u8; 4]),
    RowShl(u8),
    RowShr(u8),
    RowRor(u8),
    WaveShl1,
    WaveRol1,
    WaveShr1,
    WaveRor1,
    RowMirror,
    RowHalfMirror,
    RowBcast15,
    RowBcast31,
    /// gfx10+ (gfx1250): every lane of a row reads lane n (0..=15) of its row
    RowShare(u8),
    /// gfx10+ (gfx1250): lane i of a row reads lane i ^ n (0..=15) of its row
    RowXmask(u8),
    /// gfx10+ (gfx1250) DPP8: lane i reads lane 8 (i / 8) + sel[i % 8] (each group of 8 lanes, the same selectors)
    Dpp8([u8; 8]),
}

impl DppCtrl {
    /// A control that exists on gfx10+ only (gfx950 has none of them).
    pub fn gfx10_only(self) -> bool {
        matches!(self, DppCtrl::RowShare(_) | DppCtrl::RowXmask(_) | DppCtrl::Dpp8(_))
    }
    /// The 9-bit dpp_ctrl encoding.
    pub fn bits(self) -> u32 {
        match self {
            DppCtrl::QuadPerm(p) => p[0] as u32 & 3 | (p[1] as u32 & 3) << 2 | (p[2] as u32 & 3) << 4 | (p[3] as u32 & 3) << 6,
            DppCtrl::RowShl(n) => 0x100 + n as u32,
            DppCtrl::RowShr(n) => 0x110 + n as u32,
            DppCtrl::RowRor(n) => 0x120 + n as u32,
            DppCtrl::WaveShl1 => 0x130,
            DppCtrl::WaveRol1 => 0x134,
            DppCtrl::WaveShr1 => 0x138,
            DppCtrl::WaveRor1 => 0x13c,
            DppCtrl::RowMirror => 0x140,
            DppCtrl::RowHalfMirror => 0x141,
            DppCtrl::RowBcast15 => 0x142,
            DppCtrl::RowBcast31 => 0x143,
            DppCtrl::RowShare(n) => 0x150 + (n as u32 & 15),
            DppCtrl::RowXmask(n) => 0x160 + (n as u32 & 15),
            // (DPP8 has no dpp_ctrl: `Dpp::imm` carries its selectors)
            DppCtrl::Dpp8(_) => 0,
        }
    }
}

/// The DPP part of a `Op::Dpp` / `Op::DppAlu`: control, row / bank write masks (bit r: row r; bit b: lanes 4 b .. 4 b + 3 of every row),
/// and bound_ctrl (invalid sources read 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dpp {
    pub ctrl: DppCtrl,
    pub row_mask: u8,
    pub bank_mask: u8,
    pub bound_zero: bool,
}

impl Dpp {
    /// All rows / banks enabled, invalid sources keep `old`.
    pub const fn new(ctrl: DppCtrl) -> Dpp {
        Dpp { ctrl, row_mask: 0xf, bank_mask: 0xf, bound_zero: false }
    }
    /// dpp_ctrl | (row_mask ^ 0xf) << 12 | (bank_mask ^ 0xf) << 16 | bound_zero << 20; DPP8: 1 << 21 | the 8 three-bit selectors << 24.
    pub fn imm(self) -> i64 {
        if let DppCtrl::Dpp8(s) = self.ctrl {
            let sel = s.iter().enumerate().fold(0i64, |w, (k, x)| w | ((*x as i64) & 7) << (3 * k));
            return 1 << 21 | sel << 24;
        }
        self.ctrl.bits() as i64 | (((self.row_mask & 0xf) ^ 0xf) as i64) << 12 | (((self.bank_mask & 0xf) ^ 0xf) as i64) << 16 | (self.bound_zero as i64) << 20
    }
}

/// VALU ops with a DPP-modified first operand: `D = dpp(a) op b` (lanes not written keep `old`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DppAluOp { AddF32, SubF32, MulF32, MaxF32, MinF32, AddU32, MaxI32, MinI32, MaxU32, MinU32, AndB32, OrB32, XorB32 }

/// The gfx1250 lane permutes of `Op::Permlane`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PermlaneKind { P16, X16, P16Var, X16Var, Bcast, Up, Down, Xor }

impl PermlaneKind {
    pub fn mnemonic(self) -> &'static str {
        match self {
            PermlaneKind::P16 => "v_permlane16_b32",
            PermlaneKind::X16 => "v_permlanex16_b32",
            PermlaneKind::P16Var => "v_permlane16_var_b32",
            PermlaneKind::X16Var => "v_permlanex16_var_b32",
            PermlaneKind::Bcast => "v_permlane_bcast_b32",
            PermlaneKind::Up => "v_permlane_up_b32",
            PermlaneKind::Down => "v_permlane_down_b32",
            PermlaneKind::Xor => "v_permlane_xor_b32",
        }
    }
    /// The per-lane select is a VGPR (`_var` forms).
    pub fn var(self) -> bool {
        matches!(self, PermlaneKind::P16Var | PermlaneKind::X16Var)
    }
}

/// Atomic read-modify-write operations (B3). `IncU32`: old >= value ? 0 : old + 1 (a wrapping counter). `SwapU32`: atomic exchange (`global_atomic_swap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOp { AddU32, MaxU32, MinU32, MaxI32, MinI32, IncU32, SwapU32, AddF32, PkAddBf16, PkAddF16 }

impl AtomicOp {
    pub fn value_ty(self) -> DType {
        if self == AtomicOp::AddF32 { DType::F32 } else { DType::U32 }
    }
}

impl MemTy {
    pub fn bytes(self) -> u32 {
        match self {
            MemTy::U8 | MemTy::I8 => 1,
            MemTy::U16 | MemTy::I16 => 2,
            MemTy::B32 => 4,
            MemTy::B64 | MemTy::TrB8 | MemTy::Tr4B64 => 8,
            MemTy::B96 => 12,
            MemTy::B128 | MemTy::Tr16B128 => 16,
        }
    }
    pub fn value_ty(self) -> DType {
        match self {
            MemTy::B64 | MemTy::TrB8 | MemTy::Tr4B64 => DType::Frag2,
            MemTy::B96 | MemTy::B128 | MemTy::Tr16B128 => DType::Frag4,
            _ => DType::I32,
        }
    }
    /// A transposing form (`TrB8`, `Tr4B64`, `Tr16B128`): exists for gfx1250 global loads only.
    pub fn transposing(self) -> bool {
        matches!(self, MemTy::TrB8 | MemTy::Tr4B64 | MemTy::Tr16B128)
    }
}
impl D16Ty {
    pub fn bytes(self) -> u32 {
        if self == D16Ty::B16 { 2 } else { 1 }
    }
}

impl UnOp {
    pub fn float_in(self) -> bool {
        !matches!(self, UnOp::CvtF32I32 | UnOp::CvtF32U32 | UnOp::CvtF32Ubyte0 | UnOp::CvtF32Ubyte1 | UnOp::CvtF32Ubyte2 | UnOp::CvtF32Ubyte3 | UnOp::Ffbl | UnOp::Ffbh)
    }
    pub fn result_ty(self) -> DType {
        match self {
            UnOp::CvtI32F32 => DType::I32,
            UnOp::CvtU32F32 => DType::U32,
            UnOp::Ffbl | UnOp::Ffbh => DType::I32,
            _ => DType::F32,
        }
    }
    /// transcendental unit (longer latency, trans hazards)
    pub fn trans(self) -> bool {
        matches!(self, UnOp::RsqF32 | UnOp::SqrtF32 | UnOp::SinF32 | UnOp::CosF32)
    }
}
impl BinOp {
    pub fn packed(self) -> bool {
        matches!(self, BinOp::PkAddF16 | BinOp::PkMulF16 | BinOp::PkMaxF16 | BinOp::PkMinF16)
    }
    pub fn result_ty(self) -> DType {
        match self {
            BinOp::MinF32 => DType::F32,
            b if b.packed() => DType::U32,
            _ => DType::I32,
        }
    }
}
impl TriOp {
    pub fn result_ty(self) -> DType {
        match self {
            TriOp::Min3F32 | TriOp::Med3F32 => DType::F32,
            TriOp::PkFmaF16 => DType::U32,
            _ => DType::I32,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    ConstI32(i32),
    ConstF32(f32),

    KernargI32 { offset: u32 },
    KernargF32 { offset: u32 },
    KernargPtr { offset: u32 },

    /// Low 32 bits of the wave's `s_memtime` (core-clock counter) taken here, wave-uniform. `id` only keeps two stamps from comparing equal. The lowering pins the
    /// stamp in program order (it is a fence for the scheduler) and drains `lgkmcnt` right after it (SMEM result): place stamps where the kernel already waits.
    MemTimeLo { id: u32 },
    WorkitemId,
    /// gfx1250 (`system_vgpr_workitem_id 2`): v0 as the hardware writes it, the packed work-item ids x [9:0], y [19:10], z [29:20]
    WorkitemIdPacked,
    WorkgroupIdX,
    WorkgroupIdY,
    WorkgroupIdZ,

    AddI32(Opnd, Opnd),
    MulI32(Opnd, Opnd),
    ShlI32(Opnd, Opnd),
    LshrI32(Opnd, Opnd),
    AndI32(Opnd, Opnd),
    /// Signed 32-bit minimum (`v_min_i32`).
    MinI32(Opnd, Opnd),
    XorI32(Opnd, Opnd),

    AddF32(Opnd, Opnd),
    SubF32(Opnd, Opnd),
    MulF32(Opnd, Opnd),
    MaxF32(Opnd, Opnd),
    /// Three-way maximum (`v_max3_f32`).
    Max3F32(Opnd, Opnd, Opnd),
    FmaF32(Opnd, Opnd, Opnd),
    ExpF32(Opnd),
    RcpF32(Opnd),
    /// -a (f32). Folded into the source-negate modifier of an f32 add / sub / mul / max that reads it (`v_mul_f32_e64 d, -a, b`).
    NegF32(Opnd),

    CvtF16ToF32(Opnd),
    CvtF32ToF16(Opnd),

    CmpLtI32(Opnd, Opnd),
    CmpGeI32(Opnd, Opnd),
    /// `a < b` on f32 (`v_cmp_lt_f32`).
    CmpLtF32(Opnd, Opnd),
    NotI1(Opnd),
    Select { ty: DType, cond: Opnd, a: Opnd, b: Opnd },

    /// `base + byte_off` for a 64-bit pointer; offset is a 32-bit value.
    PtrAdd { base: Opnd, byte_off: Opnd },

    LoadU16 { base: Opnd, byte_off: u32 },
    LoadF32 { base: Opnd, byte_off: u32 },
    /// 16-byte global load (`global_load_dwordx4`) into a `Frag4`.
    LoadGlobalB128 { base: Opnd, byte_off: u32 },
    /// Device-scope coherent loads (`sc1`): bypass the non-coherent cache levels, see the other XCDs' write-through stores.
    LoadF32Coherent { base: Opnd, byte_off: u32 },
    /// Buffer resource descriptor over the scalar (kernarg) pointer `base`: 4 SGPRs = [base lo, base hi (bits 47:32), num_records, flags]. Bounds checking
    /// is off with `num_records = 0xFFFF_FFFF`; the descriptor is allocated and reused by the compiler like any other SGPR value.
    BufferRsrc { base: Opnd, num_records: u32 },
    /// Descriptor with a RUNTIME `num_records` (a wave-uniform integer value or loop variable, in bytes): dword2 of the descriptor is an SGPR copy.
    BufferRsrcDyn { base: Opnd, num_records: Opnd },
    /// MUBUF load (`buffer_load_dword[x2|x4]`): address = resource base + `voff` (per-lane byte offset, absent = `off` form) + `soff` (wave-uniform byte
    /// offset, SGPR or 0) + `imm` (12-bit). `dwords` = 1 (f32), 2 (frag2), 4 (frag4).
    BufferLoad { rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, dwords: u8 },
    /// Two MUBUF `buffer_load_dwordx4` (same rsrc / voff / soff, immediates `imm_lo` / `imm_hi`) straight into the low / high 4 dwords of ONE
    /// 8-dword fragment (Frag8, no copy; each half is its own vmcnt entry).
    BufferLoadB128x2 { rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm_lo: u32, imm_hi: u32 },
    /// `global_atomic_add` (device scope, returns the OLD value): every active lane adds `value` at `base + byte_off`.
    AtomicAddU32 { base: Opnd, byte_off: u32, value: Opnd },
    /// Read one dword from workgroup LDS; `addr` is a byte offset.
    LoadLdsB32 { addr: Opnd },
    /// Read four dwords (16 B) from workgroup LDS.
    LoadLdsB128 { addr: Opnd },
    /// Read two dwords (8 B, `ds_read_b64`) from workgroup LDS: a `Frag2`.
    LoadLdsB64 { addr: Opnd },
    /// 8-bit transposing LDS read (ds_read_b64_tr_b8), two dwords per lane.
    LoadLdsTrB8 { addr: Opnd },
    /// gfx1250 `ds_load_tr16_b128`: the 16-bit-element transposing LDS read, 16 bytes per lane -> `Frag4` (lane mapping measured by
    /// `probe_g1250_tr16`)
    LoadLdsTr16B128 { addr: Opnd },
    /// Four `ds_read_b64_tr_b8` reads written straight into the four quarters of one `Frag8`.
    LoadLdsTr4B8 { addrs: [Opnd; 4] },
    /// Two `ds_read_b128` reads written straight into the two halves of one `Frag8`.
    LoadLdsB128x2 { lo: Opnd, hi: Opnd },
    /// Broadcast lane 0 of a vector value into a scalar register.
    ReadFirstLane(Opnd),
    /// Exact mode: an authored 32-bit move into a VGPR (`v_mov_b32`, from a VGPR, an SGPR or a constant). The value is `a`.
    MovV { ty: DType, a: Opnd },
    /// Exact mode: an authored 32-bit move into an SGPR (`s_mov_b32`; `a` wave-uniform). The value is `a`.
    MovS { ty: DType, a: Opnd },
    /// A value with no instruction (exact mode): the initial value of a loop / scope variable the code writes before it reads it. Legal only
    /// as such an `init`; any other read is an IR error.
    Undef { ty: DType },
    /// Cross-lane quad permutation (`v_mov_b32_dpp quad_perm`): lane `l` receives lane `4 (l / 4) + perm[l % 4]` of `x` (all rows / banks written).
    DppQuadPerm { x: Opnd, perm: [u8; 4] },

    /// Build a two-dword fragment from two 32-bit values.
    Frag2(Opnd, Opnd),
    /// Read dword `index` (0 or 1) of a two-dword fragment.
    Frag2Lane { frag: Opnd, index: u8 },
    /// Dwords 8 half .. 8 half + 7 of the Frag16 variable `var` as a Frag8 value WITHOUT a copy (a view of the variable's registers): valid only while
    /// the variable is not written (checked by `verify`: no in-place write of `var` between the slice and any use of it).
    VarSlice8 { var: VarId, half: u8 },
    /// Dwords 4 idx .. 4 idx + 3 of a Frag8 (idx 0..1) or Frag16 (idx 0..3) variable as a Frag4 value WITHOUT a copy (a register view, as `VarSlice8`).
    VarSlice4 { var: VarId, idx: u8 },
    /// `v_permlane32_swap`: exchanges lanes 32..63 of `a` with lanes 0..31 of `b`. Result: a Frag2 whose dword 0 is the new `a` and dword 1
    /// the new `b` (use `permlane32_swap`, which returns the two values).
    Permlane32Swap { a: Opnd, b: Opnd },
    /// `v_permlane32_swap_b32 vA, vB` in place on two separate registers (exact mode): the value is the new content of a's register;
    /// `Permlane32SwapB` names the new content of b's register (the same instruction).
    Permlane32SwapA { a: Opnd, b: Opnd },
    /// gfx1250 scalar forms with their own semantics (`SaluOp`): one SALU instruction, the result in an SGPR (a pair for `AddNcU64`).
    Salu { op: SaluOp, a: Opnd, b: Opnd },
    /// gfx1250 wave-state reads (`SysValOp`): `GetReg` the hardware register field `imm` (s_getreg_b32's simm16) as an I32, `GetPc` the
    /// program counter of the next instruction (s_get_pc_i64) as a Ptr. Wave-uniform; no other effect.
    SysVal { op: SysValOp, imm: u32 },
    /// `v_swap_b32 vA, vB` (gfx1250) in place on two registers: the value is the new content of a's register (= b), `Permlane32SwapB`
    /// names the new content of b's register (= a).
    SwapA { a: Opnd, b: Opnd },
    /// `v_permlane16_swap_b32 vA, vB` in place on two registers (as `Permlane32SwapA`; `Permlane32SwapB` names b's new content).
    Permlane16SwapA { a: Opnd, b: Opnd },
    /// gfx1250 `v_cvt_pk_fp8_f32 d.l / d.h, a, b`: `old` with its low (`hi` false) or high 16 bits replaced by the two fp8 of a, b
    /// (the other half kept: a 16-bit write of the destination register; `old` None: the other half is undefined).
    CvtPkFp8Half { old: Option<Opnd>, a: Opnd, b: Opnd, hi: bool },
    /// gfx1250 `v_add_nc_u64 d, a, b`: the per-lane 64-bit sum of two register pairs (no carry out), a `Frag2`.
    VAddU64 { a: Opnd, b: Opnd },
    /// gfx1250 `s_buffer_load_b32 d, rsrc, soff offset:imm`: one dword of a buffer, uniform (KMcnt).
    SBufferLoad { rsrc: Opnd, soff: Opnd, imm: u32 },
    /// The second result of a `Permlane32SwapA` / `Permlane16SwapA` or a `SwapA` (no instruction of its own).
    Permlane32SwapB { swap: Opnd },
    /// Build a four-dword fragment from four 32-bit values.
    Frag4(Opnd, Opnd, Opnd, Opnd),
    /// Read dword `index` (0..3) of a four-dword fragment.
    Frag4Lane { frag: Opnd, index: u8 },
    /// `v_mfma_f32_16x16x16_f16` with an existing accumulator.
    MfmaF16 { a: Opnd, b: Opnd, c: Opnd },
    /// `v_mfma_f32_32x32x8_f16` with an existing accumulator.
    MfmaF16Wide { a: Opnd, b: Opnd, c: Opnd },
    /// `v_mfma_f32_32x32x8_bf16` with an existing accumulator (operands as `MfmaF16Wide`).
    MfmaBf16Wide { a: Opnd, b: Opnd, c: Opnd },
    /// Build an eight-dword fragment from eight 32-bit values.
    Frag8(Opnd, Opnd, Opnd, Opnd, Opnd, Opnd, Opnd, Opnd),
    /// Concatenate two four-dword fragments into an eight-dword fragment.
    CatFrag8(Opnd, Opnd),
    /// Pack two f32 values into two unsigned-normalized 16-bit values (low = a).
    CvtPknormU16(Opnd, Opnd),
    /// `v_mfma_scale_f32_32x32x64_f8f6f4`: block-scaled fp8 MFMA. The two scale
    /// operands are E8M0 exponents in scalar registers.
    MfmaScaleFp8_32x32x64 { a: Opnd, b: Opnd, c: Opnd, scale_a: Opnd, scale_b: Opnd },
    /// `v_mfma_f32_32x32x64_f8f6f4`: the UNSCALED fp8 (e4m3 x e4m3) MFMA (no scale operands; identical to the scaled form with both scales = 127).
    MfmaFp8_32x32x64 { a: Opnd, b: Opnd, c: Opnd },
    /// `v_smfmac_f32_16x16x128_fp8_fp8`: sparse (2:4) fp8 A times dense fp8 B, f32 accumulate.
    /// `a` is a Frag4 (the 2:4-compressed A operand), `b` a Frag8 (dense B, 128 K x 16 N),
    /// `idx` the SRC2 dword of sixteen 2-bit sparse indices, `c` the Frag4 accumulator.
    SmfmacFp8_16x16x128 { a: Opnd, b: Opnd, idx: Opnd, c: Opnd },
    /// A safe-asm instruction sequence (`amdgpu-safeasm`): its input ports are bound to `inputs` (in port order), its single output port is
    /// the result. Lowered into the same MIR as every other op, so register allocation, scheduling and the hazard passes apply to it.
    Asm { block: std::sync::Arc<amdgpu_safeasm::AsmBlock>, inputs: Vec<Opnd> },
    /// Read dword `index` (0..15) of a sixteen-dword fragment.
    Frag16Lane { frag: Opnd, index: u8 },
    /// A fragment of `ty` zeroed out.
    FragZero { ty: DType },
    /// Reinterpret the bits of an integer as `f32` (register renaming only).
    BitcastF32(Opnd),
    /// Register reinterpretation to i32 (no instruction).
    BitcastI32(Opnd),
    /// Two f32 -> two bf16 (round to nearest even) packed into one dword (_cvt_pk_bf16_f32).
    CvtPkBf16F32(Opnd, Opnd),
    /// Base-2 exponential: the hardware primitive (_exp_f32), no log2(e) scaling.
    Exp2F32(Opnd),
    /// Base-2 logarithm: the hardware primitive (v_log_f32).
    Log2F32(Opnd),
    /// A `Frag2` with both dwords set to one 32-bit value.
    Frag2Dup(Opnd),
    /// `v_pk_add_f32` on two `Frag2` operands.
    PkAddF32(Opnd, Opnd),
    /// `v_pk_mul_f32` on two `Frag2` operands.
    PkMulF32(Opnd, Opnd),
    /// Four f32 -> four E4M3 bytes of one dword (a, b low half; c, d high half): two `v_cvt_pk_fp8_f32`.
    CvtPkFp8x4F32(Opnd, Opnd, Opnd, Opnd),
    /// max(x, x of lane l ^ 32) via `v_permlane32_swap_b32` (every lane gets the max of the two halves).
    PartnerMaxF32(Opnd),
    /// Schraudolph exp2 pack: `v_cvt_pknorm_u16_f32` of (a,b) and (c,d), each u16 pair reinterpreted as bf16 and packed to E4M3
    /// (a,b low half, c,d high half) with `v_cvt_scalef32_pk_fp8_bf16` (scale operand last).
    CvtPknormP8x4(Opnd, Opnd, Opnd, Opnd, Opnd),
    /// `v_perm_b32 d, a, b, sel` (byte select).
    PermB32(Opnd, Opnd, Opnd),
    /// `v_pk_sub_u16`: per-half 16-bit subtraction (no borrow across the halves).
    PkSubU16(Opnd, Opnd),
    /// `v_cvt_pknorm_u16_f32`: two values in [0, 1] -> one dword of two u16 (65535 x).
    CvtPknormPair(Opnd, Opnd),
    /// Second half of `CvtPknormP8x4`: two u16-pair dwords (bf16 reinterpretation) -> four fp8 with a scale.
    CvtP8x4FromU16(Opnd, Opnd, Opnd),
    /// unary VALU op (`UnOp`)
    Un(UnOp, Opnd),
    /// binary VALU op (`BinOp`)
    Bin(BinOp, Opnd, Opnd),
    /// ternary VALU op (`TriOp`)
    Tri(TriOp, Opnd, Opnd, Opnd),
    /// comparison -> I1
    Cmp { pred: CmpPred, ty: CmpTy, a: Opnd, b: Opnd },
    /// global load of any width (`MemTy`); result type `ty.value_ty()`
    LoadGlobalN { base: Opnd, byte_off: u32, ty: MemTy, cache: CachePolicy },
    /// `global_load_*_d16[_hi]`: the loaded 8 / 16 bits in one half of a dword, the other half zero
    LoadGlobalD16 { base: Opnd, byte_off: u32, ty: D16Ty, hi: bool, cache: CachePolicy },
    /// MUBUF load of any width
    BufferLoadN { rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, ty: MemTy, cache: CachePolicy },
    /// LDS load of any width
    LoadLdsN { addr: Opnd, ty: MemTy },
    /// `ds_read_*_d16[_hi]`
    LoadLdsD16 { addr: Opnd, ty: D16Ty, hi: bool },
    /// `ds_read2[st64]_b32 / _b64`: two elements at `addr + off0 * s` and `addr + off1 * s` (s = element size, x 64 for `st64`) -> `Frag2` / `Frag4`
    LoadLds2 { addr: Opnd, off0: u8, off1: u8, b64: bool, st64: bool },
    /// `ds_read_b64_tr_b16`: 16-bit transpose read across the 16-lane groups (as `tr_b8` for bytes) -> `Frag2`
    LoadLdsTrB16 { addr: Opnd },
    /// 64-bit address arithmetic: `base + (u64) a * (u64) b` with `a`, `b` read as UNSIGNED 32-bit (> 4 GiB offsets; a wave-uniform result
    /// stays scalar, so it can be the base of a buffer descriptor)
    PtrMadU32 { base: Opnd, a: Opnd, b: Opnd },
    /// `v_pk_fma_f32`: a * b + c on two f32 lanes (Frag2 each)
    PkFmaF32(Opnd, Opnd, Opnd),
    /// -x on both f32 lanes of a Frag2. Exact mode: only as a source of `PkFmaF32` (the `neg_lo` / `neg_hi` modifiers; no instruction)
    PkNegF32(Opnd),
    /// "Any lane": the wave-level reading of a per-lane condition (true for the whole wave when any lane's `cond` holds) â€” the explicit marker
    /// for branching on a per-lane condition (`if` / `break_if` are wave-level). No code: the branch itself has this semantics.
    AnyLane(Opnd),
    /// Dwords `start .. start + n` of a fragment value as a value of its own WITHOUT a copy (a register view; n = 1 -> I32, 2 / 4 / 8 -> FragN)
    FragSlice { frag: Opnd, start: u8, n: u8 },
    /// The concatenation of one-dword values and fragments into one fragment of the total width (2, 4, 8 or 16 dwords; copies)
    FragCat { parts: Vec<Opnd>, dwords: u8 },
    /// LDS atomic returning the old value (`ds_<op>_rtn_*`)
    AtomicLds { op: AtomicOp, addr: Opnd, value: Opnd },
    /// global atomic returning the old value (`global_atomic_<op> ... sc0`)
    AtomicGlobal { op: AtomicOp, base: Opnd, byte_off: u32, value: Opnd },
    /// 64-bit global atomic fetch-add returning the old 64-bit value as `Frag2` (`global_atomic_add_x2 ... sc0`, agent scope)
    AtomicGlobalU64 { base: Opnd, byte_off: u32, value: Opnd },
    /// Explicit RemoteView capability wrapper on a `DType::Ptr` (e.g. pointer-chased Mori CCO handles / peer windows / SDMA rings).
    /// Zero instructions emitted; accounted explicitly in `gpu_verify`'s trust ledger while keeping tensor accesses strictly proven.
    RemotePtr { ptr: Opnd, reason: String },
    /// returning buffer atomic (`buffer_atomic_add ... sc0`, AddU32): the old value. Lanes whose offset is out of range (`>= num_records`) are
    /// dropped by the range check before reaching L2 and return 0 - a per-lane mask: e.g. only lane 0 takes a ticket (no same-address storm).
    /// `cache.sc1`: the device-coherent form (`scope:SCOPE_DEV` on gfx1250: a cross-CTA arrival counter must be performed at device scope, never against a stale
    /// per-WGP / per-CU cache state; the gfx950 spelling is unchanged: atomics are performed at L2 there)
    BufferAtomicRet { op: AtomicOp, rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, value: Opnd, cache: CachePolicy },
    /// `v_readlane_b32`: lane `lane`'s value of `x` (wave-uniform result)
    ReadLane { x: Opnd, lane: u8 },
    /// `v_writelane_b32`: `old` with lane `lane` replaced by the (uniform) `x` (a non-uniform `x` is read from the first active lane)
    WriteLane { x: Opnd, lane: u8, old: Opnd },
    /// the 32-bit half (`hi`) of the wave mask of lanes where `cond` (I1) holds (`v_cmp_ne_u32_e64` into an SGPR pair); wave-uniform
    Ballot { cond: Opnd, hi: bool },
    /// `ds_bpermute_b32`: lane k gets `x` of lane (addr[k] + offset) / 4 % 64 (a pull; no LDS memory is touched)
    Bpermute { addr: Opnd, x: Opnd, offset: u16 },
    /// `ds_permute_b32`: lane k sends its `x` to lane (addr[k] + offset) / 4 % 64 (a push; lanes nobody writes get 0)
    Permute { addr: Opnd, x: Opnd, offset: u16 },
    /// `ds_swizzle_b32 offset:pattern` (bit 15: quad-perm mode, else bit-mask mode and_mask / or_mask / xor_mask within 32 lanes)
    Swizzle { x: Opnd, pattern: u16 },
    /// `v_mov_b32_dpp`: lane i gets `x` of the lane `dpp.ctrl` names (lanes not written keep `old`)
    Dpp { dpp: Dpp, x: Opnd, old: Opnd },
    /// `v_<op>_dpp`: dpp(a) op b, lanes not written keep `old`
    DppAlu { op: DppAluOp, dpp: Dpp, a: Opnd, b: Opnd, old: Opnd },
    /// `v_permlane16_swap`: exchanges the odd 16-lane rows of `a` with the even rows of `b`; Frag2 (new a, new b)
    Permlane16Swap { a: Opnd, b: Opnd },
    /// gfx1250 lane permutes (`PermlaneKind`): lane i of the result is `x` of the source lane the kind selects with `a` / `b`; the result
    /// starts as `old` (lanes the EXEC mask disables keep it; so do lanes whose source is invalid unless `bc`, which then read 0). `fi`
    /// (fetch invalid): a disabled source lane is read anyway. The 16-lane forms: `a` / `b` the two SGPR halves of the 8 x 4-bit lane
    /// selects (`P16` / `X16`), or `a` one VGPR of per-lane selects (`P16Var` / `X16Var`, `b` unused); the group forms (`Bcast`, `Up`,
    /// `Down`, `Xor`): `a` the lane / distance / mask, `b` the group size in lanes; they read every source lane whatever EXEC says and have
    /// no `fi` / `bc` (a lowering error). `Up` / `Down`: lane i reads lane i - a / i + a of its group; a lane whose source would leave the
    /// group keeps its own value (measured on MI450, tests/gpu/g1250_probe_host.cpp `permlane`).
    Permlane { kind: PermlaneKind, x: Opnd, a: Opnd, b: Opnd, old: Opnd, fi: bool, bc: bool },
    /// gfx1250 packed lookup-table convert `v_perm_pk16_b4_u4` (`wide` false: d Frag2, a / b one dword each) / `v_perm_pk16_b8_u4` (`wide`
    /// true: d Frag4, a / b Frag2 each); `idx` a Frag2 of sixteen 4-bit indices. The hardware's lookup semantics are not modelled here; the
    /// back end emits the public LLVM mitigation around it (a safe follower, the entry prologue) and G5 (`GV-1250-PERMPK16`) checks it.
    PermPk16 { wide: bool, a: Opnd, b: Opnd, idx: Opnd },
    /// gfx1250 `v_permlane_idx_gen_b32 d, x, a`: the byte index for a backwards permute (`ds_bpermute`) built from `x` and `a`. Encoded and
    /// lowered only in exact mode: its function is not specified (no public specification), so the lowering refuses it elsewhere.
    PermlaneIdxGen { x: Opnd, a: Opnd },
    /// conversion (`CvtOp`; operands and `sel` per op)
    Cvt { op: CvtOp, srcs: [Opnd; 4], sel: u8 },
    /// D = A x B + C (`c: None`: zero accumulator) of the MFMA `kind`; result `kind.acc_ty()`
    Mfma { kind: MmaKind, a: Opnd, b: Opnd, c: Option<Opnd>, scale: Option<MmaScale> },
    /// gfx1250: D = A x B + C (`c: None`: zero accumulator) of the WMMA `kind`; result `kind.acc_ty()`; `scale` exactly for the scaled kinds
    /// `raw`: exact replays only, the author's instruction words (their reuse hints and the fields an assembler fills differently); the
    /// operands still state the dataflow and must name the registers the words encode
    Wmma { kind: WmmaKind, a: Opnd, b: Opnd, c: Option<Opnd>, scale: Option<WmmaScale>, smod: u8, raw: Option<Vec<u32>> },
    /// gfx1250 `v_cvt_scalef32_pk8_*`: eight values (`srcs`: a `Frag8` of f32 for the `*F32` kinds, a `Frag4` of packed bf16 pairs for the `*Bf16`
    /// kinds) converted to eight FP4 (result `I32`, one dword) or FP8 (`Frag2`) with the f32 factor `scale` (a power of two: the hardware uses
    /// its exponent)
    CvtScalePk8 { kind: CvtPk8Kind, srcs: Opnd, scale: Opnd },
    /// gfx1250 `v_cvt_scale_pk8_bf16_{fp4,fp8}`: eight packed FP4 (`fp8 = false`, `src`: 1 dword) or FP8 (`fp8 = true`, `src`: `Frag2`) values
    /// converted to eight BF16 (`Frag4`) with the E8M0 scale byte selected from `scale` by `sel` (`0..=7`: bit 0 = lanes 16..31, `[2:1]` = byte `(b0<<1)|b1`).
    DequantPk8Bf16 { fp8: bool, src: Opnd, scale: Opnd, sel: u8 },
    /// gfx1250 `v_pk_mul_bf16`: packed bf16 pair multiply (`sel` bits 1:0 = `op_sel[0..1]`, bits 3:2 = `op_sel_hi[0..1]`) -> `U32`.
    PkMulBf16 { a: Opnd, b: Opnd, sel: u8 },
    /// gfx1250 `ds_load_tr4_b64`: the 4-bit-element transposing LDS read, 8 bytes per lane -> `Frag2`
    LoadLdsTr4B64 { addr: Opnd },
    /// Exact mode only: one instruction emitted VERBATIM (`text`, the author's spelling and encoding), for forms the DSL does not have yet.
    /// It reads `reads` and writes the value (`dwords` registers, SGPRs when `scalar`), pinned like every exact value. The compiler knows
    /// nothing else of it: no folding, no reordering (a pinned instruction), and its other effects (SCC, a second destination) are the
    /// author's. Each one is a named deviation from a lifted kernel (docs/exact-mode.md).
    Raw { text: String, reads: Vec<Opnd>, ty: DType, scalar: bool, dwords: u8 },
    // ---- (s) SGPR words of pointers / buffer descriptors (exact mode; owner kernel-opt): zero-instruction views / assemblies ----
    /// dword 0 (low address bits) of a pointer pair, read in place
    /// The kernarg segment pointer itself (hardware `s[0:1]` at entry; no instruction). `KernargPtr` loads a pointer stored in it.
    KernargSegment,
    /// Exact mode: `s_addk_i32 d, k` (d = a + k in a's register; the author's SALU form).
    AddK { a: Opnd, k: i32 },
    /// Exact mode: `s_load_dword` from a scalar (SGPR pair) pointer: the dword at `base + byte_off` (wave-uniform).
    LoadScalar { base: Opnd, byte_off: u32 },
    PtrLo(Opnd),
    /// dword 1 (high address bits) of a pointer pair, read in place
    PtrHi(Opnd),
    /// a pointer from two dwords pinned at consecutive SGPRs (lo first); no instruction when they are already there
    PtrCat { lo: Opnd, hi: Opnd },
    /// a buffer descriptor from four dwords pinned at consecutive SGPRs (base lo, base hi | stride, num_records, format); no instruction
    /// when they are already there. gpu_verify recognises the raw-buffer pattern over a pointer (docs/exact-mode.md).
    RsrcCat { words: [Opnd; 4] },
    /// Eight uniform 32-bit words in consecutive SGPRs (gfx1250: a tensor descriptor's group 1).
    SgprCat8 { words: [Opnd; 8] },
    /// gfx1250: the trap temporary register `ttmp<idx>` (the architected workgroup / cluster ids: TTMP6 / 7 / 9).
    ReadTtmp { idx: u8 },
    /// gfx1250: kernarg dword `dword` preloaded by the hardware in SGPR s(2 + dword) (`Function::kd`
    /// `user_sgpr_kernarg_preload_length` > dword); no instruction when the value stays in that SGPR (exact mode pins it there).
    KernargPreload { dword: u8 },
}

impl Op {
    pub fn result_ty(&self) -> DType {
        match self {
            Op::Un(o, _) => o.result_ty(),
            Op::Bin(o, ..) => o.result_ty(),
            Op::Tri(o, ..) => o.result_ty(),
            Op::Cmp { .. } => DType::I1,
            Op::LoadGlobalN { ty, .. } | Op::BufferLoadN { ty, .. } | Op::LoadLdsN { ty, .. } => ty.value_ty(),
            Op::LoadGlobalD16 { .. } | Op::LoadLdsD16 { .. } => DType::I32,
            Op::LoadLds2 { b64, .. } => if *b64 { DType::Frag4 } else { DType::Frag2 },
            Op::LoadLdsTrB16 { .. } => DType::Frag2,
            Op::Mfma { kind, .. } => kind.acc_ty(),
            Op::Wmma { kind, .. } => kind.acc_ty(),
            Op::CvtScalePk8 { kind, .. } => kind.result_ty(),
            Op::DequantPk8Bf16 { .. } => DType::Frag4,
            Op::PkMulBf16 { .. } => DType::U32,
            Op::LoadLdsTr4B64 { .. } => DType::Frag2,
            Op::Raw { ty, .. } => *ty,
            Op::SysVal { op: SysValOp::GetPc, .. } | Op::SysVal { op: SysValOp::ShaderCycles, .. } => DType::Ptr,
            Op::SysVal { .. } => DType::I32,
            Op::Salu { op: SaluOp::AddNcU64 | SaluOp::MovB64, .. } => DType::Ptr,
            Op::Salu { .. } => DType::I32,
            Op::Cvt { op, .. } => op.sig().1,
            Op::Dpp { .. } => DType::U32,
            Op::AnyLane(_) => DType::I1,
            Op::PkFmaF32(..) => DType::Frag2,
            Op::PtrMadU32 { .. } => DType::Ptr,
            Op::FragSlice { n, .. } => match n {
                1 => DType::I32,
                2 => DType::Frag2,
                4 => DType::Frag4,
                _ => DType::Frag8,
            },
            Op::FragCat { dwords, .. } => match dwords {
                2 => DType::Frag2,
                4 => DType::Frag4,
                8 => DType::Frag8,
                _ => DType::Frag16,
            },
            Op::ReadLane { .. } | Op::WriteLane { .. } | Op::Ballot { .. } | Op::Bpermute { .. } | Op::Permute { .. } | Op::Swizzle { .. } => DType::I32,
            Op::AtomicLds { op, .. } | Op::AtomicGlobal { op, .. } => op.value_ty(),
            Op::AtomicGlobalU64 { .. } => DType::Frag2,
            Op::RemotePtr { .. } => DType::Ptr,
            Op::BufferAtomicRet { .. } => DType::I32,
            Op::DppAlu { op, .. } => match op {
                DppAluOp::AddF32 | DppAluOp::SubF32 | DppAluOp::MulF32 | DppAluOp::MaxF32 | DppAluOp::MinF32 => DType::F32,
                _ => DType::I32,
            },
            Op::Permlane16Swap { .. } => DType::Frag2,
            Op::ConstI32(_) | Op::KernargI32 { .. } | Op::MemTimeLo { .. } | Op::AddI32(..) | Op::MulI32(..) => DType::I32,
            Op::ShlI32(..) | Op::LshrI32(..) | Op::AndI32(..) | Op::MinI32(..) | Op::XorI32(..) | Op::LoadU16 { .. } => DType::I32,
            Op::ConstF32(_) | Op::KernargF32 { .. } => DType::F32,
            Op::AddF32(..) | Op::SubF32(..) | Op::MulF32(..) | Op::MaxF32(..) | Op::FmaF32(..) => {
                DType::F32
            }
            Op::ExpF32(..) | Op::Exp2F32(..) | Op::Log2F32(..) | Op::RcpF32(..) | Op::NegF32(..) | Op::CvtF16ToF32(..) | Op::LoadF32 { .. } | Op::LoadF32Coherent { .. } => DType::F32,
            Op::AtomicAddU32 { .. } => DType::U32,
            Op::BufferRsrc { .. } | Op::BufferRsrcDyn { .. } => DType::Rsrc,
            Op::BufferLoadB128x2 { .. } => DType::Frag8,
            Op::BufferLoad { dwords, .. } => match dwords {
                1 => DType::F32,
                2 => DType::Frag2,
                _ => DType::Frag4,
            },
            Op::CvtF32ToF16(..) => DType::I32,
            Op::WorkitemId | Op::WorkitemIdPacked | Op::WorkgroupIdX | Op::WorkgroupIdY | Op::WorkgroupIdZ => DType::U32,
            Op::CmpLtI32(..) | Op::CmpGeI32(..) | Op::CmpLtF32(..) | Op::NotI1(..) => DType::I1,
            Op::Max3F32(..) => DType::F32,
            Op::Select { ty, .. } => *ty,
            Op::PtrAdd { .. } | Op::KernargPtr { .. } | Op::KernargSegment => DType::Ptr,
            Op::Frag2(..) => DType::Frag2,
            Op::Frag2Lane { .. } | Op::Frag4Lane { .. } => DType::U32,
            Op::VarSlice8 { .. } => DType::Frag8,
            Op::VarSlice4 { .. } => DType::Frag4,
            Op::Permlane32Swap { .. } => DType::Frag2,
            Op::Permlane32SwapA { .. } | Op::Permlane32SwapB { .. } | Op::SwapA { .. } | Op::Permlane16SwapA { .. } => DType::U32,
            Op::Permlane { .. } | Op::PermlaneIdxGen { .. } => DType::U32,
            Op::PermPk16 { wide, .. } => if *wide { DType::Frag4 } else { DType::Frag2 },
            Op::VAddU64 { .. } => DType::Frag2,
            Op::CvtPkFp8Half { .. } => DType::U32,
            Op::PkNegF32(_) => DType::Frag2,
            Op::SBufferLoad { .. } => DType::I32,
            Op::Frag4(..) | Op::MfmaF16 { .. } => DType::Frag4,
            Op::MfmaF16Wide { .. } | Op::MfmaBf16Wide { .. } => DType::Frag16,
            Op::Frag8(..) => DType::Frag8,
            Op::CatFrag8(..) => DType::Frag8,
            Op::CvtPknormU16(..) | Op::CvtPkBf16F32(..) => DType::U32,
            Op::MfmaScaleFp8_32x32x64 { .. } | Op::MfmaFp8_32x32x64 { .. } => DType::Frag16,
            Op::SmfmacFp8_16x16x128 { .. } => DType::Frag4,
            Op::Asm { block, .. } => asm_out_ty(block),
            Op::FragZero { ty } => *ty,
            Op::Frag16Lane { .. } => DType::U32,
            Op::Frag2Dup(..) | Op::PkAddF32(..) | Op::PkMulF32(..) => DType::Frag2,
            Op::CvtPkFp8x4F32(..) => DType::U32,
            Op::PartnerMaxF32(..) => DType::F32,
            Op::CvtPknormP8x4(..) => DType::U32,
        Op::PermB32(..) | Op::CvtPknormPair(..) | Op::PkSubU16(..) => DType::I32,
        Op::CvtP8x4FromU16(..) => DType::U32,
            Op::BitcastF32(..) => DType::F32,
            Op::BitcastI32(..) => DType::I32,
            Op::LoadLdsB32 { .. } => DType::U32,
            Op::LoadLdsB128 { .. } => DType::Frag4,
            Op::LoadLdsTrB8 { .. } | Op::LoadLdsB64 { .. } => DType::Frag2,
            Op::LoadLdsTr16B128 { .. } => DType::Frag4,
            Op::LoadLdsTr4B8 { .. } | Op::LoadLdsB128x2 { .. } => DType::Frag8,
            Op::LoadGlobalB128 { .. } => DType::Frag4,
            Op::ReadFirstLane(..) => DType::U32,
            Op::MovV { ty, .. } | Op::MovS { ty, .. } | Op::Undef { ty } => *ty,
            Op::DppQuadPerm { .. } => DType::U32,
            Op::PtrLo(_) | Op::PtrHi(_) => DType::I32,
            Op::LoadScalar { .. } => DType::U32,
            Op::AddK { .. } => DType::I32,
            Op::PtrCat { .. } => DType::Ptr,
            Op::RsrcCat { .. } => DType::Rsrc,
            Op::SgprCat8 { .. } => DType::Sgpr8,
            Op::ReadTtmp { .. } | Op::KernargPreload { .. } => DType::I32,
        }
    }

    pub fn operands(&self) -> Vec<Opnd> {
        match self {
            Op::ConstI32(_) | Op::ConstF32(_) | Op::KernargI32 { .. } | Op::KernargF32 { .. }
            | Op::KernargPtr { .. } | Op::KernargSegment | Op::MemTimeLo { .. } | Op::WorkitemId | Op::WorkitemIdPacked | Op::WorkgroupIdX | Op::WorkgroupIdY
            | Op::WorkgroupIdZ | Op::Undef { .. } => vec![],
            Op::AddI32(a, b)
            | Op::MulI32(a, b)
            | Op::ShlI32(a, b)
            | Op::LshrI32(a, b)
            | Op::AndI32(a, b)
            | Op::MinI32(a, b)
            | Op::XorI32(a, b)
            | Op::AddF32(a, b)
            | Op::SubF32(a, b)
            | Op::MulF32(a, b)
            | Op::MaxF32(a, b)
            | Op::CmpLtI32(a, b)
            | Op::CmpGeI32(a, b)
            | Op::CmpLtF32(a, b)
            | Op::PtrAdd { base: a, byte_off: b } => vec![*a, *b],
            Op::FmaF32(a, b, c) => vec![*a, *b, *c],
            Op::Un(_, a) => vec![*a],
            Op::Bin(_, a, b) | Op::Cmp { a, b, .. } => vec![*a, *b],
            Op::Tri(_, a, b, c) => vec![*a, *b, *c],
            Op::LoadGlobalN { base, .. } => vec![*base],
            Op::LoadGlobalD16 { base, .. } => vec![*base],
            Op::BufferLoadN { rsrc, voff, soff, .. } => {
                let mut v = vec![*rsrc];
                v.extend(voff.iter().copied());
                v.push(*soff);
                v
            }
            Op::LoadLdsN { addr, .. } | Op::LoadLds2 { addr, .. } | Op::LoadLdsTrB16 { addr } | Op::LoadLdsD16 { addr, .. } => vec![*addr],
            Op::Cvt { op, srcs, .. } => srcs[..op.sig().0].to_vec(),
            Op::Dpp { x, old, .. } => vec![*x, *old],
            Op::AnyLane(c) => vec![*c],
            Op::PkFmaF32(a, b, c) => vec![*a, *b, *c],
            Op::PtrMadU32 { base, a, b } => vec![*base, *a, *b],
            Op::FragSlice { frag, .. } => vec![*frag],
            Op::FragCat { parts, .. } => parts.clone(),
            Op::ReadLane { x, .. } | Op::Swizzle { x, .. } => vec![*x],
            Op::WriteLane { x, old, .. } => vec![*x, *old],
            Op::Ballot { cond, .. } => vec![*cond],
            Op::Bpermute { addr, x, .. } | Op::Permute { addr, x, .. } => vec![*addr, *x],
            Op::AtomicLds { addr, value, .. } => vec![*addr, *value],
            Op::AtomicGlobal { base, value, .. } => vec![*base, *value],
            Op::AtomicGlobalU64 { base, value, .. } => vec![*base, *value],
            Op::RemotePtr { ptr, .. } => vec![*ptr],
            Op::BufferAtomicRet { rsrc, voff, soff, value, .. } => { let mut v = vec![*rsrc, *soff, *value]; if let Some(x) = voff { v.push(*x); } v }
            Op::DppAlu { a, b, old, .. } => vec![*a, *b, *old],
            Op::Permlane16Swap { a, b } => vec![*a, *b],
            Op::Permlane { x, a, b, old, .. } => vec![*x, *a, *b, *old],
            Op::PermlaneIdxGen { x, a } => vec![*x, *a],
            Op::PermPk16 { a, b, idx, .. } => vec![*a, *b, *idx],
            Op::Mfma { a, b, c, scale, .. } => {
                let mut v = vec![*a, *b];
                v.extend(c.iter().copied());
                if let Some(s) = scale {
                    v.push(s.sa);
                    v.push(s.sb);
                }
                v
            }
            Op::Raw { reads, .. } => reads.clone(),
            Op::SysVal { .. } => vec![],
            Op::Salu { a, b, .. } => vec![*a, *b],
            Op::CvtScalePk8 { srcs, scale, .. } => vec![*srcs, *scale],
            Op::DequantPk8Bf16 { src, scale, .. } => vec![*src, *scale],
            Op::PkMulBf16 { a, b, .. } => vec![*a, *b],
            Op::LoadLdsTr4B64 { addr } => vec![*addr],
            Op::Wmma { a, b, c, scale, .. } => {
                let mut v = vec![*a, *b];
                v.extend(c.iter().copied());
                if let Some(s) = scale {
                    v.push(s.sa);
                    v.push(s.sb);
                }
                v
            }
            Op::Max3F32(a, b, c) => vec![*a, *b, *c],
            Op::ExpF32(a) | Op::Exp2F32(a) | Op::Log2F32(a) | Op::RcpF32(a) | Op::NegF32(a) | Op::CvtF16ToF32(a) | Op::CvtF32ToF16(a) | Op::NotI1(a) => {
                vec![*a]
            }
            Op::Select { cond, a, b, .. } => vec![*cond, *a, *b],
            Op::LoadU16 { base, .. } | Op::LoadF32 { base, .. } => vec![*base],
            Op::Frag2(a, b) => vec![*a, *b],
            Op::Frag2Lane { frag, .. } => vec![*frag],
            Op::VarSlice8 { var, .. } | Op::VarSlice4 { var, .. } => vec![Opnd::Var(*var)],
            Op::Permlane32Swap { a, b } | Op::Permlane32SwapA { a, b } | Op::SwapA { a, b } | Op::Permlane16SwapA { a, b } | Op::VAddU64 { a, b } => vec![*a, *b],
            Op::SBufferLoad { rsrc, soff, .. } => vec![*rsrc, *soff],
            Op::CvtPkFp8Half { old, a, b, .. } => old.iter().copied().chain([*a, *b]).collect(),
            Op::PkNegF32(a) => vec![*a],
            Op::Permlane32SwapB { swap } => vec![*swap],
            Op::PtrLo(p) | Op::PtrHi(p) => vec![*p],
            Op::LoadScalar { base, .. } => vec![*base],
            Op::AddK { a, .. } => vec![*a],
            Op::PtrCat { lo, hi } => vec![*lo, *hi],
            Op::RsrcCat { words } => words.to_vec(),
            Op::SgprCat8 { words } => words.to_vec(),
            Op::ReadTtmp { .. } | Op::KernargPreload { .. } => vec![],
            Op::Frag4(a, b, c, d) => vec![*a, *b, *c, *d],
            Op::Frag4Lane { frag, .. } => vec![*frag],
            Op::MfmaF16 { a, b, c } => vec![*a, *b, *c],
            Op::MfmaF16Wide { a, b, c } | Op::MfmaBf16Wide { a, b, c } => vec![*a, *b, *c],
            Op::Frag8(a, b, c, d, e, f, g, h) => vec![*a, *b, *c, *d, *e, *f, *g, *h],
            Op::CatFrag8(a, b) => vec![*a, *b],
            Op::CvtPknormU16(a, b) | Op::CvtPkBf16F32(a, b) => vec![*a, *b],
            Op::MfmaScaleFp8_32x32x64 { a, b, c, scale_a, scale_b } => {
                vec![*a, *b, *c, *scale_a, *scale_b]
            }
            Op::MfmaFp8_32x32x64 { a, b, c } => vec![*a, *b, *c],
            Op::SmfmacFp8_16x16x128 { a, b, idx, c } => vec![*a, *b, *idx, *c],
            Op::Asm { inputs, .. } => inputs.clone(),
            Op::Frag16Lane { frag, .. } => vec![*frag],
            Op::Frag2Dup(a) | Op::PartnerMaxF32(a) => vec![*a],
            Op::PkAddF32(a, b) | Op::PkMulF32(a, b) => vec![*a, *b],
            Op::CvtPkFp8x4F32(a, b, c, d) => vec![*a, *b, *c, *d],
            Op::CvtPknormP8x4(a, b, c, d, e) => vec![*a, *b, *c, *d, *e],
            Op::PermB32(a, b, c) | Op::CvtP8x4FromU16(a, b, c) => vec![*a, *b, *c],
            Op::CvtPknormPair(a, b) | Op::PkSubU16(a, b) => vec![*a, *b],
            Op::FragZero { .. } => vec![],
            Op::BitcastF32(a) | Op::BitcastI32(a) => vec![*a],
            Op::LoadLdsB32 { addr } => vec![*addr],
            Op::LoadLdsB128 { addr } => vec![*addr],
            Op::LoadLdsB64 { addr } => vec![*addr],
            Op::LoadLdsTrB8 { addr } | Op::LoadLdsTr16B128 { addr } => vec![*addr],
            Op::LoadLdsTr4B8 { addrs } => addrs.to_vec(),
            Op::LoadGlobalB128 { base, .. } | Op::LoadF32Coherent { base, .. } => vec![*base],
        Op::AtomicAddU32 { base, value, .. } => vec![*base, *value],
            Op::LoadLdsB128x2 { lo, hi } => vec![*lo, *hi],
            Op::BufferRsrc { base, .. } => vec![*base],
            Op::BufferRsrcDyn { base, num_records } => vec![*base, *num_records],
            Op::BufferLoad { rsrc, voff, soff, .. } | Op::BufferLoadB128x2 { rsrc, voff, soff, .. } => {
                let mut v = vec![*rsrc];
                v.extend(voff.iter().copied());
                v.push(*soff);
                v
            }
            Op::ReadFirstLane(a) | Op::MovV { a, .. } | Op::MovS { a, .. } => vec![*a],
            Op::DppQuadPerm { x, .. } => vec![*x],
        }
    }
}

/// Contract expressions in the shared symbolic arithmetic (`amdgpu-sym`).
impl Ext {
    /// Exact symbolic value (None for division, which is bounded by `to_itv`).
    pub fn to_poly(&self, cx: &amdgpu_sym::Ctx) -> Option<amdgpu_sym::Poly> {
        use amdgpu_sym::{Poly, Sym};
        Some(match self {
            Ext::Const(c) => Poly::int(*c as i128),
            Ext::Ka(o) => cx.sym_poly(Sym::Ka(*o)),
            Ext::Grid(a) => cx.sym_poly(Sym::Grid(*a)),
            Ext::Sym(n) => cx.sym_poly(Sym::Named(n.clone())),
            Ext::Add(a, b) => a.to_poly(cx)?.add(&b.to_poly(cx)?),
            Ext::Sub(a, b) => a.to_poly(cx)?.sub(&b.to_poly(cx)?),
            Ext::Mul(a, b) => a.to_poly(cx)?.mul(&b.to_poly(cx)?)?,
            Ext::CeilDiv(..) | Ext::FloorDiv(..) => return None,
        })
    }
    /// Candidate-bound interval (divisions bounded by shifting the dividend's bounds).
    pub fn to_itv(&self, cx: &amdgpu_sym::Ctx) -> amdgpu_sym::Itv {
        use amdgpu_sym::{cap, Itv, Poly, Q};
        match self {
            Ext::Const(_) | Ext::Ka(_) | Ext::Grid(_) | Ext::Sym(_) => match self.to_poly(cx) {
                Some(p) => Itv::point(p),
                None => Itv::top(),
            },
            Ext::Add(a, b) => a.to_itv(cx).add(&b.to_itv(cx)),
            Ext::Sub(a, b) => a.to_itv(cx).add(&b.to_itv(cx).scale(Q::int(-1))),
            Ext::Mul(a, b) => a.to_itv(cx).mul(&b.to_itv(cx), cx),
            Ext::CeilDiv(a, k) => {
                let x = a.to_itv(cx);
                let k = (*k).max(1) as i128;
                Itv { lo: cap(x.lo.iter().map(|p| p.scale(Q::new(1, k))).collect()), hi: cap(x.hi.iter().map(|p| p.add(&Poly::int(k - 1)).scale(Q::new(1, k))).collect()) }
            }
            Ext::FloorDiv(a, k) => {
                let x = a.to_itv(cx);
                let k = (*k).max(1) as i128;
                Itv { lo: cap(x.lo.iter().map(|p| p.add(&Poly::int(-(k - 1))).scale(Q::new(1, k))).collect()), hi: cap(x.hi.iter().map(|p| p.scale(Q::new(1, k))).collect()) }
            }
        }
    }
}

/// Symbolic integer expression for the GPU-semantics contract (extents, ranges): constants, 32-bit kernarg scalars (by kernarg byte offset) and the launch grid
/// dimensions (in workgroups). Non-negative quantities; `Sub` is allowed (the analyzer works with intervals, see docs/gpu-semantics-verifier.md).
#[derive(Clone, Debug, PartialEq)]
pub enum Ext {
    Const(i64),
    /// The 32-bit unsigned kernarg scalar at this kernarg byte offset.
    Ka(u32),
    /// Launch grid dimension in workgroups (0 = x, 1 = y, 2 = z).
    Grid(u8),
    /// A free named non-negative symbol (>= 1 unless `sym_range` says otherwise), e.g. the batch count `B` that is not a kernarg; related to the grid by `grid_is`.
    Sym(String),
    Add(Box<Ext>, Box<Ext>),
    Sub(Box<Ext>, Box<Ext>),
    Mul(Box<Ext>, Box<Ext>),
    /// ceil(e / k) and floor(e / k) for a positive constant k.
    CeilDiv(Box<Ext>, i64),
    FloorDiv(Box<Ext>, i64),
}

impl Ext {
    pub fn c(v: i64) -> Ext {
        Ext::Const(v)
    }
    pub fn ka(offset: u32) -> Ext {
        Ext::Ka(offset)
    }
    pub fn sym(name: &str) -> Ext {
        Ext::Sym(name.to_string())
    }
    pub fn grid_x() -> Ext {
        Ext::Grid(0)
    }
    pub fn grid_y() -> Ext {
        Ext::Grid(1)
    }
    pub fn grid_z() -> Ext {
        Ext::Grid(2)
    }
    pub fn ceil_div(self, k: i64) -> Ext {
        Ext::CeilDiv(Box::new(self), k)
    }
    pub fn floor_div(self, k: i64) -> Ext {
        Ext::FloorDiv(Box::new(self), k)
    }
}

impl From<i64> for Ext {
    fn from(v: i64) -> Ext {
        Ext::Const(v)
    }
}

impl std::ops::Add for Ext {
    type Output = Ext;
    fn add(self, o: Ext) -> Ext {
        Ext::Add(Box::new(self), Box::new(o))
    }
}
impl std::ops::Sub for Ext {
    type Output = Ext;
    fn sub(self, o: Ext) -> Ext {
        Ext::Sub(Box::new(self), Box::new(o))
    }
}
impl std::ops::Mul for Ext {
    type Output = Ext;
    fn mul(self, o: Ext) -> Ext {
        Ext::Mul(Box::new(self), Box::new(o))
    }
}

/// Declared extent of a global buffer reachable from a pointer kernarg (the HOST CONTRACT: the caller guarantees the allocation).
/// Loads are checked against `alloc` (the full allocation, including any zeroed slack the kernel is allowed to read); stores and atomics against `logical`
/// when given (the slack must not be written), else against `alloc`.
#[derive(Clone, Debug)]
pub struct ArgExtent {
    pub arg: String,
    pub alloc: Ext,
    pub logical: Option<Ext>,
}

/// A named LDS tile (or ring of equal slots): slot k occupies `[base + k*slot_size, base + (k+1)*slot_size)`.
#[derive(Clone, Debug)]
pub struct TileDecl {
    pub name: String,
    pub base: i64,
    pub slot_size: i64,
    pub slots: u32,
    /// Per-WAVE private region: slot k (= wave key k) is the scratch of one wave only (`lds_private`): its events never interact with other waves.
    pub private: bool,
    /// A global-memory region (`buf_region`): not LDS; its protocol (produce / release / complete / barrier-publish / acquire / consume) is checked by gpu_protocol.
    pub global: bool,
    /// Thread-OWNED words (`lds_owned`): (col_stride, row_stride) - thread t owns the bytes `base + t col_stride + r row_stride + [0, col_stride)`.
    /// A marker whose every access is proven to lie in the issuing thread's own words is an OWNER event: owner events of different waves never
    /// touch the same bytes, and a thread's own write -> read is ordered by program order (no barrier needed between them).
    pub owned: Option<(i64, i64)>,
    /// The markers' slot operand is the slot's BYTE offset from `base` (`slot * slot_size`), e.g. a lifted ring register; the simulator divides
    /// (an offset that is not a multiple of the slot size is an error).
    pub slot_by_offset: bool,
}

/// A global-memory region of a pointer kernarg: bytes `[base, base + size)` of `arg` (v4 protocol model, intra-workgroup + the opt-in last-arriver pattern).
#[derive(Clone, Debug)]
pub struct BufRegion {
    pub name: String,
    pub arg: String,
    pub base: Ext,
    pub size: Ext,
}

/// Opt-in fused-combine pattern: every block stores its slice of `region`, releases, takes a ticket on `counter_arg`; the last arriver acquires and reads all `splits` slices.
#[derive(Clone, Debug)]
pub struct LastArriver {
    pub region: String,
    pub counter_arg: String,
    pub splits: Ext,
}

/// The kernel's GPU-semantics contract, checked by `amdgpu_codegen::gpu_verify`.
#[derive(Clone, Debug, Default)]
pub struct Contract {
    pub extents: Vec<ArgExtent>,
    /// (kernarg offset, lo, hi): the 32-bit scalar at that offset lies in [lo, hi] (host contract; `hi` = i64::MAX = unbounded).
    pub ka_ranges: Vec<(u32, i64, i64)>,
    /// (axis, expr): the launch grid dimension equals `expr` (host contract), e.g. grid z = `sym("B") * ka(0x280)` for a split launch; the analyzer substitutes it, so
    /// products and quotients by the same factor simplify exactly without a division operator.
    pub grid_defs: Vec<(u8, Ext)>,
    /// (kernarg offset, expr): the 32-bit kernarg scalar at that offset EQUALS `expr` (host contract), e.g. a row stride `ka(0x70) == grid_y * ka(0x90)`; substituted by
    /// the analyzer like the grid definitions.
    pub ka_defs: Vec<(u32, Ext)>,
    /// (kernarg offset, allowed values): the scalar takes one of these values (host contract; the analyzer uses their min/max as the range).
    pub ka_sets: Vec<(u32, Vec<i64>)>,
    /// (kernarg offset, expr): `1 << ka(offset)` EQUALS `expr` (host contract), e.g. a split count S = 1 << lg_s passed both ways; the analyzer
    /// reads a shift by that kernarg as a multiplication / floor division by `expr`.
    pub ka_pow2: Vec<(u32, Ext)>,
    /// LDS tiles / rings (v1.1 lifetime model) and the explicitly aliased pairs (allowed to overlap).
    pub tiles: Vec<TileDecl>,
    pub tile_aliases: Vec<(String, String)>,
    /// (new, old): `new` REUSES the storage of `old` (time multiplexing: `LdsPlan::tile_over` / `private(.., overlays)`). Unlike a plain alias, the
    /// protocol engine checks it: every write of one must be separated by a barrier from the other's accesses by any other wave, or provably stay
    /// inside the writer's own slice of a private `old` (GV-TILE-ALIAS-RACE).
    pub tile_reuses: Vec<(String, String)>,
    /// Explicit trust that the tile protocol is periodic in the loop iteration (see `tile_trust_periodic`): skips the affine-counter check.
    pub tile_trust: Option<String>,
    /// Global-memory regions, the last-arriver patterns and the per-region trust entries (name, reason) of the v4 protocol model.
    pub buf_regions: Vec<BufRegion>,
    pub last_arrivers: Vec<LastArriver>,
    pub buf_trusts: Vec<(String, String)>,
    /// (symbol name, lo, hi) bounds of free symbols.
    pub sym_ranges: Vec<(String, i64, i64)>,
    /// Trusted facts: a tuple of values is an injective function of the workgroup id over the listed grid axes (e.g. an XCD raster, a
    /// permutation of the tile grid). Used by the cross-workgroup store proof; counted in the trust ledger (`wg_bijection`).
    pub wg_maps: Vec<WgMap>,
    /// Trusted facts: the `then` branch of an `if` on `cond` runs in exactly one workgroup of every group of workgroups that differ only along
    /// `axes` (a last-arriver ticket). Used by the cross-workgroup store proof; counted in the trust ledger (`wg_winner`).
    pub wg_winners: Vec<WgWinner>,
}

/// See `Contract::wg_winners`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct WgWinner {
    pub cond: ValueId,
    pub axes: Vec<u8>,
    pub reason: String,
}

/// See `Contract::wg_maps`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct WgMap {
    pub outs: Vec<ValueId>,
    pub axes: Vec<u8>,
    pub reason: String,
    /// `wg_union`: the outputs are ONE index computed differently per store class (e.g. the paired causal q tiles x and n - 1 - x), injective
    /// over (workgroup, class); otherwise the tuple of outputs is injective over the workgroup
    pub union: bool,
    /// `wg_union`: the index range [lo, hi] (part of the fact)
    pub range: Option<(Ext, Ext)>,
}

/// One value set crossing a stage boundary (`StageContract`): the IR values (fragment registers), the element table they hold (`[t + threads v]`
/// -> tensor element, after any K permutation: a layout fingerprint computed by the tile layer) and storage facts.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct StageVal {
    pub name: String,
    pub values: Vec<ValueId>,
    pub table: Vec<i64>,
    pub elem_bits: u32,
    /// `vgpr` | `agpr` | `lds:<tile>` | `global` (VGPR <-> AGPR hand-overs are register moves inside the consumer and allowed)
    pub storage: String,
    /// the thread-value layout of the fragment over its tensor tile (`amdgpu_layout::Layout` text, e.g. `((32,2),(4,4,2)):((64,4),(1,8,32))`);
    /// empty = not recorded. Must match between producer and consumer when both record it.
    pub layout: String,
}

/// A scalar / per-row state crossing a stage boundary (row statistics, scales, counters): its values and which lanes own it
/// (`lane` = one per lane, `row` = per accumulator row (the lanes holding that row), `wave` = wave-uniform, `block` = workgroup-uniform).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct StageScalar {
    pub name: String,
    pub values: Vec<ValueId>,
    pub owner: String,
}

/// Memory operations allowed in flight across the stage edges (program order, linear view): at the entry the stage tolerates up to `*_in`
/// outstanding operations of the earlier code, at the exit it leaves at most `*_out` of its own. `None` = not constrained.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct StageOutstanding {
    pub vm_in: Option<u32>,
    pub lgkm_in: Option<u32>,
    pub vm_out: Option<u32>,
    pub lgkm_out: Option<u32>,
}

/// The stage's resource needs (estimates for planning; `barriers` is checked exactly, the register numbers against `amdc regplan`).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct StageResources {
    pub vgprs: Option<u32>,
    pub agprs: Option<u32>,
    pub lds_bytes: Option<u32>,
    /// barriers inside the stage (linear view, every instance)
    pub barriers: Option<u32>,
}

/// The resource contract of a pipeline STAGE (fusion hand-off, docs/fusion-layout-handoff.md Â§3): what it consumes from earlier stages and
/// hands to later ones, the LDS tiles it frees / reuses, the barrier phase at its entry (barriers before it in program order) and the wave
/// roles. Checked by `gpu_verify` at the region edge (GV-STAGE); emits no code and is not a scheduling barrier.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct StageContract {
    pub live_in: Vec<StageVal>,
    pub live_out: Vec<StageVal>,
    pub lds_freed: Vec<String>,
    pub lds_reused: Vec<String>,
    pub barrier_phase: u32,
    pub roles: Vec<String>,
    /// scalar state consumed / handed over (checked like `live_in` / `live_out`, plus the owner)
    pub scalars_in: Vec<StageScalar>,
    pub scalars_out: Vec<StageScalar>,
    pub outstanding: StageOutstanding,
    pub resources: StageResources,
}

impl StageContract {
    /// `barrier_phase` value for a stage whose phase is not constrained: stages inside versioned / role branches and pipelined loops, where the
    /// linear barrier count depends on which alternatives a transformation (e.g. the JIT specializer) keeps; their cross-wave ordering is proven
    /// by the LDS tile protocol instead.
    pub const ANY_PHASE: u32 = u32::MAX;
}

/// The split dependency counters of gfx1250 (`Stmt::WaitCounter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaitCtr {
    Load,
    Store,
    Ds,
    Km,
    X,
    Async,
    Tensor,
}

impl WaitCtr {
    pub fn mnemonic(self) -> &'static str {
        match self {
            WaitCtr::Load => "s_wait_loadcnt",
            WaitCtr::Store => "s_wait_storecnt",
            WaitCtr::Ds => "s_wait_dscnt",
            WaitCtr::Km => "s_wait_kmcnt",
            WaitCtr::X => "s_wait_xcnt",
            WaitCtr::Async => "s_wait_asynccnt",
            WaitCtr::Tensor => "s_wait_tensorcnt",
        }
    }
}

/// A 1-D / 2-D tile of a gfx1250 tensor (the D# groups 0 and 1 of `FnBuilder::tensor_desc_2d`; CDNA5 ISA section 10.11.4). Sizes and
/// strides in elements of `data_size` bytes; `tile[1]` = 0 or 1 for a 1-D tile.
#[derive(Clone, Copy, Debug)]
pub struct TensorTile {
    /// element bytes: 1, 2, 4 or 8
    pub data_size: u8,
    /// the tensor's extents (elements): dim0 (contiguous), dim1; out-of-bounds elements read as 0
    pub tensor_dim: [Opnd; 2],
    /// elements between consecutive dim1 rows (< 2^32 here)
    pub stride0: Opnd,
    /// the tile (elements): tile[0] along dim0, tile[1] rows
    pub tile: [u16; 2],
    /// LDS padding: (interval, amount) in dwords: `amount` dwords after every `interval` dwords (interval 2..256, a power of two; amount 1..128)
    pub pad: Option<(u16, u16)>,
    /// cluster multicast workgroup mask (0 outside a cluster)
    pub wg_mask: u16,
}

/// One arm of `FnBuilder::tensor_load_by_wave`: the tile / slot / version it produces and its descriptor groups 0 and 1 (computed before the
/// chain, e.g. by `tensor_desc_2d_m`).
#[derive(Clone, Debug)]
pub struct TdmArm {
    pub tile: String,
    pub slot: Opnd,
    pub version: Opnd,
    pub g0: Opnd,
    pub g1: Opnd,
}

/// Cache policy of a gfx1250 tensor operation: TH (temporal hint, 3 bits), SCOPE (2 bits), NV.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct TdmCpol {
    pub th: u8,
    pub scope: u8,
    pub nv: bool,
}

/// Statements: a flat sequence with explicit structured markers.
#[derive(Clone, Debug)]
pub enum Stmt {
    /// Opens a pipeline stage (`Node::Stage`) with its resource contract. Emits no code.
    StageBegin { name: String, contract: Box<StageContract> },
    /// Closes the innermost stage.
    StageEnd,
    /// global store of any width (`U8` / `U16` store the low bits; `hi` with `U8` / `U16`: the `_d16_hi` forms store bits 16..)
    StoreGlobalN { base: Opnd, byte_off: u32, value: Opnd, ty: MemTy, hi: bool, cache: CachePolicy },
    /// MUBUF store of any width (same `hi` rule)
    BufferStoreN { rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, value: Opnd, ty: MemTy, hi: bool, cache: CachePolicy },
    /// LDS store of any width (same `hi` rule)
    StoreLdsN { addr: Opnd, value: Opnd, ty: MemTy, hi: bool },
    /// In place: `var[start + 2 i .. + 2] = t[2 i .. + 2] * s + var[...]` for every dword pair of `t` (`v_pk_fma_f32`; `s` a Frag2, e.g. a
    /// `frag2_dup` scale)
    VarPkFma { var: VarId, start: u8, t: Opnd, s: Opnd },
    /// In place: `var[start .. start + 2] *= s` (one `v_pk_mul_f32` on the variable's own registers; `s` a Frag2: e.g. a row pair's two
    /// rescale factors)
    VarPkMul { var: VarId, start: u8, s: Opnd },
    /// LDS atomic without return
    AtomicLdsNoRet { op: AtomicOp, addr: Opnd, value: Opnd },
    /// MUBUF atomic without return (`buffer_atomic_<op>`; AddU32, AddF32, PkAddBf16, PkAddF16): range-checked against the descriptor like a store
    BufferAtomicNoRet { op: AtomicOp, rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, value: Opnd },
    /// global atomic without return
    AtomicGlobalNoRet { op: AtomicOp, base: Opnd, byte_off: u32, value: Opnd },
    /// `ds_write2[st64]_b32 / _b64`: `v0` at `addr + off0 * s`, `v1` at `addr + off1 * s`
    StoreLds2 { addr: Opnd, v0: Opnd, v1: Opnd, off0: u8, off1: u8, b64: bool, st64: bool },
    /// In-place MFMA accumulate into a loop variable: var = A x B + var (`zero`: var = A x B)
    VarMfma { var: VarId, kind: MmaKind, a: Opnd, b: Opnd, scale: Option<MmaScale>, zero: bool },
    /// Register-planning region marker (`FnBuilder::weave_region_begin/end`): the instructions lowered between a begin and its end belong to the
    /// named region (per-region pressure caps and reports, `RegMark::Cap`). Regions nest; a begin and its end sit in the same structural block.
    /// Emits no code.
    RegionMark { name: String, begin: bool },
    /// A plan unit (docs/two-weavers.md; `plan::UnitDecl::id`): no code; the instructions lowered between begin and end are tagged with the unit
    /// (`MInst::unit`). Emitted by the front-end Weaver around each spliced unit.
    UnitMark { id: u32, begin: bool },
    /// Branch-frequency hint for the `BeginIf` that follows (no code): `unlikely` = its then-branch is cold (laid out after the hot code by
    /// the `coldlayout` lowering token).
    BranchHint { unlikely: bool },
    /// LDS tile protocol marker (v1.1): from here until the next tile marker / `TileEnd`, the LDS writes and DMA issued by this wave are version `version` of slot
    /// `slot` of tile `tile`. Emits no code.
    TileProduce { tile: String, slot: Opnd, version: Opnd },
    /// ... the LDS reads issued by this wave expect version `version` of slot `slot` of tile `tile`.
    TileConsume { tile: String, slot: Opnd, version: Opnd },
    /// Ends the current tile marker scope.
    TileEnd,
    /// Contract fact: from here on `target` (a value or a loop variable) lies in [lo, hi]. For loop variables the analyzer PROVES it inductively when it can
    /// (initial value and every `set_var` stay inside) and otherwise records it as a TRUSTED assumption in the report. Lowers to nothing.
    Assume { target: Opnd, lo: Ext, hi: Ext, trusted: Option<String> },
    Let { dst: ValueId, op: Op },
    StoreU16 { base: Opnd, byte_off: u32, value: Opnd },
    StoreF32 { base: Opnd, byte_off: u32, value: Opnd },
    /// 16-byte global store of a Frag4 (`global_store_dwordx4`).
    StoreF32x4 { base: Opnd, byte_off: u32, value: Opnd },
    /// 8-byte global store of a Frag2 (`global_store_dwordx2`).
    StoreF32x2 { base: Opnd, byte_off: u32, value: Opnd },
    /// MUBUF store (`buffer_store_dword[x2|x4]`), same addressing as `Op::BufferLoad`; `value` is f32 (1), frag2 (2) or frag4 (4).
    BufferStore { rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, dwords: u8, value: Opnd },
    /// MUBUF global -> LDS DMA (`buffer_load_dword[x4] ... lds`, the analogue of `LoadGlobalLds`): the LDS destination is `M0 = lds_addr` (wave-uniform,
    /// first lane's value) + imm + 4*dwords*lane; `dwords` = 1 or 4.
    BufferLoadLds { rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, lds_addr: Opnd, imm: u32, dwords: u8 },
    /// Device-scope write-through stores (`sc1`): visible to coherent loads / atomics of other workgroups on other XCDs.
    StoreF32Wt { base: Opnd, byte_off: u32, value: Opnd },
    /// Release fence at device scope: `s_waitcnt vmcnt(0) lgkmcnt(0)` [+ `buffer_wbl2 sc1` + `s_waitcnt vmcnt(0)` when `wb`].
    FenceRelease { wb: bool },
    /// Acquire fence at device scope: `s_waitcnt vmcnt(0)` [+ `buffer_inv sc1` when `inv`]; later loads cannot move above it.
    FenceAcquire { inv: bool },
    /// System-scope cache fence (`wb`: write back L2 with `buffer_wbl2 sc0 sc1`; `inv`: invalidate caches with `buffer_inv sc0 sc1`),
    /// each followed by `s_waitcnt vmcnt(0)` so cross-GPU / SDMA engines observe the completed maintenance.
    FenceSystem { wb: bool, inv: bool },
    /// Write one dword into workgroup LDS; `addr` is a byte offset.
    StoreLdsB32 { addr: Opnd, value: Opnd },
    /// Write four dwords (16 B) into workgroup LDS.
    StoreLdsB128 { addr: Opnd, value: Opnd },
    /// Write two dwords (8 B, `ds_write_b64`; the value is a `Frag2`) into workgroup LDS.
    StoreLdsB64 { addr: Opnd, value: Opnd },
    /// `s_waitcnt lgkmcnt(count)`.
    WaitLds { count: u8 },
    /// `s_barrier`: synchronise every wave in the workgroup.
    Barrier,
    /// `s_setprio`: wave issue priority 0..3.
    SetPrio { prio: u8 },
    /// Scheduler directive (`sched_group_barrier`): see `FnBuilder::sched_group_barrier`. No instruction is emitted.
    SchedGroup { mask: u32, size: u32, sync: u32 },
    /// `s_waitcnt vmcnt(count)`: wait until at most `count` global/LDS-DMA loads are outstanding.
    WaitVm { count: u8 },
    /// gfx1250: wait until at most `count` tensor operations (TENSORcnt) of this wave are outstanding.
    WaitTensor { count: u8 },
    /// gfx1250: `s_wait_<counter>cnt count` (an explicit wait on one split counter).
    WaitCounter { counter: WaitCtr, count: u8 },
    /// gfx1250: `s_barrier_signal id` (-1 workgroup, -3 cluster, 1..16 named).
    BarrierSignal { id: i32 },
    /// Wait until every LDS WRITE (store / atomic) this wave issued before is complete, letting LDS reads issued after the last write stay in
    /// flight: the compiler computes the count (`lgkmcnt` / `DScnt` = the DS operations issued after the last write, in-order completion) after
    /// scheduling; none when no write is pending. The tile protocol takes it as the completion of the earlier writes (not of reads).
    WaitLdsWrites,
    /// gfx1250: `s_barrier_wait id`.
    BarrierWait { id: i32 },
    /// gfx1250: initialise named barrier `id` (1..=16) with `members` waves (M0 = members << 16 | id; `s_barrier_init m0`).
    BarrierInit { id: i32, members: u8 },
    /// gfx1250: join named barrier `id` (a wave is a member of at most one named barrier at a time).
    BarrierJoin { id: i32 },
    /// gfx1250: leave the joined named barrier (decrements its member count).
    BarrierLeave,
    /// gfx1250: the cluster barrier idiom: the workgroup barrier picking one wave per workgroup (`isfirst`), that wave signals the cluster
    /// barrier (-3), every wave waits on it. Needs a cluster launch (`kd` `cluster_dims` >= 2).
    ClusterBarrier,
    /// gfx1250 exact mode: `s_set_vgpr_msb imm` as the author wrote it.
    SetVgprMsb { imm: u16 },
    /// gfx1250: the wave's scheduling mode (`s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), mode`). Mode 2 (LLVM's "expert
    /// scheduling mode 2") leaves the VALU-result -> non-VALU and the vector-memory-source -> overwrite dependencies to the program: exact
    /// mode only, where the verifier then requires the author's `WaitAlu` for them (target/gfx1250/check.rs).
    SetSchedMode { mode: u8 },
    /// gfx1250: `s_wait_alu imm` (the dependency counters: va_vdst [15:12], vm_vsrc [4:2], va_sdst [11:9], va_ssrc [8], hold_cnt [7],
    /// va_vcc [1], sa_sdst [0]; all-ones fields = no wait, 0xff9f).
    WaitAlu { imm: u16 },
    /// gfx1250 TDM: `tensor_load_to_lds` with the descriptor groups g0 (4 SGPRs, `Rsrc`), g1 (8, `Sgpr8`) and the optional g2 / g3 (4 each;
    /// both or neither). `raw`: the instruction's three words as written by another assembler (exact replays; the operands still describe
    /// what it reads). Completion: TENSORcnt (`WaitTensor`).
    TensorLoadToLds { g0: Opnd, g1: Opnd, g2: Option<Opnd>, g3: Option<Opnd>, cpol: TdmCpol, raw: Option<[u32; 3]> },
    /// Exact mode only: one instruction emitted verbatim that defines no value (see `Op::Raw`); `reads` for the analyses.
    Raw { text: String, reads: Vec<Opnd> },
    /// Exact mode only: the code from here on is the author's basic block `key` (its position in the author's layout). The exact
    /// emission lays the blocks out in key order, whatever the structure's own order (a block boundary, no instruction).
    LayoutKey { key: u32 },
    /// gfx1250 wave-control instructions with no effect on the program's values or memory (`SysOp`): the version marker, a mode-register
    /// write, the idle wait, instruction / data prefetches. `reads`: the registers the instruction reads (prefetch addresses).
    Sys { op: SysOp, imm: u32, imm2: u32, reads: Vec<Opnd> },
    /// gfx1250 `global_load_async_to_lds_b128 lds, vaddr, off offset:imm`: each lane copies 16 bytes from the 64-bit address `vaddr` (+imm)
    /// to LDS byte `lds` (+imm), asynchronously (ASYNCcnt: `WaitCounter { Async }` completes it).
    LoadAsyncLds { lds: Opnd, vaddr: Opnd, imm: u32 },
    /// gfx1250 `global_store_async_from_lds_b128 vaddr, lds, off offset:imm`: each lane copies 16 bytes from LDS byte `lds` (+imm) to the 64-bit
    /// address `vaddr` (+imm), asynchronously (ASYNCcnt: `WaitCounter { Async }` completes it).
    StoreAsyncLds { lds: Opnd, vaddr: Opnd, imm: u32 },
    /// wave32: EXEC = the lane mask `mask` (an I1 compare result held as a lane mask, e.g. in VCC) - `s_mov_b32 exec_lo, <mask>`
    ExecFromMask { mask: Opnd },
    /// wave32: EXEC = `cond` (a uniform I1 in SCC) ? `a` : `b` - `s_cselect_b32 exec_lo, a, b`
    ExecSelect { cond: Opnd, a: Opnd, b: Opnd },
    /// Exact mode only: the next statement's single instruction is emitted as these words (the author's encoding: its operands and
    /// semantics are the statement's; only fields an assembler fills differently, such as an unused source, may differ from our encoding)
    AuthorWords { words: Vec<u32> },
    /// Exact mode only: when `cond` holds, continue at the block of `LayoutKey { key }`. The target is FORWARD and in the same structured
    /// region (the same arm of the same `if`, the same loop body, or the top level): the blocks of a region with gotos form a DAG; loops
    /// stay structured (no goto into, out of, or around a loop's back edge). `verify` enforces both.
    GotoIf { cond: Opnd, key: u32 },
    /// Exact mode only: continue at the block of `LayoutKey { key }` (forward, same region; see `GotoIf`). The code after it up to the
    /// next `LayoutKey` is reached only through a goto.
    Goto { key: u32 },
    /// gfx1250 TDM: `tensor_store_from_lds` (operands as `TensorLoadToLds`).
    TensorStoreFromLds { g0: Opnd, g1: Opnd, g2: Option<Opnd>, g3: Option<Opnd>, cpol: TdmCpol, raw: Option<[u32; 3]> },
    /// Global -> LDS DMA load (`global_load_lds_dwordx4` or `_dword`): lane i of the wave writes its 16 (4) bytes at
    /// `lds_addr + 16 i` (`+ 4 i`), `lds_addr` being wave-uniform; completion is tracked by `vmcnt` only.
    LoadGlobalLds { base: Opnd, lds_addr: Opnd, byte_off: i32, dwords: u8 },
    SetVar { var: VarId, value: Opnd },
    /// Multiply all sixteen dwords of a `Frag16` loop variable by an f32 scalar, in place.
    VarScaleF32 { var: VarId, scalar: Opnd },
    /// Multiply all sixteen dwords of a Frag16 loop variable by the (duplicated) scalar held in a Frag2, in place, with _pk_mul_f32.
    VarScalePk { var: VarId, pair: Opnd },
    /// Add the (duplicated) scalar held in a `Frag2` to all sixteen dwords of a `Frag16` loop variable, in place (`v_pk_add_f32`).
    VarAddPk { var: VarId, pair: Opnd },
    /// `var = mfma_f32_32x32x8_f16(a, b)` with a zero accumulator (a, b are `Frag2`).
    VarMfmaF16Z { var: VarId, a: Opnd, b: Opnd },
    /// Multiply one dword of a `Frag16` loop variable by an f32 scalar, in place.
    VarScaleLane { var: VarId, index: u8, scalar: Opnd },
    /// `var.lane[index] = value` (a 32-bit value into one dword of a fragment variable; the lowering writes the producer straight into that
    /// dword when the value has no other use).
    VarSetLane { var: VarId, index: u8, value: Opnd },
    /// `var = scaled_mfma_32x32x64_fp8(a, b, var)`: accumulate into a loop variable in place.
    /// `opsel`: E8M0 byte select of the scale dwords (bits 0..1 = byte of `scale_a`, bits 4..5 = byte of `scale_b`; 0 = byte 0), as `VarMfmaScale16`.
    VarMfmaScale { var: VarId, a: Opnd, b: Opnd, scale_a: Opnd, scale_b: Opnd, opsel: u8 },
    /// `var = a x b + c` (c a Frag16 VALUE, not the variable itself: the accumulator input and the destination are different registers)
    VarMfmaScaleC { var: VarId, a: Opnd, b: Opnd, c: Opnd, scale_a: Opnd, scale_b: Opnd },
    /// UNSCALED fp8 MFMA (`v_mfma_f32_32x32x64_f8f6f4`) into a loop variable: in place `var += a x b`
    VarMfmaFp8 { var: VarId, a: Opnd, b: Opnd },
    /// ... with a zero accumulator (`var = a x b`)
    VarMfmaFp8Z { var: VarId, a: Opnd, b: Opnd },
    /// ... with a separate accumulator input (`var = a x b + c`, c a Frag16 value, dst != c)
    VarMfmaFp8C { var: VarId, a: Opnd, b: Opnd, c: Opnd },
    /// `var += smfmac_16x16x128_fp8(a, b, idx)`: sparse-A MFMA accumulating into a `Frag4` loop variable in place.
    VarSmfmac { var: VarId, a: Opnd, b: Opnd, idx: Opnd },
    /// `var += v_mfma_scale_f32_16x16x128_f8f6f4(a, b; scale_a, scale_b)` in place on a `Frag4` loop variable (E4M3 operands, 8 dwords each).
    /// `opsel` selects the E8M0 byte of each scale dword: bits 0..1 = byte of `scale_a`, bits 4..5 = byte of `scale_b` (`op_sel` / `op_sel_hi`).
    VarMfmaScale16 { var: VarId, a: Opnd, b: Opnd, scale_a: Opnd, scale_b: Opnd, opsel: u8 },
    /// A safe-asm sequence updating the loop variable `var` in place through its in/out port (the first input port, `Seq::inout`);
    /// ``inputs`` bind to the remaining input ports in order.
    VarAsm { var: VarId, block: std::sync::Arc<amdgpu_safeasm::AsmBlock>, inputs: Vec<Opnd> },
    /// A safe-asm sequence updating SEVERAL loop variables in place: the i-th in/out port (declaration order) is bound to `vars[i]`.
    VarAsmN { vars: Vec<VarId>, block: std::sync::Arc<amdgpu_safeasm::AsmBlock>, inputs: Vec<Opnd> },
    BeginLoop { vars: Vec<VarId>, init: Vec<Opnd> },
    BreakIf { cond: Opnd },
    EndLoop,
    BeginIf { cond: Opnd },
    Else,
    EndIf,
    /// Exact mode (docs/exact-mode.md): `s_nop count` placed by the author (count + 1 wait states). Never merged or moved.
    SNop { count: u8 },
    /// Exact mode: `s_mov_b32 m0, value` placed by the author; the LDS-DMAs of an exact kernel use the current M0 and never write it.
    SetM0 { value: Opnd },
    /// Exact mode: `s_mov_b64 s[sgpr:sgpr+1], exec` (the author saves the full EXEC mask; EXEC stays full in an exact kernel).
    ExecSave { sgpr: u32 },
    /// Exact mode: `s_waitcnt vmcnt(vm) lgkmcnt(lgkm)` (the combined form).
    WaitCnt { vm: u8, lgkm: u8 },
    /// Exact mode: `s_mov_b64 exec, -1`.
    ExecAll,
    /// Exact mode: `s_mov_b64 exec, <mask>` with the mask the author wrote: an inline constant (-16..64, sign-extended to 64 bits) or a
    /// 32-bit literal (zero-extended: 0xffffffff = lanes 0-31). Other masks are not encodable (an IR error).
    ExecSet { mask: u64 },
    /// Exact mode: `s_mov_b64 exec, s[sgpr:sgpr+1]` (restores a mask saved by `ExecSave` of the same pair, unchanged in between).
    ExecRestore { sgpr: u32 },
    /// Exact mode, NON-DISPATCHED kernels only: the next statement's instruction may read a load result the lgkm / vm counter does not
    /// guarantee complete (a vendor timing reliance, docs/exact-mode.md section 5.2). Counted in the certificate (GV-TRUST-TIMING); rejected
    /// in every dispatch-reachable kernel; a waiver that waives nothing is an error.
    TrustWait { reason: String },
    /// Exact mode (gfx1250), NON-DISPATCHED kernels only: the next statement's instruction is exempt from the gfx1250 software-hazard check
    /// (a vendor reliance the public rules do not grant, e.g. no `v_nop` between a TRANS and its VALU reader). Counted in the certificate
    /// (GV-TRUST-HAZARD); a waiver that waives nothing is an error.
    TrustHazard { reason: String },
    /// Exact mode: the next statement's VALU instruction(s) use the VOP3 (`_e64`) encoding even where the VOP2 / VOPC one would encode
    /// (the author's encoding).
    EncodeE64,
    // ---- E5: exact branch forms (docs/exact-mode.md section 5; owner kernel-opt). Layout and scope only: no instruction of their own. ----
    /// The then-branch of the NEXT `BeginIf` is laid out out of line, at the `LayoutAnchor` named `anchor`: its blocks move there, the branch
    /// into it is the taken edge of the condition, and its end jumps to the if's join (a cold path that jumps back, or a loop exit body whose
    /// `break` leaves the loop). The structure (and so every analysis) is that of the plain `if`.
    BranchPlace { anchor: String },
    /// Where the out-of-line branches placed at `name` are laid out (their blocks follow the code before this point, in statement order).
    LayoutAnchor { name: String },
    /// Variables without a loop: declared and initialised like loop variables (`init`), visible to the rest of the enclosing structural
    /// block and to nested ones; written with `set_var`. Merge points of `if` / exits carry them without copies.
    DeclareVars { vars: Vec<VarId>, init: Vec<Opnd> },
}

#[derive(Clone, Debug)]
pub struct Arg {
    pub name: String,
    pub ty: DType,
    pub kernarg_offset: u32,
    pub size: u32,
}

pub const SCHED_ALU: u32 = 0x1;
pub const SCHED_VALU: u32 = 0x2;
pub const SCHED_SALU: u32 = 0x4;
pub const SCHED_MFMA: u32 = 0x8;
pub const SCHED_VMEM: u32 = 0x10;
pub const SCHED_VMEM_READ: u32 = 0x20;
pub const SCHED_VMEM_WRITE: u32 = 0x40;
pub const SCHED_DS: u32 = 0x80;
pub const SCHED_DS_READ: u32 = 0x100;
pub const SCHED_DS_WRITE: u32 = 0x200;
pub const SCHED_TRANS: u32 = 0x400;

/// What an AGPR request applies to (see FnBuilder::pin_agpr / FnBuilder::agpr).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgprTarget {
    Var(VarId),
    Val(ValueId),
}

/// One request to keep a loop variable / value in the accumulation-register file (gfx90a+/gfx950), optionally at an exact AGPR index
/// (the analogue of clang's mdgpu_pin_agpr).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgprMark {
    pub target: AgprTarget,
    pub pin: Option<u32>,
}

/// A value or a loop variable, as the target of a register-planning annotation (`RegMark`). Tuples are planned as a whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegRef {
    Val(ValueId),
    Var(VarId),
}

/// Register-planning annotations (the weaver's step 3, docs/weaver-regs.md): emitted by the kernel / weaver, honoured by the register allocator
/// and checked after allocation. An empty plan changes nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegMark {
    /// HARD: the tuple of `r` sits at arch VGPR `base` (aligned to its width).
    PinV { r: RegRef, base: u32 },
    /// HARD (exact mode): the value / variable sits at SGPR `base` (a tuple from there on).
    PinS { r: RegRef, base: u32 },
    /// HINT: place the later-defined members in the registers of an earlier one when their lifetimes are disjoint (reported when not honoured).
    Share(Vec<RegRef>),
    /// HARD: the members never use the same physical registers, even with disjoint lifetimes.
    Separate(Vec<RegRef>),
    /// HARD: at every instruction of region `region` (a weave region or a stage, nested regions included) the allocated arch-VGPR footprint
    /// (highest live physical VGPR + 1) is at most `vgprs`, and the AGPR footprint at most `agprs` when given.
    Cap { region: String, vgprs: Option<u32>, agprs: Option<u32> },
    /// The `bufs.len()` register buffers of one fragment (double / triple buffering): pairwise separate, placement reported.
    Ring { name: String, bufs: Vec<RegRef> },
    /// HARD (gfx1250): the tuple of `r` sits in VGPR group (256-register window) `group` = v[256 g .. 256 g + 255] - a loop-carried
    /// fragment set kept in its own window has a reuse distance of a whole sub-step (the vendor's A0 / A1 / B0 / B1 windows) and its
    /// instructions keep their `s_set_vgpr_msb` field. Honoured by the allocator (an error when it cannot be), checked after allocation.
    Window { r: RegRef, group: u8 },
}

/// A node of the structured kernel body (region IR): straight-line statements and nested regions. Loops, ifs and tile / buffer
/// protocol regions are trees, so a begin without its end (or an end without its begin) cannot be represented.
#[derive(Clone, Debug)]
pub enum Node {
    /// a straight-line statement (never a structure marker)
    S(Stmt),
    /// `begin_loop(vars = init) ... end_loop` (do-while; `Stmt::BreakIf` inside the body leaves it)
    Loop { vars: Vec<VarId>, init: Vec<Opnd>, body: Vec<Node> },
    /// wave-level `if cond { then } else { els }` (`els = None`: no else branch)
    If { cond: Opnd, then: Vec<Node>, els: Option<Vec<Node>> },
    /// tile / buffer protocol region: `tile_produce` / `tile_consume` (and `buf_produce` / `buf_consume`) ... `tile_end`
    Region { kind: RegionKind, tile: String, slot: Opnd, version: Opnd, body: Vec<Node> },
    /// a pipeline stage with its boundary contract (`stage_begin` ... `stage_end`): checked at the edge, transparent to lowering / scheduling
    Stage { name: String, contract: Box<StageContract>, body: Vec<Node> },
}

/// Kind of a protocol region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    Produce,
    Consume,
}

fn flatten_into(nodes: &[Node], out: &mut Vec<Stmt>) {
    for n in nodes {
        match n {
            Node::S(s) => out.push(s.clone()),
            Node::Loop { vars, init, body } => {
                out.push(Stmt::BeginLoop { vars: vars.clone(), init: init.clone() });
                flatten_into(body, out);
                out.push(Stmt::EndLoop);
            }
            Node::If { cond, then, els } => {
                out.push(Stmt::BeginIf { cond: *cond });
                flatten_into(then, out);
                if let Some(e) = els {
                    out.push(Stmt::Else);
                    flatten_into(e, out);
                }
                out.push(Stmt::EndIf);
            }
            Node::Region { kind, tile, slot, version, body } => {
                out.push(match kind {
                    RegionKind::Produce => Stmt::TileProduce { tile: tile.clone(), slot: *slot, version: *version },
                    RegionKind::Consume => Stmt::TileConsume { tile: tile.clone(), slot: *slot, version: *version },
                });
                flatten_into(body, out);
                out.push(Stmt::TileEnd);
            }
            Node::Stage { name, contract, body } => {
                out.push(Stmt::StageBegin { name: name.clone(), contract: contract.clone() });
                flatten_into(body, out);
                out.push(Stmt::StageEnd);
            }
        }
    }
}

/// Builder / parser frame of an open region.
#[derive(Clone, Debug)]
enum Frame {
    Loop { vars: Vec<VarId>, init: Vec<Opnd>, body: Vec<Node> },
    If { cond: Opnd, then: Vec<Node>, els: Option<Vec<Node>> },
    Region { kind: RegionKind, tile: String, slot: Opnd, version: Opnd, body: Vec<Node> },
    Stage { name: String, contract: Box<StageContract>, body: Vec<Node> },
}

impl Frame {
    fn name(&self) -> &'static str {
        match self {
            Frame::Loop { .. } => "loop",
            Frame::If { .. } => "if",
            Frame::Region { .. } => "tile region",
            Frame::Stage { .. } => "stage",
        }
    }
    fn nodes(&mut self) -> &mut Vec<Node> {
        match self {
            Frame::Loop { body, .. } | Frame::Region { body, .. } | Frame::Stage { body, .. } => body,
            Frame::If { then, els, .. } => els.as_mut().unwrap_or(then),
        }
    }
    fn close(self) -> Node {
        match self {
            Frame::Loop { vars, init, body } => Node::Loop { vars, init, body },
            Frame::If { cond, then, els } => Node::If { cond, then, els },
            Frame::Region { kind, tile, slot, version, body } => Node::Region { kind, tile, slot, version, body },
            Frame::Stage { name, contract, body } => Node::Stage { name, contract, body },
        }
    }
}

/// Does the node contain a tile region?
fn contains_region(n: &Node) -> bool {
    match n {
        Node::S(_) => false,
        Node::Region { .. } => true,
        Node::Loop { body, .. } | Node::Stage { body, .. } => body.iter().any(contains_region),
        Node::If { then, els, .. } => then.iter().any(contains_region) || els.iter().flatten().any(contains_region),
    }
}

/// Region-tree construction shared by the builder and `Function::parse_flat`.
#[derive(Clone, Debug, Default)]
struct TreeBuilder {
    root: Vec<Node>,
    open: Vec<Frame>,
    /// statements of the flat view emitted so far (markers included)
    count: usize,
    /// `Stmt::Barrier`s emitted so far (program order: a stage's `barrier_phase`)
    barriers: u32,
}

impl TreeBuilder {
    fn cur(&mut self) -> &mut Vec<Node> {
        match self.open.last_mut() {
            Some(f) => f.nodes(),
            None => &mut self.root,
        }
    }
    /// Appends one flat statement: a marker opens / switches / closes a region, anything else is a leaf.
    fn push(&mut self, st: Stmt) -> Result<(), String> {
        self.count += 1;
        if matches!(st, Stmt::Barrier) {
            self.barriers += 1;
        }
        match st {
            Stmt::BeginLoop { vars, init } => self.open.push(Frame::Loop { vars, init, body: Vec::new() }),
            Stmt::BeginIf { cond } => self.open.push(Frame::If { cond, then: Vec::new(), els: None }),
            Stmt::TileProduce { tile, slot, version } => {
                if self.open.iter().any(|f| matches!(f, Frame::Region { .. })) {
                    return Err(format!("tile_produce({tile}) inside an open tile region (close it with tile_end first)"));
                }
                self.open.push(Frame::Region { kind: RegionKind::Produce, tile, slot, version, body: Vec::new() })
            }
            Stmt::TileConsume { tile, slot, version } => {
                if self.open.iter().any(|f| matches!(f, Frame::Region { .. })) {
                    return Err(format!("tile_consume({tile}) inside an open tile region (close it with tile_end first)"));
                }
                self.open.push(Frame::Region { kind: RegionKind::Consume, tile, slot, version, body: Vec::new() })
            }
            Stmt::Else => match self.open.last_mut() {
                Some(Frame::If { els, .. }) if els.is_none() => *els = Some(Vec::new()),
                Some(Frame::If { .. }) => return Err("second else in one if".into()),
                other => return Err(format!("else without an open if (innermost open region: {})", other.map_or("none", |f| f.name()))),
            },
            Stmt::EndLoop => self.close(|f| matches!(f, Frame::Loop { .. }), "end_loop")?,
            Stmt::EndIf => self.close(|f| matches!(f, Frame::If { .. }), "end_if")?,
            Stmt::TileEnd => self.close(|f| matches!(f, Frame::Region { .. }), "tile_end")?,
            Stmt::StageBegin { name, contract } => {
                if self.open.iter().any(|f| matches!(f, Frame::Region { .. })) {
                    return Err(format!("stage {name} inside an open tile region (close it with tile_end first)"));
                }
                self.open.push(Frame::Stage { name, contract, body: Vec::new() })
            }
            Stmt::StageEnd => self.close(|f| matches!(f, Frame::Stage { .. }), "stage_end")?,
            other => self.cur().push(Node::S(other)),
        }
        Ok(())
    }
    fn close(&mut self, is: impl Fn(&Frame) -> bool, what: &str) -> Result<(), String> {
        match self.open.last() {
            Some(f) if is(f) => {
                let n = self.open.pop().unwrap().close();
                self.cur().push(n);
                Ok(())
            }
            other => Err(format!("{what} without its opening statement (innermost open region: {})", other.map_or("none", |f| f.name()))),
        }
    }
    fn finish(self) -> Result<Vec<Node>, String> {
        if let Some(f) = self.open.last() {
            return Err(format!("{} open regions at the end of the kernel (innermost: {})", self.open.len(), f.name()));
        }
        Ok(self.root)
    }
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub args: Vec<Arg>,
    pub kernarg_size: u32,
    pub workgroup_size: u32,
    /// Bytes of workgroup LDS this kernel declares.
    pub lds_bytes: u32,
    pub contract: Contract,
    /// the structured body (region IR, canonical)
    body: Vec<Node>,
    /// its linearization with structure markers (derived from `body`; what the passes iterate)
    flat: Vec<Stmt>,
    pub var_tys: Vec<DType>,
    pub value_tys: Vec<DType>,
    /// AGPR placement requests (empty for every existing kernel).
    pub agpr: Vec<AgprMark>,
    /// Where each value was created: the Rust source location of the builder call (`#[track_caller]`), indexed by `ValueId`. A side table
    /// for diagnostics only - not part of the IR (no equality, codec or printing; `Debug` prints nothing).
    pub src_locs: SrcLocs,
    /// Explicit compile policy (lowering options + scheduler preset). `None` = the compiler derives it from the kernel name (the historical behaviour,
    /// which every existing kernel keeps); kernels written on the tile library set it so their policy does not depend on their name.
    pub compile_profile: Option<CompileProfile>,
    /// Extra lowering option tokens for this kernel (the AMDC_LOWER_OPTS vocabulary, e.g. lgkmn), on top of its profile - so nothing is name-keyed.
    pub lower_opts: Vec<String>,
    /// Scheduler option tokens (the AMDC_SCHED_OPTS vocabulary: rewait,ldshoist,xbar,hoist=N,limit=N,...); Some turns the scheduler on for this kernel (unless AMDC_SCHED=0).
    pub sched_opts: Option<String>,
    /// Register-planning annotations ([`RegMark`]); empty for every kernel that does not plan its registers.
    pub reg_plan: Vec<RegMark>,
    /// Scheduler strategies of weave regions, keyed by region NAME (the labels of `weave_region_begin` / the Weaver / stage names): `declare_region(name, authored, tokens)`. A region without a
    /// declaration inherits its enclosing region's strategy (the kernel default at the top). Empty for every kernel that does not ask for per-region strategies (nothing changes then).
    pub regions: Vec<RegionDecl>,
    /// The kernel plan of the front-end Weaver (docs/two-weavers.md): constraints and hints for the back end. None for every kernel without one
    /// (nothing changes then).
    pub plan: Option<plan::KernelPlan>,
    /// Compile-time hint: the first rung of the retry ladders (`amdgpu_codegen::pass::OUTER_LADDER` x the inner ladder) that this kernel compiles at, so a compile can skip the rungs known to run out of registers
    /// (docs/compile-time.md). Output-neutral by construction (the skipped rungs fail) and checked by `crates/amdgpu-kernels/tests/ladder_hints.rs`; None for every kernel without an entry, cleared by specialization.
    pub ladder_hint: Option<(u8, u8)>,
    /// Output-neutral gfx1250 kernarg-preload hint (`Some(0)` skips the `PRELOAD > 0` attempt when it runs out of SGPRs); cleared by specialization.
    pub preload_hint: Option<u32>,
    /// Exact authored mode (docs/exact-mode.md): the instruction order, every register, the wait states and waits are the author's; the
    /// back end only verifies. false for every kernel that does not ask for it.
    pub exact: bool,
    /// Exact mode: the author's FP mode in the kernel descriptor (f32 denorm mode, f16/f64 denorm mode, IEEE mode); None = the defaults
    /// (denormals kept, IEEE off).
    pub fp_mode: Option<(u8, u8, bool)>,
    /// gfx1250 exact mode: kernel-descriptor directives as the author's descriptor has them (`.amdhsa_<name> <value>`, e.g.
    /// `("user_sgpr_kernarg_preload_length", 20)`), replacing the emitter's value of the same directive. Empty for every other kernel.
    pub kd: Vec<(String, i64)>,
}

/// Builder call sites of the values of a function (see `Function::src_locs`).
#[derive(Clone, Default)]
pub struct SrcLocs(pub Vec<Option<&'static std::panic::Location<'static>>>);

impl std::fmt::Debug for SrcLocs {
    fn fmt(&self, _f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl Function {
    /// The declared compile policy (`CompileProfile::policy`; the default policy without a profile).
    pub fn compile_policy(&self) -> CompilePolicy {
        self.compile_profile.map_or(DEFAULT_POLICY, |p| p.policy())
    }

    /// `file:line:col` of the builder call that created value `v`.
    pub fn value_loc(&self, v: ValueId) -> Option<String> {
        self.src_locs.0.get(v as usize).copied().flatten().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
    }
    /// The source location of statement `idx` of `stmts()`: its own value's creation site for a `Let` (exact), else the nearest preceding
    /// `Let`'s (approximate). Returns (location, exact).
    pub fn stmt_loc(&self, idx: usize) -> Option<(String, bool)> {
        let st = self.stmts();
        if let Some(Stmt::Let { dst, .. }) = st.get(idx) {
            if let Some(l) = self.value_loc(*dst) {
                return Some((l, true));
            }
        }
        (0..idx.min(st.len())).rev().find_map(|k| match &st[k] {
            Stmt::Let { dst, .. } => self.value_loc(*dst).map(|l| (l, false)),
            _ => None,
        })
    }
    /// The innermost weave region (`RegionMark`) enclosing statement `idx`.
    pub fn region_of(&self, idx: usize) -> Option<String> {
        let mut stack: Vec<String> = Vec::new();
        for (k, s) in self.stmts().iter().enumerate() {
            if k >= idx {
                break;
            }
            if let Stmt::RegionMark { name, begin } = s {
                if *begin {
                    stack.push(name.clone());
                } else {
                    stack.pop();
                }
            }
        }
        stack.pop()
    }
}

/// A weave region's scheduler strategy (declared on the function by region name; see `Function::regions`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionDecl {
    pub name: String,
    /// The order the weaver emitted is authoritative: `rewait` + the order-preserving post-passes only (no list scheduling / slotfill / ldshoist inside the region).
    pub authored: bool,
    /// Scheduler option tokens applied to the region's instructions on top of the kernel's options.
    pub tokens: String,
}

/// Compile policy of a kernel (see `amdgpu-codegen/src/lib.rs`): which lowering options and which scheduler preset it gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompileProfile {
    /// The policy of `fmha_fwd_hd128_mxfp8_vs128` (scalarize/retarget2/imm/sgpr/zeroinit lowering, full reordering list scheduler).
    Vs128,
    /// The policy of `fmha_fwd_hd128_mxfp8_t128` (as Vs128 + addrfold; scheduler: ALU across the barrier, VGPR pressure limit 248).
    T128,
    /// The policy of `fmha_fwd_hd128_mxfp8_kvsplit` (same as Vs128).
    KvSplit,
    /// The policy of the KV-split combine kernels (FMHA zeroinit lowering, no scheduler preset).
    Combine,
    /// The MXFP8 GEMM kernels (mdgpu-kernels::gemm_mxfp8): lowering dce,cmpfold,lgkmn,zeroinit, scheduler = the scoreboard wait pass (partial mcnt/lgkmcnt,
    /// including across the loop back edge) + ds_read hoisting, no instruction reordering. Kernel-specific additions go through Function::lower_opts / Function::sched_opts.
    Gemm,
    /// No FMHA-specific policy (plain lowering, scheduler only when requested by the environment).
    Default,
}

/// How a policy's lowering tokens combine with the lowering options already in effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerBase {
    /// on top of the options in effect (the default `dce,cmpfold`, or a caller's `lower::with_opts` override)
    Inherit,
    /// exactly these tokens (plus the retry ladder's and the kernel's own `lower_opts`)
    Replace,
}

/// The scheduler preset a policy selects (the kernel's `sched_opts` tokens are applied on top).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedPreset {
    /// no preset: the scheduler runs only for `sched_opts`, declared regions or the environment
    None,
    /// scoreboard (partial) waits + ds_read hoisting, no instruction reordering (docs/scheduling.md; measured best on the GEMM)
    Gemm,
    /// ALU may cross the single barrier per tile, VGPR pressure limit 248 (measured 489 -> 505 TFLOP/s on B1H8S2048; limit 246 / 248 only)
    T128,
}

/// The declared compile policy of a kernel: the data the compiler's pipeline reads (it no longer looks at kernel names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilePolicy {
    pub lower_base: LowerBase,
    pub lower: &'static [&'static str],
    /// M0 reuse for LDS-DMA loads (sched::m0::reuse)
    pub m0_reuse: bool,
    pub sched_preset: SchedPreset,
}

/// The vendor-structure FMHA lowering: `scalarize` (wave-uniform integer chains in SGPRs) for the register savings the svscale / 3-slot swizzled ring
/// need; measured on vs128 (15/15, 301.9-304.0 vs 280.6 TFLOP/s): retarget2 (cvt results written straight into the MFMA fragment lanes), imm and sgpr
/// cut ~230 copies/VALU and free 12 VGPRs; addrfold and shl are slower and stay off (docs/archive/status.md rounds 47-50).
const VS_LOWER: &[&str] = &["dce", "cmpfold", "scalarize", "retarget2", "imm", "sgpr", "zeroinit"];

impl CompileProfile {
    /// The policy table.
    pub const fn policy(self) -> CompilePolicy {
        match self {
            CompileProfile::Vs128 | CompileProfile::KvSplit => CompilePolicy { lower_base: LowerBase::Replace, lower: VS_LOWER, m0_reuse: false, sched_preset: SchedPreset::None },
            // `_t128` (4-wave blocks, one wave per SIMD): addrfold frees the DMA address temporaries so the full scheduler fits (416 -> 494 TFLOP/s)
            CompileProfile::T128 => CompilePolicy {
                lower_base: LowerBase::Replace,
                lower: &["dce", "cmpfold", "scalarize", "retarget2", "imm", "sgpr", "zeroinit", "addrfold"],
                m0_reuse: false,
                sched_preset: SchedPreset::T128,
            },
            // the FMHA kernels zero their accumulators in place (bit-exact on all 15 shapes, -160 v_mov on _t, docs/archive/status.md)
            CompileProfile::Combine => CompilePolicy { lower_base: LowerBase::Inherit, lower: &["zeroinit"], m0_reuse: false, sched_preset: SchedPreset::None },
            // partial lgkmcnt waits keep the prefetched fragment reads in flight (`lgkmn`); scalarize / scalarize2 / waveuni: the wave-uniform DMA address
            // chains (tile origins with clamps/selects, slot bases, M0, soffsets) in SALU; kabatch (kernarg loads batched into s_load_dwordx4) and imm
            // (inline constants / literals as VALU operands instead of v_mov materialisations); M0 reuse for the LDS-DMA loads
            CompileProfile::Gemm => CompilePolicy {
                lower_base: LowerBase::Replace,
                lower: &["dce", "cmpfold", "lgkmn", "zeroinit", "scalarize", "scalarize2", "waveuni", "edgepad", "kabatch", "imm"],
                m0_reuse: true,
                sched_preset: SchedPreset::Gemm,
            },
            CompileProfile::Default => DEFAULT_POLICY,
        }
    }
}

/// The policy of a kernel without a declared profile.
pub const DEFAULT_POLICY: CompilePolicy = CompilePolicy { lower_base: LowerBase::Inherit, lower: &[], m0_reuse: false, sched_preset: SchedPreset::None };

impl Function {
    /// The structured body (region IR).
    pub fn body(&self) -> &[Node] {
        &self.body
    }
    /// The body linearized with structure markers (`BeginLoop .. EndLoop`, `BeginIf .. Else .. EndIf`, `TileProduce/TileConsume .. TileEnd`); always
    /// balanced because it is derived from the tree.
    pub fn stmts(&self) -> &[Stmt] {
        &self.flat
    }
    /// A function from all of its parts (the IR text parser, `ir_text::parse`); the linear view is derived from `body`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        name: String,
        args: Vec<Arg>,
        kernarg_size: u32,
        workgroup_size: u32,
        lds_bytes: u32,
        contract: Contract,
        body: Vec<Node>,
        var_tys: Vec<DType>,
        value_tys: Vec<DType>,
        agpr: Vec<AgprMark>,
        compile_profile: Option<CompileProfile>,
        lower_opts: Vec<String>,
        sched_opts: Option<String>,
        reg_plan: Vec<RegMark>,
        regions: Vec<RegionDecl>,
    ) -> Function {
        let mut f = Function { name, args, kernarg_size, workgroup_size, lds_bytes, contract, body: Vec::new(), flat: Vec::new(), var_tys, value_tys, agpr, src_locs: SrcLocs::default(), compile_profile, lower_opts, sched_opts, reg_plan, regions, plan: None, ladder_hint: None, preload_hint: None, exact: false, fp_mode: None, kd: Vec::new() };
        f.set_body(body);
        f
    }

    /// Replaces the body.
    pub fn set_body(&mut self, body: Vec<Node>) {
        let mut flat = Vec::new();
        flatten_into(&body, &mut flat);
        self.body = body;
        self.flat = flat;
    }
    /// Builds the region tree of a flat statement sequence (fails on an unbalanced sequence).
    pub fn parse_flat(stmts: Vec<Stmt>) -> Result<Vec<Node>, String> {
        let mut tb = TreeBuilder::default();
        for (i, s) in stmts.into_iter().enumerate() {
            tb.push(s).map_err(|e| format!("stmt {i}: {e}"))?;
        }
        tb.finish()
    }
    /// Replaces the body by the tree of a flat statement sequence; panics if it is unbalanced.
    pub fn set_stmts(&mut self, stmts: Vec<Stmt>) {
        let body = Function::parse_flat(stmts).unwrap_or_else(|e| panic!("set_stmts: {e}"));
        self.set_body(body);
    }
    /// Edits the linearized body (tests: fault injection) and rebuilds the tree; panics if the edit unbalances it.
    pub fn edit_stmts(&mut self, edit: impl FnOnce(&mut Vec<Stmt>)) {
        let mut flat = self.flat.clone();
        edit(&mut flat);
        let body = Function::parse_flat(flat).unwrap_or_else(|e| panic!("edit_stmts: {e}"));
        self.set_body(body);
    }
    pub fn value_ty(&self, v: ValueId) -> Option<DType> {
        self.value_tys.get(v as usize).copied()
    }

    pub fn var_ty(&self, v: VarId) -> Option<DType> {
        self.var_tys.get(v.0 as usize).copied()
    }

}

/// Builder that allocates ids and keeps the statement stream balanced.
pub struct FnBuilder {
    pub f: Function,
    /// the region tree under construction (open loops / ifs / tile regions)
    tree: TreeBuilder,
    /// constants materialised by the expression layer (`expr.rs`), keyed by (is_float, bits): reused by later `bind`s in the same or an inner scope, cleared when a scope closes
    pub(crate) expr_consts: std::collections::HashMap<(bool, u32), ValueId>,
    /// capture mode (`capture_begin`): the region trees the open captures replaced (innermost last)
    captures: Vec<TreeBuilder>,
    /// register views of loop variables: a value defined by a lane / slice / bitcast of a variable (transitively) lowers to an alias of the
    /// variable's registers (no instruction), so every user of the value reads the variable at the user's position (`facts`)
    views: std::collections::HashMap<ValueId, Vec<VarId>>,
}

/// Handle of an open capture (`FnBuilder::capture_begin`); closed by `capture_end` in LIFO order.
#[derive(Debug, PartialEq, Eq)]
#[must_use]
pub struct CaptureId(usize);

impl FnBuilder {
    #[track_caller]
    pub fn new(name: &str, workgroup_size: u32) -> Self {
        FnBuilder {
            f: Function {
                name: name.to_string(),
                args: Vec::new(),
                kernarg_size: 0,
                workgroup_size,
                lds_bytes: 0,
                contract: Contract::default(),
                body: Vec::new(),
                flat: Vec::new(),
                var_tys: Vec::new(),
                value_tys: Vec::new(),
            agpr: Vec::new(),
                src_locs: SrcLocs::default(),
                compile_profile: None,
            lower_opts: Vec::new(),
            sched_opts: None,
            regions: Vec::new(),
            reg_plan: Vec::new(),
            plan: None,
            ladder_hint: None,
            preload_hint: None,
            exact: false,
            fp_mode: None,
            kd: Vec::new(),
            },
            expr_consts: Default::default(),
            captures: Vec::new(),
            views: Default::default(),
            tree: TreeBuilder::default(),
        }
    }

    /// Sets the explicit compile policy (see [`CompileProfile`]); without it the compiler keeps deriving the policy from the kernel name.
    #[track_caller]
    pub fn compile_profile(&mut self, p: CompileProfile) {
        self.f.compile_profile = Some(p);
    }

    /// Extra lowering option tokens for this kernel (see Function::lower_opts).
    #[track_caller]
    pub fn lower_opts(&mut self, opts: &[&str]) {
        self.f.lower_opts.extend(opts.iter().map(|s| s.to_string()));
    }

    /// Declares the scheduler strategy of the weave region named `name` (the label of `weave_region_begin` / `Weaver::phase`; a stage name works too): `authored` = the emitted order is
    /// authoritative (no list scheduling / slotfill / ldshoist inside; waits are recomputed and the order-preserving post-passes still apply), `tokens` = scheduler option tokens (the
    /// `AMDC_SCHED_OPTS` vocabulary) applied to the region's instructions only. Undeclared regions inherit the strategy of the region they are nested in.
    #[track_caller]
    pub fn declare_region(&mut self, name: &str, authored: bool, tokens: &str) {
        self.f.regions.retain(|r| r.name != name);
        self.f.regions.push(RegionDecl { name: name.to_string(), authored, tokens: tokens.to_string() });
    }

    /// Scheduler option tokens for this kernel (see Function::sched_opts).
    #[track_caller]
    pub fn sched_opts(&mut self, opts: &str) {
        self.f.sched_opts = Some(opts.to_string());
    }

    /// Declares how many bytes of workgroup LDS the kernel uses.
    #[track_caller]
    pub fn lds(&mut self, bytes: u32) {
        self.f.lds_bytes = bytes;
    }

    /// GPU-semantics contract: the pointer kernarg `name` points to an allocation of `alloc_bytes` bytes (an expression over kernarg scalars and the grid).
    #[track_caller]
    pub fn arg_tensor(&mut self, name: &str, alloc_bytes: Ext) {
        self.f.contract.extents.push(ArgExtent { arg: name.to_string(), alloc: alloc_bytes, logical: None });
    }
    /// Like `arg_tensor` with a zeroed slack at the end: reads may use `alloc_bytes`, writes must stay within `logical_bytes`.
    #[track_caller]
    pub fn arg_tensor_slack(&mut self, name: &str, logical_bytes: Ext, alloc_bytes: Ext) {
        self.f.contract.extents.push(ArgExtent { arg: name.to_string(), alloc: alloc_bytes, logical: Some(logical_bytes) });
    }
    /// Host contract: the 32-bit kernarg scalar at `offset` lies in [lo, hi] (use `i64::MAX` for no upper bound).
    #[track_caller]
    pub fn ka_range(&mut self, offset: u32, lo: i64, hi: i64) {
        self.f.contract.ka_ranges.push((offset, lo, hi));
    }
    /// Host contract: launch grid axis (0 = x, 1 = y, 2 = z) equals `expr`, e.g. `b.grid_is(2, Ext::sym("B") * Ext::ka(0x280))` for B batches x splits.
    #[track_caller]
    pub fn grid_is(&mut self, axis: u8, expr: Ext) {
        self.f.contract.grid_defs.push((axis, expr));
    }
    /// Host contract: the u32 kernarg scalar at `offset` is one of `values` (e.g. the number of KV splits in {2, 4, 8}); the min/max become its range.
    #[track_caller]
    pub fn ka_one_of(&mut self, offset: u32, values: &[i64]) {
        self.f.contract.ka_sets.push((offset, values.to_vec()));
    }
    /// Host contract: `1 << ka(offset) == e` (see `Contract::ka_pow2`).
    pub fn ka_pow2(&mut self, offset: u32, e: Ext) {
        self.f.contract.ka_pow2.push((offset, e));
    }
    /// Host contract: the u32 kernarg scalar at `offset` equals `expr` (e.g. strides derived from the shape: `b.ka_is(0x70, Ext::grid_y() * Ext::ka(0x90))`).
    #[track_caller]
    pub fn ka_is(&mut self, offset: u32, expr: Ext) {
        self.f.contract.ka_defs.push((offset, expr));
    }
    /// Bounds of a free `Ext::sym` (default [1, +inf)).
    #[track_caller]
    pub fn sym_range(&mut self, name: &str, lo: i64, hi: i64) {
        self.f.contract.sym_ranges.push((name.to_string(), lo, hi));
    }
    /// Declares an LDS tile `[base, base+size)` (one slot). Tiles must not overlap each other unless aliased with `lds_alias`.
    #[track_caller]
    pub fn lds_tile(&mut self, name: &str, base: i64, size: i64) {
        self.f.contract.tiles.push(TileDecl { name: name.to_string(), base, slot_size: size, slots: 1, private: false, global: false, owned: None, slot_by_offset: false });
    }
    /// Declares a ring of `slots` equal slots starting at `base`.
    #[track_caller]
    pub fn lds_ring(&mut self, name: &str, base: i64, slot_size: i64, slots: u32) {
        self.f.contract.tiles.push(TileDecl { name: name.to_string(), base, slot_size, slots, private: false, global: false, owned: None, slot_by_offset: false });
    }
    /// Declares a tile of thread-OWNED columns: `bytes` at `base`, thread t owning the bytes `base + t col_stride + r row_stride + [0, col_stride)`
    /// for every row r (e.g. a [rows][threads] u32 table: col_stride 4, row_stride 4 x threads). Mark accesses with the usual tile markers; a
    /// marker scope whose every access the verifier proves to be in the issuing thread's own words needs no barrier against the same thread's
    /// other owner accesses and never races with other threads' owner accesses (accesses to other threads' words are ordinary shared events).
    #[track_caller]
    pub fn lds_owned(&mut self, name: &str, base: i64, bytes: i64, col_stride: i64, row_stride: i64) {
        self.f.contract.tiles.push(TileDecl { name: name.to_string(), base, slot_size: bytes, slots: 1, private: false, global: false, owned: Some((col_stride, row_stride)), slot_by_offset: false });
    }
    /// Declares a per-WAVE private LDS region: `waves` slices of `size_per_wave` bytes at `base + wave * size_per_wave`. Mark accesses with `tile_produce/tile_consume(name,
    /// wave_key, version)` where `wave_key` is THE value the address is computed from (e.g. `base + wave_key * size + lane * 16`): the verifier proves the access lies in the
    /// slice of that very key (own wave) and that the wave reads only versions it produced and completed itself (no cross-wave publish is needed or assumed).
    #[track_caller]
    pub fn lds_private(&mut self, name: &str, base: i64, size_per_wave: i64, waves: u32) {
        self.f.contract.tiles.push(TileDecl { name: name.to_string(), base, slot_size: size_per_wave, slots: waves, private: true, global: false, owned: None, slot_by_offset: false });
    }
    /// The two tiles are allowed to overlap (time-multiplexed storage): the lifetime check then requires their events to be ordered like versions of one tile.
    #[track_caller]
    pub fn lds_alias(&mut self, a: &str, b: &str) {
        self.f.contract.tile_aliases.push((a.to_string(), b.to_string()));
    }
    /// `new` reuses the storage of `old` (it may overlap it, like `lds_alias`), and the protocol engine CHECKS the reuse (see `Contract::tile_reuses`).
    #[track_caller]
    pub fn lds_reuse(&mut self, new: &str, old: &str) {
        self.f.contract.tile_aliases.push((new.to_string(), old.to_string()));
        self.f.contract.tile_reuses.push((new.to_string(), old.to_string()));
    }
    /// Trust entry for the tile simulator: the slot / version expressions are NOT plain affine counters (xor/add/and/mul by constants) but the protocol is periodic in
    /// the loop iteration by construction, so the simulated iterations (>= 10 and >= 2 x ring slots + 4) cover every launch. Listed as TRUSTED in the report.
    #[track_caller]
    pub fn tile_trust_periodic(&mut self, reason: &str) {
        self.f.contract.tile_trust = Some(reason.to_string());
    }
    /// Declares a GLOBAL-memory region: bytes `[base, base + size)` of the pointer kernarg `arg`. Mark the writes with `buf_produce(name, gen)` and the reads with
    /// `buf_consume(name, gen)`: the verifier then checks the four protocol obligations (complete before publish: `wait_vm(0)` / `fence_release`; publish before read:
    /// release -> barrier -> acquire inside the workgroup; read before overwrite; generation consistency). `gen` follows the same affine/periodic rules as tile versions.
    #[track_caller]
    pub fn buf_region(&mut self, name: &str, arg: &str, base: Ext, size: Ext) {
        self.f.contract.tiles.push(TileDecl { name: name.to_string(), base: 0, slot_size: 1, slots: 1, private: false, global: true, owned: None, slot_by_offset: false });
        self.f.contract.buf_regions.push(BufRegion { name: name.to_string(), arg: arg.to_string(), base, size });
    }
    /// The global writes issued from here (until `tile_end` / the next marker / barrier / control boundary) produce generation `gen` of the region.
    #[track_caller]
    pub fn buf_produce(&mut self, name: &str, generation: impl Into<Opnd>) {
        self.push_stmt(Stmt::TileProduce { tile: name.to_string(), slot: Opnd::I32(0), version: generation.into() });
    }
    /// The global reads issued from here expect generation `gen` of the region.
    #[track_caller]
    pub fn buf_consume(&mut self, name: &str, generation: impl Into<Opnd>) {
        self.push_stmt(Stmt::TileConsume { tile: name.to_string(), slot: Opnd::I32(0), version: generation.into() });
    }
    /// Declares the fused-combine (last-arriver) pattern over `region`: the stores marked `buf_produce` (generation = the block's split id, derived from the workgroup id)
    /// must be followed by `fence_release`, then an atomic ticket on the pointer kernarg `counter_arg`; the reads marked `buf_consume` must sit in the branch guarded by the
    /// ticket result, after `fence_acquire` (or with `sc1` loads for the lite variant), and cover more than one slice.
    #[track_caller]
    pub fn buf_last_arriver(&mut self, region: &str, counter_arg: &str, splits: Ext) {
        self.f.contract.last_arrivers.push(LastArriver { region: region.to_string(), counter_arg: counter_arg.to_string(), splits });
    }
    /// Counted trust escape for one region: the verifier does not check it (e.g. a visibility argument it cannot make); listed in the certificate.
    #[track_caller]
    pub fn buf_trust(&mut self, region: &str, reason: &str) {
        self.f.contract.buf_trusts.push((region.to_string(), reason.to_string()));
    }
    /// See `Stmt::TileProduce`.
    #[track_caller]
    pub fn tile_produce(&mut self, tile: &str, slot: impl Into<Opnd>, version: impl Into<Opnd>) {
        self.push_stmt(Stmt::TileProduce { tile: tile.to_string(), slot: slot.into(), version: version.into() });
    }
    /// See `Stmt::TileConsume`.
    #[track_caller]
    pub fn tile_consume(&mut self, tile: &str, slot: impl Into<Opnd>, version: impl Into<Opnd>) {
        self.push_stmt(Stmt::TileConsume { tile: tile.to_string(), slot: slot.into(), version: version.into() });
    }
    #[track_caller]
    pub fn tile_end(&mut self) {
        self.push_stmt(Stmt::TileEnd);
    }
    /// Opens a pipeline stage with its boundary contract (see `Stmt::StageBegin`).
    #[track_caller]
    pub fn stage_begin(&mut self, name: &str, contract: StageContract) {
        self.push_stmt(Stmt::StageBegin { name: name.to_string(), contract: Box::new(contract) });
    }
    #[track_caller]
    pub fn stage_end(&mut self) {
        self.push_stmt(Stmt::StageEnd);
    }
    /// Adds a hand-over set to the innermost open stage's contract (its values are usually computed inside the stage).
    #[track_caller]
    pub fn stage_live_out(&mut self, v: StageVal) {
        match self.tree.open.iter_mut().rev().find(|f| matches!(f, Frame::Stage { .. })) {
            Some(Frame::Stage { contract, .. }) => contract.live_out.push(v),
            _ => panic!("{}: stage_live_out outside a stage", self.f.name),
        }
    }
    /// Adds a scalar hand-over to the innermost open stage's contract (see `StageContract::scalars_out`).
    #[track_caller]
    pub fn stage_scalar_out(&mut self, s: StageScalar) {
        match self.tree.open.iter_mut().rev().find(|f| matches!(f, Frame::Stage { .. })) {
            Some(Frame::Stage { contract, .. }) => contract.scalars_out.push(s),
            _ => panic!("{}: stage_scalar_out outside a stage", self.f.name),
        }
    }
    /// Closure form of `stage_begin` / `stage_end`.
    #[track_caller]
    pub fn stage<R>(&mut self, name: &str, contract: StageContract, f: impl FnOnce(&mut Self) -> R) -> R {
        self.stage_begin(name, contract);
        let r = f(self);
        self.stage_end();
        r
    }
    /// Contract fact `lo <= target <= hi` from this point on (see `Stmt::Assume`). Emits no code.
    #[track_caller]
    pub fn assume(&mut self, target: impl Into<Opnd>, lo: Ext, hi: Ext) {
        self.push_stmt(Stmt::Assume { target: target.into(), lo, hi, trusted: None });
    }
    /// Like `assume`, but for a loop variable whose range holds by a guard the analyzer cannot see (e.g. a counter bounded by the loop exit test): the induction
    /// check failing is NOT an error, the assumption is listed as TRUSTED with `reason`.
    /// Trusted fact: `outs` (as a tuple) is an injective function of the workgroup id over grid `axes` - two different workgroups never get the
    /// same tuple (an XCD raster permuting the tile grid, a block-order bijection). The cross-workgroup store proof may then use `outs` as the
    /// workgroup digits of those axes. Counted in the trust ledger.
    #[track_caller]
    pub fn wg_bijection(&mut self, outs: &[ValueId], axes: &[u8], reason: &str) {
        self.f.contract.wg_maps.push(WgMap { outs: outs.to_vec(), axes: axes.to_vec(), reason: reason.to_string(), union: false, range: None });
    }

    /// Trusted fact: `outs` are the same index (e.g. a q tile) as computed by different store classes of one workgroup (the paired causal
    /// tiles x and n - 1 - x, the second guarded by n - 1 - x > x), and the index is injective over (workgroup, class). The cross-workgroup
    /// store proof treats them as one digit covering `axes`. Counted in the trust ledger.
    /// Trusted fact: the `then` branch of `if cond` runs in exactly ONE workgroup of each group of workgroups that differ only along grid `axes`
    /// (the last arriver of a ticket counter shared by the group). Stores in that branch need no digit for those axes. Counted in the ledger.
    #[track_caller]
    pub fn wg_winner(&mut self, cond: ValueId, axes: &[u8], reason: &str) {
        self.f.contract.wg_winners.push(WgWinner { cond, axes: axes.to_vec(), reason: reason.to_string() });
    }

    #[track_caller]
    pub fn wg_union(&mut self, outs: &[ValueId], axes: &[u8], lo: Ext, hi: Ext, reason: &str) {
        self.f.contract.wg_maps.push(WgMap { outs: outs.to_vec(), axes: axes.to_vec(), reason: reason.to_string(), union: true, range: Some((lo, hi)) });
    }

    #[track_caller]
    pub fn assume_trusted(&mut self, target: impl Into<Opnd>, lo: Ext, hi: Ext, reason: &str) {
        self.push_stmt(Stmt::Assume { target: target.into(), lo, hi, trusted: Some(reason.to_string()) });
    }

    /// A PAGED buffer (a KV cache addressed through a page table): the buffer holds `pages_sym` pages of `page_bytes` bytes, where `pages_sym` is a free symbol (the pool's page count, not a kernarg)
    /// with the declared range 1 ..= `max_pages`. The extent is `pages_sym x page_bytes`; the bounds proof of a tile at `index x page_bytes + offset` then needs the host contract of
    /// `page_index_below` on the loaded index.
    #[track_caller]
    pub fn arg_tensor_paged(&mut self, name: &str, pages_sym: &str, page_bytes: i64, max_pages: i64) {
        self.sym_range(pages_sym, 1, max_pages);
        self.arg_tensor(name, Ext::sym(pages_sym) * Ext::c(page_bytes));
    }

    /// The host contract of a paged buffer: the page index `idx` (loaded from a page table) is below the pool's page count `pages_sym` (`arg_tensor_paged`). A TRUSTED, counted and listed fact: the
    /// host validate must check every table entry (like the slot mapping of the gfx950 paged kernels).
    #[track_caller]
    pub fn page_index_below(&mut self, idx: impl Into<Opnd>, pages_sym: &str) {
        let reason = format!("host contract: every page index loaded here is below the pool's page count `{pages_sym}` (checked by the host's validate)");
        self.assume_trusted(idx, Ext::c(0), Ext::sym(pages_sym) - Ext::c(1), &reason);
    }

    #[track_caller]
    pub fn arg(&mut self, name: &str, ty: DType, offset: u32, size: u32) {
        self.f.args.push(Arg { name: name.to_string(), ty, kernarg_offset: offset, size });
        self.f.kernarg_size = self.f.kernarg_size.max(offset + size);
    }

    /// Embed a safe-asm sequence. `inputs` bind to the block's input ports in order (types are checked against the port classes by `verify`).
    #[track_caller]
    pub fn asm(&mut self, block: amdgpu_safeasm::AsmBlock, inputs: &[Opnd]) -> ValueId {
        self.let_(Op::Asm { block: std::sync::Arc::new(block), inputs: inputs.to_vec() })
    }

    #[track_caller]
    pub fn let_(&mut self, op: Op) -> ValueId {
        let ty = op.result_ty();
        let dst = self.f.value_tys.len() as ValueId;
        let of = |o: &Opnd, views: &std::collections::HashMap<ValueId, Vec<VarId>>| match o {
            Opnd::Var(v) => vec![*v],
            Opnd::Val(x) => views.get(x).cloned().unwrap_or_default(),
            _ => Vec::new(),
        };
        let vv = match &op {
            Op::Frag2Lane { frag, .. } | Op::Frag4Lane { frag, .. } | Op::Frag16Lane { frag, .. } => of(frag, &self.views),
            Op::BitcastF32(a) | Op::BitcastI32(a) => of(a, &self.views),
            Op::VarSlice8 { var, .. } | Op::VarSlice4 { var, .. } => vec![*var],
            _ => Vec::new(),
        };
        if !vv.is_empty() {
            self.views.insert(dst, vv);
        }
        self.f.value_tys.push(ty);
        // diagnostics side table: where this value was built (the caller through the #[track_caller] builder chain)
        let loc = std::panic::Location::caller();
        let n = self.f.value_tys.len();
        if self.f.src_locs.0.len() < n {
            self.f.src_locs.0.resize(n, None);
        }
        self.f.src_locs.0[dst as usize] = Some(loc);
        self.push_stmt(Stmt::Let { dst, op });
        dst
    }

    #[track_caller]
    pub fn store_u16(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreU16 { base: base.into(), byte_off, value: value.into() });
    }

    #[track_caller]
    pub fn store_f32(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreF32 { base: base.into(), byte_off, value: value.into() });
    }

    // ---- MUBUF (buffer_load/buffer_store): SGPR resource descriptor + per-lane 32-bit byte offset + SGPR soffset + 12-bit immediate ----
    /// Resource descriptor over the kernarg pointer `base` (bounds checking off: num_records = 0xFFFFFFFF). The descriptor lives in 4 SGPRs.
    #[track_caller]
    pub fn buffer_rsrc(&mut self, base: impl Into<Opnd>) -> ValueId {
        self.let_(Op::BufferRsrc { base: base.into(), num_records: 0xFFFF_FFFF })
    }
    /// Descriptor with an explicit `num_records` (byte range; out-of-range accesses read 0 / are dropped).
    #[track_caller]
    pub fn buffer_rsrc_sized(&mut self, base: impl Into<Opnd>, num_records: u32) -> ValueId {
        self.let_(Op::BufferRsrc { base: base.into(), num_records })
    }
    #[track_caller]
    pub fn buffer_load_f32(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32) -> ValueId {
        self.let_(Op::BufferLoad { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, dwords: 1 })
    }
    #[track_caller]
    pub fn buffer_load_b64(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32) -> ValueId {
        self.let_(Op::BufferLoad { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, dwords: 2 })
    }
    #[track_caller]
    pub fn buffer_load_b128(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32) -> ValueId {
        self.let_(Op::BufferLoad { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, dwords: 4 })
    }
    /// `off` forms (no per-lane vaddr): every lane reads the same address (resource base + soff + imm).
    /// Two `buffer_load_dwordx4` (offsets `imm_lo` / `imm_hi`) into the two halves of one Frag8 (an MFMA operand), without the copy of `cat_frag8`.
    #[track_caller]
    pub fn buffer_load_b128x2(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm_lo: u32, imm_hi: u32) -> ValueId {
        self.let_(Op::BufferLoadB128x2 { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm_lo, imm_hi })
    }

    #[track_caller]
    pub fn buffer_store_f32(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::BufferStore { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, dwords: 1, value: value.into() });
    }
    #[track_caller]
    pub fn buffer_store_b64(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::BufferStore { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, dwords: 2, value: value.into() });
    }
    #[track_caller]
    pub fn buffer_store_b128(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::BufferStore { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, dwords: 4, value: value.into() });
    }
    /// MUBUF -> LDS DMA of 16 bytes per lane (`buffer_load_dwordx4 ... lds`): LDS destination = M0 (`lds_addr`) + imm + 16 * lane.
    #[track_caller]
    pub fn buffer_load_lds_b128(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, lds_addr: impl Into<Opnd>, imm: u32) {
        self.push_stmt(Stmt::BufferLoadLds { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), lds_addr: lds_addr.into(), imm, dwords: 4 });
    }
    /// Descriptor with a RUNTIME byte range: `num_records` is a wave-uniform integer (kernarg value, scalar arithmetic or loop variable). Rebuild it where the
    /// value changes (the descriptor is an ordinary SGPR-quad value). Reads at offset >= num_records return 0, writes are dropped.
    #[track_caller]
    pub fn buffer_desc_dyn(&mut self, ptr: impl Into<Opnd>, num_records_bytes: impl Into<Opnd>) -> ValueId {
        self.let_(Op::BufferRsrcDyn { base: ptr.into(), num_records: num_records_bytes.into() })
    }
    /// Alias names used by the kernels: descriptor over a kernarg pointer with `num_records` bytes (reads at offset >= num_records return 0, writes are dropped).
    #[track_caller]
    pub fn buffer_desc(&mut self, ptr: impl Into<Opnd>, num_records_bytes: u32) -> ValueId {
        self.buffer_rsrc_sized(ptr, num_records_bytes)
    }
    /// `buffer_load_dword[x4] ... lds` with the LDS slot base `lds_addr` (M0) and `dwords` = 1 or 4.
    #[track_caller]
    pub fn load_buffer_lds(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, lds_addr: impl Into<Opnd>, imm: u32, dwords: u8) {
        self.push_stmt(Stmt::BufferLoadLds { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), lds_addr: lds_addr.into(), imm, dwords });
    }
    /// 4 bytes per lane (`buffer_load_dword ... lds`).
    #[track_caller]
    pub fn buffer_load_lds_b32(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, lds_addr: impl Into<Opnd>, imm: u32) {
        self.push_stmt(Stmt::BufferLoadLds { rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), lds_addr: lds_addr.into(), imm, dwords: 1 });
    }

    #[track_caller]
    pub fn store_f32x2(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreF32x2 { base: base.into(), byte_off, value: value.into() });
    }

    #[track_caller]
    pub fn store_f32x4(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreF32x4 { base: base.into(), byte_off, value: value.into() });
    }

    #[track_caller]
    pub fn set_var(&mut self, var: VarId, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::SetVar { var, value: value.into() });
    }

    /// Declares `vars` initialised from `init`, then opens the loop body.
    #[track_caller]
    pub fn begin_loop(&mut self, inits: &[(DType, Opnd)]) -> Vec<VarId> {
        let mut vars = Vec::with_capacity(inits.len());
        let mut init = Vec::with_capacity(inits.len());
        for (ty, val) in inits {
            let id = VarId(self.f.var_tys.len() as u32);
            self.f.var_tys.push(*ty);
            vars.push(id);
            init.push(*val);
        }
        self.push_stmt(Stmt::BeginLoop { vars: vars.clone(), init });
        vars
    }

    #[track_caller]
    pub fn break_if(&mut self, cond: impl Into<Opnd>) {
        self.push_stmt(Stmt::BreakIf { cond: cond.into() });
    }

    #[track_caller]
    pub fn end_loop(&mut self) {
        self.expr_consts.clear();
        self.push_stmt(Stmt::EndLoop);
    }

    #[track_caller]
    pub fn begin_if(&mut self, cond: impl Into<Opnd>) {
        self.push_stmt(Stmt::BeginIf { cond: cond.into() });
    }

    /// `begin_if` whose then-branch is rarely taken (a rollback / overflow path): the hint lets the back end lay the branch out of the hot
    /// path (lowering token `coldlayout`); without the token it changes nothing.
    /// Exact authored mode for the whole kernel (docs/exact-mode.md).
    /// Exact mode: the author's block `key` starts here (`Stmt::LayoutKey`).
    pub fn layout_key(&mut self, key: u32) {
        self.push_stmt(Stmt::LayoutKey { key });
    }
    /// Exact mode: a forward goto to the block of `key` when `cond` holds (`Stmt::GotoIf`).
    pub fn goto_if(&mut self, cond: impl Into<Opnd>, key: u32) {
        self.push_stmt(Stmt::GotoIf { cond: cond.into(), key });
    }
    /// Exact mode: a forward goto to the block of `key` (`Stmt::Goto`).
    pub fn goto(&mut self, key: u32) {
        self.push_stmt(Stmt::Goto { key });
    }

    pub fn exact(&mut self) {
        self.f.exact = true;
    }
    /// Exact mode: an authored `s_nop count`.
    #[track_caller]
    pub fn s_nop(&mut self, count: u8) {
        self.push_stmt(Stmt::SNop { count });
    }
    /// Exact mode: an authored `s_mov_b32 m0, value`.
    #[track_caller]
    pub fn set_m0(&mut self, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::SetM0 { value: value.into() });
    }
    /// Exact mode: `s_mov_b64 s[sgpr:sgpr+1], exec`.
    #[track_caller]
    pub fn exec_save(&mut self, sgpr: u32) {
        self.push_stmt(Stmt::ExecSave { sgpr });
    }
    /// Exact mode, non-dispatched kernels only: waive the counter check of the next statement's reads (a stated timing reliance).
    #[track_caller]
    pub fn trust_wait(&mut self, reason: &str) {
        self.push_stmt(Stmt::TrustWait { reason: reason.to_string() });
    }

    /// Exact mode (gfx1250), non-dispatched kernels only: waive the software-hazard check of the next statement (see `Stmt::TrustHazard`).
    #[track_caller]
    pub fn trust_hazard(&mut self, reason: &str) {
        self.push_stmt(Stmt::TrustHazard { reason: reason.to_string() });
    }

    /// Exact mode: the next statement is encoded `_e64` (see `Stmt::EncodeE64`).
    pub fn encode_e64(&mut self) {
        self.push_stmt(Stmt::EncodeE64);
    }
    /// Scope variables WITHOUT an initial value: their registers are allocated but nothing writes them (no zeroing copies), e.g. the
    /// accumulators a peeled first K step defines with a zero-C WMMA. Every path must define a variable (`set_var`) before any read of it:
    /// `verify` (check_undef_vars) rejects a read on a path that has not defined it; the register allocator's undefined-read pruning is the
    /// MIR backstop.
    #[track_caller]
    pub fn declare_vars_undef(&mut self, tys: &[DType]) -> Vec<VarId> {
        let inits: Vec<(DType, Opnd)> = tys.iter().map(|&ty| (ty, Opnd::Val(self.undef(ty)))).collect();
        self.declare_vars(&inits)
    }

    /// A value with no instruction: the initial value of a variable that is written before it is read (exact mode).
    #[track_caller]
    pub fn undef(&mut self, ty: DType) -> ValueId {
        self.let_(Op::Undef { ty })
    }
    /// Exact mode: the combined `s_waitcnt vmcnt(vm) lgkmcnt(lgkm)`.
    #[track_caller]
    pub fn waitcnt(&mut self, vm: u8, lgkm: u8) {
        self.push_stmt(Stmt::WaitCnt { vm, lgkm });
    }
    /// Exact mode: `s_mov_b64 exec, -1`.
    #[track_caller]
    pub fn exec_all(&mut self) {
        self.push_stmt(Stmt::ExecAll);
    }
    /// Exact mode: `s_mov_b64 exec, <mask>` (see `Stmt::ExecSet`).
    #[track_caller]
    pub fn exec_set(&mut self, mask: u64) {
        self.push_stmt(Stmt::ExecSet { mask });
    }
    /// Set `exec_lo = mask, exec_hi = 0` from a wave-uniform 32-bit mask (e.g. `b.ballot(cond).0`).
    #[track_caller]
    pub fn exec_from_mask(&mut self, mask: impl Into<Opnd>) {
        self.push_stmt(Stmt::ExecFromMask { mask: mask.into() });
    }
    /// Exact mode: `s_mov_b64 exec, s[sgpr:sgpr+1]`.
    #[track_caller]
    pub fn exec_restore(&mut self, sgpr: u32) {
        self.push_stmt(Stmt::ExecRestore { sgpr });
    }
    /// HARD (exact mode): `r` sits at SGPR `base`.
    #[track_caller]
    pub fn pin_sgpr_at(&mut self, r: RegRef, base: u32) {
        self.f.reg_plan.push(RegMark::PinS { r, base });
    }

    #[track_caller]
    pub fn begin_if_unlikely(&mut self, cond: impl Into<Opnd>) {
        self.push_stmt(Stmt::BranchHint { unlikely: true });
        self.push_stmt(Stmt::BeginIf { cond: cond.into() });
    }

    #[track_caller]
    pub fn else_(&mut self) {
        self.expr_consts.clear();
        self.push_stmt(Stmt::Else);
    }

    #[track_caller]
    pub fn end_if(&mut self) {
        self.expr_consts.clear();
        self.push_stmt(Stmt::EndIf);
    }

    /// Keep the loop variable `var` in the AGPR file (any placement). MFMAs that accumulate into it use the `acc_cd` form; VALU access is
    /// done through `v_accvgpr_read/write` inserted by the compiler (docs/agpr.md).
    #[track_caller]
    pub fn pin_agpr(&mut self, var: VarId) {
        self.f.agpr.push(AgprMark { target: AgprTarget::Var(var), pin: None });
    }

    /// As `pin_agpr`, at the exact AGPR index `base` (aligned to the register width).
    #[track_caller]
    pub fn pin_agpr_at(&mut self, var: VarId, base: u32) {
        self.f.agpr.push(AgprMark { target: AgprTarget::Var(var), pin: Some(base) });
    }

    /// Mark the register tuple that holds `v` (an LDS/global load result, an MFMA result, a fragment) as AGPR-resident; returns `v`.
    #[track_caller]
    pub fn agpr(&mut self, v: ValueId) -> ValueId {
        self.f.agpr.push(AgprMark { target: AgprTarget::Val(v), pin: None });
        v
    }

    // ---- register planning (RegMark; docs/weaver-regs.md) ----

    /// HARD: keep `r` (its whole tuple) at arch VGPR `base`.
    #[track_caller]
    pub fn pin_vgpr_at(&mut self, r: RegRef, base: u32) {
        self.f.reg_plan.push(RegMark::PinV { r, base });
    }
    /// HINT: let the members share registers when their lifetimes are disjoint.
    #[track_caller]
    pub fn reg_share(&mut self, rs: &[RegRef]) {
        self.f.reg_plan.push(RegMark::Share(rs.to_vec()));
    }
    /// HARD (gfx1250): keep `r` (its whole tuple) in VGPR group `group` (0..3: the 256-register windows v[256 g ..]); see `RegMark::Window`.
    #[track_caller]
    pub fn reg_group(&mut self, r: RegRef, group: u8) {
        assert!(group < 4, "reg_group: group {group} (0..3)");
        self.f.reg_plan.push(RegMark::Window { r, group });
    }
    /// HARD: the members never share physical registers.
    #[track_caller]
    pub fn reg_separate(&mut self, rs: &[RegRef]) {
        self.f.reg_plan.push(RegMark::Separate(rs.to_vec()));
    }
    /// HARD: arch-VGPR footprint cap of region `region` (a weave region or a stage name).
    #[track_caller]
    pub fn reg_cap(&mut self, region: &str, vgprs: u32) {
        self.f.reg_plan.push(RegMark::Cap { region: region.to_string(), vgprs: Some(vgprs), agprs: None });
    }
    /// HARD: AGPR footprint cap of region `region`.
    #[track_caller]
    pub fn reg_cap_agpr(&mut self, region: &str, agprs: u32) {
        self.f.reg_plan.push(RegMark::Cap { region: region.to_string(), vgprs: None, agprs: Some(agprs) });
    }
    /// The register buffers of one fragment (pairwise separate, placement reported).
    #[track_caller]
    pub fn reg_ring(&mut self, name: &str, bufs: &[RegRef]) {
        self.f.reg_plan.push(RegMark::Ring { name: name.to_string(), bufs: bufs.to_vec() });
    }
    /// The kernel plan under construction (docs/two-weavers.md), created on first use. Only the front end (the Weaver) writes it; a kernel that never weaves has no plan.
    pub fn plan_mut(&mut self) -> &mut plan::KernelPlan {
        self.f.plan.get_or_insert_with(Default::default)
    }
    /// Opens plan unit `id` (no code; docs/two-weavers.md): the statements until `unit_end(id)` belong to the unit.
    #[track_caller]
    pub fn unit_begin(&mut self, id: u32) {
        self.push_stmt(Stmt::UnitMark { id, begin: true });
    }
    /// Closes plan unit `id` (see `Stmt::UnitMark`).
    #[track_caller]
    pub fn unit_end(&mut self, id: u32) {
        self.push_stmt(Stmt::UnitMark { id, begin: false });
    }
    /// Opens a register-planning region (no code). Must be closed by `weave_region_end` in the same structural block.
    #[track_caller]
    pub fn weave_region_begin(&mut self, name: &str) {
        self.push_stmt(Stmt::RegionMark { name: name.to_string(), begin: true });
    }
    /// Closes the innermost register-planning region.
    #[track_caller]
    pub fn weave_region_end(&mut self) {
        self.push_stmt(Stmt::RegionMark { name: String::new(), begin: false });
    }
    /// `weave_region_begin(name)`, `f`, `weave_region_end()`.
    #[track_caller]
    pub fn weave_region<R>(&mut self, name: &str, f: impl FnOnce(&mut Self) -> R) -> R {
        self.weave_region_begin(name);
        let r = f(self);
        self.weave_region_end();
        r
    }

    #[track_caller]
    pub fn finish(mut self) -> Function {
        assert!(self.captures.is_empty(), "kernel `{}`: {} capture(s) still open at finish()", self.f.name, self.captures.len());
        let tree = std::mem::take(&mut self.tree);
        let body = tree.finish().unwrap_or_else(|e| panic!("kernel `{}`: {e}", self.f.name));
        self.f.set_body(body);
        plan_derive::derive(&mut self.f);
        self.f
    }

    // ---- P1 VALU ops (docs/op-coverage-tileops.md) ----
    #[track_caller]
    pub fn un(&mut self, op: UnOp, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Un(op, a.into()))
    }
    #[track_caller]
    pub fn bin(&mut self, op: BinOp, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Bin(op, a.into(), b.into()))
    }
    #[track_caller]
    pub fn tri(&mut self, op: TriOp, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Tri(op, a.into(), b.into(), c.into()))
    }
    #[track_caller]
    pub fn cmp(&mut self, pred: CmpPred, ty: CmpTy, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Cmp { pred, ty, a: a.into(), b: b.into() })
    }

    // ---- P1 A3 memory ----
    #[track_caller]
    pub fn load_global(&mut self, base: impl Into<Opnd>, byte_off: u32, ty: MemTy) -> ValueId {
        self.load_global_c(base, byte_off, ty, CachePolicy::NONE)
    }
    /// `load_global` with a cache policy (`sc0` / `sc1` / `nt`).
    #[track_caller]
    pub fn load_global_c(&mut self, base: impl Into<Opnd>, byte_off: u32, ty: MemTy, cache: CachePolicy) -> ValueId {
        self.let_(Op::LoadGlobalN { base: base.into(), byte_off, ty, cache })
    }
    #[track_caller]
    pub fn load_global_d16(&mut self, base: impl Into<Opnd>, byte_off: u32, ty: D16Ty, hi: bool) -> ValueId {
        self.let_(Op::LoadGlobalD16 { base: base.into(), byte_off, ty, hi, cache: CachePolicy::NONE })
    }
    #[track_caller]
    pub fn store_global(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>, ty: MemTy, hi: bool) {
        self.store_global_c(base, byte_off, value, ty, hi, CachePolicy::NONE)
    }
    /// `store_global` with a cache policy.
    #[track_caller]
    pub fn store_global_c(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>, ty: MemTy, hi: bool, cache: CachePolicy) {
        self.push_stmt(Stmt::StoreGlobalN { base: base.into(), byte_off, value: value.into(), ty, hi, cache });
    }
    #[track_caller]
    pub fn buffer_load_n(&mut self, rsrc: impl Into<Opnd>, voff: Option<Opnd>, soff: impl Into<Opnd>, imm: u32, ty: MemTy) -> ValueId {
        self.buffer_load_c(rsrc, voff, soff, imm, ty, CachePolicy::NONE)
    }
    /// `buffer_load_n` with a cache policy.
    #[track_caller]
    pub fn buffer_load_c(&mut self, rsrc: impl Into<Opnd>, voff: Option<Opnd>, soff: impl Into<Opnd>, imm: u32, ty: MemTy, cache: CachePolicy) -> ValueId {
        self.let_(Op::BufferLoadN { rsrc: rsrc.into(), voff, soff: soff.into(), imm, ty, cache })
    }
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn buffer_store_n(&mut self, rsrc: impl Into<Opnd>, voff: Option<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>, ty: MemTy, hi: bool) {
        self.buffer_store_c(rsrc, voff, soff, imm, value, ty, hi, CachePolicy::NONE)
    }
    /// `buffer_store_n` with a cache policy.
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn buffer_store_c(&mut self, rsrc: impl Into<Opnd>, voff: Option<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>, ty: MemTy, hi: bool, cache: CachePolicy) {
        self.push_stmt(Stmt::BufferStoreN { rsrc: rsrc.into(), voff, soff: soff.into(), imm, value: value.into(), ty, hi, cache });
    }
    #[track_caller]
    pub fn load_lds(&mut self, addr: impl Into<Opnd>, ty: MemTy) -> ValueId {
        self.let_(Op::LoadLdsN { addr: addr.into(), ty })
    }
    #[track_caller]
    pub fn load_lds_d16(&mut self, addr: impl Into<Opnd>, ty: D16Ty, hi: bool) -> ValueId {
        self.let_(Op::LoadLdsD16 { addr: addr.into(), ty, hi })
    }
    #[track_caller]
    pub fn store_lds(&mut self, addr: impl Into<Opnd>, value: impl Into<Opnd>, ty: MemTy, hi: bool) {
        self.push_stmt(Stmt::StoreLdsN { addr: addr.into(), value: value.into(), ty, hi });
    }
    #[track_caller]
    pub fn load_lds2(&mut self, addr: impl Into<Opnd>, off0: u8, off1: u8, b64: bool, st64: bool) -> ValueId {
        self.let_(Op::LoadLds2 { addr: addr.into(), off0, off1, b64, st64 })
    }
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn store_lds2(&mut self, addr: impl Into<Opnd>, v0: impl Into<Opnd>, v1: impl Into<Opnd>, off0: u8, off1: u8, b64: bool, st64: bool) {
        self.push_stmt(Stmt::StoreLds2 { addr: addr.into(), v0: v0.into(), v1: v1.into(), off0, off1, b64, st64 });
    }
    #[track_caller]
    pub fn load_lds_tr_b16(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsTrB16 { addr: addr.into() })
    }

    /// LDS atomic: returns the old value (`ret`) or `None` (no-return form, cheaper).
    #[track_caller]
    pub fn atomic_lds(&mut self, op: AtomicOp, addr: impl Into<Opnd>, value: impl Into<Opnd>, ret: bool) -> Option<ValueId> {
        let (addr, value) = (addr.into(), value.into());
        if ret {
            Some(self.let_(Op::AtomicLds { op, addr, value }))
        } else {
            self.push_stmt(Stmt::AtomicLdsNoRet { op, addr, value });
            None
        }
    }
    /// Global atomic: returns the old value (`ret`) or `None`.
    #[track_caller]
    pub fn atomic_global(&mut self, op: AtomicOp, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>, ret: bool) -> Option<ValueId> {
        let (base, value) = (base.into(), value.into());
        if ret {
            Some(self.let_(Op::AtomicGlobal { op, base, byte_off, value }))
        } else {
            self.push_stmt(Stmt::AtomicGlobalNoRet { op, base, byte_off, value });
            None
        }
    }
    /// 64-bit global atomic fetch-add (`global_atomic_add_x2 ... sc0`, agent scope): returns the old 64-bit value as `Frag2`.
    #[track_caller]
    pub fn atomic_add_u64(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) -> ValueId {
        self.let_(Op::AtomicGlobalU64 { base: base.into(), byte_off, value: value.into() })
    }
    /// Mark a pointer as an explicit `RemoteView` (counted in `gpu_verify`'s trust ledger; emits no instructions).
    #[track_caller]
    pub fn remote_ptr(&mut self, ptr: impl Into<Opnd>, reason: impl Into<String>) -> ValueId {
        self.let_(Op::RemotePtr { ptr: ptr.into(), reason: reason.into() })
    }
    /// Build a `DType::Ptr` from two 32-bit words (`lo`, `hi`); stays SGPR if wave-uniform, VGPR otherwise.
    #[track_caller]
    pub fn ptr_cat(&mut self, lo: impl Into<Opnd>, hi: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PtrCat { lo: lo.into(), hi: hi.into() })
    }
    /// Low 32-bit word of a `DType::Ptr` (works on both SGPR and VGPR pointers).
    #[track_caller]
    pub fn ptr_lo(&mut self, ptr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PtrLo(ptr.into()))
    }
    /// High 32-bit word of a `DType::Ptr` (works on both SGPR and VGPR pointers).
    #[track_caller]
    pub fn ptr_hi(&mut self, ptr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PtrHi(ptr.into()))
    }
    /// Reinterpret a `Frag2` (e.g. from `load_global_c(..., MemTy::B64, ...)`) as a `DType::Ptr`.
    #[track_caller]
    pub fn ptr_from_frag2(&mut self, f: impl Into<Opnd>) -> ValueId {
        let f = f.into();
        let lo = self.frag2_lane(f, 0);
        let hi = self.frag2_lane(f, 1);
        self.ptr_cat(lo, hi)
    }
    /// `base + (u64) a * (u64) b` (unsigned 32-bit factors, 64-bit product): addresses beyond 4 GiB (`index * stride`). Wave-uniform operands
    /// give a scalar pointer (usable as a buffer-descriptor base: move the descriptor to the row / block, keep per-lane offsets small).
    #[track_caller]
    pub fn ptr_mad(&mut self, base: impl Into<Opnd>, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PtrMadU32 { base: base.into(), a: a.into(), b: b.into() })
    }
    /// `v_pk_fma_f32`: a * b + c, two f32 lanes per instruction (Frag2 operands).
    #[track_caller]
    pub fn pk_fma_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PkFmaF32(a.into(), b.into(), c.into()))
    }
    /// In-place block update `var[start + k] += t[k] * s` (k over the dwords of `t`, two per `v_pk_fma_f32`; `s` a Frag2 such as
    /// `frag2_dup(scale)`), e.g. the per-tile block-scale accumulation `acc += t * (sa sb)` of the blockscale GEMMs.
    #[track_caller]
    pub fn var_pk_fma(&mut self, var: VarId, start: u8, t: impl Into<Opnd>, s: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarPkFma { var, start, t: t.into(), s: s.into() });
    }
    /// In place `var[start .. start + 2] *= s` (`Stmt::VarPkMul`, one `v_pk_mul_f32`; `start` even, `s` a Frag2).
    /// `Stmt::WaitLdsWrites`: complete this wave's earlier LDS writes, the later LDS reads staying in flight (the count is the compiler's).
    pub fn wait_lds_writes(&mut self) {
        self.push_stmt(Stmt::WaitLdsWrites);
    }
    pub fn var_pk_mul(&mut self, var: VarId, start: u8, s: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarPkMul { var, start, s: s.into() });
    }
    /// Mark a per-lane condition for a wave-level branch: the wave takes the branch when ANY lane's `cond` holds (`if` / `break_if` conditions must
    /// be wave-uniform; this is the explicit way to branch on a per-lane one).
    #[track_caller]
    pub fn any_lane(&mut self, cond: impl Into<Opnd>) -> ValueId {
        self.let_(Op::AnyLane(cond.into()))
    }
    /// Dwords `start .. start + n` of fragment `frag` as a view (no instruction).
    #[track_caller]
    pub fn frag_slice(&mut self, frag: impl Into<Opnd>, start: u8, n: u8) -> ValueId {
        assert!(matches!(n, 1 | 2 | 4 | 8), "frag_slice: n is 1, 2, 4 or 8");
        self.let_(Op::FragSlice { frag: frag.into(), start, n })
    }
    /// `lo ++ hi` as one Frag4 (e.g. two `ds_read_b64_tr_b16` results = a bf16 MFMA operand). Fresh single-use parts are written IN PLACE (the
    /// defining instruction targets its half of the result: no copies, no early wait).
    #[track_caller]
    pub fn cat_frag4(&mut self, lo: impl Into<Opnd>, hi: impl Into<Opnd>) -> ValueId {
        let (lo, hi) = (lo.into(), hi.into());
        self.frag_cat(&[lo, hi])
    }
    /// Two `ds_read_b64_tr_b16` (at `addr0`, `addr1`) as one Frag4, each read writing its half directly.
    #[track_caller]
    pub fn load_lds_tr_b16x2(&mut self, addr0: impl Into<Opnd>, addr1: impl Into<Opnd>) -> ValueId {
        let r0 = self.load_lds_tr_b16(addr0);
        let r1 = self.load_lds_tr_b16(addr1);
        self.cat_frag4(r0, r1)
    }
    /// Mark a fresh load result (`buffer_load_b128`, ...) for IN-PLACE use: `set_var(var, b.inplace(load))` makes the load write the loop
    /// variable's own registers (no copy, no wait at the definition). Plain `set_var(var, load)` keeps the copy (the shipped behaviour).
    #[track_caller]
    pub fn inplace(&mut self, v: impl Into<Opnd>) -> ValueId {
        let v = v.into();
        self.frag_cat(&[v])
    }
    /// Two dwords as an (even-aligned) Frag2 with fresh single-use parts written IN PLACE - the operand form of the packed f32 ops
    /// (`v_pk_add_f32` / `v_pk_mul_f32` / `v_pk_fma_f32`): the two defining instructions target the halves of one register pair, no moves
    /// (`frag2` copies).
    #[track_caller]
    pub fn pack2(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        let p = [a.into(), b.into()];
        self.frag_cat(&p)
    }
    /// Four dwords as a Frag4 with fresh single-use parts written in place (`frag4` copies; this does not).
    #[track_caller]
    pub fn pack4(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>, d: impl Into<Opnd>) -> ValueId {
        let p = [a.into(), b.into(), c.into(), d.into()];
        self.frag_cat(&p)
    }
    /// Concatenate one-dword values / fragments into a fragment (total 2, 4, 8 or 16 dwords).
    #[track_caller]
    pub fn frag_cat(&mut self, parts: &[Opnd]) -> ValueId {
        let total: u32 = parts.iter().map(|p| self.opnd_dwords(*p)).sum();
        assert!(matches!(total, 2 | 4 | 8 | 16), "frag_cat: {total} dwords (2, 4, 8 or 16)");
        self.let_(Op::FragCat { parts: parts.to_vec(), dwords: total as u8 })
    }
    #[track_caller]
    fn opnd_dwords(&self, o: Opnd) -> u32 {
        match o {
            Opnd::Val(v) => match self.f.value_tys[v as usize] {
                DType::Frag2 | DType::Ptr => 2,
                DType::Frag4 => 4,
                DType::Frag8 => 8,
                DType::Frag16 => 16,
                _ => 1,
            },
            Opnd::Var(v) => match self.f.var_tys[v.0 as usize] {
                DType::Frag2 => 2,
                DType::Frag4 => 4,
                DType::Frag8 => 8,
                DType::Frag16 => 16,
                _ => 1,
            },
            _ => 1,
        }
    }
    /// `v_readlane_b32`: lane `lane`'s `x` (uniform).
    #[track_caller]
    pub fn read_lane(&mut self, x: impl Into<Opnd>, lane: u8) -> ValueId {
        self.let_(Op::ReadLane { x: x.into(), lane })
    }
    /// `v_writelane_b32`: `old` with lane `lane` set to `x`.
    #[track_caller]
    pub fn write_lane(&mut self, x: impl Into<Opnd>, lane: u8, old: impl Into<Opnd>) -> ValueId {
        self.let_(Op::WriteLane { x: x.into(), lane, old: old.into() })
    }
    /// (low, high) halves of the wave mask of lanes where `cond` holds.
    #[track_caller]
    pub fn ballot(&mut self, cond: impl Into<Opnd>) -> (ValueId, ValueId) {
        let c = cond.into();
        (self.let_(Op::Ballot { cond: c, hi: false }), self.let_(Op::Ballot { cond: c, hi: true }))
    }
    /// The lane's index among the lanes set in (`lo`, `hi`) below it (`v_mbcnt_lo` + `v_mbcnt_hi`); with -1 / -1: the lane id.
    #[track_caller]
    pub fn mbcnt(&mut self, lo: impl Into<Opnd>, hi: impl Into<Opnd>) -> ValueId {
        let l = self.let_(Op::Bin(BinOp::MbcntLo, lo.into(), Opnd::I32(0)));
        self.let_(Op::Bin(BinOp::MbcntHi, hi.into(), Opnd::Val(l)))
    }
    /// `ds_bpermute_b32`: lane k gets `x` of lane addr[k] / 4.
    #[track_caller]
    pub fn bpermute(&mut self, addr: impl Into<Opnd>, x: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Bpermute { addr: addr.into(), x: x.into(), offset: 0 })
    }
    /// `ds_permute_b32`: lane k sends `x` to lane addr[k] / 4.
    #[track_caller]
    pub fn permute(&mut self, addr: impl Into<Opnd>, x: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Permute { addr: addr.into(), x: x.into(), offset: 0 })
    }
    /// `ds_swizzle_b32` with the raw 16-bit pattern.
    #[track_caller]
    pub fn swizzle(&mut self, x: impl Into<Opnd>, pattern: u16) -> ValueId {
        self.let_(Op::Swizzle { x: x.into(), pattern })
    }
    /// MUBUF atomic without return (`AddU32`, `AddF32`, `PkAddBf16`, `PkAddF16`).
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    /// Returning `buffer_atomic_add` (sc0): the old value per lane. Out-of-range lanes are dropped (return 0) - mask the lanes that must not
    /// take part with an out-of-range offset, e.g. `voff = select(tid == 0, off, 0x7fff_fff0)` for a single-lane ticket.
    pub fn buffer_atomic_add_ret(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>) -> ValueId {
        self.let_(Op::BufferAtomicRet { op: AtomicOp::AddU32, rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, value: value.into(), cache: CachePolicy::NONE })
    }
    /// [`Self::buffer_atomic_add_ret`] at device scope (gfx1250 `scope:SCOPE_DEV`): the cross-CTA arrival counters of the last-arriver / rendezvous protocols
    /// (`mega_mhc_gfx1250.cu`'s `DEV = 2 << 3`): the ticket and every poll of the counter are performed at device scope, so counter increments / returns of CTAs on other WGPs are never
    /// observed through a stale CU-scope (`SCOPE_CU`) cache state.
    #[track_caller]
    pub fn buffer_atomic_add_ret_dev(&mut self, rsrc: ValueId, voff: impl Into<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>) -> ValueId {
        self.let_(Op::BufferAtomicRet { op: AtomicOp::AddU32, rsrc: Opnd::Val(rsrc), voff: Some(voff.into()), soff: soff.into(), imm, value: value.into(), cache: CachePolicy { sc0: false, sc1: true, nt: false } })
    }

    #[track_caller]
    pub fn buffer_atomic(&mut self, op: AtomicOp, rsrc: impl Into<Opnd>, voff: Option<Opnd>, soff: impl Into<Opnd>, imm: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::BufferAtomicNoRet { op, rsrc: rsrc.into(), voff, soff: soff.into(), imm, value: value.into() });
    }
    /// `v_mov_b32_dpp` with a full DPP control; lanes not written keep `old`.
    #[track_caller]
    pub fn dpp(&mut self, dpp: Dpp, x: impl Into<Opnd>, old: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Dpp { dpp, x: x.into(), old: old.into() })
    }
    /// `dpp(a) op b` in one instruction (`v_<op>_dpp`); lanes not written keep `old`.
    #[track_caller]
    pub fn dpp_alu(&mut self, op: DppAluOp, dpp: Dpp, a: impl Into<Opnd>, b: impl Into<Opnd>, old: impl Into<Opnd>) -> ValueId {
        self.let_(Op::DppAlu { op, dpp, a: a.into(), b: b.into(), old: old.into() })
    }
    /// `v_permlane16_swap_b32`: (new a, new b) as a Frag2.
    #[track_caller]
    pub fn permlane16_swap(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Permlane16Swap { a: a.into(), b: b.into() })
    }
    /// A conversion (`CvtOp`); pass the used operands in order.
    #[track_caller]
    pub fn cvt(&mut self, op: CvtOp, srcs: &[Opnd], sel: u8) -> ValueId {
        let mut s = [Opnd::I32(0); 4];
        assert_eq!(srcs.len(), op.sig().0, "cvt {op:?}: operand count");
        s[..srcs.len()].copy_from_slice(srcs);
        self.let_(Op::Cvt { op, srcs: s, sel })
    }

    // ---- P1-d MFMA ----
    /// D = A x B + C (`c: None`: zero accumulator).
    #[track_caller]
    /// gfx1250 WMMA (unscaled kinds).
    pub fn wmma(&mut self, kind: WmmaKind, a: impl Into<Opnd>, b: impl Into<Opnd>, c: Option<Opnd>) -> ValueId {
        self.let_(Op::Wmma { kind, a: a.into(), b: b.into(), c, scale: None, smod: 0, raw: None })
    }
    /// gfx1250 `v_cvt_scalef32_pk8_fp4_f32`: eight f32 values -> eight FP4 E2M1 in one dword (`I32`), each multiplied by the f32 power of two `scale` first.
    #[track_caller]
    pub fn cvt_scale_pk8_fp4_f32(&mut self, vals8: &[ValueId], scale: impl Into<Opnd>) -> ValueId {
        self.cvt_scale_pk8(CvtPk8Kind::Fp4F32, vals8, scale)
    }
    /// gfx1250 `v_cvt_scalef32_pk8_fp4_bf16`: eight bf16 values (four packed dwords) -> eight FP4 E2M1 in one dword (`I32`).
    #[track_caller]
    pub fn cvt_scale_pk8_fp4_bf16(&mut self, packs4: &[ValueId], scale: impl Into<Opnd>) -> ValueId {
        self.cvt_scale_pk8(CvtPk8Kind::Fp4Bf16, packs4, scale)
    }
    /// gfx1250 `v_cvt_scalef32_pk8_fp8_f32`: eight f32 values -> eight FP8 E4M3 (`Frag2`).
    #[track_caller]
    pub fn cvt_scale_pk8_fp8_f32(&mut self, vals8: &[ValueId], scale: impl Into<Opnd>) -> ValueId {
        self.cvt_scale_pk8(CvtPk8Kind::Fp8F32, vals8, scale)
    }
    /// gfx1250 `v_cvt_scalef32_pk8_fp8_bf16`: eight bf16 values (four packed dwords) -> eight FP8 E4M3 (`Frag2`).
    #[track_caller]
    pub fn cvt_scale_pk8_fp8_bf16(&mut self, packs4: &[ValueId], scale: impl Into<Opnd>) -> ValueId {
        self.cvt_scale_pk8(CvtPk8Kind::Fp8Bf16, packs4, scale)
    }
    /// A `v_cvt_scalef32_pk8_*` of the dwords `vals` (`kind.src_dwords()` of them; f32 values are taken as their bits) gathered into one fragment.
    #[track_caller]
    pub fn cvt_scale_pk8(&mut self, kind: CvtPk8Kind, vals: &[ValueId], scale: impl Into<Opnd>) -> ValueId {
        assert_eq!(vals.len() as u32, kind.src_dwords(), "{kind:?}: {} source dwords", kind.src_dwords());
        let parts: Vec<Opnd> = vals
            .iter()
            .map(|v| Opnd::Val(if self.f.value_tys[*v as usize] == DType::F32 { self.bitcast_i32(*v) } else { *v }))
            .collect();
        let frag = self.frag_cat(&parts);
        self.cvt_scale_pk8_frag(kind, frag, scale)
    }
    /// A `v_cvt_scalef32_pk8_*` of an existing fragment (`Frag8` of f32 or `Frag4` of packed bf16).
    #[track_caller]
    pub fn cvt_scale_pk8_frag(&mut self, kind: CvtPk8Kind, srcs: impl Into<Opnd>, scale: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtScalePk8 { kind, srcs: srcs.into(), scale: scale.into() })
    }
    /// gfx1250 block-scaled WMMA.
    pub fn wmma_scaled(&mut self, kind: WmmaKind, a: impl Into<Opnd>, b: impl Into<Opnd>, c: Option<Opnd>, s: WmmaScale) -> ValueId {
        self.let_(Op::Wmma { kind, a: a.into(), b: b.into(), c, scale: Some(s), smod: 0, raw: None })
    }
    /// gfx1250 block-scaled WMMA (`scale` or `scale16`) with explicit `a_row1` and scale format codes (`WMMA_SCALE_{E8,E5M3,E4M3}`).
    #[track_caller]
    pub fn wmma_scaled_ex(
        &mut self,
        kind: WmmaKind,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: Option<Opnd>,
        sa: impl Into<Opnd>,
        sb: impl Into<Opnd>,
        a_row1: bool,
        b_row1: bool,
        a_fmt: u8,
        b_fmt: u8,
    ) -> ValueId {
        assert!(a_fmt <= 2 && b_fmt <= 2, "wmma scale format must be 0 (E8), 1 (E5M3), or 2 (E4M3)");
        let smod = (a_row1 as u8) | ((a_fmt & 3) << 1) | ((b_fmt & 3) << 3);
        let s = WmmaScale { sa: sa.into(), sb: sb.into(), b_row1 };
        self.let_(Op::Wmma { kind, a: a.into(), b: b.into(), c, scale: Some(s), smod, raw: None })
    }
    /// gfx1250 `v_cvt_scale_pk8_bf16_{fp4,fp8}` (`fp8 = false`: 8 FP4 in 1 dword -> `Frag4`; `fp8 = true`: 8 FP8 in `Frag2` -> `Frag4`).
    #[track_caller]
    pub fn dequant_pk8_bf16(&mut self, fp8: bool, src: impl Into<Opnd>, scale: impl Into<Opnd>, sel: u8) -> ValueId {
        assert!(sel < 8, "dequant_pk8_bf16: scale_sel must be in 0..8");
        self.let_(Op::DequantPk8Bf16 { fp8, src: src.into(), scale: scale.into(), sel })
    }
    /// gfx1250 `v_pk_mul_bf16` (`op_sel = [s0, s1]`, `op_sel_hi = [h0, h1]`, each 0 or 1).
    #[track_caller]
    pub fn pk_mul_bf16(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, op_sel: [u8; 2], op_sel_hi: [u8; 2]) -> ValueId {
        let sel = (op_sel[0] & 1) | ((op_sel[1] & 1) << 1) | ((op_sel_hi[0] & 1) << 2) | ((op_sel_hi[1] & 1) << 3);
        self.let_(Op::PkMulBf16 { a: a.into(), b: b.into(), sel })
    }
    pub fn mfma(&mut self, kind: MmaKind, a: impl Into<Opnd>, b: impl Into<Opnd>, c: Option<Opnd>) -> ValueId {
        self.let_(Op::Mfma { kind, a: a.into(), b: b.into(), c, scale: None })
    }
    /// Block-scaled D = A x B + C of a scaled f8f6f4 kind (`MmaKind::scaled_f8f6f4`), E8M0 scales `s`.
    #[track_caller]
    pub fn mfma_scaled(&mut self, kind: MmaKind, a: impl Into<Opnd>, b: impl Into<Opnd>, c: Option<Opnd>, s: MmaScale) -> ValueId {
        self.let_(Op::Mfma { kind, a: a.into(), b: b.into(), c, scale: Some(s) })
    }
    /// Block-scaled var = A x B + var (`zero`: var = A x B).
    #[track_caller]
    pub fn var_mfma_scaled(&mut self, var: VarId, kind: MmaKind, a: impl Into<Opnd>, b: impl Into<Opnd>, s: MmaScale, zero: bool) {
        self.push_stmt(Stmt::VarMfma { var, kind, a: a.into(), b: b.into(), scale: Some(s), zero });
    }
    /// var = A x B + var (`zero`: var = A x B).
    #[track_caller]
    pub fn var_mfma(&mut self, var: VarId, kind: MmaKind, a: impl Into<Opnd>, b: impl Into<Opnd>, zero: bool) {
        self.push_stmt(Stmt::VarMfma { var, kind, a: a.into(), b: b.into(), scale: None, zero });
    }

    // ---- capture mode (docs/weave-capture.md) ----

    /// Starts capturing: the statements emitted from now on (and the regions opened AND closed meanwhile) go into a detached buffer instead
    /// of the current block. Ids are allocated as usual, so values defined inside are usable by later code once the capture is spliced
    /// before it (the weaver orders by the dependency facts, `facts::must_order`). Captures nest (LIFO).
    #[track_caller]
    pub fn capture_begin(&mut self) -> CaptureId {
        let inner = TreeBuilder { count: self.tree.count, barriers: self.tree.barriers, ..Default::default() };
        let outer = std::mem::replace(&mut self.tree, inner);
        self.captures.push(outer);
        CaptureId(self.captures.len())
    }

    /// Ends the capture `id` (the innermost open one) and returns its statements; the regions opened inside must be closed.
    #[track_caller]
    pub fn capture_end(&mut self, id: CaptureId) -> Captured {
        assert_eq!(id.0, self.captures.len(), "kernel `{}`: capture_end out of order (captures nest LIFO)", self.f.name);
        let outer = self.captures.pop().expect("capture_end without capture_begin");
        let inner = std::mem::replace(&mut self.tree, outer);
        self.tree.count = inner.count;
        self.tree.barriers = inner.barriers;
        let nodes = inner.finish().unwrap_or_else(|e| panic!("kernel `{}`: capture: {e}", self.f.name));
        Captured { nodes }
    }

    /// Closure form: `(captured statements, closure result)`.
    #[track_caller]
    pub fn capture<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> (Captured, R) {
        let id = self.capture_begin();
        let r = f(self);
        (self.capture_end(id), r)
    }

    /// Appends captured statements to the current block (in their captured order). Splicing every capture once, in capture order, gives
    /// exactly the function a direct build gives.
    #[track_caller]
    pub fn splice(&mut self, c: Captured) {
        self.splice_nodes(c.nodes);
    }

    /// Appends nodes (of one or more captures, in a chosen order) to the current block. A tile region may not be spliced into an open tile region.
    #[track_caller]
    pub fn splice_nodes(&mut self, nodes: impl IntoIterator<Item = Node>) {
        let in_region = self.tree.open.iter().any(|f| matches!(f, Frame::Region { .. }));
        for n in nodes {
            if in_region && contains_region(&n) {
                panic!("kernel `{}`: splicing a tile region into an open tile region", self.f.name);
            }
            self.tree.cur().push(n);
        }
    }

    /// Dependency facts of captured statements in this function (value types known). A use of a register view of a loop variable (a lane /
    /// slice / bitcast of it, no instruction of its own) is also a READ of the variable: the user reads the registers at its own position.
    #[track_caller]
    pub fn facts(&self, c: &Captured) -> Vec<facts::Facts> {
        let mut fs = c.facts(&self.f);
        for f in fs.iter_mut() {
            for u in f.uses.clone() {
                if let Some(vs) = self.views.get(&u) {
                    for v in vs {
                        if !f.var_reads.contains(v) {
                            f.var_reads.push(*v);
                        }
                    }
                }
            }
        }
        fs
    }
    /// The loop variables a value is a register view of (empty when it is a value of its own).
    #[track_caller]
    pub fn view_vars(&self, v: ValueId) -> &[VarId] {
        self.views.get(&v).map_or(&[], |x| x.as_slice())
    }

    /// Statements of the flat view emitted so far (markers included).
    pub(crate) fn tree_count(&self) -> usize {
        self.tree.count
    }

    /// Appends a statement to the innermost open region (markers open / close regions); an unbalanced end panics here, at build time.
    #[track_caller]
    fn push_stmt(&mut self, st: Stmt) {
        if let Err(e) = self.tree.push(st) {
            panic!("kernel `{}`: {e}", self.f.name);
        }
    }

    /// Closure form of `begin_loop` / `end_loop`: `body` receives the loop variables.
    #[track_caller]
    pub fn loop_<R>(&mut self, inits: &[(DType, Opnd)], body: impl FnOnce(&mut Self, &[VarId]) -> R) -> R {
        let vars = self.begin_loop(inits);
        let r = body(self, &vars);
        self.end_loop();
        r
    }
    /// Closure form of `begin_if` / `end_if`.
    #[track_caller]
    pub fn if_<R>(&mut self, cond: impl Into<Opnd>, then: impl FnOnce(&mut Self) -> R) -> R {
        self.begin_if(cond);
        let r = then(self);
        self.end_if();
        r
    }
    /// Closure form of `begin_if` / `else_` / `end_if`.
    #[track_caller]
    pub fn if_else(&mut self, cond: impl Into<Opnd>, then: impl FnOnce(&mut Self), els: impl FnOnce(&mut Self)) {
        self.begin_if(cond);
        then(self);
        self.else_();
        els(self);
        self.end_if();
    }
    /// Closure form of `tile_produce` / `tile_end`.
    #[track_caller]
    pub fn produce_region<R>(&mut self, tile: &str, slot: impl Into<Opnd>, version: impl Into<Opnd>, body: impl FnOnce(&mut Self) -> R) -> R {
        self.tile_produce(tile, slot, version);
        let r = body(self);
        self.tile_end();
        r
    }

    // ---- convenience constructors -------------------------------------

    #[track_caller]
    pub fn c_i32(&mut self, v: i32) -> ValueId {
        self.let_(Op::ConstI32(v))
    }

    #[track_caller]
    pub fn c_f32(&mut self, v: f32) -> ValueId {
        self.let_(Op::ConstF32(v))
    }

    #[track_caller]
    pub fn add_i32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::AddI32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn min_i32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MinI32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn mul_i32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MulI32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn shl_i32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::ShlI32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn add_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::AddF32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn sub_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::SubF32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn mul_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MulF32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn max_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MaxF32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn xor_i32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::XorI32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn max3_f32(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::Max3F32(a.into(), b.into(), c.into()))
    }

    #[track_caller]
    pub fn exp_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::ExpF32(a.into()))
    }

    #[track_caller]
    pub fn rcp_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::RcpF32(a.into()))
    }
    /// -a (f32), folded into a source modifier where an f32 op reads it.
    #[track_caller]
    pub fn neg_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::NegF32(a.into()))
    }

    #[track_caller]
    pub fn cvt_f32_to_f16(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtF32ToF16(a.into()))
    }

    #[track_caller]
    pub fn cmp_lt_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CmpLtF32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn cmp_lt_i32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CmpLtI32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn load_u16(&mut self, base: impl Into<Opnd>, byte_off: u32) -> ValueId {
        self.let_(Op::LoadU16 { base: base.into(), byte_off })
    }

    /// Coherent (`sc1`) f32 load: reads through to the device-coherent level.
    #[track_caller]
    pub fn load_f32_coherent(&mut self, base: impl Into<Opnd>, byte_off: u32) -> ValueId {
        self.let_(Op::LoadF32Coherent { base: base.into(), byte_off })
    }

    /// `global_atomic_add` returning the OLD value, device scope. Per-lane semantics: every active lane adds ITS `value`; pass `1` in lane 0 and `0`
    /// elsewhere for a one-ticket-per-wave counter, then `read_first_lane` the result.
    #[track_caller]
    pub fn atomic_add_u32(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) -> ValueId {
        self.let_(Op::AtomicAddU32 { base: base.into(), byte_off, value: value.into() })
    }

    #[track_caller]
    pub fn store_f32_wt(&mut self, base: impl Into<Opnd>, byte_off: u32, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreF32Wt { base: base.into(), byte_off, value: value.into() });
    }

    /// Device-scope release: wait for all earlier loads/stores, write back L2 (`buffer_wbl2 sc1`), wait again.
    #[track_caller]
    pub fn fence_release(&mut self) {
        self.push_stmt(Stmt::FenceRelease { wb: true });
    }

    /// Release without the L2 write-back (valid when every shared store used `store_*_wt`).
    #[track_caller]
    pub fn fence_release_lite(&mut self) {
        self.push_stmt(Stmt::FenceRelease { wb: false });
    }

    /// Device-scope acquire: wait for the ticket, invalidate (`buffer_inv sc1`).
    #[track_caller]
    pub fn fence_acquire(&mut self) {
        self.push_stmt(Stmt::FenceAcquire { inv: true });
    }

    #[track_caller]
    pub fn fence_acquire_lite(&mut self) {
        self.push_stmt(Stmt::FenceAcquire { inv: false });
    }

    /// System-scope release fence: wait all stores, `buffer_wbl2 sc0 sc1`, wait vmcnt(0) (visible to SDMA / peers).
    #[track_caller]
    pub fn fence_system_release(&mut self) {
        self.push_stmt(Stmt::FenceSystem { wb: true, inv: false });
    }

    /// System-scope acquire fence: wait vmcnt(0), `buffer_inv sc0 sc1`, wait vmcnt(0) (drops stale L1/L2 lines).
    #[track_caller]
    pub fn fence_system_acquire(&mut self) {
        self.push_stmt(Stmt::FenceSystem { wb: false, inv: true });
    }

    /// Full `__threadfence_system()`: wait, `buffer_wbl2 sc0 sc1`, wait, `buffer_inv sc0 sc1`, wait.
    #[track_caller]
    pub fn fence_system(&mut self) {
        self.push_stmt(Stmt::FenceSystem { wb: true, inv: true });
    }

    #[track_caller]
    pub fn load_f32(&mut self, base: impl Into<Opnd>, byte_off: u32) -> ValueId {
        self.let_(Op::LoadF32 { base: base.into(), byte_off })
    }

    #[track_caller]
    pub fn ptr_add(&mut self, base: impl Into<Opnd>, byte_off: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PtrAdd { base: base.into(), byte_off: byte_off.into() })
    }

    #[track_caller]
    pub fn frag2(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Frag2(a.into(), b.into()))
    }

    /// `v_permlane32_swap`: `(a', b')` with a' = [a lanes 0..31, b lanes 0..31] and b' = [a lanes 32..63, b lanes 32..63] (lanes 32..63 of `a`
    /// exchanged with lanes 0..31 of `b`). 32-bit values.
    #[track_caller]
    pub fn permlane32_swap(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> (ValueId, ValueId) {
        let p = self.let_(Op::Permlane32Swap { a: a.into(), b: b.into() });
        (self.frag2_lane(p, 0), self.frag2_lane(p, 1))
    }

    #[track_caller]
    pub fn frag2_lane(&mut self, frag: impl Into<Opnd>, index: u8) -> ValueId {
        self.let_(Op::Frag2Lane { frag: frag.into(), index })
    }

    #[track_caller]
    pub fn frag4(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: impl Into<Opnd>,
        d: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::Frag4(a.into(), b.into(), c.into(), d.into()))
    }

    #[track_caller]
    pub fn frag4_lane(&mut self, frag: impl Into<Opnd>, index: u8) -> ValueId {
        self.let_(Op::Frag4Lane { frag: frag.into(), index })
    }

    #[track_caller]
    pub fn mfma_f16(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::MfmaF16 { a: a.into(), b: b.into(), c: c.into() })
    }

    #[track_caller]
    pub fn bitcast_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::BitcastF32(a.into()))
    }

    #[track_caller]
    pub fn bitcast_i32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::BitcastI32(a.into()))
    }

    #[track_caller]
    pub fn mfma_f16_wide(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::MfmaF16Wide { a: a.into(), b: b.into(), c: c.into() })
    }

    /// `v_mfma_f32_32x32x8_bf16`: Frag2 x Frag2 (bf16) + Frag16.
    #[track_caller]
    pub fn mfma_bf16_wide(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MfmaBf16Wide { a: a.into(), b: b.into(), c: c.into() })
    }

    #[allow(clippy::too_many_arguments)]
    /// Concatenate two Frag4 values into a Frag8 (low half first).
    /// Pack two f32 into two unsigned-normalized 16-bit values.
    #[track_caller]
    pub fn cvt_pknorm_u16_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtPknormU16(a.into(), b.into()))
    }

    /// Pack two f32 into two E4M3 fp8 bytes (upper 16 bits are zero).
    #[track_caller]
    pub fn exp2_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Exp2F32(a.into()))
    }

    #[track_caller]
    pub fn log2_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Log2F32(a.into()))
    }

    #[track_caller]
    pub fn cvt_pk_bf16_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtPkBf16F32(a.into(), b.into()))
    }

    #[track_caller]
    pub fn cat_frag8(&mut self, lo: impl Into<Opnd>, hi: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CatFrag8(lo.into(), hi.into()))
    }

    #[track_caller]
    pub fn frag8(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: impl Into<Opnd>,
        d: impl Into<Opnd>,
        e: impl Into<Opnd>,
        f: impl Into<Opnd>,
        g: impl Into<Opnd>,
        h: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::Frag8(
            a.into(),
            b.into(),
            c.into(),
            d.into(),
            e.into(),
            f.into(),
            g.into(),
            h.into(),
        ))
    }

    #[track_caller]
    pub fn mfma_scale_fp8(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        c: impl Into<Opnd>,
        scale_a: impl Into<Opnd>,
        scale_b: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::MfmaScaleFp8_32x32x64 {
            a: a.into(),
            b: b.into(),
            c: c.into(),
            scale_a: scale_a.into(),
            scale_b: scale_b.into(),
        })
    }

    #[track_caller]
    pub fn frag16_lane(&mut self, frag: impl Into<Opnd>, index: u8) -> ValueId {
        self.let_(Op::Frag16Lane { frag: frag.into(), index })
    }

    /// Sparse fp8 MFMA (`v_smfmac_f32_16x16x128_fp8_fp8`): D = compressed A x dense B + C.
    #[track_caller]
    pub fn smfmac_fp8_16x16x128(
        &mut self,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        idx: impl Into<Opnd>,
        c: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::SmfmacFp8_16x16x128 {
            a: a.into(),
            b: b.into(),
            idx: idx.into(),
            c: c.into(),
        })
    }

    /// A zero-initialised fragment of the given type.
    #[track_caller]
    pub fn frag_zero(&mut self, ty: DType) -> ValueId {
        self.let_(Op::FragZero { ty })
    }

    /// One dword read from workgroup LDS.
    #[track_caller]
    pub fn load_lds_b32(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsB32 { addr: addr.into() })
    }

    /// One dword write into workgroup LDS.
    #[track_caller]
    pub fn store_lds_b32(&mut self, addr: impl Into<Opnd>, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreLdsB32 { addr: addr.into(), value: value.into() });
    }

    /// Four dwords (16 B) read from workgroup LDS.
    #[track_caller]
    pub fn load_lds_b128(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsB128 { addr: addr.into() })
    }

    /// `ds_read_b64`: two dwords from LDS (8-byte aligned) as a `Frag2`.
    /// Wave-uniform select of two buffer descriptors (`s_cmp` + 2 x `s_cselect_b64`, no branch): `cond` must be a (possibly negated) signed compare
    /// of wave-uniform integers. The GPU-semantics verifier proves every access through the result against BOTH descriptors.
    #[track_caller]
    pub fn select_uniform_rsrc(&mut self, cond: impl Into<Opnd>, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Select { ty: DType::Rsrc, cond: cond.into(), a: a.into(), b: b.into() })
    }
    /// Wave-uniform select of two SGPR pointers (kernarg pointers or uniform pointer arithmetic; `s_cmp` + `s_cselect_b64`). Accesses through the
    /// result are proven against BOTH pointers' extents.
    #[track_caller]
    pub fn select_uniform_ptr(&mut self, cond: impl Into<Opnd>, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Select { ty: DType::Ptr, cond: cond.into(), a: a.into(), b: b.into() })
    }

    #[track_caller]
    pub fn load_lds_b64(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsB64 { addr: addr.into() })
    }

    /// Four dwords (16 B) write into workgroup LDS.
    /// Transposing 8-bit LDS read into two dwords per lane.
    /// 16-byte global load into a `Frag4`.
    #[track_caller]
    pub fn load_b128(&mut self, base: impl Into<Opnd>, byte_off: u32) -> ValueId {
        self.let_(Op::LoadGlobalB128 { base: base.into(), byte_off })
    }

    /// Four transposing reads into one `Frag8` (bytes 8r..8r+7 from the r-th address).
    #[track_caller]
    pub fn load_lds_tr_b8x4(
        &mut self,
        a0: impl Into<Opnd>,
        a1: impl Into<Opnd>,
        a2: impl Into<Opnd>,
        a3: impl Into<Opnd>,
    ) -> ValueId {
        self.let_(Op::LoadLdsTr4B8 { addrs: [a0.into(), a1.into(), a2.into(), a3.into()] })
    }

    /// Two 16-byte LDS reads into the low and high half of one `Frag8`.
    #[track_caller]
    pub fn load_lds_b128x2(&mut self, lo: impl Into<Opnd>, hi: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsB128x2 { lo: lo.into(), hi: hi.into() })
    }

    #[track_caller]
    pub fn partner_max_f32(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PartnerMaxF32(a.into()))
    }
    #[track_caller]
    pub fn frag2_dup(&mut self, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::Frag2Dup(a.into()))
    }
    #[track_caller]
    pub fn pk_add_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PkAddF32(a.into(), b.into()))
    }
    #[track_caller]
    pub fn pk_mul_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PkMulF32(a.into(), b.into()))
    }
    #[track_caller]
    pub fn cvt_pk_fp8x4_f32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>, d: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtPkFp8x4F32(a.into(), b.into(), c.into(), d.into()))
    }
    #[track_caller]
    pub fn var_mfma_scale_c(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>, scale_a: impl Into<Opnd>, scale_b: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarMfmaScaleC { var, a: a.into(), b: b.into(), c: c.into(), scale_a: scale_a.into(), scale_b: scale_b.into() });
    }

    /// Unscaled fp8 MFMA `a x b + c` (value form; c = frag_zero gives the zero-accumulator instruction).
    #[track_caller]
    pub fn mfma_fp8_32x32x64(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MfmaFp8_32x32x64 { a: a.into(), b: b.into(), c: c.into() })
    }
    /// `var += a x b` (unscaled fp8, in place).
    #[track_caller]
    pub fn var_mfma_fp8_32x32x64(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarMfmaFp8 { var, a: a.into(), b: b.into() });
    }
    /// `var = a x b` (unscaled fp8, zero accumulator).
    #[track_caller]
    pub fn var_mfma_fp8_32x32x64_z(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarMfmaFp8Z { var, a: a.into(), b: b.into() });
    }
    /// `var = a x b + c` (unscaled fp8; c a separate Frag16 value).
    #[track_caller]
    pub fn var_mfma_fp8_32x32x64_c(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarMfmaFp8C { var, a: a.into(), b: b.into(), c: c.into() });
    }
    #[track_caller]
    pub fn var_scale_lane(&mut self, var: VarId, index: u8, scalar: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarScaleLane { var, index, scalar: scalar.into() });
    }

    /// `var.lane[index] = value` (32-bit value into one dword of a fragment variable).
    #[track_caller]
    pub fn var_set_lane(&mut self, var: VarId, index: u8, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarSetLane { var, index, value: value.into() });
    }

    /// Dwords 8 half .. 8 half + 7 of the Frag16 variable `var` as a Frag8 operand without a copy (see `Op::VarSlice8`).
    #[track_caller]
    pub fn var_slice8(&mut self, var: VarId, half: u8) -> ValueId {
        assert!(half < 2, "var_slice8: half is 0 or 1");
        self.let_(Op::VarSlice8 { var, half })
    }
    /// Dwords 4 idx .. 4 idx + 3 of a Frag8 / Frag16 variable as a Frag4 operand without a copy (see `Op::VarSlice4`).
    #[track_caller]
    pub fn var_slice4(&mut self, var: VarId, idx: u8) -> ValueId {
        self.let_(Op::VarSlice4 { var, idx })
    }
    #[track_caller]
    pub fn perm_b32(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, sel: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PermB32(a.into(), b.into(), sel.into()))
    }
    #[track_caller]
    pub fn pk_sub_u16(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PkSubU16(a.into(), b.into()))
    }
    #[track_caller]
    pub fn cvt_pknorm_pair(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtPknormPair(a.into(), b.into()))
    }
    #[track_caller]
    pub fn cvt_p8x4_from_u16(&mut self, u0: impl Into<Opnd>, u1: impl Into<Opnd>, scale: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtP8x4FromU16(u0.into(), u1.into(), scale.into()))
    }
    #[track_caller]
    pub fn cvt_pknorm_p8x4(&mut self, a: impl Into<Opnd>, b: impl Into<Opnd>, c: impl Into<Opnd>, d: impl Into<Opnd>, scale: impl Into<Opnd>) -> ValueId {
        self.let_(Op::CvtPknormP8x4(a.into(), b.into(), c.into(), d.into(), scale.into()))
    }
    #[track_caller]
    pub fn var_add_pk(&mut self, var: VarId, pair: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarAddPk { var, pair: pair.into() });
    }
    #[track_caller]
    pub fn var_mfma_f16_z(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarMfmaF16Z { var, a: a.into(), b: b.into() });
    }
    #[track_caller]
    pub fn var_scale_pk(&mut self, var: VarId, pair: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarScalePk { var, pair: pair.into() });
    }

    /// `var = scaled_mfma(a, b, var)` in place.
    #[track_caller]
    pub fn var_mfma_scale(
        &mut self,
        var: VarId,
        a: impl Into<Opnd>,
        b: impl Into<Opnd>,
        scale_a: impl Into<Opnd>,
        scale_b: impl Into<Opnd>,
    ) {
        self.push_stmt(Stmt::VarMfmaScale {
            var,
            a: a.into(),
            b: b.into(),
            scale_a: scale_a.into(),
            scale_b: scale_b.into(),
            opsel: 0,
        });
    }

    /// `var += v_mfma_scale_f32_32x32x64_f8f6f4(a, b; scale_a.byte[byte_a], scale_b.byte[byte_b])` in place: the scale operands are whole dwords and
    /// the instruction's op_sel / op_sel_hi pick the E8M0 byte (no VALU byte extraction; the vendor's form).
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn var_mfma_scale_sel(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>, scale_a: impl Into<Opnd>, scale_b: impl Into<Opnd>, byte_a: u8, byte_b: u8) {
        assert!(byte_a < 4 && byte_b < 4, "scale byte select is 0..3");
        self.push_stmt(Stmt::VarMfmaScale { var, a: a.into(), b: b.into(), scale_a: scale_a.into(), scale_b: scale_b.into(), opsel: byte_a | (byte_b << 4) });
    }

    /// `var += smfmac_16x16x128_fp8_fp8(a, b, idx)`: accumulate into a `Frag4` loop variable in place.
    #[track_caller]
    pub fn var_smfmac_fp8(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>, idx: impl Into<Opnd>) {
        self.push_stmt(Stmt::VarSmfmac { var, a: a.into(), b: b.into(), idx: idx.into() });
    }

    /// `var += v_mfma_scale_f32_16x16x128_f8f6f4(a, b; scale_a.byte[byte_a], scale_b.byte[byte_b])` on a `Frag4` loop variable.
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn var_mfma_scale16(&mut self, var: VarId, a: impl Into<Opnd>, b: impl Into<Opnd>, scale_a: impl Into<Opnd>, scale_b: impl Into<Opnd>, byte_a: u8, byte_b: u8) {
        assert!(byte_a < 4 && byte_b < 4, "scale byte select is 0..3");
        self.push_stmt(Stmt::VarMfmaScale16 { var, a: a.into(), b: b.into(), scale_a: scale_a.into(), scale_b: scale_b.into(), opsel: byte_a | (byte_b << 4) });
    }

    /// Update several loop variables in place: the i-th `Seq::inout` port is bound to `vars[i]`.
    #[track_caller]
    pub fn var_asm_n(&mut self, vars: &[VarId], block: amdgpu_safeasm::AsmBlock, inputs: &[Opnd]) {
        self.push_stmt(Stmt::VarAsmN { vars: vars.to_vec(), block: std::sync::Arc::new(block), inputs: inputs.to_vec() });
    }

    #[track_caller]
    pub fn load_lds_tr_b8(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsTrB8 { addr: addr.into() })
    }

    /// gfx1250 `ds_load_tr4_b64` (4-bit elements, 8 bytes per lane) -> `Frag2`
    #[track_caller]
    pub fn load_lds_tr4_b64(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsTr4B64 { addr: addr.into() })
    }

    /// gfx1250 `ds_load_tr16_b128` (16-bit elements, 16 bytes per lane) -> `Frag4`
    #[track_caller]
    pub fn load_lds_tr16_b128(&mut self, addr: impl Into<Opnd>) -> ValueId {
        self.let_(Op::LoadLdsTr16B128 { addr: addr.into() })
    }

    #[track_caller]
    pub fn store_lds_b128(&mut self, addr: impl Into<Opnd>, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreLdsB128 { addr: addr.into(), value: value.into() });
    }

    /// `ds_write_b64`: a `Frag2` into LDS (8-byte aligned).
    #[track_caller]
    pub fn store_lds_b64(&mut self, addr: impl Into<Opnd>, value: impl Into<Opnd>) {
        self.push_stmt(Stmt::StoreLdsB64 { addr: addr.into(), value: value.into() });
    }

    /// Broadcast lane 0 of a vector value into a scalar register.
    #[track_caller]
    pub fn read_first_lane(&mut self, v: impl Into<Opnd>) -> ValueId {
        self.let_(Op::ReadFirstLane(v.into()))
    }
    /// Exact mode: an authored `v_mov_b32` (the result is `a`, in a VGPR).
    #[track_caller]
    pub fn mov_v(&mut self, ty: DType, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MovV { ty, a: a.into() })
    }
    /// Exact mode: an authored `s_mov_b32` (the result is the wave-uniform `a`, in an SGPR).
    #[track_caller]
    pub fn mov_s(&mut self, ty: DType, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::MovS { ty, a: a.into() })
    }

    /// `v_mov_b32_dpp quad_perm:[p0,p1,p2,p3]`: lane `l` gets lane `4 (l / 4) + perm[l % 4]` of `x` (a 32-bit value; e.g. `[1,0,3,2]` swaps
    /// neighbours, `[2,3,0,1]` swaps pairs). The result is a U32 bit pattern.
    #[track_caller]
    /// gfx1250 lane permute (`Op::Permlane`): `a` / `b` per `kind` (see there), the result starting as `old`.
    pub fn permlane(&mut self, kind: PermlaneKind, x: impl Into<Opnd>, a: impl Into<Opnd>, b: impl Into<Opnd>, old: impl Into<Opnd>, fi: bool, bc: bool) -> ValueId {
        self.let_(Op::Permlane { kind, x: x.into(), a: a.into(), b: b.into(), old: old.into(), fi, bc })
    }
    /// gfx1250 `v_permlane_xor_b32`: lane `i` of a group of `group` lanes reads lane `i ^ mask` of `x` (a full permutation: the 32-bit result is the bit pattern of `x`'s element; no `old`, no select). The cross-lane
    /// exchange of a wave32 (`mask = 16, group = 32`: the two 16-lane rows) is ONE VALU instruction: prefer it, a DPP control or `permlane16_swap` to LDS (`ds_bpermute`) inside a wave.
    #[track_caller]
    pub fn permlane_xor(&mut self, x: impl Into<Opnd>, mask: i32, group: i32) -> ValueId {
        let x = x.into();
        self.permlane(PermlaneKind::Xor, x, mask, group, x, false, false)
    }
    /// gfx1250 `v_permlane_bcast_b32`: every lane of a group of `group` lanes reads lane `lane` of its group (a broadcast; the result is the bit pattern of `x`'s element).
    #[track_caller]
    pub fn permlane_bcast(&mut self, x: impl Into<Opnd>, lane: i32, group: i32) -> ValueId {
        let x = x.into();
        self.permlane(PermlaneKind::Bcast, x, lane, group, x, false, false)
    }
    /// gfx1250 `v_permlane_idx_gen_b32`.
    pub fn permlane_idx_gen(&mut self, x: impl Into<Opnd>, a: impl Into<Opnd>) -> ValueId {
        self.let_(Op::PermlaneIdxGen { x: x.into(), a: a.into() })
    }
    pub fn dpp_quad_perm(&mut self, x: impl Into<Opnd>, perm: [u8; 4]) -> ValueId {
        assert!(perm.iter().all(|p| *p < 4), "dpp_quad_perm: lane selectors are 0..3");
        self.let_(Op::DppQuadPerm { x: x.into(), perm })
    }

    /// `s_waitcnt lgkmcnt(count)`.
    #[track_caller]
    pub fn wait_lds(&mut self, count: u8) {
        self.push_stmt(Stmt::WaitLds { count });
    }

    /// `s_barrier`.
    #[track_caller]
    /// gfx1250: `s_barrier_signal id` (-1 work-group, -3 cluster, 1..=16 named); the verifier (`gpu_verify_1250`) checks the id.
    /// gfx1250: `s_wait_<counter>cnt n`.
    pub fn wait_counter(&mut self, counter: WaitCtr, count: u8) {
        self.push_stmt(Stmt::WaitCounter { counter, count });
    }

    /// gfx1250: `s_setreg_imm32_b32 hwreg(id, offset, size), value` (a mode / state register field; see `SysOp::SetRegImm`).
    pub fn set_reg_imm(&mut self, id: u32, offset: u32, size: u32, value: u32) {
        assert!(id < 64 && offset < 32 && (1..=32).contains(&size));
        self.push_stmt(Stmt::Sys { op: SysOp::SetRegImm, imm: id | offset << 6 | (size - 1) << 11, imm2: value, reads: Vec::new() });
    }

    /// gfx1250 exact mode: the wave's scheduling mode (see `Stmt::SetSchedMode`).
    pub fn set_sched_mode(&mut self, mode: u8) {
        self.push_stmt(Stmt::SetSchedMode { mode });
    }

    /// gfx1250: `s_wait_alu imm` (see `Stmt::WaitAlu`).
    pub fn wait_alu(&mut self, imm: u16) {
        self.push_stmt(Stmt::WaitAlu { imm });
    }

    /// gfx1250 exact mode: `s_set_vgpr_msb imm`.
    pub fn set_vgpr_msb(&mut self, imm: u16) {
        self.push_stmt(Stmt::SetVgprMsb { imm });
    }

    /// gfx1250: initialise named barrier `id` for `members` waves.
    pub fn barrier_init(&mut self, id: i32, members: u8) {
        self.push_stmt(Stmt::BarrierInit { id, members });
    }

    /// gfx1250: join named barrier `id`.
    pub fn barrier_join(&mut self, id: i32) {
        self.push_stmt(Stmt::BarrierJoin { id });
    }

    /// gfx1250: leave the joined named barrier.
    pub fn barrier_leave(&mut self) {
        self.push_stmt(Stmt::BarrierLeave);
    }

    /// gfx1250: the cluster-wide barrier (see `Stmt::ClusterBarrier`).
    pub fn cluster_barrier(&mut self) {
        self.push_stmt(Stmt::ClusterBarrier);
    }

    pub fn barrier_signal(&mut self, id: i32) {
        self.push_stmt(Stmt::BarrierSignal { id });
    }

    /// gfx1250 launch fact for the hang-safety verifier: barrier `id` is signalled by `per_wg` waves of every work-group per phase (e.g. the cluster barrier: exactly 1). A TRUSTED
    /// item: the verifier proves the count itself when the signalling condition is a function of the wave id, and requires this declaration (listed by `trusted_items`) when it cannot.
    pub fn barrier_signal_count(&mut self, id: i32, per_wg: u32) {
        self.f.kd.push((format!("g5:signals_per_wg:{id}"), per_wg as i64));
    }

    /// gfx1250 launch fact for the tile-protocol verifier: the wave-uniform runtime ifs INSIDE this kernel's loops (e.g. "stage the next tile or not" with matching wait counts) are explored per simulated
    /// iteration (each occurrence a decision, at most 6 per path) instead of being rejected as unsupported. A TRUSTED, listed limit: only the simulated iterations are covered, not every sequence of
    /// outcomes over a longer run.
    pub fn loop_ifs_explored(&mut self) {
        self.f.kd.push(("g5:loop_ifs_explored".to_string(), 1));
    }

    /// gfx1250 launch fact for the tile-protocol verifier: the outermost loop of this kernel is the TILE LOOP of a persistent kernel, whose body (the K pipeline and the epilogue) is self-contained:
    /// the verifier simulates the body once and CHECKS that it ends quiescent (every tensor operation drained, a barrier after the last LDS access) instead of unrolling the loop.
    pub fn persistent_tile_loop(&mut self) {
        self.f.kd.push(("g5:persistent_tile_loop".to_string(), 1));
    }

    /// PROTOTYPE launch fact (trusted, listed): the tile body may end with tensor STORES outstanding (the next tile's epilogue waits for them before it rewrites the staging region, and the
    /// kernel drains after the loop); the protocol's quiescence check does not require a drain at the end of the body.
    /// The persistent tile loop in its CARRY form (with `persistent_tile_loop`): the body issues the next tile's first stage (a top-level `if`
    /// late in the body) and the first tile's under its prologue `if` (the first top-level `if` with tile markers); gpu_protocol checks that
    /// the two stages produce the same slots (versions shifted by a constant), that nothing of the body precedes the prologue, that the
    /// carried stage's bytes are untouched after its issue, and that the rest of the body ends quiescent (GV-TILE-CARRY).
    pub fn persistent_tile_carry(&mut self) {
        self.f.kd.push(("g5:persistent_tile_carry".to_string(), 1));
    }
    /// `persistent_tile_carry` with `k` carried stages (a deeper ring: the last `k` top-level marker `if`s of the body are the carry `if`s, one
    /// stage each, together reproducing the prologue's stages; e.g. `k = R - 1` for an R-slot ring of one-window stages)
    pub fn persistent_tile_carry_stages(&mut self, k: u32) {
        self.f.kd.push(("g5:persistent_tile_carry".to_string(), k.max(1) as i64));
    }
    /// Launch contract for the tile protocol: the outermost pipelined loop (the K loop) runs a multiple of `m` iterations (the host must
    /// check it, e.g. K a multiple of two ring windows); gpu_protocol simulates only those counts and lists the assumption (GV-ASSUME).
    pub fn loop_trip_multiple(&mut self, m: u32) {
        self.loop_trip(m, 0);
    }
    /// `loop_trip_multiple` with a residue: the loop runs `m k + r` iterations (e.g. a peeled last window: K windows = loop iterations + 1).
    pub fn loop_trip(&mut self, m: u32, r: u32) {
        self.f.kd.push(("g5:loop_trip_multiple".to_string(), m as i64));
        self.f.kd.push(("g5:loop_trip_residue".to_string(), r as i64));
    }
    pub fn persistent_tile_overlap_stores(&mut self) {
        self.f.kd.push(("g5:persistent_tile_overlap_stores".to_string(), 1));
    }

    /// gfx1250 launch fact for the hang-safety verifier: the tensor descriptors of this kernel are built by the HOST (kernarg words), so their global base and extent cannot be proved
    /// (GV-TDM-PROV / GV-GLB-*). A TRUSTED item, listed by `trusted_items`; for evidence / probe kernels only.
    pub fn tdm_host_descriptor(&mut self) {
        self.f.kd.push(("g5:tdm_host_descriptor".to_string(), 1));
    }

    /// gfx1250 launch fact for the hang-safety verifier (`GV-1250-BAR-COUNT`): every wave waits on barrier `id` the same number of times per phase even though the waves wait in different loops
    /// (different wave paths that iterate the same trip count). A TRUSTED item (listed by `trusted_items`): the verifier cannot compare loop trip counts.
    pub fn barrier_wait_trips_match(&mut self, id: i32) {
        self.f.kd.push((format!("g5:wait_trips_match:{id}"), 1));
    }

    /// gfx1250: `global_load_async_to_lds_b128 lds, vaddr, off offset:imm`: each lane copies 16 bytes from its 64-bit address `vaddr` + imm to
    /// LDS byte `lds` + imm, asynchronously (completed by `wait_counter(WaitCtr::Async, n)`).
    pub fn load_async_lds_b128(&mut self, lds: impl Into<Opnd>, vaddr: impl Into<Opnd>, imm: u32) {
        self.push_stmt(Stmt::LoadAsyncLds { lds: lds.into(), vaddr: vaddr.into(), imm });
    }

    /// gfx1250: `global_store_async_from_lds_b128 vaddr, lds, off offset:imm`: each lane copies 16 bytes from LDS byte `lds` + imm to its 64-bit
    /// address `vaddr` + imm, asynchronously (completed by `wait_counter(WaitCtr::Async, n)`).
    pub fn store_async_lds_b128(&mut self, lds: impl Into<Opnd>, vaddr: impl Into<Opnd>, imm: u32) {
        self.push_stmt(Stmt::StoreAsyncLds { lds: lds.into(), vaddr: vaddr.into(), imm });
    }

    /// gfx1250: the shader-clock cycle counter (`s_get_shader_cycles_u64`), a wave-uniform 64-bit value (as a Ptr-typed pair; `PtrLo` gives
    /// the low word). A debugging / timing aid.
    pub fn shader_cycles(&mut self) -> ValueId {
        self.let_(Op::SysVal { op: SysValOp::ShaderCycles, imm: 0 })
    }

    /// gfx1250: the program counter (`s_get_pc_i64`), a wave-uniform 64-bit value.
    pub fn get_pc(&mut self) -> ValueId {
        self.let_(Op::SysVal { op: SysValOp::GetPc, imm: 0 })
    }

    /// gfx1250: `global_prefetch_b8 voff, base (+ offset)`: a one-byte-per-lane prefetch of `base + voff` (`base` a wave-uniform pointer). No data returns, but a bad address is a translation
    /// fault reported to the host: the bounds rule proves it like a global load.
    pub fn prefetch_global(&mut self, voff: impl Into<Opnd>, base: impl Into<Opnd>, offset: u32) {
        self.push_stmt(Stmt::Sys { op: SysOp::PrefetchGlobal, imm: offset, imm2: 0, reads: vec![voff.into(), base.into()] });
    }

    /// gfx1250: MODE.SCALAR_PREFETCH_EN = 1 (`s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1`): without it every `s_prefetch_*` is a NOP
    /// (CDNA5 ISA 8.5 / the MODE register table).
    pub fn enable_scalar_prefetch(&mut self) {
        self.push_stmt(Stmt::Sys { op: SysOp::SetRegImm, imm: 1 | (24 << 6), imm2: 1, reads: vec![] });
    }

    /// gfx1250: `s_prefetch_inst pc, offset, count, 0`: a hint to fetch `count + 1` instruction-cache lines from `pc + offset` (no effect on
    /// values or memory; `count` a wave-uniform value).
    pub fn prefetch_inst(&mut self, pc: impl Into<Opnd>, offset: u32, count: impl Into<Opnd>) {
        self.push_stmt(Stmt::Sys { op: SysOp::PrefetchInst, imm: offset, imm2: 0, reads: vec![pc.into(), count.into()] });
    }

    /// gfx1250: `s_sleep imm`: sleep for 64 x `imm` clocks (a FINITE sleep: the indefinite forms are rejected by `GV-1250-SLEEP`).
    pub fn sleep(&mut self, imm: u32) {
        assert!(imm < 0x8000, "a finite sleep: the high bit makes it indefinite");
        self.push_stmt(Stmt::Sys { op: SysOp::Sleep, imm, imm2: 0, reads: vec![] });
    }

    /// gfx1250: `s_prefetch_inst pc, offset, soffset, len`: fetch `len + 1` instruction-cache lines from `pc + offset` (`len` 0..=31; a hint: no effect
    /// on values or memory). `zero` = `Opnd::I32(0)` emits the `null` soffset (no register: GV-1250-PREFETCH-BOUNDS sees the offset in place).
    pub fn prefetch_inst_len(&mut self, pc: impl Into<Opnd>, offset: u32, zero: impl Into<Opnd>, len: u32) {
        self.push_stmt(Stmt::Sys { op: SysOp::PrefetchInst, imm: offset, imm2: len, reads: vec![pc.into(), zero.into()] });
    }

    /// gfx1250: `s_barrier_wait id` (the operand is an inline constant by construction).
    pub fn barrier_wait(&mut self, id: i32) {
        self.push_stmt(Stmt::BarrierWait { id });
    }

    /// gfx1250: wait for the tensor operations of this wave (at most `count` outstanding).
    pub fn wait_tensor(&mut self, count: u8) {
        self.push_stmt(Stmt::WaitTensor { count });
    }

    /// gfx1250: eight uniform words in consecutive SGPRs (a tensor descriptor's group 1).
    pub fn sgpr_cat8(&mut self, words: [Opnd; 8]) -> ValueId {
        self.let_(Op::SgprCat8 { words })
    }

    /// `tensor_desc_2d` for TDM 2D Gather with 32-bit row indices (`g0[0] = 0xc000_0001`: valid + 32-bit gather mode); pass `(g2, g3)` (4 int32
    /// row indices each, 8 gathered rows total) to `tensor_load_to_lds`.
    pub fn tensor_desc_2d_gather(&mut self, t: &TensorTile, base: Opnd, byte_off: Opnd, lds_addr: Opnd) -> (ValueId, ValueId) {
        let (_, g1) = self.tensor_desc_2d(t, base, byte_off, lds_addr);
        let p = self.let_(Op::PtrAdd { base, byte_off });
        let lo = self.let_(Op::PtrLo(Opnd::Val(p)));
        let hi = self.let_(Op::PtrHi(Opnd::Val(p)));
        let hm = self.let_(Op::AndI32(Opnd::Val(hi), Opnd::I32(0x01ff_ffff)));
        let w3 = self.let_(Op::AddI32(Opnd::Val(hm), Opnd::I32(0x8000_0000u32 as i32)));
        let g0 = self.let_(Op::RsrcCat { words: [Opnd::I32(0xc000_0001u32 as i32), lds_addr, Opnd::Val(lo), Opnd::Val(w3)] });
        (g0, g1)
    }

    /// gfx1250: the tensor descriptor groups 0 and 1 of a 1-D / 2-D tile `t` whose first element is at `base + byte_off` (a uniform pointer
    /// and offset) and lands at LDS byte `lds_addr` (uniform). Returns (g0, g1) for `tensor_load_to_lds` / `tensor_store_from_lds`.
    /// Every word is a uniform scalar value; words of constants fold.
    pub fn tensor_desc_2d(&mut self, t: &TensorTile, base: Opnd, byte_off: Opnd, lds_addr: Opnd) -> (ValueId, ValueId) {
        self.tensor_desc_2d_m(t, base, byte_off, lds_addr, None)
    }

    /// `tensor_desc_2d` with a COMPUTED workgroup (multicast) mask: group 1 word 0 = the constant fields | `mask` (a uniform value whose bits 15:0 are the mask, bits above must be zero: `and` it with
    /// 0xffff so the verifier can see it). `t.wg_mask` must be 0.
    pub fn tensor_desc_2d_m(&mut self, t: &TensorTile, base: Opnd, byte_off: Opnd, lds_addr: Opnd, mask: Option<Opnd>) -> (ValueId, ValueId) {
        assert!(mask.is_none() || t.wg_mask == 0, "a computed multicast mask replaces the static one");
        let ds = match t.data_size {
            1 => 0u32,
            2 => 1,
            4 => 2,
            8 => 3,
            d => panic!("tensor data_size {d}: 1, 2, 4 or 8 bytes"),
        };
        let (pad_en, pi, pa) = match t.pad {
            None => (0u32, 0u32, 0u32),
            Some((iv, am)) => {
                assert!(iv.is_power_of_two() && (2..=256).contains(&iv) && (1..=128).contains(&am), "tensor padding: interval 2..256 (power of two), amount 1..128 dwords");
                (1, iv.trailing_zeros() - 1, am as u32 - 1)
            }
        };
        // group 0: [1:0] count = 1, [63:32] lds_addr, [120:64] global_addr (57 bits), [127:126] type = 2
        let p = self.let_(Op::PtrAdd { base, byte_off });
        let lo = self.let_(Op::PtrLo(Opnd::Val(p)));
        let hi = self.let_(Op::PtrHi(Opnd::Val(p)));
        let hm = self.let_(Op::AndI32(Opnd::Val(hi), Opnd::I32(0x01ff_ffff)));
        // (the fields of a word are disjoint: `+` is `|`, and stays in SALU)
        let w3 = self.let_(Op::AddI32(Opnd::Val(hm), Opnd::I32(0x8000_0000u32 as i32)));
        let g0 = self.let_(Op::RsrcCat { words: [Opnd::I32(1), lds_addr, Opnd::Val(lo), Opnd::Val(w3)] });
        // group 1 (256 bits): see the field table of CDNA5 ISA Table 63
        let w0 = t.wg_mask as u32 | ds << 16 | pad_en << 20 | pi << 22 | pa << 25;
        let w0o = match mask {
            None => Opnd::I32(w0 as i32),
            // (the fields are disjoint: `+` is `|` and stays in SALU)
            Some(m) => Opnd::Val(self.let_(Op::AddI32(Opnd::I32(w0 as i32), m))),
        };
        let c = |x: Opnd| match x {
            Opnd::I32(v) => Some(v as u32),
            _ => None,
        };
        // a word = (a >> sa) | (b << sb), folded when both are constants
        let mut word = |s: &mut Self, a: Option<(Opnd, u32)>, b: Option<(Opnd, u32)>, k: u32| -> Opnd {
            let part = |s: &mut Self, x: Option<(Opnd, u32)>, left: bool| -> Option<Opnd> {
                let (o, sh) = x?;
                Some(match c(o) {
                    Some(v) => Opnd::I32((if left { v << sh } else { v >> sh }) as i32),
                    None if sh == 0 => o,
                    None => Opnd::Val(if left { s.let_(Op::ShlI32(o, Opnd::I32(sh as i32))) } else { s.let_(Op::LshrI32(o, Opnd::I32(sh as i32))) }),
                })
            };
            let pa = part(s, a, false);
            let pb = part(s, b, true);
            let mut acc = Opnd::I32(k as i32);
            for x in [pa, pb].into_iter().flatten() {
                acc = match (c(acc), c(x)) {
                    (Some(u), Some(v)) => Opnd::I32((u | v) as i32),
                    (Some(0), None) => x,
                    _ => Opnd::Val(s.let_(Op::AddI32(acc, x))),
                };
            }
            acc
        };
        let [d0, d1] = t.tensor_dim;
        let w1 = word(self, None, Some((d0, 16)), 0);
        let w2 = word(self, Some((d0, 16)), Some((d1, 16)), 0);
        let w3g = word(self, Some((d1, 16)), None, (t.tile[0] as u32) << 16);
        let w4 = Opnd::I32((t.tile[1] as u32) as i32);
        let w5 = t.stride0;
        let g1 = self.let_(Op::SgprCat8 { words: [w0o, w1, w2, w3g, w4, w5, Opnd::I32(0), Opnd::I32(0)] });
        (g0, g1)
    }

    /// gfx1250 TDM load (see `Stmt::TensorLoadToLds`).
    pub fn tensor_load_to_lds(&mut self, g0: Opnd, g1: Opnd, g23: Option<(Opnd, Opnd)>, cpol: TdmCpol) {
        self.push_stmt(Stmt::TensorLoadToLds { g0, g1, g2: g23.map(|x| x.0), g3: g23.map(|x| x.1), cpol, raw: None });
    }

    /// gfx1250: ONE tensor load per wave, its operand chosen by a wave-uniform selector `sel` (e.g. the wave index): the wave whose `sel` is
    /// `k` issues `arms[k]` (a selector >= arms.len() - 1 issues the last arm). In the IR this is the chain
    /// `if sel == 0 { produce(arm 0) } else if sel == 1 { produce(arm 1) } ... else { produce(last arm) }`, each arm one tile-produce region
    /// holding one `tensor_load_to_lds` - so the verifier reasons per wave about which tile / slot / version each wave's operation produces,
    /// the descriptor bounds of every arm, the multicast requests per operand, and each wave's own tensor counter. Every descriptor is
    /// computed BEFORE the chain (the arms hold nothing else). With the `tdmsel` lowering token (gfx1250) the chain is if-converted: the
    /// descriptor words that differ between the arms are selected with `s_cmp_eq_u32` + `s_cselect_b32` (no branch) and one
    /// `tensor_load_to_lds` is issued; without it the chain is lowered as branches. Both are the same per-wave program.
    pub fn tensor_load_by_wave(&mut self, sel: Opnd, arms: &[TdmArm], cpol: TdmCpol) {
        assert!(arms.len() >= 2, "tensor_load_by_wave: at least two arms");
        let conds: Vec<ValueId> = (0..arms.len() - 1).map(|k| self.cmp(CmpPred::Eq, CmpTy::I32, sel, Opnd::I32(k as i32))).collect();
        for (k, c) in conds.iter().enumerate() {
            self.begin_if(Opnd::Val(*c));
            let a = &arms[k];
            self.tile_produce(&a.tile, a.slot, a.version);
            self.tensor_load_to_lds(a.g0, a.g1, None, cpol);
            self.tile_end();
            self.else_();
        }
        let a = arms.last().unwrap();
        self.tile_produce(&a.tile, a.slot, a.version);
        self.tensor_load_to_lds(a.g0, a.g1, None, cpol);
        self.tile_end();
        for _ in 0..conds.len() {
            self.end_if();
        }
    }

    /// gfx1250 TDM load / store whose instruction words are given verbatim (an exact replay; the groups still name what it reads).
    pub fn tensor_op_raw(&mut self, load: bool, g0: Opnd, g1: Opnd, g23: Option<(Opnd, Opnd)>, cpol: TdmCpol, raw: [u32; 3]) {
        let (g2, g3) = (g23.map(|x| x.0), g23.map(|x| x.1));
        self.push_stmt(if load {
            Stmt::TensorLoadToLds { g0, g1, g2, g3, cpol, raw: Some(raw) }
        } else {
            Stmt::TensorStoreFromLds { g0, g1, g2, g3, cpol, raw: Some(raw) }
        });
    }

    /// gfx1250 TDM store (see `Stmt::TensorStoreFromLds`).
    pub fn tensor_store_from_lds(&mut self, g0: Opnd, g1: Opnd, g23: Option<(Opnd, Opnd)>, cpol: TdmCpol) {
        self.push_stmt(Stmt::TensorStoreFromLds { g0, g1, g2: g23.map(|x| x.0), g3: g23.map(|x| x.1), cpol, raw: None });
    }

    pub fn wait_vm(&mut self, count: u8) {
        self.push_stmt(Stmt::WaitVm { count });
    }
    /// Scheduler directive, the analogue of ``__builtin_amdgcn_sched_group_barrier(mask, size, sync)``. Consecutive directives of one basic block form the issue
    /// pipeline of that block: group 1 = the next ``size`` instructions of the ``mask`` class (in program order, among those not placed yet), then group 2, ...;
    /// everything a selected instruction depends on is pulled in just before it, every register / memory / barrier dependence is respected, and the instructions
    /// no group selects follow in program order. Honoured by the scheduler of ``CompileProfile::Gemm`` (or explicit ``sched_opts``); otherwise ignored.
    /// Mask bits as in LLVM: ``SCHED_ALU`` 0x1 (any ALU incl. MFMA), ``SCHED_VALU`` 0x2, ``SCHED_SALU`` 0x4, ``SCHED_MFMA`` 0x8, ``SCHED_VMEM`` 0x10,
    /// ``SCHED_VMEM_READ`` 0x20 (buffer/global loads, LDS-DMA included), ``SCHED_VMEM_WRITE`` 0x40, ``SCHED_DS`` 0x80, ``SCHED_DS_READ`` 0x100, ``SCHED_DS_WRITE`` 0x200,
    /// ``SCHED_TRANS`` 0x400 (transcendental VALU ops: ``v_exp``, ``v_rcp``, ``v_rsq``, ``v_log``, ``v_sqrt``).
    #[track_caller]
    pub fn sched_group_barrier(&mut self, mask: u32, size: u32, sync: u32) {
        self.push_stmt(Stmt::SchedGroup { mask, size, sync });
    }

    /// ``repeat`` times the group sequence ``groups`` (``(mask, size)`` pairs) as ``sched_group_barrier`` directives, e.g. one MFMA then two ``ds_read``s then one DMA:
    /// ``b.sched_pattern(&[(SCHED_MFMA, 1), (SCHED_DS_READ, 2), (SCHED_VMEM_READ, 1)], 64)``.
    #[track_caller]
    pub fn sched_pattern(&mut self, groups: &[(u32, u32)], repeat: u32) {
        for _ in 0..repeat {
            for &(mask, size) in groups {
                self.sched_group_barrier(mask, size, 0);
            }
        }
    }
    /// 16-byte (dwords = 4) or 4-byte (dwords = 1) global -> LDS DMA load; see `Stmt::LoadGlobalLds`.
    #[track_caller]
    pub fn load_global_lds(&mut self, base: impl Into<Opnd>, lds_addr: impl Into<Opnd>, byte_off: i32, dwords: u8) {
        self.push_stmt(Stmt::LoadGlobalLds { base: base.into(), lds_addr: lds_addr.into(), byte_off, dwords });
    }
    #[track_caller]
    pub fn set_prio(&mut self, prio: u8) {
        self.push_stmt(Stmt::SetPrio { prio });
    }
    #[track_caller]
    pub fn barrier(&mut self) {
        self.push_stmt(Stmt::Barrier);
    }
    /// Timing stamp: the low 32 bits of this wave's `s_memtime` (core-clock ticks), as a wave-uniform i32 value. Subtract two stamps (wrapping `sub`) for cycles;
    /// store them through a debug-buffer argument (`store_f32` of the value / bitcast) to read per-wave stamps on the host (`tools/stamp_host.py`, `docs/stamps.md`).
    /// Opt-in: a kernel without stamps compiles to the same instructions as before. Cost: one `s_memtime` + a full `s_waitcnt lgkmcnt(0)` + one `s_mov_b32`; put
    /// stamps at points where the kernel already drains (e.g. right after a tile's `vmcnt(0) lgkmcnt(0)` + barrier). Pinned in program order against other memory ops.
    /// Byte offset of this wave's stamp record in a debug buffer laid out `[workgroup][wave][slot]` of u32: `((wg * waves_per_wg + tid / 64) * slots) * 4`.
    /// `wg` is the linear workgroup index (for a 2-D grid pass `bx + by * grid_x`).
    #[track_caller]
    pub fn stamp_rec_off(&mut self, wg: impl Into<Opnd>, slots: u32, waves_per_wg: u32) -> ValueId {
        let tid = self.let_(Op::WorkitemId);
        let c6 = self.c_i32(6);
        let wave = self.let_(Op::LshrI32(Opnd::Val(tid), Opnd::Val(c6)));
        let cw = self.c_i32(waves_per_wg as i32);
        let wgw = self.mul_i32(wg.into(), cw);
        let idx = self.add_i32(wgw, wave);
        let cb = self.c_i32((slots * 4) as i32);
        self.mul_i32(idx, cb)
    }
    /// Store a stamp (or any i32) into slot `slot` of the record at `rec_off` (from `stamp_rec_off`) of the debug buffer `buf` (a pointer argument). All 64 lanes
    /// store the same dword to the same address (one coalesced write).
    #[track_caller]
    pub fn stamp_store(&mut self, buf: impl Into<Opnd>, rec_off: impl Into<Opnd>, slot: u32, stamp: ValueId) {
        let p = self.ptr_add(buf, rec_off);
        let f = self.bitcast_f32(stamp);
        self.store_f32(p, slot * 4, f);
    }
    #[track_caller]
    pub fn memtime_lo(&mut self) -> ValueId {
        let id = self.f.value_tys.len() as u32;
        self.let_(Op::MemTimeLo { id })
    }
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

fn opnd_ty(f: &Function, o: Opnd) -> Result<DType, String> {
    match o {
        Opnd::Val(v) => f.value_ty(v).ok_or_else(|| format!("use of undefined value v{v}")),
        Opnd::Var(v) => f.var_ty(v).ok_or_else(|| format!("use of undefined var v{v}")),
        Opnd::I32(_) => Ok(DType::I32),
        Opnd::F32(_) => Ok(DType::F32),
    }
}

fn expect_int(f: &Function, o: Opnd, what: &str) -> Result<(), String> {
    let t = opnd_ty(f, o)?;
    if t.is_int() || t == DType::U32 {
        Ok(())
    } else {
        Err(format!("{what}: expected integer operand, found {}", t.name()))
    }
}

/// Type / range checks of the P1 memory statements (any-width stores, two-address LDS stores).
fn check_mem_stmt(f: &Function, st: &Stmt) -> Vec<String> {
    let mut e = Vec::new();
    let data = |e: &mut Vec<String>, value: Opnd, ty: MemTy, hi: bool| {
        let want = match ty {
            MemTy::B64 | MemTy::TrB8 | MemTy::Tr4B64 => Some(DType::Frag2),
            MemTy::B96 | MemTy::B128 | MemTy::Tr16B128 => Some(DType::Frag4),
            _ => None,
        };
        match (want, opnd_ty(f, value)) {
            (Some(w), Ok(t)) if t != w => e.push(format!("{ty:?} store: expected {}, found {}", w.name(), t.name())),
            (None, Ok(_)) => {
                if let Err(x) = expect_dword(f, value, "store value") {
                    e.push(x);
                }
            }
            (_, Err(x)) => e.push(x),
            _ => {}
        }
        if hi && ty.bytes() > 2 {
            e.push(format!("{ty:?} store: only 8 / 16-bit stores have a d16_hi form"));
        }
    };
    match st {
        Stmt::StoreGlobalN { base, byte_off, value, ty, hi, .. } => {
            if !matches!(opnd_ty(f, *base), Ok(DType::Ptr)) {
                e.push("global store: base must be a pointer".into());
            }
            if *byte_off > 4095 {
                e.push(format!("global store: byte offset {byte_off} exceeds the 13-bit signed immediate (4095)"));
            }
            data(&mut e, *value, *ty, *hi);
        }
        Stmt::BufferStoreN { rsrc, voff, soff, imm, value, ty, hi, .. } => {
            e.extend(check_buffer_access(f, *rsrc, *voff, *soff, *imm, 1));
            data(&mut e, *value, *ty, *hi);
        }
        Stmt::StoreLdsN { addr, value, ty, hi } => {
            if let Err(x) = expect_int(f, *addr, "lds store address") {
                e.push(x);
            }
            data(&mut e, *value, *ty, *hi);
        }
        Stmt::BufferAtomicNoRet { op, rsrc, voff, soff, imm, value } => {
            if !matches!(op, AtomicOp::AddU32 | AtomicOp::AddF32 | AtomicOp::PkAddBf16 | AtomicOp::PkAddF16) {
                e.push(format!("buffer atomic {op:?}: only AddU32 / AddF32 / PkAddBf16 / PkAddF16"));
            }
            e.extend(check_buffer_access(f, *rsrc, *voff, *soff, *imm, 1));
            if let Err(x) = expect_dword(f, *value, "atomic value") {
                e.push(x);
            }
        }
        Stmt::AtomicLdsNoRet { addr, value, op } => {
            if matches!(op, AtomicOp::PkAddBf16 | AtomicOp::PkAddF16 | AtomicOp::SwapU32) {
                e.push(format!("lds atomic {op:?}: not supported on LDS"));
            }
            if let Err(x) = expect_int(f, *addr, "lds atomic address") {
                e.push(x);
            }
            if let Err(x) = expect_dword(f, *value, "atomic value") {
                e.push(x);
            }
        }
        Stmt::AtomicGlobalNoRet { base, value, byte_off, op } => {
            if matches!(op, AtomicOp::SwapU32) {
                e.push("global atomic SwapU32: use returning form".into());
            }
            if !matches!(opnd_ty(f, *base), Ok(DType::Ptr)) {
                e.push("global atomic: base must be a pointer".into());
            }
            if *byte_off > 4095 {
                e.push(format!("global atomic: byte offset {byte_off} exceeds 4095"));
            }
            if let Err(x) = expect_dword(f, *value, "atomic value") {
                e.push(x);
            }
        }
        Stmt::StoreLds2 { addr, v0, v1, b64, .. } => {
            if let Err(x) = expect_int(f, *addr, "lds store address") {
                e.push(x);
            }
            for v in [*v0, *v1] {
                data(&mut e, v, if *b64 { MemTy::B64 } else { MemTy::B32 }, false);
            }
        }
        _ => {}
    }
    e
}

/// Operand types of an MFMA of `kind` (and that lowering supports the combination).
fn check_mfma(f: &Function, kind: MmaKind, a: Opnd, b: Opnd, c: Option<Opnd>, scale: Option<&MmaScale>) -> Vec<String> {
    let mut e = Vec::new();
    if !kind.lowerable() {
        e.push(format!("mfma {kind:?}: combination not supported yet"));
        return e;
    }
    if scale.is_some() != kind.scaled {
        e.push(format!("mfma {kind:?}: scale operands {} for a {}scaled kind", if scale.is_some() { "given" } else { "missing" }, if kind.scaled { "" } else { "non-" }));
    }
    for (what, o, want) in [("A", a, kind.operand_ty(kind.a)), ("B", b, kind.operand_ty(kind.b))] {
        match opnd_ty(f, o) {
            Ok(t) if t == want => {}
            Ok(t) => e.push(format!("mfma {what}: expected {}, found {}", want.name(), t.name())),
            Err(x) => e.push(x),
        }
    }
    if let Some(c) = c {
        match opnd_ty(f, c) {
            Ok(t) if t == kind.acc_ty() => {}
            Ok(t) => e.push(format!("mfma C: expected {}, found {}", kind.acc_ty().name(), t.name())),
            Err(x) => e.push(x),
        }
    }
    e
}

fn check_wmma(f: &Function, kind: WmmaKind, a: Opnd, b: Opnd, c: Option<Opnd>, scale: Option<&WmmaScale>) -> Vec<String> {
    let mut e = Vec::new();
    if scale.is_some() != kind.scaled() {
        e.push(format!("wmma {kind:?}: scale operands {} for a {}scaled kind", if scale.is_some() { "given" } else { "missing" }, if kind.scaled() { "" } else { "non-" }));
    }
    let mut ops = vec![("A", a, WmmaKind::frag(kind.a_dwords())), ("B", b, WmmaKind::frag(kind.b_dwords()))];
    if let Some(c) = c {
        ops.push(("C", c, kind.acc_ty()));
    }
    for (what, o, want) in ops {
        match opnd_ty(f, o) {
            Ok(t) if t == want => {}
            Ok(t) => e.push(format!("wmma {what}: expected {}, found {}", want.name(), t.name())),
            Err(x) => e.push(x),
        }
    }
    if let Some(s) = scale {
        for (what, o) in [("scale A", s.sa), ("scale B", s.sb)] {
            if kind.scale_dwords() == 2 {
                match opnd_ty(f, o) {
                    Ok(DType::Frag2) => {}
                    Ok(t) => e.push(format!("wmma {what}: expected Frag2, found {}", t.name())),
                    Err(x) => e.push(x),
                }
            } else if let Err(x) = expect_int(f, o, &format!("wmma {what}")) {
                e.push(x);
            }
        }
    }
    e
}

/// Type / range checks of the P1 memory loads.
fn check_mem_op(f: &Function, op: &Op) -> Vec<String> {
    let mut e = Vec::new();
    match op {
        Op::LoadGlobalN { base, byte_off, .. } | Op::LoadGlobalD16 { base, byte_off, .. } => {
            if !matches!(opnd_ty(f, *base), Ok(DType::Ptr)) {
                e.push("global load: base must be a pointer".into());
            }
            if *byte_off > 4095 {
                e.push(format!("global load: byte offset {byte_off} exceeds the 13-bit signed immediate (4095)"));
            }
        }
        Op::BufferLoadN { ty, .. } | Op::LoadLdsN { ty, .. } if ty.transposing() => e.push(format!("the transposing form (MemTy::{ty:?}) exists for global loads only (gfx1250 global_load_tr*)")),
        Op::CvtScalePk8 { kind, srcs, scale } => {
            let want = if kind.src_dwords() == 8 { DType::Frag8 } else { DType::Frag4 };
            match opnd_ty(f, *srcs) {
                Ok(t) if t == want => {}
                Ok(t) => e.push(format!("cvt_scale_pk8 {kind:?}: sources expected {}, found {}", want.name(), t.name())),
                Err(x) => e.push(x),
            }
            if let Err(x) = expect_float(f, *scale, "cvt_scale_pk8 scale") {
                e.push(x);
            }
        }
        Op::DequantPk8Bf16 { fp8, src, scale, sel } => {
            if *sel >= 8 {
                e.push(format!("dequant_pk8_bf16: scale_sel {sel} exceeds 7"));
            }
            if *fp8 {
                match opnd_ty(f, *src) {
                    Ok(DType::Frag2) => {}
                    Ok(t) => e.push(format!("dequant_pk8_bf16 fp8: expected Frag2, found {}", t.name())),
                    Err(x) => e.push(x),
                }
            } else if let Err(x) = expect_int(f, *src, "dequant_pk8_bf16 fp4 src") {
                e.push(x);
            }
            if let Err(x) = expect_int(f, *scale, "dequant_pk8_bf16 scale") {
                e.push(x);
            }
        }
        Op::PkMulBf16 { a, b, sel } => {
            if *sel >= 16 {
                e.push(format!("pk_mul_bf16: sel {sel} exceeds 15"));
            }
            for (what, o) in [("a", *a), ("b", *b)] {
                if let Err(x) = expect_int(f, o, &format!("pk_mul_bf16 {what}")) {
                    e.push(x);
                }
            }
        }
        Op::BufferLoadN { rsrc, voff, soff, imm, .. } => e.extend(check_buffer_access(f, *rsrc, *voff, *soff, *imm, 1)),
        Op::Mfma { kind, a, b, c, scale } => e.extend(check_mfma(f, *kind, *a, *b, *c, scale.as_ref())),
        Op::Wmma { kind, a, b, c, scale, .. } => e.extend(check_wmma(f, *kind, *a, *b, *c, scale.as_ref())),
        Op::Raw { text, dwords, .. } => {
            if !f.exact {
                e.push(format!("raw instruction `{text}` outside exact mode"));
            }
            if ![1u8, 2, 4, 8, 16].contains(dwords) {
                e.push(format!("raw instruction `{text}`: {dwords} result dwords"));
            }
        }
        Op::AtomicLds { addr, value, op } => {
            if matches!(op, AtomicOp::PkAddBf16 | AtomicOp::PkAddF16 | AtomicOp::SwapU32) {
                e.push(format!("lds atomic {op:?}: not supported on LDS"));
            }
            if let Err(x) = expect_int(f, *addr, "lds atomic address") {
                e.push(x);
            }
            if let Err(x) = expect_dword(f, *value, "atomic value") {
                e.push(x);
            }
        }
        Op::BufferAtomicRet { op, rsrc, voff, soff, imm, value, .. } => {
            if *op != AtomicOp::AddU32 {
                e.push(format!("returning buffer atomic {op:?}: only AddU32"));
            }
            e.extend(check_buffer_access(f, *rsrc, *voff, *soff, *imm, 1));
            if let Err(x) = expect_dword(f, *value, "atomic value") {
                e.push(x);
            }
        }
        Op::AtomicGlobal { base, value, byte_off, .. } => {
            if !matches!(opnd_ty(f, *base), Ok(DType::Ptr)) {
                e.push("global atomic: base must be a pointer".into());
            }
            if *byte_off > 4095 {
                e.push(format!("global atomic: byte offset {byte_off} exceeds 4095"));
            }
            if let Err(x) = expect_dword(f, *value, "atomic value") {
                e.push(x);
            }
        }
        Op::AtomicGlobalU64 { base, value, byte_off } => {
            if !matches!(opnd_ty(f, *base), Ok(DType::Ptr)) {
                e.push("global atomic u64: base must be a pointer".into());
            }
            if *byte_off > 4095 {
                e.push(format!("global atomic u64: byte offset {byte_off} exceeds 4095"));
            }
            if !matches!(opnd_ty(f, *value), Ok(DType::Frag2)) {
                e.push("global atomic u64: value must be Frag2".into());
            }
        }
        Op::RemotePtr { ptr, .. } => {
            if !matches!(opnd_ty(f, *ptr), Ok(DType::Ptr)) {
                e.push("remote_ptr: operand must be a pointer".into());
            }
        }
        Op::Dpp { x, old, dpp } | Op::DppAlu { a: x, old, dpp, .. } => {
            for s in [*x, *old] {
                if let Err(e2) = expect_dword(f, s, "dpp operand") {
                    e.push(e2);
                }
            }
            let ok = match dpp.ctrl {
                DppCtrl::RowShl(n) | DppCtrl::RowShr(n) | DppCtrl::RowRor(n) => (1..=15).contains(&n),
                DppCtrl::QuadPerm(p) => p.iter().all(|x| *x < 4),
                DppCtrl::RowShare(n) | DppCtrl::RowXmask(n) => n < 16,
                DppCtrl::Dpp8(s) => s.iter().all(|x| *x < 8),
                _ => true,
            };
            if !ok {
                e.push(format!("dpp {:?}: shift / permutation out of range", dpp.ctrl));
            }
        }
        Op::Cvt { op, srcs, sel } => {
            let (n, _, max_sel) = op.sig();
            if *sel > max_sel {
                e.push(format!("cvt {op:?}: select {sel} out of range (0..={max_sel})"));
            }
            // the fp6 / bf6 packs take whole fragments (Frag16 / Frag8) except their last (scale) operand
            let frag = |o: CvtOp, k: usize| -> Option<DType> {
                use CvtOp::*;
                match o {
                    Scale2xPk16Fp6F32 | Scale2xPk16Bf6F32 if k < 2 => Some(DType::Frag16),
                    ScalePk32Fp6F16 | ScalePk32Fp6Bf16 | ScalePk32Bf6F16 | ScalePk32Bf6Bf16 if k == 0 => Some(DType::Frag16),
                    ScalePk32F16Fp6 | ScalePk32Bf16Fp6 | ScalePk32F16Bf6 | ScalePk32Bf16Bf6 if k == 0 => Some(DType::Frag8),
                    _ => None,
                }
            };
            for (k, s) in srcs[..n].iter().enumerate() {
                match frag(*op, k) {
                    Some(want) => {
                        if !matches!(opnd_ty(f, *s), Ok(t) if t == want) {
                            e.push(format!("cvt {op:?}: operand {k} must be a {want:?}"));
                        }
                    }
                    None => {
                        if let Err(x) = expect_dword(f, *s, "cvt operand") {
                            e.push(x);
                        }
                    }
                }
            }
            // the scale operand: only its exponent is used (E8M0) - a constant that is not a power of two is certainly a mistake
            let scale_slot = match op {
                CvtOp::ScalePkBf16Fp8 | CvtOp::ScalePkF16Fp8 | CvtOp::ScalePkBf16Bf8 | CvtOp::ScalePkF16Bf8 | CvtOp::ScalePkF32Fp8 | CvtOp::ScalePkF32Bf8
                | CvtOp::ScalePkF32Fp4 | CvtOp::ScalePkBf16Fp4 | CvtOp::ScalePkF16Fp4 => Some(1),
                CvtOp::ScalePkFp8F32 | CvtOp::ScalePkBf8F32 | CvtOp::ScalePkFp4F32 | CvtOp::Scale2xPk16Fp6F32 | CvtOp::Scale2xPk16Bf6F32 => Some(2),
                CvtOp::ScalePk32Fp6F16 | CvtOp::ScalePk32Fp6Bf16 | CvtOp::ScalePk32Bf6F16 | CvtOp::ScalePk32Bf6Bf16 | CvtOp::ScalePk32F16Fp6 | CvtOp::ScalePk32Bf16Fp6
                | CvtOp::ScalePk32F16Bf6 | CvtOp::ScalePk32Bf16Bf6 => Some(1),
                _ => None,
            };
            if let Some(k) = scale_slot {
                let c = match srcs[k] {
                    Opnd::F32(x) => Some(x),
                    Opnd::Val(v) => match f.stmts().iter().find_map(|s| match s {
                        Stmt::Let { dst, op: Op::ConstF32(x) } if *dst == v => Some(*x),
                        _ => None,
                    }) {
                        Some(x) => Some(x),
                        None => None,
                    },
                    _ => None,
                };
                if let Some(x) = c {
                    let m = x.abs().to_bits() & 0x7f_ffff;
                    if m != 0 || x == 0.0 || !x.is_finite() {
                        e.push(format!("cvt {op:?}: scale {x} is not a power of two; the hardware uses only its exponent (E8M0): it would act as {}", if x.is_finite() && x != 0.0 { f32::from_bits(x.abs().to_bits() & 0x7f80_0000).to_string() } else { "garbage".to_string() }));
                    }
                }
            }
        }
        Op::LoadLdsN { addr, .. } | Op::LoadLdsD16 { addr, .. } | Op::LoadLds2 { addr, .. } | Op::LoadLdsTrB16 { addr } | Op::LoadLdsTr4B64 { addr } => {
            if let Err(x) = expect_int(f, *addr, "lds load address") {
                e.push(x);
            }
        }
        _ => {}
    }
    e
}

/// A one-dword scalar value of any type (packed containers).
fn expect_dword(f: &Function, o: Opnd, what: &str) -> Result<(), String> {
    let t = opnd_ty(f, o)?;
    if t.is_int() || t.is_float() || t == DType::U32 {
        Ok(())
    } else {
        Err(format!("{what}: expected a one-dword operand, found {}", t.name()))
    }
}

fn expect_float(f: &Function, o: Opnd, what: &str) -> Result<(), String> {
    let t = opnd_ty(f, o)?;
    if t.is_float() {
        Ok(())
    } else {
        Err(format!("{what}: expected float operand, found {}", t.name()))
    }
}

/// Shared checks of a MUBUF access: descriptor operand type, integer offsets, 12-bit immediate, supported width.
fn check_buffer_access(f: &Function, rsrc: Opnd, voff: Option<Opnd>, soff: Opnd, imm: u32, dwords: u8) -> Vec<String> {
    let mut errs = Vec::new();
    match opnd_ty(f, rsrc) {
        Ok(DType::Rsrc) => {}
        other => errs.push(format!("buffer access: descriptor operand is {other:?}, expected rsrc (use buffer_rsrc)")),
    }
    if let Some(v) = voff {
        if let Err(e) = expect_int(f, v, "buffer voffset") {
            errs.push(e);
        }
    }
    if let Err(e) = expect_int(f, soff, "buffer soffset") {
        errs.push(e);
    }
    if imm > 4095 {
        errs.push(format!("buffer immediate offset {imm} does not fit the 12-bit field"));
    }
    if !matches!(dwords, 1 | 2 | 4) {
        errs.push(format!("buffer access of {dwords} dwords is not supported (1, 2 or 4)"));
    }
    errs
}
fn expect_ptr(f: &Function, o: Opnd, what: &str) -> Result<(), String> {
    let t = opnd_ty(f, o)?;
    if t == DType::Ptr {
        Ok(())
    } else {
        Err(format!("{what}: expected pointer operand, found {}", t.name()))
    }
}

/// Structural, scope and type validation. Returns every problem found.
/// Register-planning regions (`Stmt::RegionMark`): every begin has its end in the same structural block (loop / if arm / tile / stage).
fn check_region_marks(f: &Function, errs: &mut Vec<String>) {
    let mut depth = 0i64;
    let mut stack: Vec<(String, i64, usize)> = Vec::new();
    let mut units: Vec<(u32, i64, usize)> = Vec::new();
    for (idx, st) in f.stmts().iter().enumerate() {
        match st {
            Stmt::BeginLoop { .. } | Stmt::BeginIf { .. } | Stmt::TileProduce { .. } | Stmt::TileConsume { .. } | Stmt::StageBegin { .. } => depth += 1,
            Stmt::EndLoop | Stmt::EndIf | Stmt::TileEnd | Stmt::StageEnd => depth -= 1,
            Stmt::RegionMark { name, begin: true } => stack.push((name.clone(), depth, idx)),
            Stmt::RegionMark { begin: false, .. } => match stack.pop() {
                Some((n, d, at)) if d != depth => errs.push(format!("stmt {idx}: region `{n}` (opened at stmt {at}) is closed in another structural block")),
                Some(_) => {}
                None => errs.push(format!("stmt {idx}: weave_region_end without an open region")),
            },
            Stmt::BranchHint { .. } if !matches!(f.stmts().get(idx + 1), Some(Stmt::BeginIf { .. })) => errs.push(format!("stmt {idx}: a branch hint must be followed by an `if`")),
            Stmt::BranchPlace { anchor } => {
                if !matches!(f.stmts().get(idx + 1), Some(Stmt::BeginIf { .. })) {
                    errs.push(format!("stmt {idx}: an out-of-line placement must be followed by an `if`"));
                }
                if !f.stmts().iter().any(|s| matches!(s, Stmt::LayoutAnchor { name } if name == anchor)) {
                    errs.push(format!("stmt {idx}: out-of-line placement at `{anchor}`: no layout anchor of that name"));
                }
            }
            Stmt::LayoutAnchor { name } => {
                if f.stmts().iter().filter(|s| matches!(s, Stmt::LayoutAnchor { name: n } if n == name)).count() > 1 {
                    errs.push(format!("stmt {idx}: layout anchor `{name}` declared more than once"));
                }
            }
            Stmt::UnitMark { id, begin: true } => units.push((*id, depth, idx)),
            Stmt::UnitMark { id, begin: false } => match units.pop() {
                Some((u, d, at)) if u != *id || d != depth => errs.push(format!("stmt {idx}: unit {id} end does not close unit {u} (opened at stmt {at}) in the same structural block")),
                Some(_) => {}
                None => errs.push(format!("stmt {idx}: unit {id} end without an open unit")),
            },
            _ => {}
        }
    }
    for (n, _, at) in stack {
        errs.push(format!("stmt {at}: region `{n}` is never closed"));
    }
    for (u, _, at) in units {
        errs.push(format!("stmt {at}: unit {u} is never closed"));
    }
}

/// `Stmt::Sys` (gfx1250 wave control, no value / memory effect): `Version` (s_version imm), `SetRegImm` (s_setreg_imm32_b32: imm = the
/// hwreg simm16 = id [5:0], offset [10:6], size-1 [15:11]; imm2 = the value; the scheduling mode has its own `SetSchedMode`), `WaitIdle`
/// (s_wait_idle), `PrefetchInst` (s_prefetch_inst base, imm = byte offset, len, imm2 = the cache immediate; reads [base pair, length]),
/// `PrefetchGlobal` (global_prefetch_b8 voff, base; reads [voff, base pair]; imm = offset).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SysOp {
    Version,
    SetRegImm,
    WaitIdle,
    PrefetchInst,
    PrefetchGlobal,
    /// `v_nop` (a VALU slot; the author's issue padding)
    VNop,
    /// `s_sleep imm`
    Sleep,
}

/// `Op::SysVal`: `GetReg` (s_getreg_b32, imm = the hwreg simm16), `GetPc` (s_get_pc_i64).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SysValOp {
    GetReg,
    GetPc,
    /// `s_get_shader_cycles_u64`: the 64-bit shader-clock counter (gfx1250; a debugging / timing aid, no other effect)
    ShaderCycles,
}

/// The scalar forms of `Op::Salu` (gfx1250 SALU; each one instruction, wave-uniform operands).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SaluOp {
    /// `s_mov_b64 d, a` (b unused): a copy of an SGPR pair
    MovB64,
    /// `s_add_co_u32 d, a, b`: the low word of a 64-bit add (a + b; SCC = the carry out, read by the `AddCoCiU32` it pairs with)
    AddCoU32,
    /// `s_add_co_ci_u32 d, a, b`: a + b + SCC, the carry of the `AddCoU32` before it (the lift pairs them: no other SCC writer between)
    AddCoCiU32,
    /// `s_add_co_i32 d, a, b`: a + b (32-bit wrap; SCC = signed overflow)
    AddCoI32,
    /// `s_sub_co_i32 d, a, b`: a - b (32-bit wrap; SCC = signed overflow)
    SubCoI32,
    /// `s_bfe_u32 d, a, b`: (a >> b[4:0]) & ((1 << b[22:16]) - 1) (width 0 = 0; SCC = result != 0)
    BfeU32,
    /// `s_bitset0_b32 d, b` with d = a in place: a & !(1 << (b & 31))
    Bitset0,
    /// `s_bitset1_b32 d, b` with d = a in place: a | (1 << (b & 31))
    Bitset1,
    /// `s_add_nc_u64 d, a, b`: 64-bit a + b (no carry out; SCC unchanged)
    AddNcU64,
}

impl SaluOp {
    /// The 32-bit semantics (`AddNcU64`: the 64-bit sum of the zero-extended operands, truncated).
    pub fn eval(self, a: u64, b: u64) -> u64 {
        let (a32, b32) = (a as u32, b as u32);
        match self {
            SaluOp::AddCoI32 => a32.wrapping_add(b32) as u64,
            SaluOp::SubCoI32 => a32.wrapping_sub(b32) as u64,
            SaluOp::BfeU32 => {
                let (off, w) = (b32 & 31, (b32 >> 16) & 0x7f);
                if w == 0 {
                    0
                } else if w >= 32 {
                    (a32 >> off) as u64
                } else {
                    ((a32 >> off) & ((1u32 << w) - 1)) as u64
                }
            }
            SaluOp::Bitset0 => (a32 & !(1u32 << (b32 & 31))) as u64,
            SaluOp::Bitset1 => (a32 | (1u32 << (b32 & 31))) as u64,
            SaluOp::AddNcU64 => a.wrapping_add(b),
            SaluOp::MovB64 => a,
            SaluOp::AddCoU32 => a32.wrapping_add(b32) as u64,
            // (the carry-in is the paired AddCoU32's carry: `eval` of the high word alone assumes 0)
            SaluOp::AddCoCiU32 => a32.wrapping_add(b32) as u64,
        }
    }
}

/// The exact-mode gotos (`Stmt::GotoIf` / `Stmt::Goto`): each target `LayoutKey` exists once, lies AFTER the goto and in the same
/// structured region (same arm of the same if, same loop body, or the top level). So a region's blocks form a DAG and loops stay structured.
pub fn check_gotos(f: &Function) -> Vec<String> {
    let stmts = f.stmts();
    // region of each statement: (the opening statement of the innermost if / loop, the arm); the top level is (usize::MAX, 0)
    let mut stack: Vec<(usize, u8)> = vec![(usize::MAX, 0)];
    let mut keys: std::collections::HashMap<u32, (usize, (usize, u8))> = std::collections::HashMap::new();
    let mut gotos: Vec<(usize, u32, (usize, u8))> = Vec::new();
    let mut errs = Vec::new();
    for (i, st) in stmts.iter().enumerate() {
        match st {
            Stmt::BeginIf { .. } | Stmt::BeginLoop { .. } => stack.push((i, 0)),
            Stmt::Else => {
                if let Some(top) = stack.last_mut() {
                    top.1 = 1;
                }
            }
            Stmt::EndIf | Stmt::EndLoop => {
                if stack.len() > 1 {
                    stack.pop();
                }
            }
            Stmt::LayoutKey { key } => {
                if keys.insert(*key, (i, *stack.last().unwrap())).is_some() {
                    errs.push(format!("stmt {i}: layout key {key} declared twice"));
                }
            }
            Stmt::GotoIf { key, .. } | Stmt::Goto { key } => gotos.push((i, *key, *stack.last().unwrap())),
            _ => {}
        }
    }
    for (i, key, region) in gotos {
        match keys.get(&key) {
            None => errs.push(format!("stmt {i}: goto to layout key {key}, which no LayoutKey declares")),
            // (a backward goto - an author's loop the lifter could not structure, e.g. a multi-entry persistent tile loop - only with the
            // TRUSTED launch fact `g5:exact_unstructured_cfg`: the IR-level analyses then see no structured loop there; the asm-level rules
            // run on the final text's control flow as always)
            Some(&(t, _)) if t <= i && !f.kd.iter().any(|(k, v)| k == "g5:exact_unstructured_cfg" && *v != 0) => {
                errs.push(format!("stmt {i}: goto to layout key {key} (stmt {t}) is backward: only forward gotos (a loop is a structured loop; an exact replay of an unstructured author CFG declares `g5:exact_unstructured_cfg`)"))
            }
            Some(&(t, _)) if t <= i => {}
            Some(&(t, r)) if r != region => {
                errs.push(format!("stmt {i}: goto to layout key {key} (stmt {t}) leaves its structured region (into / out of an if arm or a loop body)"))
            }
            _ => {}
        }
    }
    errs
}

pub fn verify(f: &Function) -> Vec<String> {
    let mut errs = Vec::new();
    check_var_slices(f, &mut errs);
    check_undef_reads(f, &mut errs);
    if !f.exact {
        check_undef_vars(f, &mut errs);
    }
    check_uniform_branches(f, &mut errs);
    check_region_marks(f, &mut errs);
    if f.exact {
        errs.extend(check_gotos(f));
    }
    if let Some(p) = &f.plan {
        errs.extend(plan::verify(p));
    }

    // Region stack: values visible in the current scope.
    let mut scopes: Vec<HashSet<ValueId>> = vec![HashSet::new()];
    let mut loop_depth = 0usize;
    let mut if_depth = 0usize;
    let mut loop_vars: Vec<Vec<VarId>> = Vec::new();
    // variables of loops that already ended: their final values may be updated by straight-line code after the loop (peeled iterations)
    let mut done_vars: Vec<VarId> = Vec::new();
    // Vars stay readable after their loop ends: the register holds the final
    // value carried by the last iteration.
    let mut vars_defined: HashSet<VarId> = HashSet::new();

    let visible = |scopes: &Vec<HashSet<ValueId>>, v: ValueId| {
        scopes.iter().any(|s| s.contains(&v))
    };

    for (idx, st) in f.stmts().iter().enumerate() {
        let here = |e: String| format!("stmt {idx}: {e}");
        match st {
            Stmt::Let { dst, op } => {
                for o in op.operands() {
                    if let Opnd::Val(v) = o {
                        if !visible(&scopes, v) {
                            errs.push(here(format!("operand v{v} is not visible here")));
                        }
                    }
                    if let Opnd::Var(v) = o {
                        if !vars_defined.contains(&v) {
                            errs.push(here(format!("var{v} used before its loop")));
                        }
                    }
                }
                errs.extend(check_mem_op(f, op).into_iter().map(|e| here(e)));
                match op {
                    Op::Asm { block, inputs } => {
                        if inputs.len() != block.inputs().len() {
                            errs.push(here(format!("asm block `{}`: {} inputs bound, {} ports", block.name(), inputs.len(), block.inputs().len())));
                        } else {
                            for (k, (p, o)) in block.inputs().iter().zip(inputs).enumerate() {
                                let ty = match o {
                                    Opnd::Val(v) => f.value_ty(*v),
                                    Opnd::Var(v) => f.var_ty(*v),
                                    Opnd::I32(_) => Some(DType::I32),
                                    Opnd::F32(_) => Some(DType::F32),
                                };
                                match ty {
                                    Some(t) if asm_port_accepts(p.class, t) => {}
                                    other => errs.push(here(format!("asm block `{}`: input {k} is {other:?}, the port is {:?}", block.name(), p.class))),
                                }
                            }
                        }
                        if block.outputs().is_empty() {
                            errs.push(here(format!("asm block `{}` has no output port", block.name())));
                        }
                    }
                    Op::AddI32(a, b)
                    | Op::MulI32(a, b)
                    | Op::ShlI32(a, b)
                    | Op::LshrI32(a, b)
                    | Op::AndI32(a, b)
                    | Op::MinI32(a, b)
                    | Op::XorI32(a, b)
                    | Op::CmpLtI32(a, b)
                    | Op::CmpGeI32(a, b) => {
                        if let Err(e) = expect_int(f, *a, "int op") {
                            errs.push(here(e));
                        }
                        if let Err(e) = expect_int(f, *b, "int op") {
                            errs.push(here(e));
                        }
                    }
                    Op::Un(o, a) => {
                        let r = if o.float_in() { expect_float(f, *a, "unary op") } else { expect_int(f, *a, "unary op") };
                        if let Err(e) = r {
                            errs.push(here(e));
                        }
                    }
                    Op::Bin(o, a, b) => {
                        for x in [*a, *b] {
                            let r = match o {
                                BinOp::MinF32 => expect_float(f, x, "binary op"),
                                o if o.packed() => expect_dword(f, x, "packed op"),
                                _ => expect_int(f, x, "binary op"),
                            };
                            if let Err(e) = r {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::Tri(o, a, b, c) => {
                        for x in [*a, *b, *c] {
                            let r = match o {
                                TriOp::Min3F32 | TriOp::Med3F32 => expect_float(f, x, "ternary op"),
                                TriOp::PkFmaF16 => expect_dword(f, x, "packed op"),
                                _ => expect_int(f, x, "ternary op"),
                            };
                            if let Err(e) = r {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::Cmp { pred, ty, a, b } => {
                        if matches!(pred, CmpPred::Lg | CmpPred::Uno | CmpPred::Ord) && *ty != CmpTy::F32 {
                            errs.push(here(format!("{pred:?} is a float-only predicate")));
                        }
                        for x in [*a, *b] {
                            let r = if *ty == CmpTy::F32 { expect_float(f, x, "compare") } else { expect_int(f, x, "compare") };
                            if let Err(e) = r {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::AddF32(a, b) | Op::SubF32(a, b) | Op::MulF32(a, b) | Op::MaxF32(a, b) | Op::CmpLtF32(a, b) => {
                        if let Err(e) = expect_float(f, *a, "float op") {
                            errs.push(here(e));
                        }
                        if let Err(e) = expect_float(f, *b, "float op") {
                            errs.push(here(e));
                        }
                    }
                    Op::FmaF32(a, b, c) => {
                        for o in [a, b, c] {
                            if let Err(e) = expect_float(f, *o, "fma") {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::Max3F32(a, b, c) => {
                        for o in [a, b, c] {
                            if let Err(e) = expect_float(f, *o, "max3") {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::ExpF32(a) | Op::Exp2F32(a) | Op::Log2F32(a) | Op::RcpF32(a) | Op::NegF32(a) => {
                        if let Err(e) = expect_float(f, *a, "unary float") {
                            errs.push(here(e));
                        }
                    }
                    Op::CvtF32ToF16(a) => {
                        if let Err(e) = expect_float(f, *a, "cvt") {
                            errs.push(here(e));
                        }
                    }
                    Op::CvtF16ToF32(a) => {
                        if let Err(e) = expect_int(f, *a, "cvt") {
                            errs.push(here(e));
                        }
                    }
                    Op::NotI1(a) => {
                        if let Ok(t) = opnd_ty(f, *a) {
                            if t != DType::I1 {
                                errs.push(here(format!("not: expected i1, found {}", t.name())));
                            }
                        }
                    }
                    Op::Select { cond, a, b, ty } => {
                        match opnd_ty(f, *cond) {
                            Ok(DType::I1) => {}
                            Ok(t) => errs.push(here(format!("select: cond must be i1, found {}", t.name()))),
                            Err(e) => errs.push(here(e)),
                        }
                        for o in [a, b] {
                            if let Ok(t) = opnd_ty(f, *o) {
                                if t != *ty {
                                    errs.push(here(format!("select: branch type {} != {}", t.name(), ty.name())));
                                }
                            }
                        }
                    }
                    Op::PtrAdd { base, byte_off } => {
                        if let Err(e) = expect_ptr(f, *base, "ptradd") {
                            errs.push(here(e));
                        }
                        if let Err(e) = expect_int(f, *byte_off, "ptradd") {
                            errs.push(here(e));
                        }
                    }
                    Op::AtomicAddU32 { base, value, .. } => {
                        if let Err(e) = expect_ptr(f, *base, "atomic add") {
                            errs.push(here(e));
                        }
                        if let Err(e) = expect_int(f, *value, "atomic add value") {
                            errs.push(here(e));
                        }
                    }
                    Op::LoadU16 { base, .. } | Op::LoadF32 { base, .. } | Op::LoadF32Coherent { base, .. } => {
                        if let Err(e) = expect_ptr(f, *base, "load") {
                            errs.push(here(e));
                        }
                    }
                    Op::BufferRsrc { base, .. } => {
                        if let Err(e) = expect_ptr(f, *base, "buffer descriptor base") {
                            errs.push(here(e));
                        }
                    }
                    Op::BufferRsrcDyn { base, num_records } => {
                        if let Err(e) = expect_ptr(f, *base, "buffer descriptor base") {
                            errs.push(here(e));
                        }
                        if let Err(e) = expect_int(f, *num_records, "buffer descriptor num_records") {
                            errs.push(here(e));
                        }
                    }
                    Op::BufferLoad { rsrc, voff, soff, imm, dwords } => {
                        for e in check_buffer_access(f, *rsrc, *voff, *soff, *imm, *dwords) {
                            errs.push(here(e));
                        }
                    }
                    Op::BufferLoadB128x2 { rsrc, voff, soff, imm_lo, imm_hi } => {
                        for imm in [*imm_lo, *imm_hi] {
                            for e in check_buffer_access(f, *rsrc, *voff, *soff, imm, 4) {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::Frag2(a, b) => {
                        for o in [a, b] {
                            if let Err(e) = expect_int(f, *o, "frag2") {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::Frag4(a, b, c, d) => {
                        for o in [a, b, c, d] {
                            if let Err(e) = expect_int(f, *o, "frag4") {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::Frag2Lane { frag, index } => {
                        match opnd_ty(f, *frag) {
                            Ok(DType::Frag2) => {}
                            Ok(t) => errs.push(here(format!("frag2lane: expected frag2, found {}", t.name()))),
                            Err(e) => errs.push(here(e)),
                        }
                        if *index > 1 {
                            errs.push(here("frag2lane: index out of range".to_string()));
                        }
                    }
                    Op::Frag4Lane { frag, index } => {
                        match opnd_ty(f, *frag) {
                            Ok(DType::Frag4) => {}
                            Ok(t) => errs.push(here(format!("frag4lane: expected frag4, found {}", t.name()))),
                            Err(e) => errs.push(here(e)),
                        }
                        if *index > 3 {
                            errs.push(here("frag4lane: index out of range".to_string()));
                        }
                    }
                    Op::MfmaF16 { a, b, c } => {
                        for (o, want, what) in [(*a, DType::Frag2, "a"), (*b, DType::Frag2, "b"), (*c, DType::Frag4, "c")] {
                            if let Ok(t) = opnd_ty(f, o) {
                                if t != want {
                                    errs.push(here(format!("mfma: operand {what} is {}, expected {}", t.name(), want.name())));
                                }
                            }
                        }
                    }
                    Op::BitcastI32(_) => {}
                    Op::BitcastF32(a) => {
                        if let Err(e) = expect_int(f, *a, "bitcast") {
                            errs.push(here(e));
                        }
                    }
                    Op::MfmaF16Wide { a, b, c } | Op::MfmaBf16Wide { a, b, c } => {
                        for (o, want, what) in [
                            (*a, DType::Frag2, "a"),
                            (*b, DType::Frag2, "b"),
                            (*c, DType::Frag16, "c"),
                        ] {
                            if let Ok(t) = opnd_ty(f, o) {
                                if t != want {
                                    errs.push(here(format!(
                                        "wide mfma: operand {what} is {}, expected {}",
                                        t.name(),
                                        want.name()
                                    )));
                                }
                            }
                        }
                    }
                    Op::Frag16Lane { frag, index } => {
                        match opnd_ty(f, *frag) {
                            Ok(DType::Frag16) | Ok(DType::Frag8) | Ok(DType::Frag4) | Ok(DType::Frag2) => {}
                            Ok(t) => errs.push(here(format!(
                                "frag16lane: expected a fragment, found {}",
                                t.name()
                            ))),
                            Err(e) => errs.push(here(e)),
                        }
                        if *index > 15 {
                            errs.push(here("frag16lane: index out of range".to_string()));
                        }
                    }
                    Op::FragZero { .. } => {}
                    Op::CvtPknormU16(a, b) => {
                        for o in [a, b] {
                            if let Err(e) = expect_float(f, *o, "pknorm") {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::CvtPkBf16F32(a, b) => {
                        for o in [a, b] {
                            if let Err(e) = expect_float(f, *o, "cvt_pk_bf16") {
                                errs.push(here(e));
                            }
                        }
                    }
                    Op::CatFrag8(a, b) => {
                        for o in [a, b] {
                            match opnd_ty(f, *o) {
                                Ok(DType::Frag4) => {}
                                Ok(t) => errs.push(here(format!(
                                    "catfrag8: expected frag4, found {}",
                                    t.name()
                                ))),
                                Err(e) => errs.push(here(e)),
                            }
                        }
                    }
                    Op::Frag8(a, b, c, d, e, ff, g, h) => {
                        for o in [a, b, c, d, e, ff, g, h] {
                            if let Err(err) = expect_int(f, *o, "frag8") {
                                errs.push(here(err));
                            }
                        }
                    }
                    Op::MfmaFp8_32x32x64 { a, b, c } => {
                        for (o, want, what) in [(*a, DType::Frag8, "a"), (*b, DType::Frag8, "b"), (*c, DType::Frag16, "c")] {
                            if let Ok(t) = opnd_ty(f, o) {
                                if t != want {
                                    errs.push(here(format!("fp8 mfma: operand {what} is {}, expected {}", t.name(), want.name())));
                                }
                            }
                        }
                    }
                    Op::MfmaScaleFp8_32x32x64 { a, b, c, scale_a, scale_b } => {
                        for (o, want, what) in [
                            (*a, DType::Frag8, "a"),
                            (*b, DType::Frag8, "b"),
                            (*c, DType::Frag16, "c"),
                        ] {
                            if let Ok(t) = opnd_ty(f, o) {
                                if t != want {
                                    errs.push(here(format!(
                                        "scaled mfma: operand {what} is {}, expected {}",
                                        t.name(),
                                        want.name()
                                    )));
                                }
                            }
                        }
                        for (o, what) in [(*scale_a, "scale_a"), (*scale_b, "scale_b")] {
                            if let Err(err) = expect_int(f, o, what) {
                                errs.push(here(err));
                            }
                        }
                    }
                    Op::LoadLdsTrB8 { addr } | Op::LoadLdsTr16B128 { addr } | Op::LoadLdsTr4B64 { addr } => {
                        if let Err(e) = expect_int(f, *addr, "lds transposing load address") {
                            errs.push(here(e));
                        }
                    }
                    Op::LoadLdsB128 { addr } => {
                        if let Err(e) = expect_int(f, *addr, "lds128 load address") {
                            errs.push(here(e));
                        }
                    }
                    Op::LoadLdsB64 { addr } => {
                        if let Err(e) = expect_int(f, *addr, "lds64 load address") {
                            errs.push(here(e));
                        }
                    }
                    Op::LoadLdsB32 { addr } => {
                        if let Err(e) = expect_int(f, *addr, "lds load address") {
                            errs.push(here(e));
                        }
                    }
                    Op::ReadFirstLane(a) => {
                        if let Err(e) = expect_int(f, *a, "readfirstlane") {
                            errs.push(here(e));
                        }
                    }
                    _ => {}
                }
                // Scope: value becomes visible here.
                scopes.last_mut().unwrap().insert(*dst);
            }
            Stmt::StoreU16 { base, value, .. } => {
                if let Err(e) = expect_ptr(f, *base, "store") {
                    errs.push(here(e));
                }
                if let Err(e) = expect_int(f, *value, "store u16") {
                    errs.push(here(e));
                }
                if let Opnd::Var(v) = value {
                    if !vars_defined.contains(v) {
                        errs.push(here(format!("var{v} used before its loop")));
                    }
                }
            }
            Stmt::StoreF32x4 { base, .. } | Stmt::StoreF32x2 { base, .. } => {
                if let Err(e) = expect_ptr(f, *base, "store") {
                    errs.push(here(e));
                }
            }
            Stmt::BufferStore { rsrc, voff, soff, imm, dwords, value } => {
                for e in check_buffer_access(f, *rsrc, *voff, *soff, *imm, *dwords) {
                    errs.push(here(e));
                }
                let want = match dwords {
                    1 => DType::F32,
                    2 => DType::Frag2,
                    _ => DType::Frag4,
                };
                match opnd_ty(f, *value) {
                    Ok(t) if t == want || (*dwords == 1 && t == DType::U32) => {}
                    other => errs.push(here(format!("buffer_store x{dwords} value is {other:?}, expected {}", want.name()))),
                }
            }
            Stmt::BufferLoadLds { rsrc, voff, soff, lds_addr, imm, dwords } => {
                if !matches!(dwords, 1 | 4) {
                    errs.push(here(format!("buffer_load lds supports 1 or 4 dwords, not {dwords}")));
                }
                for e in check_buffer_access(f, *rsrc, *voff, *soff, *imm, *dwords) {
                    errs.push(here(e));
                }
                if let Err(e) = expect_int(f, *lds_addr, "buffer_load lds address") {
                    errs.push(here(e));
                }
            }
            Stmt::FenceRelease { .. } | Stmt::FenceAcquire { .. } | Stmt::FenceSystem { .. } => {}
            Stmt::StoreF32Wt { base, value, .. } => {
                if let Err(e) = expect_ptr(f, *base, "store") {
                    errs.push(here(e));
                }
                if let Err(e) = expect_float(f, *value, "store.wt f32") {
                    errs.push(here(e));
                }
            }
            Stmt::StoreF32 { base, value, .. } => {
                if let Err(e) = expect_ptr(f, *base, "store") {
                    errs.push(here(e));
                }
                if let Err(e) = expect_float(f, *value, "store f32") {
                    errs.push(here(e));
                }
                if let Opnd::Var(v) = value {
                    if !vars_defined.contains(v) {
                        errs.push(here(format!("var{v} used before its loop")));
                    }
                }
            }
            Stmt::VarMfma { var, kind, a, b, scale, .. } => {
                for o in stmt_operands(st) {
                    if let Opnd::Val(v) = o {
                        if !visible(&scopes, v) {
                            errs.push(here(format!("operand v{v} is not visible here")));
                        }
                    }
                }
                if !vars_defined.contains(var) {
                    errs.push(here(format!("var{var} used before its loop")));
                } else if f.var_tys.get(var.0 as usize) != Some(&kind.acc_ty()) {
                    errs.push(here(format!("var_mfma: var{var} must be {}", kind.acc_ty().name())));
                }
                errs.extend(check_mfma(f, *kind, *a, *b, None, scale.as_ref()).into_iter().map(here));
            }
            Stmt::StoreGlobalN { .. } | Stmt::BufferStoreN { .. } | Stmt::StoreLdsN { .. } | Stmt::StoreLds2 { .. } | Stmt::AtomicLdsNoRet { .. } | Stmt::AtomicGlobalNoRet { .. } | Stmt::BufferAtomicNoRet { .. } => {
                for o in stmt_operands(st) {
                    if let Opnd::Val(v) = o {
                        if !visible(&scopes, v) {
                            errs.push(here(format!("operand v{v} is not visible here")));
                        }
                    }
                }
                errs.extend(check_mem_stmt(f, st).into_iter().map(here));
            }
            Stmt::StoreLdsB32 { addr, value } => {
                if let Err(e) = expect_int(f, *addr, "lds store address") {
                    errs.push(here(e));
                }
                if let Err(e) = expect_int(f, *value, "lds store value") {
                    errs.push(here(e));
                }
                for o in [addr, value] {
                    if let Opnd::Val(v) = o {
                        if !visible(&scopes, *v) {
                            errs.push(here(format!("operand v{v} is not visible here")));
                        }
                    }
                }
            }
            Stmt::StoreLdsB64 { addr, value } => {
                if let Err(e) = expect_int(f, *addr, "lds64 store address") {
                    errs.push(here(e));
                }
                match opnd_ty(f, *value) {
                    Ok(DType::Frag2) => {}
                    Ok(t) => errs.push(here(format!("lds64 store: expected frag2, found {}", t.name()))),
                    Err(e) => errs.push(here(e)),
                }
            }
            Stmt::StoreLdsB128 { addr, value } => {
                if let Err(e) = expect_int(f, *addr, "lds128 store address") {
                    errs.push(here(e));
                }
                match opnd_ty(f, *value) {
                    Ok(DType::Frag4) => {}
                    Ok(t) => errs.push(here(format!("lds128 store: expected frag4, found {}", t.name()))),
                    Err(e) => errs.push(here(e)),
                }
            }
            // (the tensor operations' descriptor groups are checked by lowering: SGPR tuples of the right width)
            Stmt::WaitTensor { .. } | Stmt::TensorLoadToLds { .. } | Stmt::TensorStoreFromLds { .. } => {}
            Stmt::WaitCounter { .. } | Stmt::BarrierSignal { .. } | Stmt::BarrierWait { .. } | Stmt::SetVgprMsb { .. } | Stmt::WaitLdsWrites => {}
            Stmt::Sys { .. } | Stmt::ExecFromMask { .. } | Stmt::ExecSelect { .. } | Stmt::LoadAsyncLds { .. } | Stmt::StoreAsyncLds { .. } => {}
            Stmt::LayoutKey { .. } | Stmt::Goto { .. } | Stmt::AuthorWords { .. } => {
                if !f.exact {
                    errs.push(here("a layout key / goto outside exact mode".to_string()));
                }
            }
            Stmt::GotoIf { cond, .. } => {
                if !f.exact {
                    errs.push(here("a goto outside exact mode".to_string()));
                }
                match opnd_ty(f, *cond) {
                    Ok(DType::I1) => {}
                    Ok(t) => errs.push(here(format!("goto condition: expected i1, found {}", t.name()))),
                    Err(e) => errs.push(here(e)),
                }
            }
            Stmt::Raw { text, reads } => {
                if !f.exact {
                    errs.push(here(format!("raw instruction `{text}` outside exact mode")));
                }
                for o in reads {
                    if let Opnd::Val(v) = o {
                        if !visible(&scopes, *v) {
                            errs.push(here(format!("raw instruction reads v{v} before its definition")));
                        }
                    }
                }
            }
            Stmt::BarrierInit { .. } | Stmt::BarrierJoin { .. } | Stmt::BarrierLeave | Stmt::ClusterBarrier => {}
            Stmt::SetSchedMode { .. } | Stmt::WaitAlu { .. } => {}
            Stmt::WaitLds { .. } | Stmt::Barrier | Stmt::SetPrio { .. } | Stmt::SchedGroup { .. } | Stmt::WaitVm { .. } | Stmt::StageEnd | Stmt::RegionMark { .. } | Stmt::UnitMark { .. } | Stmt::BranchHint { .. } | Stmt::SNop { .. } | Stmt::BranchPlace { .. } | Stmt::LayoutAnchor { .. } | Stmt::ExecSave { .. } | Stmt::ExecAll | Stmt::ExecSet { .. } | Stmt::ExecRestore { .. } | Stmt::WaitCnt { .. } | Stmt::TrustWait { .. } | Stmt::TrustHazard { .. } | Stmt::EncodeE64 => {}
            Stmt::SetM0 { value } => {
                if let Opnd::Val(v) = value {
                    if !visible(&scopes, *v) {
                        errs.push(here(format!("set_m0 reads v{v} before its definition")));
                    }
                }
            }
            Stmt::DeclareVars { vars, init } => {
                if vars.len() != init.len() {
                    errs.push(here("declare_vars: vars/init length mismatch".into()));
                }
                for (i, var) in vars.iter().enumerate() {
                    if let Some(Opnd::Val(v)) = init.get(i) {
                        if !visible(&scopes, *v) {
                            errs.push(here(format!("var init v{v} is not visible")));
                        }
                    }
                    if let (Some(vt), Some(e)) = (f.var_ty(*var), init.get(i)) {
                        if let Ok(t) = opnd_ty(f, *e) {
                            if vt != t && !(vt.is_int() && t.is_int()) {
                                errs.push(here(format!("var{var} type {} != init {}", vt.name(), t.name())));
                            }
                        }
                    }
                }
                vars_defined.extend(vars.iter().copied());
                // assignable in the rest of the function (set_var), like the variables of a finished loop
                done_vars.extend(vars.iter().copied());
            }
            Stmt::StageBegin { name, contract } => {
                for v in contract.live_in.iter().chain(contract.live_out.iter()).flat_map(|x| x.values.iter()) {
                    if let Err(e) = opnd_ty(f, Opnd::Val(*v)) {
                        errs.push(here(format!("stage {name}: contract value v{v}: {e}")));
                    }
                }
            }
            Stmt::Assume { target, .. } => {
                if let Err(e) = expect_int(f, *target, "assume target") {
                    errs.push(here(e));
                }
            }
            Stmt::TileProduce { tile, slot, version } | Stmt::TileConsume { tile, slot, version } => {
                if !f.contract.tiles.iter().any(|t| &t.name == tile) {
                    errs.push(here(format!("tile marker names undeclared tile `{tile}` (lds_tile / lds_ring)")));
                }
                for (o, what) in [(*slot, "tile slot"), (*version, "tile version")] {
                    if let Err(e) = expect_int(f, o, what) {
                        errs.push(here(e));
                    }
                }
            }
            Stmt::TileEnd => {}
            Stmt::LoadGlobalLds { base, lds_addr, dwords, .. } => {
                if let Err(e) = expect_ptr(f, *base, "dma base") {
                    errs.push(here(e));
                }
                if let Err(e) = expect_int(f, *lds_addr, "dma lds address") {
                    errs.push(here(e));
                }
                if *dwords != 1 && *dwords != 4 {
                    errs.push(here("dma: dwords must be 1 or 4".to_string()));
                }
            }
            Stmt::SetVar { var, value } => {
                // Any enclosing loop's variable may be updated; an inner loop can
                // therefore update an outer loop's accumulator.
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} assigned outside its loop")));
                }
                if let (Some(vt), Ok(t)) = (f.var_ty(*var), opnd_ty(f, *value)) {
                    if vt != t && !(vt.is_int() && t.is_int()) {
                        errs.push(here(format!("var{var} type {} != {}", vt.name(), t.name())));
                    }
                }
                if let Opnd::Val(v) = value {
                    if !visible(&scopes, *v) {
                        errs.push(here(format!("operand v{v} is not visible here")));
                    }
                }
            }
            Stmt::VarScaleF32 { var, scalar } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} scaled outside its loop")));
                }
                if f.var_ty(*var) != Some(DType::Frag16) {
                    errs.push(here(format!("var{var} must be a frag16 to be scaled in place")));
                }
                if let Err(e) = expect_float(f, *scalar, "var scale") {
                    errs.push(here(e));
                }
            }
            Stmt::VarSetLane { var, index, value } => {
                let lanes = match f.var_ty(*var) {
                    Some(DType::Frag16) => 16,
                    Some(DType::Frag8) => 8,
                    Some(DType::Frag4) => 4,
                    Some(DType::Frag2) => 2,
                    _ => 0,
                };
                if *index as usize >= lanes {
                    errs.push(here(format!("var{var}.lane[{index}]: not a lane of a fragment variable")));
                }
                match opnd_ty(f, *value) {
                    Ok(DType::I32 | DType::U32 | DType::F32) => {}
                    Ok(t) => errs.push(here(format!("var set lane: expected a 32-bit value, found {}", t.name()))),
                    Err(e) => errs.push(here(e)),
                }
            }
            Stmt::VarScaleLane { var, index, .. } => {
                let lanes = match f.var_ty(*var) {
                    Some(DType::Frag16) => 16,
                    Some(DType::Frag8) => 8,
                    Some(DType::Frag4) => 4,
                    Some(DType::Frag2) => 2,
                    _ => 0,
                };
                if lanes == 0 {
                    errs.push(here(format!("var{var} must be a frag16, frag8, frag4 or frag2")));
                } else if *index as usize >= lanes {
                    errs.push(here(format!("var{var}: lane {index} of a {lanes}-dword fragment")));
                }
            }
            Stmt::VarAddPk { var, .. } | Stmt::VarMfmaF16Z { var, .. } => {
                if f.var_ty(*var) != Some(DType::Frag16) {
                    errs.push(here(format!("var{var} must be a frag16")));
                }
            }
            Stmt::VarPkFma { var, start, t: tt, s } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} updated outside its loop")));
                }
                let vw = match f.var_ty(*var) {
                    Some(DType::Frag2) => 2,
                    Some(DType::Frag4) => 4,
                    Some(DType::Frag8) => 8,
                    Some(DType::Frag16) => 16,
                    _ => 0,
                };
                let tw = match opnd_ty(f, *tt) {
                    Ok(DType::Frag2) => 2,
                    Ok(DType::Frag4) => 4,
                    Ok(DType::Frag8) => 8,
                    Ok(DType::Frag16) => 16,
                    _ => 0,
                };
                if vw == 0 || tw == 0 || *start % 2 != 0 || *start as u32 + tw > vw {
                    errs.push(here(format!("var_pk_fma: var{var} ({vw} dwords) start {start} t ({tw} dwords): t must be a fragment inside the variable at an even offset")));
                }
                if !matches!(opnd_ty(f, *s), Ok(DType::Frag2)) {
                    errs.push(here("var_pk_fma: the scale must be a Frag2 (e.g. frag2_dup(s))".to_string()));
                }
            }
            Stmt::VarPkMul { var, start, s } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} updated outside its loop")));
                }
                let vw = match f.var_ty(*var) {
                    Some(DType::Frag2) => 2,
                    Some(DType::Frag4) => 4,
                    Some(DType::Frag8) => 8,
                    Some(DType::Frag16) => 16,
                    _ => 0,
                };
                if vw == 0 || *start % 2 != 0 || *start as u32 + 2 > vw {
                    errs.push(here(format!("var_pk_mul: var{var} ({vw} dwords) start {start}: a dword pair inside the variable at an even offset")));
                }
                if !matches!(opnd_ty(f, *s), Ok(DType::Frag2)) {
                    errs.push(here("var_pk_mul: the factor must be a Frag2".to_string()));
                }
            }
            Stmt::VarScalePk { var, pair } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} scaled outside its loop")));
                }
                if f.var_ty(*var) != Some(DType::Frag16) {
                    errs.push(here(format!("var{var} must be a frag16 to be scaled in place")));
                }
                if let Ok(t) = opnd_ty(f, *pair) {
                    if t != DType::Frag2 {
                        errs.push(here(format!("var scale pair: expected frag2, found {}", t.name())));
                    }
                }
            }
            Stmt::VarMfmaScaleC { var, .. } | Stmt::VarMfmaFp8Z { var, .. } | Stmt::VarMfmaFp8C { var, .. } => {
                if f.var_ty(*var) != Some(DType::Frag16) {
                    errs.push(here(format!("var{var} must be a frag16 accumulator")));
                }
            }
            Stmt::VarMfmaFp8 { var, a, b } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} accumulated outside its loop")));
                }
                if f.var_ty(*var) != Some(DType::Frag16) {
                    errs.push(here(format!("var{var} must be a frag16 accumulator")));
                }
                for o in [a, b] {
                    match opnd_ty(f, *o) {
                        Ok(DType::Frag8) => {}
                        other => errs.push(here(format!("fp8 mfma operand is {other:?}, expected frag8"))),
                    }
                }
            }
            Stmt::VarMfmaScale { var, a, b, scale_a, scale_b, .. } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} accumulated outside its loop")));
                }
                if f.var_ty(*var) != Some(DType::Frag16) {
                    errs.push(here(format!("var{var} must be a frag16 accumulator")));
                }
                for (o, ty) in [(a, DType::Frag8), (b, DType::Frag8)] {
                    match opnd_ty(f, *o) {
                        Ok(t) if t == ty => {}
                        Ok(t) => errs.push(here(format!("mfma operand is {}, expected {}", t.name(), ty.name()))),
                        Err(e) => errs.push(here(e)),
                    }
                }
                for o in [scale_a, scale_b] {
                    if let Err(e) = expect_int(f, *o, "mfma scale") {
                        errs.push(here(e));
                    }
                }
            }
            Stmt::VarAsm { var, block, inputs } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} updated by an asm block outside its loop")));
                }
                let ports: Vec<_> = block.inputs().iter().collect();
                match ports.first() {
                    Some(p0) if p0.mutable => {
                        if !f.var_ty(*var).map_or(false, |t| asm_port_accepts(p0.class, t)) {
                            errs.push(here(format!("asm block `{}`: in/out port {:?} does not match var{var}", block.name(), p0.class)));
                        }
                    }
                    _ => errs.push(here(format!("asm block `{}` has no leading in/out port for var{var}", block.name()))),
                }
                if ports.len() != inputs.len() + 1 || ports.iter().skip(1).any(|p| p.mutable) {
                    errs.push(here(format!("asm block `{}`: {} inputs bound for {} remaining ports", block.name(), inputs.len(), ports.len().saturating_sub(1))));
                } else {
                    for (k, (p, o)) in ports.iter().skip(1).zip(inputs).enumerate() {
                        match opnd_ty(f, *o) {
                            Ok(t) if asm_port_accepts(p.class, t) => {}
                            other => errs.push(here(format!("asm block `{}`: input {k} is {other:?}, the port is {:?}", block.name(), p.class))),
                        }
                    }
                }
            }
            Stmt::VarAsmN { vars, block, inputs } => {
                let muts: Vec<_> = block.inputs().iter().filter(|p| p.mutable).collect();
                if muts.len() != vars.len() {
                    errs.push(here(format!("asm block `{}` has {} in/out ports, {} variables bound", block.name(), muts.len(), vars.len())));
                } else {
                    for (k, (p, v)) in muts.iter().zip(vars).enumerate() {
                        let ok = loop_vars.iter().rev().any(|vs| vs.contains(v)) || done_vars.contains(v);
                        if !ok {
                            errs.push(here(format!("var{v} updated by an asm block outside its loop")));
                        }
                        if !f.var_ty(*v).map_or(false, |t| asm_port_accepts(p.class, t)) {
                            errs.push(here(format!("asm block `{}`: in/out port {k} ({:?}) does not match var{v}", block.name(), p.class)));
                        }
                    }
                }
                let ro: Vec<_> = block.inputs().iter().filter(|p| !p.mutable).collect();
                if ro.len() != inputs.len() {
                    errs.push(here(format!("asm block `{}`: {} inputs bound for {} read-only ports", block.name(), inputs.len(), ro.len())));
                } else {
                    for (k, (p, o)) in ro.iter().zip(inputs).enumerate() {
                        match opnd_ty(f, *o) {
                            Ok(t) if asm_port_accepts(p.class, t) => {}
                            other => errs.push(here(format!("asm block `{}`: input {k} is {other:?}, the port is {:?}", block.name(), p.class))),
                        }
                    }
                }
            }
            Stmt::VarMfmaScale16 { var, a, b, scale_a, scale_b, .. } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} accumulated outside its loop")));
                }
                if f.var_ty(*var) != Some(DType::Frag4) {
                    errs.push(here(format!("var{var} must be a frag4 accumulator (16x16 MFMA)")));
                }
                for (o, ty) in [(a, DType::Frag8), (b, DType::Frag8)] {
                    match opnd_ty(f, *o) {
                        Ok(t) if t == ty => {}
                        Ok(t) => errs.push(here(format!("mfma 16x16x128 operand is {}, expected {}", t.name(), ty.name()))),
                        Err(e) => errs.push(here(e)),
                    }
                }
                for (o, what) in [(scale_a, "scale_a"), (scale_b, "scale_b")] {
                    if let Err(e) = expect_int(f, *o, what) {
                        errs.push(here(e));
                    }
                }
            }
            Stmt::VarSmfmac { var, a, b, idx } => {
                let ok = loop_vars.iter().rev().any(|vs| vs.contains(var)) || done_vars.contains(var);
                if !ok {
                    errs.push(here(format!("var{var} accumulated outside its loop")));
                }
                if f.var_ty(*var) != Some(DType::Frag4) {
                    errs.push(here(format!("var{var} must be a frag4 accumulator")));
                }
                for (o, ty) in [(a, DType::Frag4), (b, DType::Frag8)] {
                    match opnd_ty(f, *o) {
                        Ok(t) if t == ty => {}
                        Ok(t) => errs.push(here(format!("smfmac operand is {}, expected {}", t.name(), ty.name()))),
                        Err(e) => errs.push(here(e)),
                    }
                }
                if let Err(e) = expect_int(f, *idx, "smfmac index") {
                    errs.push(here(e));
                }
            }
            Stmt::BeginLoop { vars, init } => {
                if vars.len() != init.len() {
                    errs.push(here("begin_loop: vars/init length mismatch".into()));
                }
                for (i, var) in vars.iter().enumerate() {
                    if let Some(Opnd::Val(v)) = init.get(i) {
                        if !visible(&scopes, *v) {
                            errs.push(here(format!("loop init v{v} is not visible")));
                        }
                    }
                    if let (Some(vt), Some(e)) = (f.var_ty(*var), init.get(i)) {
                        if let Ok(t) = opnd_ty(f, *e) {
                            if vt != t && !(vt.is_int() && t.is_int()) {
                                errs.push(here(format!("loop var{var} type {} != init {}", vt.name(), t.name())));
                            }
                        }
                    }
                }
                loop_vars.push(vars.clone());
                vars_defined.extend(vars.iter().copied());
                loop_depth += 1;
                scopes.push(HashSet::new());
            }
            Stmt::BreakIf { cond } => {
                if loop_depth == 0 {
                    errs.push(here("break outside loop".into()));
                }
                if let Ok(t) = opnd_ty(f, *cond) {
                    if t != DType::I1 {
                        errs.push(here(format!("break: expected i1, found {}", t.name())));
                    }
                }
                if let Opnd::Val(v) = cond {
                    if !visible(&scopes, *v) {
                        errs.push(here(format!("operand v{v} is not visible here")));
                    }
                }
            }
            Stmt::EndLoop => {
                if loop_depth == 0 {
                    errs.push(here("endloop without loop".into()));
                } else {
                    loop_depth -= 1;
                    if let Some(vs) = loop_vars.pop() {
                    done_vars.extend(vs);
                }
                    // Values (including loop variables) stay visible after the
                    // loop: a loop variable then holds its last value, which is
                    // what the lowering leaves in its register.
                    let inner = scopes.pop().unwrap_or_default();
                    if let Some(parent) = scopes.last_mut() {
                        parent.extend(inner);
                    } else {
                        errs.push(here("endloop without enclosing scope".into()));
                    }
                }
            }
            Stmt::BeginIf { cond } => {
                match opnd_ty(f, *cond) {
                    Ok(DType::I1) => {}
                    Ok(t) => errs.push(here(format!("if: expected i1, found {}", t.name()))),
                    Err(e) => errs.push(here(e)),
                }
                if_depth += 1;
                scopes.push(HashSet::new());
            }
            Stmt::Else => {
                if if_depth == 0 {
                    errs.push(here("else without if".into()));
                }
                scopes.pop();
                scopes.push(HashSet::new());
            }
            Stmt::EndIf => {
                if if_depth == 0 {
                    errs.push(here("endif without if".into()));
                } else {
                    if_depth -= 1;
                    scopes.pop();
                }
            }
        }
    }

    if loop_depth != 0 {
        errs.push("unterminated loop".to_string());
    }
    if if_depth != 0 {
        errs.push("unterminated if".to_string());
    }
    errs
}
/// Kernel definitions built with this DSL.
pub mod expr;
pub mod print;
pub mod facts;
pub mod plan_derive;
pub mod units;
pub use facts::Captured;
pub mod ir_text;
pub mod plan;
pub mod tdm_pad;
mod ir_codec;
pub mod specialize;
pub use expr::{ev, ox, varx};
pub use expr::{Cond, Ptr, F32, I32};

/// Every `Opnd` a statement reads (loop variables read implicitly by in-place `Var*` statements are not listed).
/// The value / variable operands a statement reads (structure and contract markers: none).
/// `Undef` values are only the initial values of loop / scope variables: any other read is an error.
fn check_undef_reads(f: &Function, errs: &mut Vec<String>) {
    let undef: std::collections::HashSet<ValueId> = f.stmts().iter().filter_map(|s| match s {
        Stmt::Let { dst, op: Op::Undef { .. } } => Some(*dst),
        _ => None,
    }).collect();
    if undef.is_empty() {
        return;
    }
    for (idx, st) in f.stmts().iter().enumerate() {
        if matches!(st, Stmt::BeginLoop { .. }) || format!("{st:?}").starts_with("DeclareVars") {
            continue;
        }
        for o in stmt_operands(st) {
            if let Opnd::Val(v) = o {
                if undef.contains(&v) {
                    errs.push(format!("stmt {idx}: reads the undefined value v{v} (Undef is only a variable's initial value)"));
                }
            }
        }
    }
}

/// Variables declared with an `Undef` initial value (`declare_vars_undef`, or a loop variable starting undefined) must be defined
/// (`set_var`) on every path before any read. A structured walk: `if` arms join by intersection (an arm without `else` keeps the state
/// before the `if`), a loop body is checked in its first iteration and the state after the loop is the intersection over its exits
/// (`break_if` / `break`). Kernels with gotos are not checked here (exact mode only).
fn check_undef_vars(f: &Function, errs: &mut Vec<String>) {
    use std::collections::HashSet;
    let undef_vals: HashSet<ValueId> = f.stmts().iter().filter_map(|s| match s {
        Stmt::Let { dst, op: Op::Undef { .. } } => Some(*dst),
        _ => None,
    }).collect();
    if undef_vals.is_empty() {
        return;
    }
    // the variables that START undefined
    let mut tracked: HashSet<u32> = HashSet::new();
    for s in f.stmts() {
        if let Stmt::BeginLoop { vars, init } | Stmt::DeclareVars { vars, init } = s {
            for (v, i) in vars.iter().zip(init.iter()) {
                if matches!(i, Opnd::Val(x) if undef_vals.contains(x)) {
                    tracked.insert(v.0);
                }
            }
        }
    }
    if tracked.is_empty() {
        return;
    }
    // the undefined set: `undef` = tracked variables NOT defined on every path to here
    let mut undef: HashSet<u32> = HashSet::new();
    // if stack: (state before the if, state at the end of the then arm once `else` is met)
    let mut ifs: Vec<(HashSet<u32>, Option<HashSet<u32>>)> = Vec::new();
    // loop stack: the join (union of undefined) over the exits
    let mut loops: Vec<Option<HashSet<u32>>> = Vec::new();
    let mut reported: HashSet<u32> = HashSet::new();
    for (idx, st) in f.stmts().iter().enumerate() {
        let mut read = |o: &Opnd, undef: &HashSet<u32>, errs: &mut Vec<String>| {
            if let Opnd::Var(v) = o {
                if undef.contains(&v.0) && reported.insert(v.0) {
                    errs.push(format!("stmt {idx}: reads the variable var{} before it is defined on every path (declared without an initial value: set_var it first)", v.0));
                }
            }
        };
        match st {
            Stmt::BeginLoop { vars, init } | Stmt::DeclareVars { vars, init } => {
                for (v, i) in vars.iter().zip(init.iter()) {
                    if matches!(i, Opnd::Val(x) if undef_vals.contains(x)) {
                        undef.insert(v.0);
                    } else {
                        read(i, &undef, errs);
                        undef.remove(&v.0);
                    }
                }
                if matches!(st, Stmt::BeginLoop { .. }) {
                    loops.push(None);
                }
            }
            Stmt::SetVar { var, value } => {
                read(value, &undef, errs);
                undef.remove(&var.0);
            }
            Stmt::BeginIf { cond } => {
                read(cond, &undef, errs);
                ifs.push((undef.clone(), None));
            }
            Stmt::Else => {
                if let Some((before, then_end)) = ifs.last_mut() {
                    *then_end = Some(undef.clone());
                    undef = before.clone();
                }
            }
            Stmt::EndIf => {
                if let Some((before, then_end)) = ifs.pop() {
                    // the join: undefined on either path
                    let other = then_end.unwrap_or(before);
                    undef = undef.union(&other).copied().collect();
                }
            }
            Stmt::BreakIf { cond } => {
                read(cond, &undef, errs);
                if let Some(l) = loops.last_mut() {
                    *l = Some(match l.take() {
                        Some(s) => s.union(&undef).copied().collect(),
                        None => undef.clone(),
                    });
                }
            }
            Stmt::EndLoop => {
                // after the loop: undefined on some exit (a loop without a break never exits: keep the state)
                if let Some(Some(s)) = loops.pop() {
                    undef = s;
                }
            }
            Stmt::Goto { .. } | Stmt::GotoIf { .. } => return,
            _ => {
                if format!("{st:?}").starts_with("Break") {
                    if let Some(l) = loops.last_mut() {
                        *l = Some(match l.take() {
                            Some(s) => s.union(&undef).copied().collect(),
                            None => undef.clone(),
                        });
                    }
                }
                for o in stmt_operands(st) {
                    read(&o, &undef, errs);
                }
                // in-place variable statements read the variable
                let dbg = format!("{st:?}");
                if dbg.starts_with("Var") {
                    for v in tracked.iter() {
                        if dbg.contains(&format!("var: VarId({v})")) && undef.contains(v) && reported.insert(*v) {
                            errs.push(format!("stmt {idx}: updates the variable var{v} in place before it is defined on every path"));
                        }
                    }
                }
            }
        }
    }
}

pub fn stmt_operands(st: &Stmt) -> Vec<Opnd> {
    match st {
        Stmt::Let { op, .. } => op.operands(),
        Stmt::StoreU16 { base, value, .. } | Stmt::StoreF32 { base, value, .. } | Stmt::StoreF32x4 { base, value, .. } | Stmt::StoreF32Wt { base, value, .. } | Stmt::StoreF32x2 { base, value, .. } => vec![*base, *value],
        Stmt::FenceRelease { .. } | Stmt::FenceAcquire { .. } | Stmt::FenceSystem { .. } => vec![],
        Stmt::StoreLdsB32 { addr, value } | Stmt::StoreLdsB128 { addr, value } | Stmt::StoreLdsB64 { addr, value } => vec![*addr, *value],
        Stmt::LoadGlobalLds { base, lds_addr, .. } => vec![*base, *lds_addr],
        Stmt::BufferStore { rsrc, voff, soff, value, .. } => {
            let mut v = vec![*rsrc];
            v.extend(voff.iter().copied());
            v.push(*soff);
            v.push(*value);
            v
        }
        Stmt::BufferLoadLds { rsrc, voff, soff, lds_addr, .. } => {
            let mut v = vec![*rsrc];
            v.extend(voff.iter().copied());
            v.push(*soff);
            v.push(*lds_addr);
            v
        }
        Stmt::SetVar { value, .. } => vec![*value],
        Stmt::StoreGlobalN { base, value, .. } => vec![*base, *value],
        Stmt::BufferStoreN { rsrc, voff, soff, value, .. } => {
            let mut v = vec![*rsrc];
            v.extend(voff.iter().copied());
            v.push(*soff);
            v.push(*value);
            v
        }
        Stmt::StoreLdsN { addr, value, .. } => vec![*addr, *value],
        Stmt::StoreLds2 { addr, v0, v1, .. } => vec![*addr, *v0, *v1],
        Stmt::VarPkFma { t, s, .. } => vec![*t, *s],
        Stmt::VarPkMul { s, .. } => vec![*s],
        Stmt::AtomicLdsNoRet { addr, value, .. } => vec![*addr, *value],
        Stmt::AtomicGlobalNoRet { base, value, .. } => vec![*base, *value],
        Stmt::BufferAtomicNoRet { rsrc, voff, soff, value, .. } => {
            let mut v = vec![*rsrc];
            v.extend(voff.iter().copied());
            v.push(*soff);
            v.push(*value);
            v
        }
        Stmt::VarMfma { a, b, scale, .. } => {
            let mut v = vec![*a, *b];
            if let Some(s) = scale {
                v.push(s.sa);
                v.push(s.sb);
            }
            v
        }
        Stmt::VarScaleF32 { scalar, .. } | Stmt::VarScaleLane { scalar, .. } => vec![*scalar],
        Stmt::VarSetLane { var, value, .. } => vec![Opnd::Var(*var), *value],
        Stmt::VarScalePk { pair, .. } | Stmt::VarAddPk { pair, .. } => vec![*pair],
        Stmt::VarMfmaF16Z { a, b, .. } => vec![*a, *b],
        Stmt::VarMfmaScale { a, b, scale_a, scale_b, .. } => {
            vec![*a, *b, *scale_a, *scale_b]
        }
        Stmt::VarMfmaScaleC { a, b, c, scale_a, scale_b, .. } => vec![*a, *b, *c, *scale_a, *scale_b],
        Stmt::VarMfmaFp8 { a, b, .. } | Stmt::VarMfmaFp8Z { a, b, .. } => vec![*a, *b],
        Stmt::VarMfmaFp8C { a, b, c, .. } => vec![*a, *b, *c],
        Stmt::VarSmfmac { a, b, idx, .. } => vec![*a, *b, *idx],
        Stmt::VarMfmaScale16 { a, b, scale_a, scale_b, .. } => vec![*a, *b, *scale_a, *scale_b],
        Stmt::VarAsm { inputs, .. } | Stmt::VarAsmN { inputs, .. } => inputs.clone(),
        Stmt::BeginLoop { init, .. } | Stmt::DeclareVars { init, .. } => init.clone(),
        Stmt::Raw { reads, .. } => reads.clone(),
        Stmt::Sys { reads, .. } => reads.clone(),
        Stmt::ExecFromMask { mask } => vec![*mask],
        Stmt::LoadAsyncLds { lds, vaddr, .. } | Stmt::StoreAsyncLds { lds, vaddr, .. } => vec![*lds, *vaddr],
        Stmt::ExecSelect { cond, a, b } => vec![*cond, *a, *b],
        Stmt::GotoIf { cond, .. } => vec![*cond],
        Stmt::TensorLoadToLds { g0, g1, g2, g3, .. } | Stmt::TensorStoreFromLds { g0, g1, g2, g3, .. } => {
            let mut v = vec![*g0, *g1];
            v.extend(g2.iter().copied());
            v.extend(g3.iter().copied());
            v
        }
        // (the M0 value an exact kernel sets for its DMAs is a read)
        Stmt::SetM0 { value } => vec![*value],
        Stmt::BreakIf { cond } | Stmt::BeginIf { cond } => vec![*cond],
        _ => Vec::new(),
    }
}

/// Value type of a safe-asm block's single output port (`I32` for one dword: callers bitcast as needed).
pub fn asm_out_ty(b: &amdgpu_safeasm::AsmBlock) -> DType {
    use amdgpu_safeasm::AClass;
    match b.outputs().first().map(|p| p.class) {
        Some(AClass::V2) => DType::Frag2,
        Some(AClass::V4) => DType::Frag4,
        Some(AClass::V8) => DType::Frag8,
        Some(AClass::V16) => DType::Frag16,
        _ => DType::I32,
    }
}

/// The DSL type a safe-asm input port of class `c` accepts (one dword: any 32-bit value).
pub fn asm_port_accepts(c: amdgpu_safeasm::AClass, ty: DType) -> bool {
    use amdgpu_safeasm::AClass;
    match c {
        AClass::V1 => matches!(ty, DType::I32 | DType::U32 | DType::F32 | DType::F16),
        AClass::V2 => matches!(ty, DType::Frag2 | DType::Ptr),
        AClass::V4 => ty == DType::Frag4,
        AClass::V8 => ty == DType::Frag8,
        AClass::V16 => ty == DType::Frag16,
        AClass::S1 | AClass::S2 => false,
    }
}

/// The variables a statement writes in place.
pub fn stmt_var_writes(st: &Stmt) -> Vec<VarId> {
    match st {
        Stmt::SetVar { var, .. }
        | Stmt::VarScaleF32 { var, .. }
        | Stmt::VarScalePk { var, .. }
        | Stmt::VarPkFma { var, .. }
        | Stmt::VarPkMul { var, .. }
        | Stmt::VarAddPk { var, .. }
        | Stmt::VarMfmaF16Z { var, .. }
        | Stmt::VarScaleLane { var, .. }
        | Stmt::VarSetLane { var, .. }
        | Stmt::VarMfmaScale { var, .. }
        | Stmt::VarMfmaScale16 { var, .. }
        | Stmt::VarMfmaScaleC { var, .. }
        | Stmt::VarMfmaFp8 { var, .. }
        | Stmt::VarMfmaFp8Z { var, .. }
        | Stmt::VarMfmaFp8C { var, .. }
        | Stmt::VarSmfmac { var, .. }
        | Stmt::VarMfma { var, .. }
        | Stmt::VarAsm { var, .. } => vec![*var],
        Stmt::VarAsmN { vars, .. } | Stmt::BeginLoop { vars, .. } | Stmt::DeclareVars { vars, .. } => vars.clone(),
        _ => Vec::new(),
    }
}

/// `VarSlice8` views: a slice of `var` must not be used after an in-place write of `var` (it would read the new registers). Over the linear
/// statement order (a write inside a loop body that precedes the slice's definition in the next iteration is a new slice value).
fn check_var_slices(f: &Function, errs: &mut Vec<String>) {
    let mut live: std::collections::HashMap<ValueId, (VarId, bool)> = std::collections::HashMap::new();
    for (idx, st) in f.stmts().iter().enumerate() {
        for o in stmt_operands(st) {
            if let Opnd::Val(v) = o {
                if let Some((var, stale)) = live.get(&v) {
                    if *stale {
                        errs.push(format!("stmt {idx}: v{v} (a slice of var{var}) is used after var{var} was written"));
                    }
                }
            }
        }
        if let Stmt::Let { dst, op: Op::VarSlice8 { var, half } } = st {
            if f.var_ty(*var) != Some(DType::Frag16) || *half > 1 {
                errs.push(format!("stmt {idx}: var_slice8 needs a frag16 variable and half 0 / 1"));
            }
            live.insert(*dst, (*var, false));
        }
        if let Stmt::Let { dst, op: Op::VarSlice4 { var, idx: q } } = st {
            let ok = match f.var_ty(*var) {
                Some(DType::Frag8) => *q < 2,
                Some(DType::Frag16) => *q < 4,
                _ => false,
            };
            if !ok {
                errs.push(format!("stmt {idx}: var_slice4 needs a frag8 (idx 0..1) or frag16 (idx 0..3) variable"));
            }
            live.insert(*dst, (*var, false));
        }
        for w in stmt_var_writes(st) {
            for (_, (var, stale)) in live.iter_mut() {
                if *var == w {
                    *stale = true;
                }
            }
        }
    }
}

/// Wave-uniform values (a conservative forward analysis): constants, kernel arguments, workgroup ids, `workitem_id >> k` (k >= 6: one value
/// per 64-lane wave of a 1-D workgroup), `readfirstlane` / `readlane` / `ballot`, and pure ops / loads whose operands are all uniform (a load
/// from a uniform address returns the same value in every lane); loop variables whose initial value and every write are uniform.
pub fn uniform_values(f: &Function) -> (std::collections::HashSet<ValueId>, std::collections::HashSet<VarId>) {
    use std::collections::HashSet;
    let stmts = f.stmts();
    let mut uvars: HashSet<VarId> = (0..f.var_tys.len() as u32).map(VarId).collect();
    loop {
        let mut u: HashSet<ValueId> = HashSet::new();
        let mut wid: HashSet<ValueId> = HashSet::new();
        let mut consts: std::collections::HashMap<ValueId, i32> = std::collections::HashMap::new();
        let is_u = |o: &Opnd, u: &HashSet<ValueId>, uv: &HashSet<VarId>| match o {
            Opnd::I32(_) | Opnd::F32(_) => true,
            Opnd::Val(v) => u.contains(v),
            Opnd::Var(v) => uv.contains(v),
        };
        let mut changed = false;
        for st in stmts {
            match st {
                Stmt::Let { dst, op } => {
                    if let Op::ConstI32(k) = op {
                        consts.insert(*dst, *k);
                    }
                    let uni = match op {
                        Op::WorkitemId => {
                            wid.insert(*dst);
                            false
                        }
                        Op::LshrI32(Opnd::Val(a), b) if wid.contains(a) => match b {
                            Opnd::I32(k) => *k >= 6,
                            Opnd::Val(v) => consts.get(v).map_or(false, |k| *k >= 6),
                            _ => false,
                        },
                        Op::ReadFirstLane(_) | Op::ReadLane { .. } | Op::Ballot { .. } | Op::AnyLane(_) | Op::MovS { .. } => true,
                        // a verbatim instruction: uniform exactly when it writes SGPRs (the author's choice of instruction)
                        Op::Raw { scalar, .. } => *scalar,
                        Op::Wmma { .. } => false,
                        // per-lane by construction (lane permutes, matrix results, atomics' per-lane old values, asm)
                        Op::Permlane { .. } | Op::PermlaneIdxGen { .. } | Op::Dpp { .. } | Op::DppAlu { .. } | Op::DppQuadPerm { .. } | Op::Permlane32Swap { .. } | Op::SwapA { .. } | Op::Permlane16SwapA { .. } | Op::VAddU64 { .. } | Op::CvtPkFp8Half { .. } | Op::Permlane32SwapA { .. } | Op::Permlane32SwapB { .. } | Op::Permlane16Swap { .. }
                        | Op::Bpermute { .. } | Op::Permute { .. } | Op::Swizzle { .. } | Op::WriteLane { .. } | Op::PartnerMaxF32(..)
                        | Op::MfmaF16 { .. } | Op::MfmaF16Wide { .. } | Op::MfmaBf16Wide { .. } | Op::MfmaScaleFp8_32x32x64 { .. } | Op::MfmaFp8_32x32x64 { .. }
                        | Op::SmfmacFp8_16x16x128 { .. } | Op::Mfma { .. } | Op::AtomicLds { .. } | Op::AtomicGlobal { .. } | Op::AtomicGlobalU64 { .. } | Op::BufferAtomicRet { .. } | Op::AtomicAddU32 { .. }
                        | Op::Asm { .. } | Op::LoadLdsTrB8 { .. } | Op::LoadLdsTr4B8 { .. } | Op::LoadLdsTrB16 { .. } | Op::LoadLdsTr16B128 { .. } | Op::LoadLdsTr4B64 { .. } | Op::CvtScalePk8 { .. } | Op::DequantPk8Bf16 { .. } | Op::PkMulBf16 { .. } => false,
                        _ => op.operands().iter().all(|o| is_u(o, &u, &uvars)),
                    };
                    if uni {
                        u.insert(*dst);
                    }
                }
                Stmt::BeginLoop { vars, init } | Stmt::DeclareVars { vars, init } => {
                    for (v, i) in vars.iter().zip(init.iter()) {
                        if uvars.contains(v) && !is_u(i, &u, &uvars) {
                            uvars.remove(v);
                            changed = true;
                        }
                    }
                }
                Stmt::SetVar { var, value } => {
                    if uvars.contains(var) && !is_u(value, &u, &uvars) {
                        uvars.remove(var);
                        changed = true;
                    }
                }
                _ => {
                    for w in stmt_var_writes(st) {
                        if uvars.remove(&w) {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            return (u, uvars);
        }
    }
}

/// `break_if` and `begin_if` branch on the WAVE (`s_cbranch_vccnz` / scalar compare): a per-lane condition would exit / skip for the whole wave
/// when ANY lane's condition holds, silently running the wrong trip count. Every branch condition must be wave-uniform.
fn check_uniform_branches(f: &Function, errs: &mut Vec<String>) {
    let (u, uv) = uniform_values(f);
    for (idx, st) in f.stmts().iter().enumerate() {
        let (cond, what) = match st {
            Stmt::BreakIf { cond } => (cond, "break_if"),
            Stmt::BeginIf { cond } => (cond, "if"),
            _ => continue,
        };
        let ok = match cond {
            Opnd::I32(_) | Opnd::F32(_) => true,
            Opnd::Val(v) => u.contains(v),
            Opnd::Var(v) => uv.contains(v),
        };
        if !ok {
            errs.push(format!(
                "stmt {idx}: {what} condition {cond:?} is not provably wave-uniform (wrap it in `any_lane(..)` if the wave-level 'any lane' reading is intended): DSL branches are wave-level (the whole wave branches when ANY \
                 lane's condition holds), so a per-lane condition silently runs the wrong trip count / skips lanes that should run. Use wave-uniform \
                 bounds (kernel arguments, workgroup ids, readfirstlane / readlane / ballot results) and predicate the per-lane work instead (select, \
                 masked buffer offsets)"
            ));
        }
    }
}

/// E5: exact branch forms and scope variables (docs/exact-mode.md section 5; layout / scope only, no instruction of their own).
impl FnBuilder {
    /// `begin_if` whose then-branch is laid out out of line at the layout anchor `anchor` (`layout_anchor`): the condition's taken edge
    /// enters it, its end jumps to the join (a cold path), or `break`s out of the enclosing loop (a loop exit with its own body).
    #[track_caller]
    pub fn begin_if_at(&mut self, cond: impl Into<Opnd>, anchor: &str) {
        self.push_stmt(Stmt::BranchPlace { anchor: anchor.to_string() });
        self.push_stmt(Stmt::BeginIf { cond: cond.into() });
    }
    /// The place where the out-of-line branches anchored at `name` are laid out.
    #[track_caller]
    pub fn layout_anchor(&mut self, name: &str) {
        self.push_stmt(Stmt::LayoutAnchor { name: name.to_string() });
    }
    /// Variables without a loop, initialised from `inits` (like `begin_loop`'s): visible to the rest of the enclosing structural block.
    #[track_caller]
    pub fn declare_vars(&mut self, inits: &[(DType, Opnd)]) -> Vec<VarId> {
        let mut vars = Vec::with_capacity(inits.len());
        let mut init = Vec::with_capacity(inits.len());
        for (ty, val) in inits {
            let id = VarId(self.f.var_tys.len() as u32);
            self.f.var_tys.push(*ty);
            vars.push(id);
            init.push(*val);
        }
        self.push_stmt(Stmt::DeclareVars { vars: vars.clone(), init });
        vars
    }
}
