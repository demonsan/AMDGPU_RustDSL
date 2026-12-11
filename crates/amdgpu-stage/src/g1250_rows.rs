//! The composable gfx1250 row / token stage library (docs/fusion-stage-library-design.md §1, docs/g1250-rows.md): wave32 stage builders for the
//! row kernels (residual add, RMSNorm, dual RMSNorm, clamped SwiGLU, MX 1x32 block quantization, per-head QK-norm + RoPE + paged KV store) that the
//! kernel families instantiate and the GEMM epilogues / other families reuse.
//!
//! Every builder returns a [`StageInst`] (its emission units, boundary contract and hand-over) plus the values it produces, so stages compose in
//! both ways of `amdgpu_stage::stage`:
//! * sequentially through [`StageInst::emit`]: a `Node::Stage` region per stage, its contract (`StageVal` / `StageScalar`) checked by GV-STAGE;
//! * interleaved through [`stage::compose`]: the instances' units (one unit per wave step) are woven into ONE phase by the Weaver
//!   ([`step_order`]: `scale_i -> quant_i -> store_i` per step, so a step's values die before the next step's are born) and the back-end Weaver
//!   (`bweave`) may reorder them further within the dependences.
//!
//! The wave32 fragment model: a lane holds one 16-byte chunk (8 bf16 = 4 packed dwords = [`StageVal`] `elem_bits` 128, or 8 f32 values) per step,
//! the 4 lanes of a quad hold the 32 elements of one MX block, a wave step covers 256 elements = 8 MX blocks. A row of `n` elements is `n / 8`
//! chunks; lane `l` of wave `w` of the row holds chunk `32 (w + W i) + l` in step `i` (`W` = waves per row; `row_mode`) or, in the 2-D tile form
//! (`tile_mode`, no cross-lane row reduction: SwiGLU), chunk `32 (c P + i) + l` of the row's column tile `c` of `P` steps. Chunks past the end
//! of the row (the last step of a row that is not a whole number of steps) are masked: loads return zero (buffer out-of-range) or a clamped chunk
//! (global), their contribution to a reduction is selected to zero, their stores are dropped by an offset past every descriptor.
//!
//! Kernels bind the stage descriptors (`buffer_desc_dyn` over `M x row bytes`: rows past `M` read zeros and their stores are dropped).

use amdgpu_dsl::{CachePolicy, CmpPred, CmpTy, CvtPk8Kind, DType, DppAluOp, FnBuilder, MemTy, Op, Opnd, StageContract, StageScalar, StageVal, UnOp, ValueId};
use amdgpu_tile::mx::{block32_e8m0, scale_offset, MxDtype, MxRoundMode, ScaleLayout};
use amdgpu_tile::prims::{act, bf16x8_to_f32, bf16x8_to_f32_pairs, Act};
use amdgpu_tile::shared::{Shared, SlotIdx};
use amdgpu_tile::tileop::{group_allreduce_w, wave_allreduce_w};
use amdgpu_tile::{ev, Lane};

use crate::stage::{Prim, StageInst};
use crate::weave::Units;

/// Threads of a row CTA: 8 wave32.
pub const ROW_THREADS: u32 = 256;
/// The wave roles of every row stage (all waves run every stage).
fn roles() -> Vec<String> {
    vec!["all".to_string()]
}

/// Offset past every descriptor: out-of-range buffer loads return 0, stores are dropped.
pub const OOB: i32 = -16;

/// How a row of `n` elements is spread over waves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGeom {
    /// elements per row (a multiple of 256)
    pub n: u32,
    /// waves per row: 1, 2, 4, 8 (256-thread CTAs, `8 / w` rows each) or 16, 32 (512 / 1024-thread CTAs, one row each; `row_mode`; the waves exchange partial sums through LDS)
    pub w: u32,
    /// `tile_mode`: the steps `P` of one wave's column tile (the row is split into column tiles of `P` steps over a 2-D grid); 0 = `row_mode`
    pub tile: u32,
    /// lane-block form (`RowGeom::lane_block`): a lane owns ONE whole 32-element MX block (4 consecutive 16-byte chunks), a row of `n` elements spans `n / 1024` waves (one row per CTA)
    pub lb: bool,
    /// one row per CTA of `32 w` threads (row mode; the launch shape of the vendor Triton row kernel: 128-thread CTAs at `w = 4`): finer CTA granularity, a CTA's waves are only its own row's
    pub solo: bool,
}

impl RowGeom {
    /// Row mode: `w` waves per row, `8 / w` rows per CTA.
    pub fn row(n: u32, w: u32) -> RowGeom {
        assert!(n >= 256 && n % 256 == 0, "RowGeom: n = {n} (a multiple of 256)");
        assert!([1, 2, 4, 8, 16, 32].contains(&w), "RowGeom: {w} waves per row (1, 2, 4, 8, 16 or 32)");
        RowGeom { n, w, tile: 0, lb: false, solo: false }
    }
    /// Head mode: one wave per head row of `n` elements (a multiple of 32: the quad blocks stay whole), chunks past the row end masked (a wave holds
    /// 256 elements per step: `n = 192` runs 24 lanes, `n = 576` three steps).
    pub fn head(n: u32) -> RowGeom {
        assert!(n >= 32 && n % 32 == 0, "RowGeom: head width {n} (a multiple of 32)");
        RowGeom { n, w: 1, tile: 0, lb: false, solo: false }
    }
    /// Tile mode: every wave handles `p` steps of one row's columns.
    pub fn tile(n: u32, p: u32) -> RowGeom {
        assert!(n >= 256 && n % 256 == 0, "RowGeom: n = {n} (a multiple of 256)");
        assert!(p >= 1, "RowGeom: {p} steps per tile");
        RowGeom { n, w: 1, tile: p, lb: false, solo: false }
    }
    /// Tile + Lane-block mode (`_s_lb` / `_sn_lb`): 2-D grid where each wave owns `1,024` columns (`32` lanes x `32`-element MX block = `4` contiguous `b128` chunks/lane),
    /// eliminating DPP quad-exchange and writing contiguous `16 B/lane` `buffer_store_b128` (`mxfp4` & `mxfp8`) + `32`-lane contiguous `scale` bytes!
    pub fn tile_lb(n: u32) -> RowGeom {
        assert!(n >= 256 && n % 256 == 0, "RowGeom::tile_lb: n = {n} (a multiple of 256)");
        let tiles = n.div_ceil(1024);
        let w = if tiles % 8 == 0 {
            8
        } else if tiles % 4 == 0 {
            4
        } else if tiles % 2 == 0 {
            2
        } else {
            4
        };
        RowGeom { n, w, tile: 4, lb: true, solo: true }
    }
    /// Lane-block form: a lane owns one whole MX block of 32 elements (4 consecutive 16-byte chunks, steps `i = 0..4` are the chunks `4 b + i` of block `b = 32 wave + lane`), so the block amax is a pure
    /// in-lane reduction (no quad exchange), the E8M0 scale is one byte per lane and the quantized block is 32 contiguous bytes per lane; a row of `n` elements (`n` a multiple of 1024) takes `n / 1024`
    /// waves of a `32 n / 1024`-thread CTA (one row per CTA). The layout of the vendor Triton row kernel (`_fused_rms_mxfp8_kernel`).
    pub fn lane_block(n: u32) -> RowGeom {
        assert!(n >= 1024 && n % 1024 == 0, "RowGeom::lane_block: n = {n} (a multiple of 1024)");
        RowGeom { n, w: n / 1024, tile: 0, lb: true, solo: false }
    }
    /// Row mode, one row per `32 w`-thread CTA (`solo`).
    pub fn row_solo(n: u32, w: u32) -> RowGeom {
        assert!([2, 4, 8].contains(&w), "RowGeom::row_solo: {w} waves per row (2, 4 or 8)");
        RowGeom { solo: true, ..RowGeom::row(n, w) }
    }
    pub fn tile_mode(&self) -> bool {
        self.tile > 0
    }
    /// Threads of the CTA of this geometry: 256 (8 wave32), or `32 w` for the wide-row forms (`w` = 16 / 32: one row per CTA).
    pub fn threads(&self) -> u32 {
        if self.w > 8 || self.lb || self.solo {
            32 * self.w
        } else {
            ROW_THREADS
        }
    }
    /// Rows a CTA processes (row mode).
    pub fn rows_per_cta(&self) -> u32 {
        (self.threads() / 32) / self.w
    }
    /// 16-byte chunks (8 elements) per row.
    pub fn chunks(&self) -> u32 {
        self.n / 8
    }
    /// Steps of the whole row (one wave step = 32 chunks).
    pub fn row_steps(&self) -> u32 {
        self.chunks().div_ceil(32)
    }
    /// Chunks between consecutive steps of a lane.
    pub fn lane_stride(&self) -> u32 {
        if self.lb {
            1
        } else if self.tile_mode() {
            32
        } else {
            32 * self.w
        }
    }
    /// Steps one wave runs.
    pub fn steps(&self) -> usize {
        if self.tile_mode() {
            self.tile as usize
        } else if self.lb {
            4
        } else {
            self.chunks().div_ceil(self.lane_stride()) as usize
        }
    }
    /// Column tiles (waves) per row of the tile form.
    pub fn tiles_per_row(&self) -> u32 {
        assert!(self.tile_mode());
        if self.lb {
            self.n.div_ceil(1024)
        } else {
            self.row_steps().div_ceil(self.tile)
        }
    }
    /// Step `i` of every lane is inside the row for every wave of the geometry (no mask needed).
    pub fn step_full(&self, i: usize) -> bool {
        !self.tile_mode() && (self.lb || (i as u32 + 1) * self.lane_stride() <= self.chunks())
    }
    /// MX blocks (E8M0 scales) per row: `n / 32`.
    pub fn k_scales(&self) -> u32 {
        self.n / 32
    }
    /// The element table (`[t + 256 v]` -> row element) of `vals` values per step per lane (thread `t`, tile 0 of a 2-D grid): the layout
    /// fingerprint GV-STAGE compares between a producer and its consumers.
    pub fn table(&self, vals: usize) -> Vec<i64> {
        let steps = self.steps();
        let threads = self.threads() as i64;
        let mut t = Vec::with_capacity(threads as usize * steps * vals);
        for v in 0..steps * vals {
            let (i, k) = ((v / vals) as i64, (v % vals) as i64);
            for th in 0..threads {
                let (wave, lane) = (th / 32, th % 32);
                let chunk0 = if self.tile_mode() && self.lb {
                    4 * (wave * 32 + lane)
                } else if self.tile_mode() {
                    wave * self.tile as i64 * 32 + lane
                } else if self.lb {
                    4 * ((wave % self.w as i64) * 32 + lane)
                } else {
                    (wave % self.w as i64) * 32 + lane
                };
                let chunk = chunk0 + i * self.lane_stride() as i64;
                t.push(8 * chunk + if vals == 1 { 0 } else { k * 8 / vals as i64 });
            }
        }
        t
    }
}

/// The per-lane coordinates of a row kernel (kernel glue: computed once before the stages).
#[derive(Clone, Copy, Debug)]
pub struct RowCtx {
    pub geom: RowGeom,
    pub lane: Lane,
    /// the row of this lane's wave
    pub row: ValueId,
    /// the row of the wave inside the CTA (row mode; 0 in tile mode)
    pub row_in_cta: ValueId,
    /// the wave's index inside its row (row mode) / its column tile (tile mode)
    pub wave_in_row: ValueId,
    /// the first chunk of this lane (steps add `lane_stride` chunks)
    pub chunk0: ValueId,
    /// M (the kernarg row count) as an i32 value
    pub m: ValueId,
    /// head mode: the token (grid y) and the head of the wave; row mode: `row` / the wave's row index
    pub token: ValueId,
    pub head: ValueId,
    /// head mode with a head count that is not a multiple of 8: the condition `head < heads` (waves past the last head store nothing)
    pub row_ok: Option<ValueId>,
}

impl RowCtx {
    /// Row mode: the CTA's `8 / w` rows, `w` consecutive waves per row. `m` = the kernarg `M`.
    pub fn row_mode(b: &mut FnBuilder, geom: RowGeom, m: ValueId) -> RowCtx {
        assert!(!geom.tile_mode());
        let lane = Lane::new_w(b, 32);
        let bx = b.let_(Op::WorkgroupIdX);
        if geom.lb {
            // lane-block form: one row per CTA, wave `w` holds the blocks `32 w + lane` (chunk `4 (32 w + lane)` of the first step)
            let wave_in_row = lane.wave;
            let chunk0 = b.bind_i32((ev(lane.wave) << 7) + (ev(lane.lane) << 2));
            return RowCtx { geom, lane, row: bx, row_in_cta: b.c_i32(0), wave_in_row, chunk0, m, token: bx, head: wave_in_row, row_ok: None };
        }
        if geom.solo {
            // one row per CTA: the CTA's waves are the row's waves
            let wave_in_row = lane.wave;
            let chunk0 = b.bind_i32((ev(lane.wave) << 5) + lane.lane());
            return RowCtx { geom, lane, row: bx, row_in_cta: b.c_i32(0), wave_in_row, chunk0, m, token: bx, head: wave_in_row, row_ok: None };
        }
        let w = geom.w as i32;
        let row_in_cta = b.bind_i32(lane.wave().lshr(w.trailing_zeros() as i32));
        let row = b.bind_i32(ev(bx) * geom.rows_per_cta() as i32 + ev(row_in_cta));
        let wave_in_row = b.bind_i32(lane.wave() & (w - 1));
        let chunk0 = b.bind_i32((ev(wave_in_row) << 5) + lane.lane());
        RowCtx { geom, lane, row, row_in_cta, wave_in_row, chunk0, m, token: row, head: wave_in_row, row_ok: None }
    }
    /// Row mode with `group` consecutive row slots per CTA: the context of the CTA's `idx`-th slot (`idx < group`): the CTA covers the `rows_per_cta * group` rows
    /// `bx * rows_per_cta * group ..`, slot `idx` holds the rows `idx * rows_per_cta ..` of them (`self` = the row-mode context, shared lane / M). The waves run the slots one after the other
    /// (the loads of every slot first), so a CTA streams `group` rows per wave-set for the same launch cost.
    pub fn row_group(&self, b: &mut FnBuilder, group: u32, idx: u32) -> RowCtx {
        assert!(!self.geom.tile_mode() && idx < group);
        let bx = b.let_(Op::WorkgroupIdX);
        let rpc = self.geom.rows_per_cta() as i32;
        let row = b.bind_i32(ev(bx) * (rpc * group as i32) + rpc * idx as i32 + ev(self.row_in_cta));
        RowCtx { row, token: row, ..*self }
    }
    /// Tile mode: grid x = column tile groups of 8 tiles (one per wave), grid y = the row.
    pub fn tile_mode(b: &mut FnBuilder, geom: RowGeom, m: ValueId) -> RowCtx {
        assert!(geom.tile_mode());
        let lane = Lane::new_w(b, 32);
        let bx = b.let_(Op::WorkgroupIdX);
        let row = b.let_(Op::WorkgroupIdY);
        let w_cta = (geom.threads() / 32) as i32;
        let tile = b.bind_i32(ev(bx) * w_cta + lane.wave());
        let chunk0 = if geom.lb {
            b.bind_i32((ev(tile) << 7) + (lane.lane() << 2))
        } else {
            b.bind_i32(ev(tile) * (32 * geom.tile as i32) + lane.lane())
        };
        RowCtx { geom, lane, row, row_in_cta: b.c_i32(0), wave_in_row: tile, chunk0, m, token: row, head: tile, row_ok: None }
    }
    /// Head mode: grid x = head groups of 8 heads (one per wave), grid y = the token; row = `token * heads + head` of the `[T, H, D]` tensor, `m` = `T * H`.
    pub fn head_mode(b: &mut FnBuilder, geom: RowGeom, heads: u32, m: ValueId) -> RowCtx {
        assert!(!geom.tile_mode() && geom.w == 1);
        let lane = Lane::new_w(b, 32);
        let bx = b.let_(Op::WorkgroupIdX);
        let token = b.let_(Op::WorkgroupIdY);
        let head = b.bind_i32((ev(bx) << 3) + lane.wave());
        // the wave's head is wave-uniform: SGPR values (a head past H gates a whole wave)
        let head = b.read_first_lane(head);
        let row = b.bind_i32(ev(token) * heads as i32 + ev(head));
        let chunk0 = lane.lane;
        let row_ok = (heads % 8 != 0).then(|| b.cmp(CmpPred::Lt, CmpTy::I32, head, heads as i32));
        RowCtx { geom, lane, row, row_in_cta: lane.wave, wave_in_row: head, chunk0, m, token, head, row_ok }
    }
    /// Head mode with `group` head groups per wave: the same context for the wave's `r`-th head group (`r < group`): the CTA covers the `8 * group` consecutive heads
    /// `bx * 8 * group ..`, wave `w` takes the heads `bx * 8 * group + 8 r + w` (so every group of 8 is coalesced). `self` is a head-mode context (the token, the lane and `m`
    /// are shared); only the head, the row and the tail mask change. One CTA then launches `group` rows per wave (fewer, fatter CTAs: the launch rate bounds the small head rows).
    pub fn head_group(&self, b: &mut FnBuilder, heads: u32, group: u32, r: u32) -> RowCtx {
        assert!(!self.geom.tile_mode() && self.geom.w == 1 && r < group);
        let bx = b.let_(Op::WorkgroupIdX);
        let head = b.bind_i32(ev(bx) * (8 * group) as i32 + (8 * r) as i32 + self.lane.wave());
        let head = b.read_first_lane(head);
        let row = b.bind_i32(ev(self.token) * heads as i32 + ev(head));
        let row_ok = (heads % (8 * group) != 0).then(|| b.cmp(CmpPred::Lt, CmpTy::I32, head, heads as i32));
        RowCtx { row, row_in_cta: self.lane.wave, wave_in_row: head, head, row_ok, ..*self }
    }
    /// The chunk of step `i` of this lane.
    pub fn chunk(&self, b: &mut FnBuilder, i: usize) -> ValueId {
        if i == 0 {
            self.chunk0
        } else {
            b.bind_i32(ev(self.chunk0) + (i as u32 * self.geom.lane_stride()) as i32)
        }
    }
    /// The condition `chunk(i) < chunks` (None: always true).
    pub fn step_valid(&self, b: &mut FnBuilder, i: usize) -> Option<ValueId> {
        if self.geom.step_full(i) {
            return None;
        }
        let c = self.chunk(b, i);
        Some(b.cmp(CmpPred::Lt, CmpTy::I32, c, self.geom.chunks() as i32))
    }
    /// The byte offset of this lane's first chunk in a tensor with `row_stride` bytes per row (0: a vector shared by all rows), `col_base` bytes
    /// before the row's first element and `chunk_bytes` bytes per chunk, bound once per tensor (the steps add their constant stride to it).
    pub fn base(&self, b: &mut FnBuilder, row_stride: i64, col_base: i64, chunk_bytes: i64) -> ValueId {
        if row_stride == 0 {
            b.bind_i32(ev(self.chunk0) * chunk_bytes as i32 + col_base as i32)
        } else {
            // (a power-of-two stride is a shift: `v_mul_lo_u32` is a quarter-rate VALU instruction and its constant sits in a VGPR)
            let rs = if row_stride > 0 && row_stride.count_ones() == 1 { ev(self.row) << row_stride.trailing_zeros() as i32 } else { ev(self.row) * row_stride as i32 };
            b.bind_i32(rs + ev(self.chunk0) * chunk_bytes as i32 + col_base as i32)
        }
    }
    /// The byte offset of step `i` from `base` (`RowCtx::base`); a masked chunk gets [`OOB`].
    pub fn step_off(&self, b: &mut FnBuilder, base: ValueId, i: usize, chunk_bytes: i64) -> ValueId {
        let mut off = if i == 0 { base } else { b.bind_i32(ev(base) + (i as u32 * self.geom.lane_stride()) as i32 * chunk_bytes as i32) };
        if let Some(v) = self.step_valid(b, i) {
            off = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(v), a: Opnd::Val(off), b: Opnd::I32(OOB) });
        }
        match self.row_ok {
            None => off,
            Some(ok) => b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(ok), a: Opnd::Val(off), b: Opnd::I32(OOB) }),
        }
    }
    /// The row is inside the tensor (`row < M`).
    pub fn row_valid(&self, b: &mut FnBuilder) -> ValueId {
        if let Some(ok) = self.row_ok {
            return ok;
        }
        b.cmp(CmpPred::Lt, CmpTy::I32, self.row, self.m)
    }
}

/// A row operand held in registers: one packed-bf16 `Frag4` (8 elements) per step, with its stage hand-over description.
#[derive(Clone, Debug)]
pub struct RowFrag {
    pub frags: Vec<ValueId>,
    pub sv: StageVal,
}

/// 8 f32 values per step (`vals[8 i + k]`): the normalised / activated row of the E stages.
#[derive(Clone, Debug)]
pub struct RowF32 {
    pub vals: Vec<ValueId>,
    pub sv: StageVal,
    /// the 8 values of each step already assembled into one `Frag8` (empty: the consumers gather `vals`): the packed norm stage writes its four `v_pk_mul_f32` results straight into the
    /// fragment, so the block-scale convert reads it without the 8 gathering moves (`vals` are views of it)
    pub cat: Vec<ValueId>,
}

/// The unpacked f32 pairs (`Frag2`, elements `2 d, 2 d + 1`) of a bf16 row operand, four per step; `sv` describes the same values as scalars (`vals[8 i + k]`) for the stage hand-over.
#[derive(Clone, Debug)]
pub struct RowPairs {
    pub pairs: Vec<ValueId>,
    pub sv: StageVal,
}

/// A scalar hand-over (a row statistic).
#[derive(Clone, Debug)]
pub struct RowScalar {
    pub value: ValueId,
    pub sc: StageScalar,
}

fn sval(name: &str, values: Vec<ValueId>, bits: u32, table: Vec<i64>) -> StageVal {
    StageVal { name: name.into(), values, table, elem_bits: bits, storage: "vgpr".into(), layout: String::new() }
}

fn contract(live_in: Vec<StageVal>, scalars_in: Vec<StageScalar>) -> StageContract {
    StageContract { live_in, scalars_in, barrier_phase: StageContract::ANY_PHASE, roles: roles(), ..Default::default() }
}

/// Eight f32 values -> one packed-bf16 `Frag4` (round to nearest even).
pub fn pack_bf16x8(b: &mut FnBuilder, v: &[ValueId]) -> ValueId {
    assert_eq!(v.len(), 8);
    let w: Vec<ValueId> = (0..4).map(|k| b.cvt_pk_bf16_f32(v[2 * k], v[2 * k + 1])).collect();
    b.frag4(w[0], w[1], w[2], w[3])
}

/// The weave order of a `compose`d phase whose instances have one unit per step: instance `k` is `(prefix, first, count)`: `prefix` leading setup units
/// (hoisted first, in instance order), then `count` step units for the steps `first .. first + count`. The steps run in order, every instance's step `i`
/// before step `i + 1` of any (`scale_i -> quant_i -> store_i`: a step's values die before the next step's are born). Unit ids are the compose ids (the
/// instances' units in instance order).
pub fn step_order(insts: &[(usize, usize, usize)]) -> Vec<usize> {
    let mut base = Vec::with_capacity(insts.len());
    let mut at = 0usize;
    for &(pre, _, cnt) in insts {
        base.push(at);
        at += pre + cnt;
    }
    let mut ord = Vec::with_capacity(at);
    for (k, &(pre, _, _)) in insts.iter().enumerate() {
        ord.extend(base[k]..base[k] + pre);
    }
    let last = insts.iter().map(|x| x.1 + x.2).max().unwrap_or(0);
    for i in 0..last {
        for (k, &(pre, first, cnt)) in insts.iter().enumerate() {
            if i >= first && i < first + cnt {
                ord.push(base[k] + pre + (i - first));
            }
        }
    }
    ord
}

/// `(leading setup units, step units)` of an instance for [`step_order`] (`steps` = the geometry's step count).
pub fn step_spec(inst: &StageInst<'_>, steps: usize) -> (usize, usize, usize) {
    (inst.units.len() - steps, 0, steps)
}

// ------------------------------------------------------------------------------------------------------------------------------ M: loads

/// Where a row stage reads its operand from.
#[derive(Clone, Copy, Debug)]
pub enum RowSrc {
    /// a buffer descriptor over `M x row_stride` bytes (rows past `M` and masked chunks read zeros)
    Buffer { rsrc: ValueId },
    /// a kernarg pointer, 64-bit address arithmetic (`PtrAdd` + `global_load`, the form `clause` groups); the kernel's host contract: M is a
    /// multiple of the rows per CTA (no tail rows)
    Global { ptr: ValueId },
}

/// `row_load_bf16_stage`: coalesced 16-byte loads of one bf16 row operand (`name`: `x`, `res`, `gate`, `up`, `gamma`...). `row_stride` bytes per row
/// (0: a vector shared by all rows, e.g. gamma), `col_base` bytes before the row's first element (the `up` half of a `[M, 2 D]` gate-up row). `cache`:
/// `CachePolicy::NONE` for the Small / Medium regimes, `CachePolicy::NT` (`th:TH_LOAD_NT`) for Large streaming.
pub fn row_load_bf16_stage(b: &mut FnBuilder, cx: &RowCtx, name: &str, src: RowSrc, row_stride: i64, col_base: i64, cache: CachePolicy) -> (StageInst<'static>, RowFrag) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut frags = Vec::with_capacity(steps);
    let base = cx.base(b, row_stride, col_base, 16);
    // a global source: one 64-bit pointer per tensor, the steps are immediate offsets (clamped chunk pointers in the 2-D form, whose tiles can run
    // past the row end)
    let step_bytes = cx.geom.lane_stride() as u32 * 16;
    let per_group = (4096 / step_bytes).max(1) as usize; // the instruction offset reaches 4095 bytes
    let ptrs: Vec<ValueId> = match src {
        RowSrc::Global { ptr } if !cx.geom.tile_mode() => {
            let p0 = b.ptr_add(ptr, base);
            (0..steps.div_ceil(per_group))
                .map(|g| if g == 0 { p0 } else { b.ptr_add(p0, (g * per_group) as i32 * step_bytes as i32) })
                .collect()
        }
        _ => Vec::new(),
    };
    for i in 0..steps {
        let (_, f) = u.capture(b, format!("load.{name}.{i}"), |b| match src {
            RowSrc::Buffer { rsrc } => {
                let off = cx.step_off(b, base, i, 16);
                b.buffer_load_c(rsrc, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, cache)
            }
            RowSrc::Global { ptr } => {
                if cx.geom.tile_mode() {
                    // the 2-D form: the chunk is clamped (the consumers mask the lanes past the row end)
                    let chunk = cx.chunk(b, i);
                    let cmax = b.c_i32(cx.geom.chunks() as i32 - 1);
                    let cc = b.let_(Op::MinI32(Opnd::Val(chunk), Opnd::Val(cmax)));
                    let o = if row_stride == 0 { b.bind_i32(ev(cc) * 16 + col_base as i32) } else { b.bind_i32(ev(cx.row) * row_stride as i32 + ev(cc) * 16 + col_base as i32) };
                    let p = b.ptr_add(ptr, o);
                    b.load_global_c(p, 0, MemTy::B128, cache)
                } else {
                    b.load_global_c(ptrs[i / per_group], (i % per_group) as u32 * step_bytes, MemTy::B128, cache)
                }
            }
        });
        frags.push(f);
    }
    let sv = sval(name, frags.clone(), 128, cx.geom.table(1));
    let inst = StageInst::new("move.row_load_g1250", Prim::M, format!("load.{name}"), contract(Vec::new(), Vec::new()), u)
        .param("n", cx.geom.n)
        .param("dtype", "bf16")
        .param("cache", if cache == CachePolicy::NONE { "none" } else { "nt" })
        .handover({
            let sv = sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
    (inst, RowFrag { frags, sv })
}

/// `row_load_bf16_imm_stage` (M): `row_load_bf16_stage` of a buffer source with the step addresses as INSTRUCTION offsets: the steps that are whole (`step_full`) share one VGPR base per group of
/// steps whose byte distance fits the 12-bit offset field (4095 B), so a step costs no address VALU instruction (the base form: one `v_mov` + `v_add_nc_u32` per load). A partial step keeps
/// its masked offset (`step_off`).
pub fn row_load_bf16_imm_stage(b: &mut FnBuilder, cx: &RowCtx, name: &str, rsrc: ValueId, row_stride: i64, col_base: i64, cache: CachePolicy) -> (StageInst<'static>, RowFrag) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut frags = Vec::with_capacity(steps);
    let step_bytes = cx.geom.lane_stride() as i64 * 16;
    let per_group = ((4096 / step_bytes).max(1)) as usize;
    let (_, base) = u.capture(b, format!("load.{name}.setup"), |b| cx.base(b, row_stride, col_base, 16));
    let mut gbase: Vec<ValueId> = vec![base];
    for g in 1..steps.div_ceil(per_group) {
        let (_, gb) = u.capture(b, format!("load.{name}.setup{g}"), |b| b.bind_i32(ev(base) + (g * per_group) as i32 * step_bytes as i32));
        gbase.push(gb);
    }
    for i in 0..steps {
        let (_, f) = u.capture(b, format!("load.{name}.{i}"), |b| {
            if cx.geom.step_full(i) && cx.row_ok.is_none() {
                b.buffer_load_c(rsrc, Some(Opnd::Val(gbase[i / per_group])), 0i32, (i % per_group) as u32 * step_bytes as u32, MemTy::B128, cache)
            } else {
                let off = cx.step_off(b, base, i, 16);
                b.buffer_load_c(rsrc, Some(Opnd::Val(off)), 0i32, 0, MemTy::B128, cache)
            }
        });
        frags.push(f);
    }
    let sv = sval(name, frags.clone(), 128, cx.geom.table(1));
    let inst = StageInst::new("move.row_load_g1250", Prim::M, format!("load.{name}"), contract(Vec::new(), Vec::new()), u)
        .param("n", cx.geom.n)
        .param("dtype", "bf16")
        .param("cache", if cache == CachePolicy::NONE { "none" } else { "nt" })
        .param("imm", true)
        .handover({
            let sv = sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
    (inst, RowFrag { frags, sv })
}

// ------------------------------------------------------------------------------------------------------------------------------ E: residual add

/// `residual_add_stage` (E): `r = bf16(x + res)` per step (the f32 sum rounded to bf16, as aiter's `add_rmsnorm`). `r` is handed to the norm stages and,
/// with `res_out`, stored (`res_out` = (descriptor, row stride bytes)).
pub fn residual_add_stage(b: &mut FnBuilder, cx: &RowCtx, x: &RowFrag, res: &RowFrag, res_out: Option<(ValueId, i64)>, cache: CachePolicy) -> (StageInst<'static>, RowFrag) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut frags = Vec::with_capacity(steps);
    let obase = res_out.map(|(_, stride)| cx.base(b, stride, 0, 16));
    for i in 0..steps {
        let (_, r) = u.capture(b, format!("add.{i}"), |b| {
            let (xf, rf) = (bf16x8_to_f32(b, x.frags[i]), bf16x8_to_f32(b, res.frags[i]));
            let s: Vec<ValueId> = (0..8).map(|k| b.add_f32(xf[k], rf[k])).collect();
            let r = pack_bf16x8(b, &s);
            if let (Some((rsrc, _)), Some(ob)) = (res_out, obase) {
                let off = cx.step_off(b, ob, i, 16);
                b.buffer_store_c(rsrc, Some(Opnd::Val(off)), 0i32, 0, r, MemTy::B128, false, cache);
            }
            r
        });
        frags.push(r);
    }
    let sv = sval("r", frags.clone(), 128, cx.geom.table(1));
    let inst = StageInst::new("map.residual_add", Prim::E, "residual_add", contract(vec![x.sv.clone(), res.sv.clone()], Vec::new()), u)
        .param("res_out", res_out.is_some())
        .handover({
            let sv = sv.clone();
            move |_b| (vec![sv.clone()], Vec::new())
        });
    (inst, RowFrag { frags, sv })
}

// ------------------------------------------------------------------------------------------------------------------------------ R: row statistics

/// The LDS the multi-wave row reductions exchange partial sums through: a declared 1 KB tile (`wave x lane` f32; every lane of a wave holds the
/// wave's partial sum, so each lane reads its own column of the row's waves back: no bank conflicts, no single-lane store).
pub const RS_BYTES: i64 = 8 * 32 * 4;

/// `rms_sumsq_stage` (R): `inv_rms = rsqrt(mean(x^2) + eps)` of the row held in `x`: the lane's squares, a DPP all-reduce over the wave and, for
/// `w > 1`, the exchange of the `w` waves' partial sums through the declared LDS tile `rs` (`gpu_protocol` checks the produce / barrier / consume).
/// Masked chunks contribute zero. `eps`: an f32 value; `inv_n` = `1 / n`.
pub fn rms_sumsq_stage(b: &mut FnBuilder, cx: &RowCtx, x: &RowFrag, eps: ValueId, inv_n: f32, rs: Option<&Shared>, tag: &str) -> (StageInst<'static>, RowScalar) {
    let geom = cx.geom;
    assert!(geom.w == 1 || rs.is_some(), "rms_sumsq_stage: {} waves per row need the LDS exchange tile", geom.w);
    let steps = geom.steps();
    let mut u = Units::new();
    let mut parts = Vec::with_capacity(steps);
    for i in 0..steps {
        let (_, s) = u.capture(b, format!("rms{tag}.sq.{i}"), |b| {
            let xf = bf16x8_to_f32(b, x.frags[i]);
            // 8 squares as a chain of fused multiply-adds
            let mut acc = b.mul_f32(xf[0], xf[0]);
            for &v in &xf[1..] {
                acc = b.let_(Op::FmaF32(Opnd::Val(v), Opnd::Val(v), Opnd::Val(acc)));
            }
            match cx.step_valid(b, i) {
                None => acc,
                Some(v) => {
                    let z = b.c_f32(0.0);
                    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(v), a: Opnd::Val(acc), b: Opnd::Val(z) })
                }
            }
        });
        parts.push(s);
    }
    let (_, inv) = u.capture(b, format!("rms{tag}.reduce"), |b| {
        // pairwise sum of the steps, then the wave
        let mut cur = parts.clone();
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            for c in cur.chunks(2) {
                next.push(if c.len() == 2 { b.add_f32(c[0], c[1]) } else { c[0] });
            }
            cur = next;
        }
        let wave_sum = wave_allreduce_w(b, 32, DppAluOp::AddF32, cur[0]);
        let total = match rs {
            None => wave_sum,
            Some(rs) => {
                // the wave partials sit in `w` consecutive dwords (every lane of a wave stores the same value to its dword: one coalesced store, no lane-0 predication), then EACH wave reads them with ONE
                // `ds_load_b32` per lane (lane `l` takes the partial of wave `l mod w` of its row: no bank conflict) and finishes the sum with the DPP / permlane all-reduce over `w` lanes: no
                // `w`-load serial chain with its address arithmetic on the critical path (the old form: `w` loads + `w - 1` adds per wave; 1.75 -> 1.67 us at `M = 4`, `N = 5120`, `_w8`)
                let slot = SlotIdx::new(0, 0);
                let mine = b.bind_i32((cx.lane.wave() << 2) + rs.base as i32);
                // `w` waves per row that is not a power of two (the lane-block form: 5 / 7 waves): the lanes of an aligned group of `g = 2^ceil(log2 w)` read the waves' dwords (`min(lane mod g, w - 1)`), the lanes
                // past the row's last wave contribute 0
                let g = geom.w.next_power_of_two().max(2);
                let in_w = g == geom.w;
                let lig = b.bind_i32(ev(cx.lane.lane) & (g as i32 - 1));
                let rd = if in_w { lig } else { b.let_(Op::MinI32(Opnd::Val(lig), Opnd::I32(geom.w as i32 - 1))) };
                let a = b.bind_i32(((ev(cx.row_in_cta) * geom.w as i32 + ev(rd)) << 2) + rs.base as i32);
                let bits = b.bitcast_i32(wave_sum);
                rs.at(&slot).write(b, |b| b.store_lds(mine, bits, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let got = rs.at(&slot).read(b, |b| b.load_lds(a, MemTy::B32));
                b.wait_lds(0);
                let vf = b.bitcast_f32(got);
                let vf = if in_w {
                    vf
                } else {
                    let ok = b.cmp(CmpPred::Lt, CmpTy::I32, lig, geom.w as i32);
                    let z = b.c_f32(0.0);
                    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(vf), b: Opnd::Val(z) })
                };
                group_allreduce_w(b, 32, g, DppAluOp::AddF32, vf)
            }
        };
        let c = b.c_f32(inv_n);
        let mean = b.mul_f32(total, c);
        let me = b.add_f32(mean, eps);
        b.un(UnOp::RsqF32, me)
    });
    let sc = StageScalar { name: format!("inv_rms{tag}"), values: vec![inv], owner: "row".into() };
    let inst = StageInst::new("reduce.row_sumsq_w", Prim::R, format!("rms{tag}"), contract(vec![x.sv.clone()], Vec::new()), u)
        .param("n", geom.n)
        .param("waves_per_row", geom.w)
        .handover({
            let sc = sc.clone();
            move |_b| (Vec::new(), vec![sc.clone()])
        });
    (inst, RowScalar { value: inv, sc })
}

/// `rms_sumsq_pair_stage` (R): the two row statistics of a dual norm (two slices of one row: `x0` of `cx0`, `x1` of `cx1`, the same wave -> row mapping) with ONE cross-wave
/// exchange: both slices' partial sums go to their declared tiles `rs[0]`, `rs[1]` (`RS_BYTES` each), then ONE barrier and one read-back, so the second slice's reduction no
/// longer waits for a second LDS round trip. Returns `(stage, inv0, inv1)`; `inv_k = rsqrt(mean(x_k^2) + eps_k)`.
pub fn rms_sumsq_pair_stage(b: &mut FnBuilder, cx0: &RowCtx, x0: &RowFrag, inv_n0: f32, cx1: &RowCtx, x1: &RowFrag, inv_n1: f32, eps: ValueId, rs: [Option<&Shared>; 2]) -> (StageInst<'static>, RowScalar, RowScalar) {
    let geom = cx0.geom;
    assert!(geom.w == cx1.geom.w, "rms_sumsq_pair_stage: both slices need the same waves per row");
    assert!(geom.w == 1 || (rs[0].is_some() && rs[1].is_some()), "rms_sumsq_pair_stage: {} waves per row need the LDS exchange tile", geom.w);
    let mut u = Units::new();
    let mut parts: [Vec<ValueId>; 2] = [Vec::new(), Vec::new()];
    for (k, (cx, x)) in [(cx0, x0), (cx1, x1)].into_iter().enumerate() {
        for i in 0..cx.geom.steps() {
            let (_, s) = u.capture(b, format!("rms{k}.sq.{i}"), |b| {
                let xf = bf16x8_to_f32(b, x.frags[i]);
                let mut acc = b.mul_f32(xf[0], xf[0]);
                for &v in &xf[1..] {
                    acc = b.let_(Op::FmaF32(Opnd::Val(v), Opnd::Val(v), Opnd::Val(acc)));
                }
                match cx.step_valid(b, i) {
                    None => acc,
                    Some(v) => {
                        let z = b.c_f32(0.0);
                        b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(v), a: Opnd::Val(acc), b: Opnd::Val(z) })
                    }
                }
            });
            parts[k].push(s);
        }
    }
    let (_, (inv0, inv1)) = u.capture(b, "rms.reduce", |b| {
        let mut waves = [None, None];
        for k in 0..2 {
            let mut cur = parts[k].clone();
            while cur.len() > 1 {
                let mut next = Vec::with_capacity(cur.len().div_ceil(2));
                for c in cur.chunks(2) {
                    next.push(if c.len() == 2 { b.add_f32(c[0], c[1]) } else { c[0] });
                }
                cur = next;
            }
            waves[k] = Some(wave_allreduce_w(b, 32, DppAluOp::AddF32, cur[0]));
        }
        let totals = if geom.w == 1 {
            [waves[0].unwrap(), waves[1].unwrap()]
        } else {
            let slot = SlotIdx::new(0, 0);
            // (the single-load exchange of `rms_sumsq_stage`: one dword per wave, one `ds_load_b32` per lane and slice, a DPP all-reduce over `w` lanes)
            let a_rd = b.bind_i32(((ev(cx0.row_in_cta) * geom.w as i32 + (ev(cx0.lane.lane) & (geom.w as i32 - 1))) << 2) + 0);
            let mut got = [None, None];
            for k in 0..2 {
                let rk = rs[k].unwrap();
                let mine = b.bind_i32((cx0.lane.wave() << 2) + rk.base as i32);
                let bits = b.bitcast_i32(waves[k].unwrap());
                rk.at(&slot).write(b, |b| b.store_lds(mine, bits, MemTy::B32, false));
            }
            b.wait_lds(0);
            b.barrier();
            for k in 0..2 {
                let rk = rs[k].unwrap();
                let a = b.bind_i32(ev(a_rd) + rk.base as i32);
                got[k] = Some(rk.at(&slot).read(b, |b| b.load_lds(a, MemTy::B32)));
            }
            b.wait_lds(0);
            let mut tot = [0; 2];
            for k in 0..2 {
                let vf = b.bitcast_f32(got[k].unwrap());
                tot[k] = group_allreduce_w(b, 32, geom.w, DppAluOp::AddF32, vf);
            }
            tot
        };
        let mut out = [totals[0], totals[1]];
        for (k, inv_n) in [inv_n0, inv_n1].into_iter().enumerate() {
            let c = b.c_f32(inv_n);
            let mean = b.mul_f32(totals[k], c);
            let me = b.add_f32(mean, eps);
            out[k] = b.un(UnOp::RsqF32, me);
        }
        (out[0], out[1])
    });
    let sc0 = StageScalar { name: "inv_rms0".into(), values: vec![inv0], owner: "row".into() };
    let sc1 = StageScalar { name: "inv_rms1".into(), values: vec![inv1], owner: "row".into() };
    let inst = StageInst::new("reduce.row_sumsq_w", Prim::R, "rms_pair", contract(vec![x0.sv.clone(), x1.sv.clone()], Vec::new()), u)
        .param("n", geom.n)
        .param("waves_per_row", geom.w)
        .param("slices", 2u32)
        .handover({
            let (a, c) = (sc0.clone(), sc1.clone());
            move |_b| (Vec::new(), vec![a.clone(), c.clone()])
        });
    (inst, RowScalar { value: inv0, sc: sc0 }, RowScalar { value: inv1, sc: sc1 })
}

/// `rms_sumsq_pair_stage` on packed f32 pairs (see `rms_sumsq_pk_stage`): both slices' squares as `v_pk_mul_f32` / `v_pk_fma_f32`, one cross-wave exchange, and the unpacked pairs of both slices
/// handed to `rms_scale_pk_stage`. Returns `(stage, inv0, inv1, pairs0, pairs1)`.
pub fn rms_sumsq_pair_pk_stage(b: &mut FnBuilder, cx0: &RowCtx, x0: &RowFrag, inv_n0: f32, cx1: &RowCtx, x1: &RowFrag, inv_n1: f32, eps: ValueId, rs: [Option<&Shared>; 2]) -> (StageInst<'static>, RowScalar, RowScalar, RowPairs, RowPairs) {
    let geom = cx0.geom;
    assert!(geom.w == cx1.geom.w, "rms_sumsq_pair_pk_stage: both slices need the same waves per row");
    assert!(geom.w == 1 || (rs[0].is_some() && rs[1].is_some()), "rms_sumsq_pair_pk_stage: {} waves per row need the LDS exchange tile", geom.w);
    let mut u = Units::new();
    let mut parts: [Vec<ValueId>; 2] = [Vec::new(), Vec::new()];
    let mut pairs: [Vec<ValueId>; 2] = [Vec::new(), Vec::new()];
    let mut lanes: [Vec<ValueId>; 2] = [Vec::new(), Vec::new()];
    for (k, (cx, x)) in [(cx0, x0), (cx1, x1)].into_iter().enumerate() {
        for i in 0..cx.geom.steps() {
            let (_, (sq, p, l)) = u.capture(b, format!("rms{k}.sq.{i}"), |b| {
                let p = bf16x8_to_f32_pairs(b, x.frags[i]);
                let mut acc = b.pk_mul_f32(p[0], p[0]);
                for &q in &p[1..] {
                    acc = b.pk_fma_f32(q, q, acc);
                }
                let (l0, l1) = (b.frag2_lane(acc, 0), b.frag2_lane(acc, 1));
                let (f0, f1) = (b.bitcast_f32(l0), b.bitcast_f32(l1));
                let mut l = Vec::with_capacity(8);
                for &q in &p {
                    for d in 0..2u8 {
                        let v = b.frag2_lane(q, d);
                        l.push(b.bitcast_f32(v));
                    }
                }
                (b.add_f32(f0, f1), p, l)
            });
            parts[k].push(sq);
            pairs[k].extend(p);
            lanes[k].extend(l);
        }
    }
    let xsv = [sval("xf0", lanes[0].clone(), 32, cx0.geom.table(8)), sval("xf1", lanes[1].clone(), 32, cx1.geom.table(8))];
    let (_, (inv0, inv1)) = u.capture(b, "rms.reduce", |b| {
        let mut waves = [None, None];
        for k in 0..2 {
            let mut cur = parts[k].clone();
            while cur.len() > 1 {
                let mut next = Vec::with_capacity(cur.len().div_ceil(2));
                for c in cur.chunks(2) {
                    next.push(if c.len() == 2 { b.add_f32(c[0], c[1]) } else { c[0] });
                }
                cur = next;
            }
            waves[k] = Some(wave_allreduce_w(b, 32, DppAluOp::AddF32, cur[0]));
        }
        let totals = if geom.w == 1 {
            [waves[0].unwrap(), waves[1].unwrap()]
        } else {
            let slot = SlotIdx::new(0, 0);
            // (the single-load exchange of `rms_sumsq_stage`: one dword per wave, one `ds_load_b32` per lane and slice, a DPP all-reduce over `w` lanes)
            let a_rd = b.bind_i32(((ev(cx0.row_in_cta) * geom.w as i32 + (ev(cx0.lane.lane) & (geom.w as i32 - 1))) << 2) + 0);
            let mut got = [None, None];
            for k in 0..2 {
                let rk = rs[k].unwrap();
                let mine = b.bind_i32((cx0.lane.wave() << 2) + rk.base as i32);
                let bits = b.bitcast_i32(waves[k].unwrap());
                rk.at(&slot).write(b, |b| b.store_lds(mine, bits, MemTy::B32, false));
            }
            b.wait_lds(0);
            b.barrier();
            for k in 0..2 {
                let rk = rs[k].unwrap();
                let a = b.bind_i32(ev(a_rd) + rk.base as i32);
                got[k] = Some(rk.at(&slot).read(b, |b| b.load_lds(a, MemTy::B32)));
            }
            b.wait_lds(0);
            let mut tot = [0; 2];
            for k in 0..2 {
                let vf = b.bitcast_f32(got[k].unwrap());
                tot[k] = group_allreduce_w(b, 32, geom.w, DppAluOp::AddF32, vf);
            }
            tot
        };
        let mut out = [totals[0], totals[1]];
        for (k, inv_n) in [inv_n0, inv_n1].into_iter().enumerate() {
            let c = b.c_f32(inv_n);
            let mean = b.mul_f32(totals[k], c);
            let me = b.add_f32(mean, eps);
            out[k] = b.un(UnOp::RsqF32, me);
        }
        (out[0], out[1])
    });
    let sc0 = StageScalar { name: "inv_rms0".into(), values: vec![inv0], owner: "row".into() };
    let sc1 = StageScalar { name: "inv_rms1".into(), values: vec![inv1], owner: "row".into() };
    let inst = StageInst::new("reduce.row_sumsq_w", Prim::R, "rms_pair", contract(vec![x0.sv.clone(), x1.sv.clone()], Vec::new()), u)
        .param("n", geom.n)
        .param("waves_per_row", geom.w)
        .param("slices", 2u32)
        .param("packed", true)
        .handover({
            let (a, c, xv) = (sc0.clone(), sc1.clone(), xsv.clone());
            move |_b| (vec![xv[0].clone(), xv[1].clone()], vec![a.clone(), c.clone()])
        });
    let [p0, p1] = pairs;
    (inst, RowScalar { value: inv0, sc: sc0 }, RowScalar { value: inv1, sc: sc1 }, RowPairs { pairs: p0, sv: xsv[0].clone() }, RowPairs { pairs: p1, sv: xsv[1].clone() })
}

// ------------------------------------------------------------------------------------------------------------------------------ E: norm scale

/// `rms_scale_stage` (E): `y = x * inv_rms * gamma` per step as f32 (`gamma`: the packed-bf16 weights of this lane's chunks). With `with_handover` the
/// stage hands `y` over (sequential `emit`); without, it is meant for [`crate::stage::compose`] (which takes no hand-overs).
pub fn rms_scale_stage(b: &mut FnBuilder, cx: &RowCtx, x: &RowFrag, gamma: &RowFrag, inv: &RowScalar, with_handover: bool, tag: &str) -> (StageInst<'static>, RowF32) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut vals: Vec<ValueId> = Vec::with_capacity(8 * steps);
    for i in 0..steps {
        let (_, y) = u.capture(b, format!("scale{tag}.{i}"), |b| {
            let (xf, gf) = (bf16x8_to_f32(b, x.frags[i]), bf16x8_to_f32(b, gamma.frags[i]));
            (0..8)
                .map(|k| {
                    let t = b.mul_f32(xf[k], inv.value);
                    b.mul_f32(t, gf[k])
                })
                .collect::<Vec<ValueId>>()
        });
        vals.extend(y);
    }
    let sv = sval(&format!("y{tag}"), vals.clone(), 32, cx.geom.table(8));
    let mut inst = StageInst::new("map.rms_scale", Prim::E, format!("scale{tag}"), contract(vec![x.sv.clone(), gamma.sv.clone()], vec![inv.sc.clone()]), u).param("map", "x * inv_rms * gamma");
    if with_handover {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, RowF32 { vals, sv, cat: Vec::new() })
}

/// `rms_sumsq_pk_stage` (R): `rms_sumsq_stage` with the squares on packed f32 pairs (`v_pk_mul_f32` + 3 `v_pk_fma_f32` per 8-element chunk instead of 8 scalar
/// `v_fma_f32`): the bf16 pairs unpack straight into even-aligned register pairs (`bf16x8_to_f32_pairs`), the pair's two lanes meet in one scalar add per step. Buffer sources only
/// (masked chunks load zero, so they contribute zero without a select).
pub fn rms_sumsq_pk_stage(b: &mut FnBuilder, cx: &RowCtx, x: &RowFrag, eps: ValueId, inv_n: f32, rs: Option<&Shared>, tag: &str) -> (StageInst<'static>, RowScalar, RowPairs) {
    let geom = cx.geom;
    assert!(geom.w == 1 || rs.is_some(), "rms_sumsq_pk_stage: {} waves per row need the LDS exchange tile", geom.w);
    let steps = geom.steps();
    let mut u = Units::new();
    let mut parts = Vec::with_capacity(steps);
    let mut pairs = Vec::with_capacity(4 * steps);
    let mut lanes = Vec::with_capacity(8 * steps);
    for i in 0..steps {
        let (_, (s, p, l)) = u.capture(b, format!("rms{tag}.sq.{i}"), |b| {
            let p = bf16x8_to_f32_pairs(b, x.frags[i]);
            let mut acc = b.pk_mul_f32(p[0], p[0]);
            for &q in &p[1..] {
                acc = b.pk_fma_f32(q, q, acc);
            }
            let (l0, l1) = (b.frag2_lane(acc, 0), b.frag2_lane(acc, 1));
            let (f0, f1) = (b.bitcast_f32(l0), b.bitcast_f32(l1));
            // (the hand-over names the pairs' elements as scalar views)
            let mut l = Vec::with_capacity(8);
            for &q in &p {
                for d in 0..2u8 {
                    let v = b.frag2_lane(q, d);
                    l.push(b.bitcast_f32(v));
                }
            }
            (b.add_f32(f0, f1), p, l)
        });
        parts.push(s);
        pairs.extend(p);
        lanes.extend(l);
    }
    let xsv = sval(&format!("xf{tag}"), lanes, 32, cx.geom.table(8));
    let (_, inv) = u.capture(b, format!("rms{tag}.reduce"), |b| {
        let mut cur = parts.clone();
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            for c in cur.chunks(2) {
                next.push(if c.len() == 2 { b.add_f32(c[0], c[1]) } else { c[0] });
            }
            cur = next;
        }
        let wave_sum = wave_allreduce_w(b, 32, DppAluOp::AddF32, cur[0]);
        let total = match rs {
            None => wave_sum,
            Some(rs) => {
                let slot = SlotIdx::new(0, 0);
                let mine = b.bind_i32((cx.lane.wave() << 2) + rs.base as i32);
                let g = geom.w.next_power_of_two().max(2);
                let in_w = g == geom.w;
                let lig = b.bind_i32(ev(cx.lane.lane) & (g as i32 - 1));
                let rd = if in_w { lig } else { b.let_(Op::MinI32(Opnd::Val(lig), Opnd::I32(geom.w as i32 - 1))) };
                let a = b.bind_i32(((ev(cx.row_in_cta) * geom.w as i32 + ev(rd)) << 2) + rs.base as i32);
                let bits = b.bitcast_i32(wave_sum);
                rs.at(&slot).write(b, |b| b.store_lds(mine, bits, MemTy::B32, false));
                b.wait_lds(0);
                b.barrier();
                let got = rs.at(&slot).read(b, |b| b.load_lds(a, MemTy::B32));
                b.wait_lds(0);
                let vf = b.bitcast_f32(got);
                let vf = if in_w {
                    vf
                } else {
                    let ok = b.cmp(CmpPred::Lt, CmpTy::I32, lig, geom.w as i32);
                    let z = b.c_f32(0.0);
                    b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(ok), a: Opnd::Val(vf), b: Opnd::Val(z) })
                };
                group_allreduce_w(b, 32, g, DppAluOp::AddF32, vf)
            }
        };
        let c = b.c_f32(inv_n);
        let mean = b.mul_f32(total, c);
        let me = b.add_f32(mean, eps);
        b.un(UnOp::RsqF32, me)
    });
    let sc = StageScalar { name: format!("inv_rms{tag}"), values: vec![inv], owner: "row".into() };
    let inst = StageInst::new("reduce.row_sumsq_w", Prim::R, format!("rms{tag}"), contract(vec![x.sv.clone()], Vec::new()), u)
        .param("n", geom.n)
        .param("waves_per_row", geom.w)
        .param("packed", true)
        .handover({
            let (sc, xsv) = (sc.clone(), xsv.clone());
            move |_b| (vec![xsv.clone()], vec![sc.clone()])
        });
    (inst, RowScalar { value: inv, sc }, RowPairs { pairs, sv: xsv })
}

/// `rms_scale_pk_stage` (E): `rms_scale_stage` on packed f32 pairs: per 8-element chunk 4 `v_pk_mul_f32` by the (duplicated) `inv_rms` and 4 by gamma; `x` arrives unpacked (the pairs
/// of `rms_sumsq_pk_stage`: no second bf16 unpack), `gamma` unpacks here. The four results of a chunk are written straight into one `Frag8` (`RowF32::cat`, the convert's source). The same
/// rounding as the scalar stage (`(x * inv) * gamma`).
pub fn rms_scale_pk_stage(b: &mut FnBuilder, cx: &RowCtx, x: &RowPairs, gamma: &RowFrag, inv: &RowScalar, with_handover: bool, tag: &str) -> (StageInst<'static>, RowF32) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let (_, inv2) = u.capture(b, format!("scale{tag}.setup"), |b| b.frag2_dup(inv.value));
    let mut vals: Vec<ValueId> = Vec::with_capacity(8 * steps);
    let mut cat: Vec<ValueId> = Vec::with_capacity(steps);
    for i in 0..steps {
        let (_, (y, c)) = u.capture(b, format!("scale{tag}.{i}"), |b| {
            let gp = bf16x8_to_f32_pairs(b, gamma.frags[i]);
            let mut ys = Vec::with_capacity(4);
            for k in 0..4 {
                let t = b.pk_mul_f32(x.pairs[4 * i + k], inv2);
                ys.push(b.pk_mul_f32(t, gp[k]));
            }
            let parts: Vec<Opnd> = ys.iter().map(|&v| Opnd::Val(v)).collect();
            let f8 = b.frag_cat(&parts);
            let out: Vec<ValueId> = (0..8u8)
                .map(|k| {
                    let l = b.let_(Op::Frag16Lane { frag: Opnd::Val(f8), index: k });
                    b.bitcast_f32(l)
                })
                .collect();
            (out, f8)
        });
        vals.extend(y);
        cat.push(c);
    }
    let sv = sval(&format!("y{tag}"), vals.clone(), 32, cx.geom.table(8));
    let mut inst = StageInst::new("map.rms_scale", Prim::E, format!("scale{tag}"), contract(vec![x.sv.clone(), gamma.sv.clone()], vec![inv.sc.clone()]), u).param("map", "x * inv_rms * gamma").param("packed", true);
    if with_handover {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, RowF32 { vals, sv, cat })
}

/// `swiglu_limit_stage` (E): `silu(min(gate, L)) * clamp(up, -L, L)` for `limit = Some(L)` (an f32 value: the kernel's runtime `limit` kernarg, `+inf`
/// disables it), or `silu(gate) * up` for `None`, as f32 per step.
pub fn swiglu_limit_stage(b: &mut FnBuilder, cx: &RowCtx, gate: &RowFrag, up: &RowFrag, limit: Option<ValueId>, with_handover: bool) -> (StageInst<'static>, RowF32) {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let mut vals: Vec<ValueId> = Vec::with_capacity(8 * steps);
    let nlim = limit.map(|l| {
        let z = b.c_f32(0.0);
        b.sub_f32(z, l)
    });
    for i in 0..steps {
        let (_, y) = u.capture(b, format!("swiglu.{i}"), |b| {
            let (gf, uf) = (bf16x8_to_f32(b, gate.frags[i]), bf16x8_to_f32(b, up.frags[i]));
            (0..8)
                .map(|k| {
                    let (g, p) = match (limit, nlim) {
                        (Some(l), Some(nl)) => (b.bin(amdgpu_dsl::BinOp::MinF32, gf[k], l), b.tri(amdgpu_dsl::TriOp::Med3F32, uf[k], nl, l)),
                        _ => (gf[k], uf[k]),
                    };
                    let s = act(b, g, Act::Silu);
                    b.mul_f32(s, p)
                })
                .collect::<Vec<ValueId>>()
        });
        vals.extend(y);
    }
    let sv = sval("y", vals.clone(), 32, cx.geom.table(8));
    let mut inst = StageInst::new("map.swiglu_limit", Prim::E, "swiglu", contract(vec![gate.sv.clone(), up.sv.clone()], Vec::new()), u).param("limit", limit.is_some());
    if with_handover {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, RowF32 { vals, sv, cat: Vec::new() })
}

// ------------------------------------------------------------------------------------------------------------------------------ M: bf16 store

/// `row_store_bf16_stage` (M): the f32 row packed to bf16 and stored (`out`: descriptor, row stride bytes).
pub fn row_store_bf16_stage(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, out: (ValueId, i64), cache: CachePolicy, with_contract: bool) -> StageInst<'static> {
    let steps = cx.geom.steps();
    let mut u = Units::new();
    // (every value a unit of a woven phase uses is defined by a unit: the weave may place the unit before code built after it)
    let (_, obase) = u.capture(b, "store.bf16.setup", |b| cx.base(b, out.1, 0, 16));
    for i in 0..steps {
        u.capture(b, format!("store.bf16.{i}"), |b| {
            let f = pack_bf16x8(b, &y.vals[8 * i..8 * i + 8]);
            let off = cx.step_off(b, obase, i, 16);
            b.buffer_store_c(out.0, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, cache);
        });
    }
    let c = if with_contract { contract(vec![y.sv.clone()], Vec::new()) } else { contract(Vec::new(), Vec::new()) };
    StageInst::new("move.row_store_bf16", Prim::M, "store.bf16", c, u).param("dtype", "bf16")
}

// ------------------------------------------------------------------------------------------------------------------------------ Q: MX quantization

/// The input of an MX quantization stage.
#[derive(Clone, Debug)]
pub enum MxIn {
    /// 8 f32 per step (normalised / activated)
    F32(RowF32),
    /// packed bf16 per step: the `cvt_scale_pk8_*_bf16` fast path of the pure `quant_mxfp{8,4}_bf16` kernels (no f32 round trip)
    Bf16(RowFrag),
}

/// The MX quantization of a row: per step the quantized dwords (`Frag2` of 8 FP8 / one dword of 8 FP4) and the E8M0 byte of the lane's block (an
/// i32 in 0..=254, identical in the 4 lanes of a quad).
#[derive(Clone, Debug)]
pub struct MxRow {
    pub q: Vec<ValueId>,
    pub e: Vec<ValueId>,
    pub sv_q: StageVal,
    pub sv_e: StageVal,
}

/// MX quantization parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxCfg {
    pub dtype: MxDtype,
    pub mode: MxRoundMode,
    pub layout: ScaleLayout,
}

impl MxCfg {
    /// The defaults of the shipped quantizers: FP8 `RoundUp` (OCP), FP4 `Even` (aiter / Quark `dynamic_mxfp4_quant`).
    pub fn new(dtype: MxDtype, layout: ScaleLayout) -> MxCfg {
        let mode = if dtype == MxDtype::Fp4E2m1 { MxRoundMode::Even } else { MxRoundMode::RoundUp };
        MxCfg { dtype, mode, layout }
    }
    /// Bytes of quantized data per lane per step: FP8 8, FP4 4.
    pub fn q_bytes(&self) -> i64 {
        if self.dtype == MxDtype::Fp4E2m1 {
            4
        } else {
            8
        }
    }
}

/// `mx_quant_stage` (Q): per step the amax of each 32-element block (the 4 lanes of a quad), its E8M0 scale in `cfg.mode`, and the block-scale convert
/// (`v_cvt_scalef32_pk8_{fp8,fp4}_{f32,bf16}`).
pub fn mx_quant_stage(b: &mut FnBuilder, cx: &RowCtx, input: &MxIn, cfg: MxCfg, with_handover: bool) -> (StageInst<'static>, MxRow) {
    if cx.geom.lb {
        let MxIn::F32(y) = input else { panic!("the lane-block quantizer takes the f32 row of a norm stage") };
        return mx_quant_stage_lb(b, cx, y, cfg, with_handover);
    }
    let steps = cx.geom.steps();
    let mut u = Units::new();
    let (mut q, mut e) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
    for i in 0..steps {
        let (_, (qi, ei)) = u.capture(b, format!("quant.{i}"), |b| {
            let y8: Vec<ValueId> = match input {
                MxIn::F32(y) => y.vals[8 * i..8 * i + 8].to_vec(),
                MxIn::Bf16(x) => bf16x8_to_f32(b, x.frags[i]).to_vec(),
            };
            let (fwd, e8) = block32_e8m0(b, &y8, cfg.dtype, cfg.mode);
            let qv = match (input, cfg.dtype) {
                (MxIn::F32(y), MxDtype::Fp8E4m3) if !y.cat.is_empty() => b.cvt_scale_pk8_frag(CvtPk8Kind::Fp8F32, y.cat[i], fwd),
                (MxIn::F32(y), MxDtype::Fp4E2m1) if !y.cat.is_empty() => b.cvt_scale_pk8_frag(CvtPk8Kind::Fp4F32, y.cat[i], fwd),
                (MxIn::F32(_), MxDtype::Fp8E4m3) => b.cvt_scale_pk8_fp8_f32(&y8, fwd),
                (MxIn::F32(_), MxDtype::Fp4E2m1) => b.cvt_scale_pk8_fp4_f32(&y8, fwd),
                (MxIn::Bf16(x), MxDtype::Fp8E4m3) => b.cvt_scale_pk8_frag(CvtPk8Kind::Fp8Bf16, x.frags[i], fwd),
                (MxIn::Bf16(x), MxDtype::Fp4E2m1) => b.cvt_scale_pk8_frag(CvtPk8Kind::Fp4Bf16, x.frags[i], fwd),
            };
            (qv, e8)
        });
        q.push(qi);
        e.push(ei);
    }
    let qbits = (cfg.q_bytes() * 8) as u32;
    let sv_q = sval("q", q.clone(), qbits, cx.geom.table(1));
    let sv_e = sval("e8m0", e.clone(), 32, cx.geom.table(1));
    let live_in = match input {
        MxIn::F32(y) => y.sv.clone(),
        MxIn::Bf16(x) => x.sv.clone(),
    };
    let mut inst = StageInst::new("quant.mx_block32", Prim::Q, "quant", contract(vec![live_in], Vec::new()), u)
        .param("format", if cfg.dtype == MxDtype::Fp4E2m1 { "mxfp4" } else { "mxfp8" })
        .param("mode", format!("{:?}", cfg.mode))
        .param("layout", format!("{:?}", cfg.layout))
        .param("input", if matches!(input, MxIn::Bf16(_)) { "bf16" } else { "f32" });
    if with_handover {
        let (a, c) = (sv_q.clone(), sv_e.clone());
        inst = inst.handover(move |_b| (vec![a.clone(), c.clone()], Vec::new()));
    }
    (inst, MxRow { q, e, sv_q, sv_e })
}

/// `mx_quant_stage` of the lane-block form (`RowGeom::lane_block`): the lane's 4 steps are ONE 32-element MX block, so the amax is the in-lane max tree over the 32 values (no quad exchange), the E8M0
/// scale is computed once, and the 4 block-scale converts share it. `e[i]` is the lane's one scale byte for every step (the store stage writes it once).
fn mx_quant_stage_lb(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, cfg: MxCfg, with_handover: bool) -> (StageInst<'static>, MxRow) {
    let steps = cx.geom.steps();
    assert_eq!(steps, 4);
    let mut u = Units::new();
    // unit 0: the block amax over the 4 steps (needs every step of the scale stage: the kernel orders the lane-block phase stage by stage, `emit_tail_seq`), the E8M0 scale and the first convert;
    // units 1 .. 3: the other converts with the same forward scale
    let mut q = Vec::with_capacity(steps);
    let mut sc: Option<(ValueId, ValueId)> = None;
    for i in 0..steps {
        let (_, (qi, s)) = u.capture(b, format!("quant.lb.{i}"), |b| {
            let (fwd, e8) = match sc {
                Some(s) => s,
                None => {
                    let amax = amdgpu_tile::mx::amax_tree_f32(b, &y.vals);
                    amdgpu_tile::mx::e8m0_from_amax(b, amax, cfg.dtype, cfg.mode)
                }
            };
            let y8 = &y.vals[8 * i..8 * i + 8];
            let qv = match cfg.dtype {
                MxDtype::Fp8E4m3 => b.cvt_scale_pk8_fp8_f32(y8, fwd),
                MxDtype::Fp4E2m1 => b.cvt_scale_pk8_fp4_f32(y8, fwd),
            };
            (qv, (fwd, e8))
        });
        sc = Some(s);
        q.push(qi);
    }
    let e = vec![sc.expect("4 steps").1; steps];
    let qbits = (cfg.q_bytes() * 8) as u32;
    let sv_q = sval("q", q.clone(), qbits, cx.geom.table(1));
    let sv_e = sval("e8m0", e.clone(), 32, cx.geom.table(1));
    let mut inst = StageInst::new("quant.mx_block32", Prim::Q, "quant", contract(vec![y.sv.clone()], Vec::new()), u)
        .param("format", if cfg.dtype == MxDtype::Fp4E2m1 { "mxfp4" } else { "mxfp8" })
        .param("mode", format!("{:?}", cfg.mode))
        .param("layout", format!("{:?}", cfg.layout))
        .param("input", "f32")
        .param("lane_block", true);
    if with_handover {
        let (a, c) = (sv_q.clone(), sv_e.clone());
        inst = inst.handover(move |_b| (vec![a.clone(), c.clone()], Vec::new()));
    }
    (inst, MxRow { q, e, sv_q, sv_e })
}

/// The destinations of `mx_store_stage`.
#[derive(Clone, Copy, Debug)]
pub struct MxDst {
    /// descriptor of the quantized data (`M x n` bytes FP8, `M x n / 2` FP4)
    pub q: ValueId,
    /// descriptor of the scales (natural `[M, n / 32]` or the aiter pre-shuffled `[ceil(M / 32) 32, n / 32]`)
    pub s: ValueId,
}

/// `mx_store_stage` (M): the quantized data (b64 FP8 / b32 FP4 per lane and step) and the E8M0 bytes (one byte per quad, written by the quad's first
/// lane) in `cfg.layout`. For the pre-shuffled layout rows past `M` are masked (`row < M`): the scale tensor is padded to a multiple of 32 rows and
/// the stage never writes the padding rows' bytes (they stay as the host initialised them).
pub fn mx_store_stage(b: &mut FnBuilder, cx: &RowCtx, mx: &MxRow, dst: MxDst, cfg: MxCfg, cache: CachePolicy, with_contract: bool) -> StageInst<'static> {
    let steps = cx.geom.steps();
    let geom = cx.geom;
    let (q_row, q_chunk) = if cfg.dtype == MxDtype::Fp4E2m1 { (geom.n as i64 / 2, 4) } else { (geom.n as i64, 8) };
    let mut u = Units::new();
    // the data base, the quad leader and the row mask, once
    let (_, (qbase, leader, rowok)) = u.capture(b, "store.mx.setup", |b| {
        let qbase = cx.base(b, q_row, 0, q_chunk);
        let q3 = b.let_(Op::AndI32(Opnd::Val(cx.lane.lane), Opnd::I32(3)));
        (qbase, b.cmp(CmpPred::Eq, CmpTy::I32, q3, 0), cx.row_valid(b))
    });
    for i in 0..steps {
        u.capture(b, format!("store.mx.{i}"), |b| {
            let off = cx.step_off(b, qbase, i, q_chunk);
            if geom.lb {
                // lane-block form: the lane's block is 32 contiguous FP8 bytes (16 for FP4): ONE / TWO `buffer_store_b128` of 16 B per lane (the vendor Triton kernel's store width) instead of 4 b64 / b32
                let dw = |b: &mut FnBuilder, v: ValueId, d: u8| -> ValueId {
                    let l = b.frag2_lane(Opnd::Val(v), d);
                    b.bitcast_i32(l)
                };
                match cfg.dtype {
                    MxDtype::Fp8E4m3 if i % 2 == 0 => {
                        let (a0, a1) = (dw(b, mx.q[i], 0), dw(b, mx.q[i], 1));
                        let (a2, a3) = (dw(b, mx.q[i + 1], 0), dw(b, mx.q[i + 1], 1));
                        let f = b.frag4(a0, a1, a2, a3);
                        b.buffer_store_c(dst.q, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, cache);
                    }
                    MxDtype::Fp4E2m1 if i == 0 => {
                        let f = b.frag4(mx.q[0], mx.q[1], mx.q[2], mx.q[3]);
                        b.buffer_store_c(dst.q, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, cache);
                    }
                    _ => {}
                }
            } else {
                match cfg.dtype {
                    MxDtype::Fp8E4m3 => b.buffer_store_c(dst.q, Some(Opnd::Val(off)), 0i32, 0, mx.q[i], MemTy::B64, false, cache),
                    MxDtype::Fp4E2m1 => b.buffer_store_c(dst.q, Some(Opnd::Val(off)), 0i32, 0, mx.q[i], MemTy::B32, false, cache),
                }
            }
            if geom.lb && i > 0 {
                // lane-block form: the lane's 4 steps are one MX block, one scale byte per lane (written with step 0)
                return;
            }
            let c = cx.chunk(b, i);
            let ks = b.bind_i32(ev(c).lshr(2));
            let so = scale_offset(b, cfg.layout, cx.row, ks, geom.k_scales());
            // (MI450 measured: gathering the 8 scale bytes of a wave step into one dword / b64 store (v_readlane x 8, or two DPP row shifts) is SLOWER than the 8 one-byte stores of the quad
            // leaders: M = 4096, D = 18432 SwiGLU 77.8 / 94.5 us against 70.8 us, N = 7168 norm 18.6 / 25.8 against 15.9 us)
            let mut so = if geom.lb { so } else { b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(leader), a: Opnd::Val(so), b: Opnd::I32(OOB) }) };
            so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(rowok), a: Opnd::Val(so), b: Opnd::I32(OOB) });
            if let Some(v) = cx.step_valid(b, i) {
                so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(v), a: Opnd::Val(so), b: Opnd::I32(OOB) });
            }
            b.buffer_store_c(dst.s, Some(Opnd::Val(so)), 0i32, 0, mx.e[i], MemTy::U8, false, CachePolicy::NONE);
        });
    }
    let c = if with_contract { contract(vec![mx.sv_q.clone(), mx.sv_e.clone()], Vec::new()) } else { contract(Vec::new(), Vec::new()) };
    StageInst::new("move.mx_store", Prim::M, "store.mx", c, u).param("layout", format!("{:?}", cfg.layout))
}

/// `mx_store_stage_imm` (M): `mx_store_stage` of the row geometry (`row_mode`, every step whole, FP8 / FP4) with the step addresses as instruction offsets: the data and the scale byte of step `i`
/// sit a constant byte distance from step 0 (`lane_stride` chunks later: data `lane_stride * q_chunk`; scales `lane_stride / 4` bytes natural, `8 lane_stride` bytes in the pre-shuffled
/// layout, whose block index advances by `lane_stride / 32`), so the quad leaders' masked scale offset is computed ONCE (a masked lane / row gets a base past every descriptor) and every
/// step is a bare store with an immediate offset. Groups of steps whose distance exceeds the 12-bit offset field re-base with one `v_add`.
pub fn mx_store_stage_imm(b: &mut FnBuilder, cx: &RowCtx, mx: &MxRow, dst: MxDst, cfg: MxCfg, cache: CachePolicy) -> StageInst<'static> {
    let steps = cx.geom.steps();
    let geom = cx.geom;
    assert!(!geom.lb && !geom.tile_mode() && cx.row_ok.is_none() && (0..steps).all(|i| geom.step_full(i)), "mx_store_stage_imm: whole row-mode steps only");
    assert!(geom.lane_stride() % 32 == 0);
    let (q_row, q_chunk) = if cfg.dtype == MxDtype::Fp4E2m1 { (geom.n as i64 / 2, 4) } else { (geom.n as i64, 8) };
    let q_step = geom.lane_stride() as i64 * q_chunk;
    let s_step = match cfg.layout {
        ScaleLayout::Natural => geom.lane_stride() as i64 / 4,
        ScaleLayout::AiterPreshuffle | ScaleLayout::KShuffled => 8 * geom.lane_stride() as i64,
    };
    let (qg, sg) = (((4096 / q_step).max(1)) as usize, ((4096 / s_step).max(1)) as usize);
    // a lane / row that must not write: a base past every descriptor (the sum with the immediates stays above any size)
    const BIG: i32 = i32::MIN;
    let mut u = Units::new();
    let (_, (qbase, sbase)) = u.capture(b, "store.mx.setup", |b| {
        let qbase = cx.base(b, q_row, 0, q_chunk);
        let q3 = b.let_(Op::AndI32(Opnd::Val(cx.lane.lane), Opnd::I32(3)));
        let leader = b.cmp(CmpPred::Eq, CmpTy::I32, q3, 0);
        let rowok = cx.row_valid(b);
        let ks = b.bind_i32(ev(cx.chunk0).lshr(2));
        let so = scale_offset(b, cfg.layout, cx.row, ks, geom.k_scales());
        let so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(leader), a: Opnd::Val(so), b: Opnd::I32(BIG) });
        let so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(rowok), a: Opnd::Val(so), b: Opnd::I32(BIG) });
        (qbase, so)
    });
    let mut qb: Vec<ValueId> = vec![qbase];
    for g in 1..steps.div_ceil(qg) {
        let (_, v) = u.capture(b, format!("store.mx.qsetup{g}"), |b| b.bind_i32(ev(qbase) + (g * qg) as i32 * q_step as i32));
        qb.push(v);
    }
    let mut sb: Vec<ValueId> = vec![sbase];
    for g in 1..steps.div_ceil(sg) {
        let (_, v) = u.capture(b, format!("store.mx.ssetup{g}"), |b| b.bind_i32(ev(sbase) + (g * sg) as i32 * s_step as i32));
        sb.push(v);
    }
    for i in 0..steps {
        u.capture(b, format!("store.mx.{i}"), |b| {
            let (qo, so) = ((i % qg) as i64 * q_step, (i % sg) as i64 * s_step);
            match cfg.dtype {
                MxDtype::Fp8E4m3 => b.buffer_store_c(dst.q, Some(Opnd::Val(qb[i / qg])), 0i32, qo as u32, mx.q[i], MemTy::B64, false, cache),
                MxDtype::Fp4E2m1 => b.buffer_store_c(dst.q, Some(Opnd::Val(qb[i / qg])), 0i32, qo as u32, mx.q[i], MemTy::B32, false, cache),
            }
            b.buffer_store_c(dst.s, Some(Opnd::Val(sb[i / sg])), 0i32, so as u32, mx.e[i], MemTy::U8, false, CachePolicy::NONE);
        });
    }
    StageInst::new("move.mx_store", Prim::M, "store.mx", contract(Vec::new(), Vec::new()), u).param("layout", format!("{:?}", cfg.layout)).param("imm", true)
}

/// The scale tensor bytes of `rows` rows in `layout`: natural `rows * n / 32`, pre-shuffled `ceil(rows / 32) * 32 * n / 32` (host contract: the
/// pre-shuffled scale tensor is allocated for whole 32-row groups).
pub fn mx_scale_bytes(layout: ScaleLayout, rows: i64, n: i64) -> i64 {
    match layout {
        ScaleLayout::Natural => rows * (n / 32),
        ScaleLayout::AiterPreshuffle | ScaleLayout::KShuffled => (rows + 31) / 32 * 32 * (n / 32),
    }
}

/// The number of E8M0 scale bytes per row of an `n`-element row (`n / 32`).
pub fn mx_k_scales(n: u32) -> u32 {
    n / 32
}

/// Marker so downstream crates can name the wave-uniform scalar owners used by the row stages.
pub const OWNER_ROW: &str = "row";

// ------------------------------------------------------------------------------------------------------------------------------ E: RoPE

/// The rotation style of the rotary dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// rotate half: the partner of element `i` of the rotary part is `i + DR / 2`
    Neox,
    /// interleaved pairs `(2 i, 2 i + 1)`
    Gptj,
}

/// A head row `[D_nope | D_rope]` (the rotary part last, `D_rope = 64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeCfg {
    pub style: RopeStyle,
    pub dn: u32,
    pub dr: u32,
}

impl RopeCfg {
    pub fn new(style: RopeStyle, dn: u32, dr: u32) -> RopeCfg {
        assert!(dr == 64, "RopeCfg: D_rope = {dr} (64)");
        assert!(dn % 64 == 0, "RopeCfg: D_nope = {dn} (a multiple of 64: the rotary chunks stay inside one wave step)");
        RopeCfg { style, dn, dr }
    }
    /// The head width `D = D_nope + D_rope`.
    pub fn d(&self) -> u32 {
        self.dn + self.dr
    }
    /// The wave step that holds the 8 rotary chunks and the first rotary lane inside it.
    pub fn rope_step(&self) -> (usize, u32) {
        let c = self.dn / 8;
        ((c / 32) as usize, c % 32)
    }
}

fn bf16x4_to_f32(b: &mut FnBuilder, frag2: ValueId) -> [ValueId; 4] {
    let mut out = [0; 4];
    for d in 0..2u8 {
        let l = b.frag2_lane(Opnd::Val(frag2), d);
        let w = b.bitcast_i32(l);
        let lo = b.bind_i32(ev(w) << 16);
        let hi = b.bind_i32(ev(w) & (0xffff_0000u32 as i32));
        out[2 * d as usize] = b.bitcast_f32(lo);
        out[2 * d as usize + 1] = b.bitcast_f32(hi);
    }
    out
}

/// `rope_stage` (E): rotates the rotary part (the last `dr` elements of the head row held in `y`, 8 chunks of one wave step) by the cos / sin row of the
/// position `pos` (a wave-uniform i32 value) of the table `cs` (a descriptor over `P x dr` bf16, cos in the first half of a row, sin in the second;
/// positions past `P` read zeros). The other elements pass through unchanged (the same values, no copy). One unit: the rotary step. NeoX partners
/// are the lanes `l ^ 4` (a DPP `row_xmask` exchange), GPT-J pairs live inside the lane.
pub fn rope_stage(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, cfg: RopeCfg, cs: ValueId, pos: ValueId, with_handover: bool) -> (StageInst<'static>, RowF32, usize) {
    rope_stage_dir(b, cx, y, cfg, cs, pos, with_handover, false, 1)
}

/// `rope_stage` with the direction and the head packing: `inverse` rotates by the opposite angle (the sine table negated: the inverse RoPE of an attention output before its quantization);
/// `pack` heads of `D` elements share a row of the geometry (`n = pack * D`, one wave step holds the whole row: the rotary part of head `e` sits at the lanes `16 e + 8 ..` for `D = 128`): the
/// rotation of every head is the same function of the lane inside its head (pack 1 = the unpacked stage).
#[allow(clippy::too_many_arguments)]
pub fn rope_stage_dir(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, cfg: RopeCfg, cs: ValueId, pos: ValueId, with_handover: bool, inverse: bool, pack: u32) -> (StageInst<'static>, RowF32, usize) {
    rope_stage_tab(b, cx, y, cfg, cs, pos, None, with_handover, inverse, pack)
}

/// The NeoX rotation factors of ONE position as the lane needs them: `cos[k]` and `ssgn[k] = +-sin[k]` (the lane's half of the rotary pair carries the sign) of its 8 chunk elements, with `cos = 1`, `ssgn = 0` on the
/// non-rotary lanes (the rotation `own * cos + partner * ssgn` is then the identity there: no per-element select in the stage). Built ONCE per token by the kernel (`rope_tab_load`) and shared by every head
/// row of the token (`rope_stage_tab`), instead of once per row inside the stage.
#[derive(Clone, Debug)]
pub struct RopeTab {
    pub cos: Vec<ValueId>,
    pub ssgn: Vec<ValueId>,
}

/// `rope_tab_load`: the NeoX cos / sin loads of `pos` for the geometry of `cx` (a packed row of `pack` heads: the lane inside its head) and the factors above (`inverse`: the opposite angle). Issue it
/// right after the row loads: nothing else waits for it.
pub fn rope_tab_load(b: &mut FnBuilder, cx: &RowCtx, cfg: RopeCfg, cs: ValueId, pos: ValueId, pack: u32, inverse: bool) -> RopeTab {
    let raw = rope_tab_issue(b, cx, cfg, cs, pos, pack);
    rope_tab_finish(b, cx, cfg, raw, inverse)
}

/// The two vector loads of a table row (and the lane's rotary predicate): nothing waits for them here, so a kernel can issue them among its row loads and build the factors
/// (`rope_tab_finish`) just before the first rotation.
#[derive(Clone, Copy, Debug)]
pub struct RopeTabRaw {
    c: ValueId,
    sn: ValueId,
    is_rope: ValueId,
}

/// `rope_tab_load`, first half: the cos / sin loads of `pos` (masked out of range on the non-rotary lanes).
pub fn rope_tab_issue(b: &mut FnBuilder, cx: &RowCtx, cfg: RopeCfg, cs: ValueId, pos: ValueId, pack: u32) -> RopeTabRaw {
    assert_eq!(cfg.style, RopeStyle::Neox, "the pre-loaded rotary table is the NeoX table");
    let (_, first) = cfg.rope_step();
    let lane = cx.lane.lane;
    let j = if pack > 1 { b.bind_i32((ev(lane) & 15) - first as i32) } else { b.bind_i32(ev(lane) - first as i32) };
    let flag = b.bind_i32(ev(j).ge(0).select_i32(1, 0) & ev(j).lt(8).select_i32(1, 0));
    let is_rope = b.bind_cond(ev(flag).eq(1));
    let row_off = b.bind_i32(ev(pos) * (2 * cfg.dr) as i32);
    let half = (cfg.dr / 2) as i32 * 2;
    let p = b.bind_i32((ev(j) & 3) << 4);
    let ca = b.bind_i32(ev(row_off) + ev(p));
    let sa = b.bind_i32(ev(ca) + half);
    let (ca, sa) = (mask_off(b, is_rope, ca), mask_off(b, is_rope, sa));
    let c = b.buffer_load_c(cs, Some(Opnd::Val(ca)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
    let sn = b.buffer_load_c(cs, Some(Opnd::Val(sa)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
    RopeTabRaw { c, sn, is_rope }
}

/// `rope_tab_load`, second half: the factors from the loaded rows (`inverse`: the opposite angle).
pub fn rope_tab_finish(b: &mut FnBuilder, cx: &RowCtx, _cfg: RopeCfg, raw: RopeTabRaw, inverse: bool) -> RopeTab {
    let lane = cx.lane.lane;
    let is_rope = raw.is_rope;
    let (cf, sf) = (bf16x8_to_f32(b, raw.c), bf16x8_to_f32(b, raw.sn));
    let lo = b.bind_cond((ev(lane) & 4).eq(0));
    let (m1, p1) = (b.c_f32(-1.0), b.c_f32(1.0));
    let (lo_v, hi_v) = if inverse { (p1, m1) } else { (m1, p1) };
    let sgn = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(lo), a: Opnd::Val(lo_v), b: Opnd::Val(hi_v) });
    // the loads of the non-rotary lanes are masked out of range (they return 0): `ssgn = +-sin` is then already 0 there, and `cos = 0 + 1` needs ONE add of the lane constant `nr` (1 off the
    // rotary lanes, 0 on them) instead of a compare + select per element
    let zero = b.c_f32(0.0);
    let nr = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(is_rope), a: Opnd::Val(zero), b: Opnd::Val(p1) });
    let (mut cos, mut ssgn) = (Vec::new(), Vec::new());
    for k in 0..8 {
        cos.push(b.add_f32(cf[k], nr));
        ssgn.push(b.mul_f32(sf[k], sgn));
    }
    RopeTab { cos, ssgn }
}

/// `rope_stage_dir` with an optional pre-loaded cos / sin row (`tab`, NeoX only): the stage then issues no table load.
#[allow(clippy::too_many_arguments)]
pub fn rope_stage_tab(b: &mut FnBuilder, cx: &RowCtx, y: &RowF32, cfg: RopeCfg, cs: ValueId, pos: ValueId, tab: Option<&RopeTab>, with_handover: bool, inverse: bool, pack: u32) -> (StageInst<'static>, RowF32, usize) {
    assert!(tab.is_none() || cfg.style == RopeStyle::Neox, "a pre-loaded rotary table is NeoX only");
    assert_eq!(cx.geom.n, cfg.d() * pack, "the rotary stage's geometry row width is pack x (D_nope + D_rope)");
    assert!(pack == 1 || (cfg.d() == 128 && pack == 2), "rotary stage: packing is for two 128-wide heads per wave step");
    let (step, first) = cfg.rope_step();
    let mut vals = y.vals.clone();
    let mut u = Units::new();
    let (_, z) = u.capture(b, "rope", |b| {
        let lane = cx.lane.lane;
        // (packed heads: the lane inside its head, `lane & 15`)
        // (the lane's rotary predicate and the table row offset: only the forms that load / select inside the stage need them; a pre-loaded table carries them)
        let (j, is_rope, row_off) = if tab.is_some() {
            let z = b.c_i32(0);
            (z, z, z)
        } else {
            let j = if pack > 1 { b.bind_i32((ev(lane) & 15) - first as i32) } else { b.bind_i32(ev(lane) - first as i32) };
            let flag = b.bind_i32(ev(j).ge(0).select_i32(1, 0) & ev(j).lt(8).select_i32(1, 0));
            let is_rope = b.bind_cond(ev(flag).eq(1));
            let row_off = b.bind_i32(ev(pos) * (2 * cfg.dr) as i32);
            (j, is_rope, row_off)
        };
        let own: Vec<ValueId> = y.vals[8 * step..8 * step + 8].to_vec();
        let half = (cfg.dr / 2) as i32 * 2; // bytes of the cos half
        let (cosv, sinv): (Vec<ValueId>, Vec<ValueId>) = match cfg.style {
            RopeStyle::Neox => {
                if tab.is_some() {
                    (Vec::new(), Vec::new())
                } else {
                    let p = b.bind_i32((ev(j) & 3) << 4);
                    let ca = b.bind_i32(ev(row_off) + ev(p));
                    let sa = b.bind_i32(ev(ca) + half);
                    let (ca, sa) = (mask_off(b, is_rope, ca), mask_off(b, is_rope, sa));
                    let c = b.buffer_load_c(cs, Some(Opnd::Val(ca)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
                    let s = b.buffer_load_c(cs, Some(Opnd::Val(sa)), 0i32, 0, MemTy::B128, CachePolicy::NONE);
                    (bf16x8_to_f32(b, c).to_vec(), bf16x8_to_f32(b, s).to_vec())
                }
            }
            RopeStyle::Gptj => {
                let p = b.bind_i32((ev(j) & 7) << 3);
                let ca = b.bind_i32(ev(row_off) + ev(p));
                let sa = b.bind_i32(ev(ca) + half);
                let (ca, sa) = (mask_off(b, is_rope, ca), mask_off(b, is_rope, sa));
                let c = b.buffer_load_c(cs, Some(Opnd::Val(ca)), 0i32, 0, MemTy::B64, CachePolicy::NONE);
                let s = b.buffer_load_c(cs, Some(Opnd::Val(sa)), 0i32, 0, MemTy::B64, CachePolicy::NONE);
                (bf16x4_to_f32(b, c).to_vec(), bf16x4_to_f32(b, s).to_vec())
            }
        };
        let mut rot = [0; 8];
        match cfg.style {
            RopeStyle::Neox if tab.is_some() => {
                // the pre-built factors (cos = 1, ssgn = 0 off the rotary lanes): `own cos + partner ssgn` everywhere, no select
                let t = tab.expect("tab");
                // `partner ssgn` is ONE `v_mul_f32_dpp` (the DPP exchange fused into the multiply), then `own cos + that` one FMA: 2 VALU per element (was exchange + mul + FMA)
                for k in 0..8 {
                    let pt = b.dpp_alu(amdgpu_dsl::DppAluOp::MulF32, amdgpu_dsl::Dpp::new(amdgpu_dsl::DppCtrl::RowXmask(4)), own[k], t.ssgn[k], own[k]);
                    rot[k] = b.let_(Op::FmaF32(Opnd::Val(own[k]), Opnd::Val(t.cos[k]), Opnd::Val(pt)));
                }
            }
            RopeStyle::Neox => {
                let lo = b.bind_cond((ev(lane) & 4).eq(0));
                let (m1, p1) = (b.c_f32(-1.0), b.c_f32(1.0));
                let (lo_v, hi_v) = if inverse { (p1, m1) } else { (m1, p1) };
                let sgn = b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(lo), a: Opnd::Val(lo_v), b: Opnd::Val(hi_v) });
                for k in 0..8 {
                    let pw = b.dpp(amdgpu_dsl::Dpp::new(amdgpu_dsl::DppCtrl::RowXmask(4)), own[k], own[k]);
                    let partner = b.bitcast_f32(pw);
                    let ss = b.mul_f32(sinv[k], sgn);
                    let t = b.mul_f32(own[k], cosv[k]);
                    rot[k] = b.let_(Op::FmaF32(Opnd::Val(partner), Opnd::Val(ss), Opnd::Val(t)));
                }
            }
            RopeStyle::Gptj => {
                for i in 0..4 {
                    let (x0, x1) = (own[2 * i], own[2 * i + 1]);
                    let (c, s) = (cosv[i], sinv[i]);
                    let t1 = b.mul_f32(x0, c);
                    let t2 = b.mul_f32(x1, s);
                    if inverse {
                        rot[2 * i] = b.add_f32(t1, t2);
                        let t3 = b.mul_f32(x1, c);
                        let t4 = b.mul_f32(x0, s);
                        rot[2 * i + 1] = b.sub_f32(t3, t4);
                    } else {
                        rot[2 * i] = b.sub_f32(t1, t2);
                        let t3 = b.mul_f32(x1, c);
                        let t4 = b.mul_f32(x0, s);
                        rot[2 * i + 1] = b.add_f32(t3, t4);
                    }
                }
            }
        }
        if tab.is_some() {
            rot.to_vec()
        } else {
            (0..8).map(|k| b.let_(Op::Select { ty: DType::F32, cond: Opnd::Val(is_rope), a: Opnd::Val(rot[k]), b: Opnd::Val(own[k]) })).collect::<Vec<ValueId>>()
        }
    });
    vals[8 * step..8 * step + 8].copy_from_slice(&z);
    let sv = sval("z", vals.clone(), 32, cx.geom.table(8));
    let mut inst = StageInst::new("map.rope", Prim::E, "rope", contract(vec![y.sv.clone()], Vec::new()), u).param("style", format!("{:?}", cfg.style)).param("dn", cfg.dn).param("dr", cfg.dr);
    if with_handover {
        let sv = sv.clone();
        inst = inst.handover(move |_b| (vec![sv.clone()], Vec::new()));
    }
    (inst, RowF32 { vals, sv, cat: Vec::new() }, step)
}

fn mask_off(b: &mut FnBuilder, cond: ValueId, off: ValueId) -> ValueId {
    b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(cond), a: Opnd::Val(off), b: Opnd::I32(OOB) })
}

/// `qknorm_rope_stage` (E, E): the per-head RMSNorm scale (`y = x * inv_rms * gamma`, `rms_scale_stage`) and the rotation of its rotary part
/// (`rope_stage`) as two instances for [`stage::compose`](crate::stage::compose); returns them with the rotated row and the rotary step.
pub fn qknorm_rope_stage(b: &mut FnBuilder, cx: &RowCtx, x: &RowFrag, gamma: &RowFrag, inv: &RowScalar, cfg: RopeCfg, cs: ValueId, pos: ValueId) -> (Vec<StageInst<'static>>, RowF32, usize) {
    qknorm_rope_stage_tag(b, cx, x, gamma, inv, cfg, cs, pos, "")
}

/// `qknorm_rope_stage` with a name tag (several head groups of one kernel: the stage names stay distinct).
#[allow(clippy::too_many_arguments)]
pub fn qknorm_rope_stage_tag(b: &mut FnBuilder, cx: &RowCtx, x: &RowFrag, gamma: &RowFrag, inv: &RowScalar, cfg: RopeCfg, cs: ValueId, pos: ValueId, tag: &str) -> (Vec<StageInst<'static>>, RowF32, usize) {
    let (sc, y) = rms_scale_stage(b, cx, x, gamma, inv, false, tag);
    let (rp, z, step) = rope_stage(b, cx, &y, cfg, cs, pos, false);
    (vec![sc, rp], z, step)
}

// ------------------------------------------------------------------------------------------------------------------------------ M: paged KV store

/// The format of a paged KV cache row.
#[derive(Clone, Copy, Debug)]
pub enum KvFmt<'a> {
    /// bf16 `[S][H][D]`
    Bf16,
    /// static per-tensor FP8 (E4M3): `fp8(y * inv_scale)` (`inv_scale` = the f32 reciprocal of the kernel's `k_scale`)
    Fp8 { inv_scale: ValueId },
    /// MXFP4 data `[S][H][D / 2]` and E8M0 scales `[S][H][D / 32]` (`scale_cache`: the kernarg pointer)
    Mxfp4 { mx: &'a MxRow, scale_cache: ValueId },
}

/// Where a wave's head row goes: the cache slot (wave-uniform), the validity of the slot and head (a condition), the head.
#[derive(Clone, Copy, Debug)]
pub struct KvSlot {
    pub slot: ValueId,
    pub ok: ValueId,
    pub heads: u32,
}

/// `paged_kv_store_stage` (M): the head row (`z`, f32; for MXFP4 the quantized `mx`) stored to the paged cache. The cache is addressed with a 64-bit
/// base per token: `ptr_mad(cache, slot, H * row_bytes)` (`cache + (u64) slot * (H * row_bytes)`: pools past 4 GiB) bound as the wave's buffer descriptor over the token's `H`
/// head rows (`num_records = H * row_bytes`, or 0 for a negative / out-of-range slot or a head past `H`), the lane's byte offset
/// `head * row_bytes + chunk * chunk_bytes` (masked chunks and masked lanes get an offset past the descriptor): a padding token (slot < 0) writes nothing.
/// DSL branches are wave-level, so per-lane validity is predicated through the descriptor and the offsets, as every store of the library.
pub fn paged_kv_store_stage(b: &mut FnBuilder, cx: &RowCtx, z: &RowF32, fmt: KvFmt<'_>, cache: ValueId, slot: KvSlot, with_contract: bool) -> StageInst<'static> {
    let geom = cx.geom;
    let steps = geom.steps();
    let d = geom.n as i32;
    let (row_bytes, chunk_bytes) = match fmt {
        KvFmt::Bf16 => (2 * d, 16),
        KvFmt::Fp8 { .. } => (d, 8),
        KvFmt::Mxfp4 { .. } => (d / 2, 4),
    };
    let h = slot.heads as i32;
    let mut u = Units::new();
    // the token's descriptors, the lane's row offsets and the quad leader: one setup unit (wave-uniform bases / sizes)
    let (_, (r_c, r_s, hrow, srow, leader)) = u.capture(b, "store.kv.setup", |b| {
        let tok_desc = |b: &mut FnBuilder, ptr: ValueId, rb: i32| -> ValueId {
            // `cache + (u64) slot * (H * rb)`: a 64-bit scalar base (pools past 4 GiB), the descriptor covers the token's rows only
            let hrb = b.c_i32(h * rb);
            let base = b.ptr_mad(ptr, slot.slot, hrb);
            let full = b.c_i32(h * rb);
            let zero = b.c_i32(0);
            let n = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(slot.ok), a: Opnd::Val(full), b: Opnd::Val(zero) });
            let n = b.read_first_lane(n);
            b.buffer_desc_dyn(base, n)
        };
        let r_c = tok_desc(b, cache, row_bytes);
        let r_s = match fmt {
            KvFmt::Mxfp4 { scale_cache, .. } => Some(tok_desc(b, scale_cache, d / 32)),
            _ => None,
        };
        let hrow = b.bind_i32(ev(cx.head) * row_bytes);
        let srow = b.bind_i32(ev(cx.head) * (d / 32));
        let q3 = b.let_(Op::AndI32(Opnd::Val(cx.lane.lane), Opnd::I32(3)));
        let leader = b.cmp(CmpPred::Eq, CmpTy::I32, q3, 0);
        (r_c, r_s, hrow, srow, leader)
    });
    for i in 0..steps {
        u.capture(b, format!("store.kv.{i}"), |b| {
            let chunk = cx.chunk(b, i);
            let valid = cx.step_valid(b, i);
            let mask = |b: &mut FnBuilder, off: ValueId| match valid {
                None => off,
                Some(v) => b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(v), a: Opnd::Val(off), b: Opnd::I32(OOB) }),
            };
            let off = b.bind_i32(ev(hrow) + ev(chunk) * chunk_bytes);
            let off = mask(b, off);
            match fmt {
                KvFmt::Bf16 => {
                    let f = pack_bf16x8(b, &z.vals[8 * i..8 * i + 8]);
                    b.buffer_store_c(r_c, Some(Opnd::Val(off)), 0i32, 0, f, MemTy::B128, false, CachePolicy::NT);
                }
                KvFmt::Fp8 { inv_scale } => {
                    let words = amdgpu_tile::prims::fp8_pack(b, &z.vals[8 * i..8 * i + 8], inv_scale);
                    let f2 = b.frag2(words[0], words[1]);
                    b.buffer_store_c(r_c, Some(Opnd::Val(off)), 0i32, 0, f2, MemTy::B64, false, CachePolicy::NT);
                }
                KvFmt::Mxfp4 { mx, .. } => {
                    b.buffer_store_c(r_c, Some(Opnd::Val(off)), 0i32, 0, mx.q[i], MemTy::B32, false, CachePolicy::NT);
                    let ks = b.bind_i32(ev(chunk).lshr(2));
                    let so = b.bind_i32(ev(srow) + ev(ks));
                    let so = mask(b, so);
                    let so = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(leader), a: Opnd::Val(so), b: Opnd::I32(OOB) });
                    b.buffer_store_c(r_s.expect("scale descriptor"), Some(Opnd::Val(so)), 0i32, 0, mx.e[i], MemTy::U8, false, CachePolicy::NONE);
                }
            }
        });
    }
    let mut live_in = vec![z.sv.clone()];
    if let KvFmt::Mxfp4 { mx, .. } = fmt {
        live_in = vec![mx.sv_q.clone(), mx.sv_e.clone()];
    }
    let c = if with_contract { contract(live_in, Vec::new()) } else { contract(Vec::new(), Vec::new()) };
    StageInst::new("move.paged_kv_store", Prim::M, "store.kv", c, u).param("format", match fmt {
        KvFmt::Bf16 => "bf16",
        KvFmt::Fp8 { .. } => "fp8",
        KvFmt::Mxfp4 { .. } => "mxfp4",
    })
}
