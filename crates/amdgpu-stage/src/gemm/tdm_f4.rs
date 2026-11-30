//! The MXFP4 (block-scaled f4) variant of the TDM-producer GEMM stage template (`gemm::tdm`): A[M][K] x B[N][K]^T with fp4 e2m1 operands (two per byte, low nibble first) and E8M0 scales per 32 K
//! (one byte per row and K block), `v_wmma_scale_f32_32x16x128_f4`.
//!
//! The ring slot of a K tile of 128 elements holds, per workgroup: A (BM rows x 64 bytes), B (BN rows x 64 bytes), the A scales (BM rows x 4 bytes) and the B scales (BN x 4): four tensor loads
//! per stage (the scale tiles are [rows][1 dword] tiles of the [rows][K / 32 bytes] scale arrays). The window reads, per wave, the A fragments (32 rows x 128: two `ds_load_b128` per 16-row half),
//! the B fragments (16 x 128: two `ds_load_b128`), the scale words (one `ds_load_b32` per row) and issues `tm x tn` scaled WMMAs into loop-carried accumulators.
//!
//! Lane layouts (docs/target-gfx1250.md section 3, checked on hardware by `probe_g1250_wmma_f4`): a lane `l` (h = l / 16, m = l % 16) holds, for matrix row m, the dwords
//! `[K 32 h .. +32)` and `[K 64 + 32 h .. +32)` of the row, i.e. bytes `16 h .. +16` and `32 + 16 h .. +16` of the 64-byte row; the A scale of lane `l` is row `l` of the 32-row block (4 bytes: one per
//! 32 K), the B scale (lanes 0..15) row `l`; C / D dword v: row `v % 8 + 8 h + 16 (v / 8)`, column `m`.

use amdgpu_dsl::{ev, DType, FnBuilder, Op, Opnd, ValueId, VarId, WmmaKind, WmmaScale};
use amdgpu_tile::lane::{Role, TileIt};
use amdgpu_tile::shared::{Shared, SlotIdx};

use super::tdm::tdm_group0;
use crate::PipeBody;

/// The shape of the workgroup: `wm x wn` waves, each wave `tm x tn` WMMAs (32 x 16 blocks) per K tile of 128.
#[derive(Clone, Copy, Debug)]
pub struct F4Shape {
    pub wm: i32,
    pub wn: i32,
    pub tm: i32,
    pub tn: i32,
    /// K sub-steps of 128 per ring slot (a slot holds `ks x 128` K elements: A / B rows of `64 ks` bytes, scale rows of `4 ks` bytes)
    pub ks: i32,
    /// relaxed tensor waits: in the steady state each window completes the tile staged in the PREVIOUS window (`wait_tensor(4)`, the four loads of the stage just issued stay in flight), so a
    /// stage has two windows of latency instead of one; the prologue still drains
    pub relax: bool,
    /// the cluster of workgroups (cx x cy, workgroup index x fastest) that share operand tiles: the A tile (and its scales) is multicast to the workgroups of the same cluster row, the B tile to those of the same
    /// column. A multicast is a rendezvous of identical requests, so every workgroup of the row issues the very same slices (per wave) with the same mask; 1 x 1 = no cluster
    pub cx: i32,
    pub cy: i32,
    /// the output is bf16 (round to nearest even, row-major M x N x 2 bytes) instead of f32: half the C bytes (the vendor writes bf16)
    pub bf16: bool,
    /// cluster only: keep the workgroups of the cluster in lockstep, one cluster barrier per K tile (the vendor loop's `s_barrier_signal -3` / wait): the multicast rendezvous then finds its peers
    /// asking at about the same time instead of waiting for the timeout
    pub lock: bool,
    /// cluster lock only: the cluster barrier is SPLIT: every workgroup signals it as soon as all its waves have finished reading the slot (before the last sub-step's WMMAs of a staged window) and waits for it at the
    /// end of the window, after its own tensor wait and the workgroup barrier: the skew between the workgroups is absorbed by the last sub-step instead of stalling the whole workgroup
    pub split: bool,
}

impl F4Shape {
    pub fn bm(&self) -> i32 {
        self.wm * self.tm * 32
    }
    pub fn bn(&self) -> i32 {
        self.wn * self.tn * 16
    }
    pub fn waves(&self) -> i32 {
        self.wm * self.wn
    }
}

/// The overlapped epilogue of a persistent swap kernel (bf16 output): the finished tile's accumulators are packed into `prev` (loop variables of the tile loop, 4 dwords per 16-byte store) and
/// stored from registers by the NEXT tile's K loop, 4 stores per iteration (`window`), the remainder after that loop; `mr` / `n0` are the previous tile's lane row and column base, `hp` is
/// 1 once a previous tile exists.
#[derive(Clone)]
pub struct Ovl {
    /// the previous tile's row pointers, one per block column j: `C + ((mr + 16 j) N + n0) * 2` (the lane's row `mr` and column base `n0` of that tile), so a store is one pointer plus an
    /// immediate offset and no address arithmetic runs in the K loop
    pub ptrs: Vec<VarId>,
    pub hp: VarId,
    pub prev: Vec<VarId>,
    /// the blocks (of `tm * tn`, i-major) whose packed accumulators are carried into the next tile's loop: group g stores blocks 2 g and 2 g + 1, so `groups = kept / 2`; the other
    /// blocks are stored straight at the end of the tile (the VGPR budget holds only a part of a second accumulator set)
    pub groups: i32,
    /// all kept groups in one `if` at iteration 0 (instead of one `if` per iteration)
    pub burst: bool,
}

impl Ovl {
    /// The four 16-byte stores of group `g` of the previous tile's packed accumulators (`tm` x `tn` blocks, block index i * tn + j).
    pub fn store_group(&self, b: &mut FnBuilder, pc: ValueId, tm: i32, g: i32) {
        for q in 0..2 {
            let blk = 2 * g + q;
            // j-major blocks: a group covers 128 contiguous bytes of each of 16 rows (two i, two h) per 4 stores
            let (i, j) = (blk % tm, blk / tm);
            for h in 0..2i32 {
                let p = b.let_(Op::PtrAdd { base: Opnd::Val(pc), byte_off: Opnd::Var(self.ptrs[j as usize]) });
                b.store_f32x4(p, (i * 64 + h * 32) as u32, Opnd::Var(self.prev[(blk * 2 + h) as usize]));
            }
        }
    }
}

pub struct TdmF4Body {
    pub sh: F4Shape,
    /// the rings: A / B tiles (bytes) and the scale tiles
    pub a: Shared,
    pub b: Shared,
    pub sa: Shared,
    pub sb: Shared,
    /// kernarg pointers: A, B, A scales, B scales
    pub pa: ValueId,
    pub pb: ValueId,
    pub psa: ValueId,
    pub psb: ValueId,
    /// byte offsets of this workgroup's first row of A / B (row0 * K / 2) and of the scale arrays (row0 * K / 32)
    pub a_org: ValueId,
    pub b_org: ValueId,
    pub sa_org: ValueId,
    pub sb_org: ValueId,
    /// group 1 of the four tensors
    pub g1a: ValueId,
    /// `hreq`: group 1 of the HALF-ROW load (tile width half the row, the LDS pad widened so the row pitch is unchanged): the A / B tile is loaded by two TDMs of 128 B x rows (the vendor's 128-byte requests) instead of one of 256 B x rows
    pub g1a_h: Option<ValueId>,
    pub g1b_h: Option<ValueId>,
    pub g1b: ValueId,
    pub g1sa: ValueId,
    pub g1sb: ValueId,
    /// per-lane LDS offsets inside a slot's tile: A / B fragment (row (wave's first row + m) * 64 + 16 h) per 16-row group, and the scale rows
    pub abase: ValueId,
    pub bbase: ValueId,
    pub sabase: ValueId,
    pub sbbase: ValueId,
    /// this wave's byte offsets (LDS) of its slice of the A / B / A-scale / B-scale tile when the waves load cooperatively (each wave `rows / waves` rows; the global origins already carry the slice);
    /// zero when every wave loads the whole tile
    pub wl: [ValueId; 4],
    /// the loop-carried accumulators, tm x tn (bound by `bind_state`)
    pub acc: Vec<VarId>,
    /// set once the loop is being emitted (`bind_state`): the prologue's stages complete fully, the steady-state ones as `sh.relax` says
    pub steady: bool,
    /// the condition "this is wave 0 of the workgroup" (wave-uniform): the one wave per workgroup that signals the cluster barrier
    pub leader: ValueId,
    /// the pipeline's ring depth (set by the driver): `slots - 2` stages stay in flight at the end of a relaxed window
    pub depth: u8,
    /// LDS padding bytes after every A / B row of a slot (the TDM's pad: `row_pad / 4` dwords after each `64 ks`-byte row), 0 = none; the
    /// A / B row stride in LDS is `64 ks + row_pad`
    pub row_pad: i32,
    /// wave roles: role A (waves 0, 1) issues only the A and SA loads, role B (waves 2, 3) only B and SB (2 tensor loads per wave per stage instead of 4: the per-operation cost of the tensor
    /// unit, not the bytes, is what the many tiny scale loads cost); `Role::All` issues all four
    pub roles: bool,
    /// the scales in the vendor's preshuffled layout (aiter `shuffle_scale_f4`: [rows / 32][K / 128][32 rows][4 bytes]): a stage's scale
    /// slice is rows / 32 TDM rows of 128 ks contiguous bytes (instead of rows of 4 ks bytes); in LDS [row block][k tile][32][4]
    pub scale_shuf: bool,
    /// timing stamps of the K loop (the shader-cycle counter at four points of every steady iteration, summed per phase into loop variables; the kernel stores the sums): stage issue,
    /// window (fragment reads + WMMA issue), the tensor / LDS wait, the barrier and loop overhead
    pub stamps: bool,
    /// no software pipeline inside the window: the fragments of sub-step s + 1 are read after the WMMAs of s (one fragment set live instead of two: for the kernels that run two
    /// workgroups per CU, whose other workgroup hides the read latency)
    pub nopf: bool,
    /// timing experiment (WRONG results): the fragments of sub-step 0 serve all sub-steps (a quarter of the LDS reads)
    pub hoist: bool,
    /// ingest-only profile (WRONG results): no fragment reads and no WMMAs in the window
    pub nowin: bool,
    /// the in-window software pipeline reads TWO sub-steps ahead (fragments of s + 2 are issued before the WMMAs of s): hides the LDS latency that one sub-step of WMMAs (32 x ~10 cycles) does not
    pub ahead2: bool,
    /// 3-slot cluster lock (prototype): the next stage is issued in the MIDDLE of the window (after the first sub-step's WMMAs), after the cluster barrier wait; the window-end `stage_complete` only waits for the
    /// landed stage (relaxed), meets the workgroup and signals the cluster barrier (no wait): the skew of the 16 workgroups is absorbed by half a window instead of stalling every iteration
    pub defer: bool,
    /// `vrg`: the loop's fragment sets live in fixed VGPR groups (vendor-style windows): the carried / next set (X) A -> group 0, B + scales -> group 1; the in-step set (Y) A -> group 2, B + scales -> group 3 (a set is rewritten a full sub-step after its last reader)
    pub vrg: bool,
    /// vrg partial modes (diagnosis): 1 = only the in-step set Y, 2 = only the carried / next set X and the variables
    pub vrg_mode: u8,
    /// `op1`: ONE tensor operation per wave per stage (the vendor's arrangement): in a role arm the wave with `wsel == 0` loads the WHOLE operand tile, the other wave the WHOLE scale tile
    /// (`tensor_load_by_wave`; with the `tdmsel` lowering token a select of the differing descriptor words and one load, no branch). The four full-tile group-1 descriptors and the per-wave origin
    /// NEGATED offsets (wave slice rows x pitch) that turn a wave's origin into the role's tile origin.
    pub op1: bool,
    /// natural-row-order tiled weights (see `RingOpts::natural`): the fragment half adds 8 rows inside the 16-row group instead of the next group
    pub natural: bool,
    /// `zc`: the first steady edge of the 4-slot loops is PEELED (straight-line, before the loop) and its first 32 WMMAs take C = 0 (the accumulator variable is set to the zero fragment right before each; with the lowering token `zeroc` / AMDC_ZERO_C=1 the WMMA uses the inline-0 form and the zeroing moves die): no per-tile accumulator zeroing. Needs nkv / 4 >= 3
    pub zc: bool,
    /// set while the peeled edge is emitted
    pub zc_first: bool,
    /// `tdmh`: hoist the steady-loop SGPR descriptor calculation (`stage_prep`) ahead of `s_barrier_wait -1` (into the 4-WMMA barrier shadow) and single-clamp `key`
    pub tdm_hoist: bool,
    /// `thv`: the vendor's per-operand TDM cache policy: the activations (ring B in the swapped kernels) and their scales `th 2` (high temporal), the weights (ring A) and theirs `th 5` (regular, non-temporal in the MALL); overrides `th_data` / `th_scale`
    pub thv: bool,
    /// discriminators of the op1 race (diagnosis only): 1 = `wait_tensor(0)` before stage 2 and before stage 3 in the vlite prologue; 2 = 1 + a cluster barrier (-3) pair after each of those waits
    pub disc: u8,
    /// `op1m`: the vendor's wave -> operand mapping: the waves of role A issue the A tile (wave 0) and the B tile (wave 1), the waves of role B the A scales (wave 2) and the B scales (wave 3)
    pub op1m: bool,
    /// mutation test only (`_xmutwait`): the vlite prologue's former constant `wait_tensor(2)` before stage 3
    pub xmut_wait: bool,
    pub wsel: Opnd,
    pub org_off: [ValueId; 4],
    pub g1f: [Option<ValueId>; 4],
    /// `tdmq<N>` (R-TDM-QUIET): the steady window's stage (the TDM issue) goes out after WMMA N of sub-step 0 (a DS-quiet slot) instead of at the window start, next to the fragment burst: -1 = off
    pub tdmq: i32,
    pub pending_q: Option<(amdgpu_dsl::I32, SlotIdx, Role)>,
    /// `jit<L>` (R-DS-SPREAD): the fragments of sub-step 0 of a window are loaded just in time, in the order the WMMAs consume them, L WMMAs ahead (no 40-load burst before WMMA 0): -1 = off
    pub jit0: i32,
    pub pending: Option<(amdgpu_dsl::I32, SlotIdx, Role)>,
    /// per STATIC ring slot, the lane's fragment base addresses (slot base + lane offset) of the A, B, A-scale and B-scale rings, computed once before the loops: the window's `ds_load`s then address
    /// `base + immediate` with no VALU address arithmetic inside the WMMA loop (a VALU -> LDS address dependency costs an `s_wait_alu va_vdst` drain in expert scheduling mode 2)
    pub slot_bases: Vec<[ValueId; 4]>,
    pub slot_bases_y: Vec<[ValueId; 4]>,
    /// drain overlap (carry mode): the previous tile's `dov_stores` tensor stores per wave may still be in flight at the prologue (waited only down to that count), and the first window issues its stage in
    /// the middle after the drain + a workgroup and a cluster barrier (`first_win` = (it == 0, it != 0) of the window being emitted)
    pub dov: bool,
    /// the order of the 32 WMMAs of a sub-step: 0 = i outer, j inner (A reused 7 of 8); 1 = 2 x 2 blocks (each pair of consecutive WMMAs shares A or B); 2 = j outer, i inner (B reused 3 of 4)
    pub wmma_order: u8,
    /// A and B pre-shuffled in 16 x 16-byte tiles (host `BPRESHUF=3`, the vendor's ABpreShuffle layout): memory [row group g][K chunk c][row r][16 bytes], a stage slice = ONE contiguous run per group
    /// (4096 bytes for 512 K): long tensor rows, and the fragment loads (lane m reads the 16 bytes of row m of a chunk) are bank-conflict free with NO row padding
    pub pre3: bool,
    /// `pre3` for the B ring too (false with `b_rowmajor`: only the A ring is in 16 x 16-byte tiles)
    pub pre3b: bool,
    /// cache-policy `th` of the operand loads and of the scale loads (0 = default; the vendor kernel uses 2 and 5 on its two kinds of loads)
    pub th_data: u8,
    /// ROW1 scale packing (`matrix_b_scale:MATRIX_SCALE_ROW1`): ONE B-scale VGPR per PAIR of B fragments (lanes 0 .. 15 = the scales of fragment 2 p, lanes 16 .. 31 those of fragment 2 p + 1): half the B-scale loads and registers;
    /// needs the lane base of the B-scale ring to include the lane group (g x 16 rows) and no preshuffled scales
    pub row1: bool,
    /// timing-only bound: no scale tiles are loaded or read (every scale operand is a constant register): wrong results, measures the LDS / L2 cost of the scales
    pub noscale: bool,
    /// cross-stage fragment pipeline (ks 1, lock cluster kernels): the fragments of window t + 1 are read while the WMMAs of window t run, and the stage barrier of window t + 1 is taken at the START of window t
    /// (after the relaxed landing wait), so the fragment pipeline does not restart at the stage boundary; the fragments are loop-carried (`xvars`: A, A scales, B, B scales)
    pub xpipe: bool,
    /// the multi-stage carry (`slots - 1` stages of the next tile in flight at the back edge): see `Pipeline::carry` + `pair`
    pub rcarry: bool,
    /// timing-only ablation of `xpipe`: the next window's fragments are loaded but not carried (wrong results): measures the window without the copies
    pub xnocopy: bool,
    /// timing-only ablations of the xpipe window (wrong results): xnowmma = no WMMAs, xnoload = the next set is the current one (no fragment loads)
    pub xnowmma: bool,
    pub xnoload: bool,
    /// `xpipe` with two static fragment sets (`Pipeline::pair`): set 0 = the loop variables, set 1 = values handed from the even window to the odd one: no copies
    pub xpair: bool,
    pub xpar: u8,
    pub xnext: Vec<Opnd>,
    pub xvars: Vec<VarId>,
    /// TIMING-ONLY experiment (wrong results): the fragments of sub-step 0 of the next window are read at the END of this window (from the same slot: stale data, identical LDS traffic) and carried in `xvars` across
    /// the barrier, so the next window's first WMMAs do not wait for loads issued after the barrier (bounds what removing the window-start bubble can give)
    pub xbub: bool,
    /// the vendor-pattern fragment schedule: the 40 loads of sub-step s + 1 are issued BETWEEN the WMMAs of sub-step s (20 spread over the first 8 WMMAs, 20 over WMMAs 16 .. 23) instead of as one burst before them
    pub spread: bool,
    /// `spread` with the load order of the WAR rule (backend): a next-set load overwrites the registers of the set read one sub-step ago; a ds_load whose destination was read by WMMA k needs no `s_wait_alu`
    /// once WMMA k + 8 has issued (a scaled WMMA is two VA_VDST increments, the counter saturates at 15): items are sorted by the position of their destination's last reader (i-major WMMA order)
    pub spread_ord: bool,
    /// `vloop`: the vendor-shaped loop (see `vloop`); the fragments of the next step are loop-carried (`xvars`)
    pub vloop: bool,
    /// `vipf`: instruction prefetch of the once-per-tile code (the special / last edge and the epilogue are fetched cold every tile otherwise)
    pub vipf: bool,
    /// `vnocarry2`: the vendor-style tile boundary of the carry-less persistent vloop: the last edge issues no dummy stage, the epilogue's stores are not waited for, the next tile refills stages 0 / 1 at once, stage 2 after the half-0 store retired, stage 3 after the half-1 store retired (counted waits)
    pub vnocarry2: bool,
    /// `sp3`: THREE fragment sets live in the spread window: the loads of sub-step s + 2 are issued during sub-step s (s = 0: sub-steps 1 and 2), and the loads that reuse a set's registers start only after >= 8 WMMAs have aged its last reader (a scaled WMMA is two VA_VDST increments, the counter saturates at 15): no `s_wait_alu` WAR waits
    pub sp3: bool,
    /// `vfour`: the persistent vloop with ALL FOUR ring stages carried across tiles (the staging is outside the ring: `_vchunk`): the last edge issues the next tile's stages 0 .. 3 (its steps 0 .. 3), no special edge
    pub vfour: bool,
    /// `vburst`: no loop-carried fragment set: every back edge loads its first set at its top (the last step skips the next-stage loads): no register copies at the back edge
    pub vburst: bool,
    /// `skew`: the B-role waves load the B fragments (and SB) BEFORE the A fragments in every sub-step (the A-role waves A first): the two LDS pipes (waves 0 / 2 and 1 / 3) do not read the same segment in the same phase
    pub skew: bool,
    /// `scw` (with `sp3`): the scale dwords of ALL sub-steps of the window are loaded at the window start (the burst), each sub-step into its own registers (4 sets of 8 VGPRs): no scale reload ever lands behind the last reader of the same register (the four scale WARs of the six per window)
    pub scw: bool,
    /// `scf`: the scale loads (SA, SB: 4 + 4 dwords) come FIRST in a sub-step's item order (they were last: issued right behind the last WMMA that reads the previous scale registers, 1 - 6 WMMAs: four of the six remaining WAR waits)
    pub scf: bool,
    /// `ablL` (ENERGY ACCOUNTING ONLY, wrong results): no in-window fragment loads: every sub-step re-reads the first set
    pub abl_l: bool,
    /// the role of the arm being generated (set by the stage calls; read by the window's item order)
    pub role_b: bool,
    /// `vlite`: the carry of two stages WITHOUT a special edge: the last edge issues the next tile's stages 0 and 1 in its steps 0 and 1, the next tile issues stage 2 after `tensorcnt 1` (the half-0 store retired) and stage 3 after `tensorcnt 2` (half 1 retired) straight before its loop
    pub vlite: bool,
    /// wide scale loads: ONE `ds_load_b128` per scale row block at the start of the window returns the scales of all four sub-steps (16 bytes per row = K / 32 for 512 K): 8 - 12 LDS instructions per window instead of 48
    pub wsc: bool,
    /// K rotation (cluster kernels): the tile's K slices are visited from a per-cluster start (physical K offset = (logical + rot) mod K): the clusters of a row / column no longer request the same A / B slice at the same time
    /// (L2 tag stalls of the lockstep requests); (rot in K elements, K) of the workgroup, constant over its tiles and equal in a whole cluster
    pub krot: Option<(ValueId, ValueId)>,
    pub th_scale: u8,
    pub dov_stores: i32,
    pub first_win: Option<(ValueId, ValueId)>,
    /// the overlapped epilogue (see `Ovl`)
    pub ovl: Option<Ovl>,
    /// the C pointer (kernarg) for the overlapped stores
    pub pc_c: ValueId,
    /// row permutation of the A operand (the swap mode's epilogue): the 32 operand rows of a block are the B-matrix rows with bits 3 and 4 of the row index exchanged, so that a lane's
    /// accumulator holds 16 CONTIGUOUS columns of C (v = 0 .. 7: n .. n + 7, v = 8 .. 15: n + 8 .. n + 15, the lane group g adding 16 g)
    pub perm: bool,
    /// the phase sums (stage issue, window, wait, barrier) and the last wait-done stamp: loop variables, bound with the accumulators
    pub stamp_vars: Vec<VarId>,
    /// the stamps of the iteration being emitted: stage end, window end
    pub st_t1: Option<ValueId>,
    pub st_t2: Option<ValueId>,
    /// carry mode (a persistent tile loop whose next tile's first stage is issued in this tile's last window): `first_tile` = the wave-uniform "this is the loop's first tile" condition (only
    /// then the prologue stages tile 0), `next_orgs` = the next tile's (a_org, b_org, sa_org, sb_org)
    pub carry: bool,
    pub first_tile: Option<ValueId>,
    pub next_orgs: Option<[ValueId; 4]>,
    /// carry mode: "a next tile exists" (wave-uniform); without it the last tile issues no stage
    pub next_live: Option<ValueId>,
}

impl TdmF4Body {
    /// tensor operations a wave issues per stage: 1 with `op1` (the role's wave 0 the operand tile, wave 1 the scale tile), else 2 (operand + scale) in the role split, 4 without roles
    pub fn ops_per_stage(&self) -> u8 {
        if self.op1 && self.roles && !self.noscale { 1 } else if self.roles { 2 } else { 4 }
    }

    fn lock_stamp(&mut self, b: &mut FnBuilder) {
        if self.stamps && self.steady {
            if let Some(t2) = self.st_t2.take() {
                let t3 = cyc(b);
                let d = b.bind_i32(ev(t3) - ev(t2));
                add_to(b, self.stamp_vars[2], d);
                b.set_var(self.stamp_vars[4], Opnd::Val(t3));
            }
        }
    }
}

fn cyc(b: &mut FnBuilder) -> ValueId {
    let c = b.shader_cycles();
    b.let_(Op::PtrLo(Opnd::Val(c)))
}

fn add_to(b: &mut FnBuilder, var: VarId, delta: ValueId) {
    let n = b.bind_i32(amdgpu_dsl::varx(var) + ev(delta));
    b.set_var(var, Opnd::Val(n));
}

impl TdmF4Body {
    fn stage_prep(
        &mut self,
        b: &mut FnBuilder,
        role: Role,
        key0: &amdgpu_dsl::I32,
        slot: &SlotIdx,
        ptile: [Option<ValueId>; 4],
    ) -> (Option<ValueId>, Option<ValueId>, Option<ValueId>, Option<ValueId>, Option<ValueId>, Option<ValueId>) {
        let (do_a, do_b) = match (self.roles, role) {
            (true, Role::A) => (true, false),
            (true, Role::B) => (false, true),
            _ => (true, true),
        };
        let key_v = if let Some((r, kk)) = self.krot {
            let kv = b.bind_i32(key0.clone());
            let s = b.add_i32(Opnd::Val(kv), Opnd::Val(r));
            let c = b.bind_cond(ev(s).lt(ev(kk)));
            let negk = b.let_(Op::MulI32(Opnd::Val(kk), Opnd::I32(-1)));
            let d = b.add_i32(Opnd::Val(s), Opnd::Val(negk));
            let w = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::Val(s), b: Opnd::Val(d) });
            b.assume_trusted(w, amdgpu_dsl::Ext::c(0), amdgpu_dsl::Ext::ka(40) - amdgpu_dsl::Ext::c(512), "rotated K offset: (key + rot) mod K with key <= K - 512 a multiple of 512 and rot = cid (K / 2048) 512 < K a multiple of 512 (cid <= 3): the sum is < 2 K, one conditional subtraction leaves a multiple of 512 in [0, K - 512]");
            w
        } else {
            b.bind_i32(key0.clone())
        };
        let ks = if self.scale_shuf { key_v } else { b.bind_i32(ev(key_v).lshr(5)) };
        let kb_a = if do_a {
            Some(if self.pre3 { b.let_(Op::ShlI32(Opnd::Val(key_v), Opnd::I32(3))) } else { b.bind_i32(ev(key_v).lshr(1)) })
        } else {
            None
        };
        let kb_b = if do_b {
            Some(if self.pre3 && self.pre3b {
                kb_a.unwrap_or_else(|| b.let_(Op::ShlI32(Opnd::Val(key_v), Opnd::I32(3))))
            } else {
                b.bind_i32(ev(key_v).lshr(1))
            })
        } else {
            None
        };
        let (ra, rb, rsa, rsb) = (self.a.at(slot), self.b.at(slot), self.sa.at(slot), self.sb.at(slot));
        let vl_static = self.vloop;
        let lds = |b: &mut FnBuilder, r: &amdgpu_tile::shared::SlotRef<'_>| {
            if let (true, Opnd::I32(c), true) = (vl_static, r.idx.slot, r.sh.slots > 1) {
                Opnd::Val(b.bind_i32(amdgpu_dsl::I32::c(c * r.sh.slot_stride as i32 + r.sh.base as i32)))
            } else {
                Opnd::Val(b.bind_i32(r.base()))
            }
        };
        let wl = self.wl;
        let g0a = if let Some(ka) = kb_a {
            let (base, off) = match ptile[0] {
                Some(p) => (p, ka),
                None => (self.pa, b.add_i32(self.a_org, ka)),
            };
            let la = lds(b, &ra);
            let la = Opnd::Val(b.add_i32(la, wl[0]));
            Some(tdm_group0(b, base, off, la))
        } else {
            None
        };
        let g0b = if let Some(kb) = kb_b {
            let (base, off) = match ptile[1] {
                Some(p) => (p, kb),
                None => (self.pb, b.add_i32(self.b_org, kb)),
            };
            let lb = lds(b, &rb);
            let lb = Opnd::Val(b.add_i32(lb, wl[1]));
            Some(tdm_group0(b, base, off, lb))
        } else {
            None
        };
        let g0sa = if do_a && !self.noscale {
            let (base, off) = match ptile[2] {
                Some(p) => (p, ks),
                None => (self.psa, b.add_i32(self.sa_org, ks)),
            };
            let lsa = lds(b, &rsa);
            let lsa = Opnd::Val(b.add_i32(lsa, wl[2]));
            Some(tdm_group0(b, base, off, lsa))
        } else {
            None
        };
        let g0sb = if do_b && !self.noscale {
            let (base, off) = match ptile[3] {
                Some(p) => (p, ks),
                None => (self.psb, b.add_i32(self.sb_org, ks)),
            };
            let lsb = lds(b, &rsb);
            let lsb = Opnd::Val(b.add_i32(lsb, wl[3]));
            Some(tdm_group0(b, base, off, lsb))
        } else {
            None
        };
        let half_bytes = (64 * self.sh.ks) as i32 / 2;
        let g0a_h = if let (Some(ka), Some(_)) = (kb_a, self.g1a_h) {
            let oa = b.add_i32(self.a_org, ka);
            let oa2 = b.add_i32(oa, Opnd::I32(half_bytes));
            let la = lds(b, &ra);
            let la = Opnd::Val(b.add_i32(la, wl[0]));
            let la2 = Opnd::Val(b.add_i32(la, Opnd::I32(half_bytes)));
            Some(tdm_group0(b, self.pa, oa2, la2))
        } else {
            None
        };
        let g0b_h = if let (Some(kb), Some(_)) = (kb_b, self.g1b_h) {
            let ob = b.add_i32(self.b_org, kb);
            let ob2 = b.add_i32(ob, Opnd::I32(half_bytes));
            let lb = lds(b, &rb);
            let lb = Opnd::Val(b.add_i32(lb, wl[1]));
            let lb2 = Opnd::Val(b.add_i32(lb, Opnd::I32(half_bytes)));
            Some(tdm_group0(b, self.pb, ob2, lb2))
        } else {
            None
        };
        (g0a, g0b, g0sa, g0sb, g0a_h, g0b_h)
    }

    fn stage_fire(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx, prep: (Option<ValueId>, Option<ValueId>, Option<ValueId>, Option<ValueId>, Option<ValueId>, Option<ValueId>)) {
        let (do_a, do_b) = match (self.roles, role) {
            (true, Role::A) => (true, false),
            (true, Role::B) => (false, true),
            _ => (true, true),
        };
        let (g0a, g0b, g0sa, g0sb, g0a_h, g0b_h) = prep;
        let (ra, rb, rsa, rsb) = (self.a.at(slot), self.b.at(slot), self.sa.at(slot), self.sb.at(slot));
        let mut cp = amdgpu_dsl::TdmCpol::default();
        cp.th = self.th_data;
        let mut cps = amdgpu_dsl::TdmCpol::default();
        cps.th = self.th_scale;
        let (mut cpa, mut cpb, mut cpsa, mut cpsb) = (cp, cp, cps, cps);
        if self.thv {
            cpa.th = 5;
            cpsa.th = 5;
            cpb.th = 2;
            cpsb.th = 2;
        }
        let (g1a, g1b, g1sa, g1sb) = (self.g1a, self.g1b, self.g1sa, self.g1sb);
        if do_a {
            ra.write(b, |b| {
                if let Some(h) = self.g1a_h {
                    b.tensor_load_to_lds(Opnd::Val(g0a.expect("descriptor")), Opnd::Val(h), None, cpa);
                    b.tensor_load_to_lds(Opnd::Val(g0a_h.expect("half descriptor")), Opnd::Val(h), None, cpa);
                } else {
                    b.tensor_load_to_lds(Opnd::Val(g0a.expect("descriptor")), Opnd::Val(g1a), None, cpa);
                }
            });
        }
        if do_b {
            rb.write(b, |b| {
                if let Some(h) = self.g1b_h {
                    b.tensor_load_to_lds(Opnd::Val(g0b.expect("descriptor")), Opnd::Val(h), None, cpb);
                    b.tensor_load_to_lds(Opnd::Val(g0b_h.expect("half descriptor")), Opnd::Val(h), None, cpb);
                } else {
                    b.tensor_load_to_lds(Opnd::Val(g0b.expect("descriptor")), Opnd::Val(g1b), None, cpb);
                }
            });
        }
        if do_a && !self.noscale {
            rsa.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0sa.expect("descriptor")), Opnd::Val(g1sa), None, cpsa));
        }
        if do_b && !self.noscale {
            rsb.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0sb.expect("descriptor")), Opnd::Val(g1sb), None, cpsb));
        }
    }

    fn stage_impl(&mut self, b: &mut FnBuilder, role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        let stamp_t0 = if self.stamps && self.steady { Some(cyc(b)) } else { None };
        if let Some(t0) = stamp_t0 {
            // the barrier and loop overhead of the previous iteration: from its wait-done stamp to this stage's start
            let d = b.bind_i32(ev(t0) - amdgpu_dsl::varx(self.stamp_vars[4]));
            add_to(b, self.stamp_vars[3], d);
        }
        let (do_a, do_b) = match (self.roles, role) {
            (true, Role::A) => (true, false),
            (true, Role::B) => (false, true),
            _ => (true, true),
        };
        let op1_active = self.op1 && self.roles && !self.noscale && self.g1f.iter().all(|g| g.is_some());
        let key0 = &(if let Some((r, kk)) = self.krot {
            let kv = b.bind_i32(key0.clone());
            let s = b.add_i32(Opnd::Val(kv), Opnd::Val(r));
            let c = b.bind_cond(ev(s).lt(ev(kk)));
            let negk = b.let_(Op::MulI32(Opnd::Val(kk), Opnd::I32(-1)));
            let d = b.add_i32(Opnd::Val(s), Opnd::Val(negk));
            let w = b.let_(Op::Select { ty: DType::I32, cond: Opnd::Val(c), a: Opnd::Val(s), b: Opnd::Val(d) });
            b.assume_trusted(w, amdgpu_dsl::Ext::c(0), amdgpu_dsl::Ext::ka(40) - amdgpu_dsl::Ext::c(512), "rotated K offset: (key + rot) mod K with key <= K - 512 a multiple of 512 and rot = cid (K / 2048) 512 < K a multiple of 512 (cid <= 3): the sum is < 2 K, one conditional subtraction leaves a multiple of 512 in [0, K - 512]");
            ev(w)
        } else {
            key0.clone()
        });
        // `key0`: the K element offset of the tile (tile_rows = 128: tile << 7); bytes of an fp4 row: / 2; of a scale row: / 32
        let kb = b.bind_i32(key0.clone().lshr(1));
        // the scales' K byte offset: K / 32 bytes per row, or (preshuffled) K / 128 tiles of 128 bytes = K bytes
        let ks = if self.scale_shuf { b.bind_i32(key0.clone()) } else { b.bind_i32(key0.clone().lshr(5)) };
        let kb_a = if self.pre3 { b.let_(Op::ShlI32(Opnd::Val(kb), Opnd::I32(4))) } else { kb };
        let kb_b = if self.pre3 && self.pre3b { kb_a } else { kb };
        // only the descriptors this role issues (the other role's four scalar descriptor builds were dead code that the scalar pipeline kept)
        let (ra, rb, rsa, rsb) = (self.a.at(slot), self.b.at(slot), self.sa.at(slot), self.sb.at(slot));
        // a static slot (the vloop): the slot's byte address is a constant (the generic `base()` binds `slot * stride` at run time: a `s_mov` + `s_mul` + `s_add` per descriptor)
        let vl_static = self.vloop;
        let lds = |b: &mut FnBuilder, r: &amdgpu_tile::shared::SlotRef<'_>| {
            if let (true, Opnd::I32(c), true) = (vl_static, r.idx.slot, r.sh.slots > 1) {
                Opnd::Val(b.bind_i32(amdgpu_dsl::I32::c(c * r.sh.slot_stride as i32 + r.sh.base as i32)))
            } else {
                Opnd::Val(b.bind_i32(r.base()))
            }
        };
        let wl = self.wl;
        if op1_active {
            // one tensor operation per wave: the wave of the role with `wsel == 0` the operand tile, the other the scale tile; whole tiles (the wave's origin minus its slice offset)
            assert!(self.th_data == self.th_scale, "op1: one cache policy per stage");
            let mut cp1 = amdgpu_dsl::TdmCpol::default();
            cp1.th = self.th_data;
            let (r_t, r_s, p_t, p_s, o_t, o_s, k_t, k_s, i_t, i_s) = if self.op1m {
                if do_a {
                    (&ra, &rb, self.pa, self.pb, self.a_org, self.b_org, kb_a, kb_b, 0usize, 1usize)
                } else {
                    (&rsa, &rsb, self.psa, self.psb, self.sa_org, self.sb_org, ks, ks, 2usize, 3usize)
                }
            } else if do_a {
                (&ra, &rsa, self.pa, self.psa, self.a_org, self.sa_org, kb_a, ks, 0usize, 2usize)
            } else {
                (&rb, &rsb, self.pb, self.psb, self.b_org, self.sb_org, kb_b, ks, 1usize, 3usize)
            };
            let ot = b.add_i32(o_t, k_t);
            let lt = lds(b, r_t);
            let g0t = tdm_group0(b, p_t, ot, lt);
            let os = b.add_i32(o_s, k_s);
            let ls = lds(b, r_s);
            let g0s = tdm_group0(b, p_s, os, ls);
            let arms = [
                amdgpu_dsl::TdmArm { tile: r_t.sh.name.clone(), slot: r_t.idx.slot, version: r_t.idx.gen, g0: Opnd::Val(g0t), g1: Opnd::Val(self.g1f[i_t].expect("g1")) },
                amdgpu_dsl::TdmArm { tile: r_s.sh.name.clone(), slot: r_s.idx.slot, version: r_s.idx.gen, g0: Opnd::Val(g0s), g1: Opnd::Val(self.g1f[i_s].expect("g1")) },
            ];
            b.tensor_load_by_wave(self.wsel, &arms, cp1);
            if let Some(t0) = stamp_t0 {
                let t1 = cyc(b);
                let d = b.bind_i32(ev(t1) - ev(t0));
                add_to(b, self.stamp_vars[0], d);
            }
            return;
        }
        let g0a = if do_a {
            let oa = b.add_i32(self.a_org, kb_a);
            let la = lds(b, &ra);
            let la = Opnd::Val(b.add_i32(la, wl[0]));
            Some(tdm_group0(b, self.pa, oa, la))
        } else {
            None
        };
        let g0b = if do_b {
            let ob = b.add_i32(self.b_org, kb_b);
            let lb = lds(b, &rb);
            let lb = Opnd::Val(b.add_i32(lb, wl[1]));
            Some(tdm_group0(b, self.pb, ob, lb))
        } else {
            None
        };
        let g0sa = if do_a && !self.noscale {
            let osa = b.add_i32(self.sa_org, ks);
            let lsa = lds(b, &rsa);
            let lsa = Opnd::Val(b.add_i32(lsa, wl[2]));
            Some(tdm_group0(b, self.psa, osa, lsa))
        } else {
            None
        };
        let g0sb = if do_b && !self.noscale {
            let osb = b.add_i32(self.sb_org, ks);
            let lsb = lds(b, &rsb);
            let lsb = Opnd::Val(b.add_i32(lsb, wl[3]));
            Some(tdm_group0(b, self.psb, osb, lsb))
        } else {
            None
        };
        let mut cp = amdgpu_dsl::TdmCpol::default();
        cp.th = self.th_data;
        let mut cps = amdgpu_dsl::TdmCpol::default();
        cps.th = self.th_scale;
        let (mut cpa, mut cpb, mut cpsa, mut cpsb) = (cp, cp, cps, cps);
        if self.thv {
            cpa.th = 5;
            cpsa.th = 5;
            cpb.th = 2;
            cpsb.th = 2;
        }
        let (g1a, g1b, g1sa, g1sb) = (self.g1a, self.g1b, self.g1sa, self.g1sb);
        // half-row requests: the second TDM reads the second half of every row (global origin + half a row, LDS address + half a row)
        let half_bytes = (64 * self.sh.ks) as i32 / 2;
        let g0a_h = if do_a && self.g1a_h.is_some() {
            let oa = b.add_i32(self.a_org, kb_a);
            let oa2 = b.add_i32(oa, Opnd::I32(half_bytes));
            let la = lds(b, &ra);
            let la = Opnd::Val(b.add_i32(la, wl[0]));
            let la2 = Opnd::Val(b.add_i32(la, Opnd::I32(half_bytes)));
            Some(tdm_group0(b, self.pa, oa2, la2))
        } else {
            None
        };
        let g0b_h = if do_b && self.g1b_h.is_some() {
            let ob = b.add_i32(self.b_org, kb_b);
            let ob2 = b.add_i32(ob, Opnd::I32(half_bytes));
            let lb = lds(b, &rb);
            let lb = Opnd::Val(b.add_i32(lb, wl[1]));
            let lb2 = Opnd::Val(b.add_i32(lb, Opnd::I32(half_bytes)));
            Some(tdm_group0(b, self.pb, ob2, lb2))
        } else {
            None
        };
        if do_a {
            ra.write(b, |b| {
                if let Some(h) = self.g1a_h {
                    b.tensor_load_to_lds(Opnd::Val(g0a.expect("descriptor")), Opnd::Val(h), None, cpa);
                    b.tensor_load_to_lds(Opnd::Val(g0a_h.expect("half descriptor")), Opnd::Val(h), None, cpa);
                } else {
                    b.tensor_load_to_lds(Opnd::Val(g0a.expect("descriptor")), Opnd::Val(g1a), None, cpa);
                }
            });
        }
        if do_b {
            rb.write(b, |b| {
                if let Some(h) = self.g1b_h {
                    b.tensor_load_to_lds(Opnd::Val(g0b.expect("descriptor")), Opnd::Val(h), None, cpb);
                    b.tensor_load_to_lds(Opnd::Val(g0b_h.expect("half descriptor")), Opnd::Val(h), None, cpb);
                } else {
                    b.tensor_load_to_lds(Opnd::Val(g0b.expect("descriptor")), Opnd::Val(g1b), None, cpb);
                }
            });
        }
        if do_a && !self.noscale {
            rsa.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0sa.expect("descriptor")), Opnd::Val(g1sa), None, cpsa));
        }
        if do_b && !self.noscale {
            rsb.write(b, |b| b.tensor_load_to_lds(Opnd::Val(g0sb.expect("descriptor")), Opnd::Val(g1sb), None, cpsb));
        }
        if let Some(t0) = stamp_t0 {
            let t1 = cyc(b);
            let d = b.bind_i32(ev(t1) - ev(t0));
            add_to(b, self.stamp_vars[0], d);
            self.st_t1 = Some(t1);
        }
    }
}

impl TdmF4Body {
    /// The vendor-shaped K loop (non-persistent 4 x 4 cluster, ks 2, a 4-slot ring unrolled by 4): ONE continuous software-pipelined fragment stream across the 256-K stages, the synchronisation in the middle of
    /// every 64-WMMA step (`s_wait_tensorcnt`: two stages still in flight, workgroup barrier split around 4 WMMAs, the step's stage issue right after it), the next stage's first fragments loaded after it, one
    /// cluster barrier (pacing) per back edge. Slot reuse is per workgroup: the multicast load of stage k + 4 into slot k % 4 is requested by a workgroup only after ITS OWN barrier that follows its reads of stage k
    /// (a multicast rendezvous writes a workgroup's LDS only once that workgroup has requested it). The stream carries two static fragment sets (`xvars` = the next step's sub-step 0 set).
    pub fn vloop(&mut self, b: &mut FnBuilder, role: Role, nkv: ValueId, nkv_bound: amdgpu_dsl::Ext) {
        use amdgpu_dsl::varx;
        let sh = self.sh;
        assert!(sh.ks == 2 && self.roles && sh.cx * sh.cy > 1 && sh.lock && !self.noscale, "vloop: ks 2, a 4-slot ring, roles, a lock cluster, scales");
        let (arow, brow) = (64 * sh.ks + self.row_pad, 64 * sh.ks + self.row_pad);
        let srow_bytes = 4 * sh.ks;
        let (perm_c, scale_shuf_c, pre3_c, row1_c) = (self.perm, self.scale_shuf, self.pre3, self.row1);
        let nat_c = self.natural;
        let pre3b_c = self.pre3 && self.pre3b;
        let (abase, bbase, sabase, sbbase) = (self.abase, self.bbase, self.sabase, self.sbbase);
        let (a_s, b_s, sa_s, sb_s) = (self.a.clone(), self.b.clone(), self.sa.clone(), self.sb.clone());
        let slot_bases = self.slot_bases.clone();
        let slot_bases_y = self.slot_bases_y.clone();
        let leader = self.leader;
        let (tm, tn) = (sh.tm, sh.tn);
        #[derive(Clone, Copy)]
        enum It {
            A(i32, i32, i32),
            Sa(i32),
            B(i32, i32),
            Sb(i32),
        }
        struct Pend {
            pa: Vec<Vec<Opnd>>,
            psa: Vec<Opnd>,
            pb: Vec<Vec<Opnd>>,
            psb: Vec<Opnd>,
        }
        struct Frag {
            fa: Vec<Opnd>,
            sa: Vec<Opnd>,
            fb: Vec<Opnd>,
            sb: Vec<Opnd>,
        }
        let new_pend = || Pend { pa: vec![Vec::new(); tm as usize], psa: Vec::new(), pb: vec![Vec::new(); tn as usize], psb: Vec::new() };
        let items: Vec<It> = {
            let mut v = Vec::new();
            for i in 0..tm {
                for half in 0..2 {
                    for piece in 0..2 {
                        v.push(It::A(i, half, piece));
                    }
                }
            }
            for i in 0..tm {
                v.push(It::Sa(i));
            }
            for j in 0..tn {
                for piece in 0..2 {
                    v.push(It::B(j, piece));
                }
            }
            for p in 0..(if row1_c { tn / 2 } else { tn }) {
                v.push(It::Sb(p));
            }
            v
        };
        let emit_item = |b: &mut FnBuilder, slot: &SlotIdx, s: i32, it: It, pd: &mut Pend| {
            let sbs: Option<[ValueId; 4]> = match slot.slot {
                Opnd::I32(k) if s == 1 && (k as usize) < slot_bases_y.len() => Some(slot_bases_y[k as usize]),
                Opnd::I32(k) if (k as usize) < slot_bases.len() => Some(slot_bases[k as usize]),
                _ => None,
            };
            let (ra, rb, rsa, rsb) = (a_s.at(slot), b_s.at(slot), sa_s.at(slot), sb_s.at(slot));
            match it {
                It::A(i, half, piece) => ra.read(b, |b| {
                    let addr = b.bind_i32((match sbs { Some(v) => ev(v[0]), None => ra.base() + ev(abase) }) + (if pre3_c { (i * 2 + half) * (1024 * sh.ks) + s * 1024 + piece * 512 } else { (i * 32 + half * if perm_c { 8 } else { 16 }) * arow + s * 64 + piece * 32 }));
                    pd.pa[i as usize].push(Opnd::Val(b.load_lds_b128(addr)));
                }),
                It::Sa(i) => rsa.read(b, |b| {
                    let st = if scale_shuf_c { 128 * s } else { 4 * s };
                    let addr = b.bind_i32((match sbs { Some(v) => ev(v[2]), None => rsa.base() + ev(sabase) }) + i * 32 * srow_bytes + st);
                    pd.psa.push(Opnd::Val(b.load_lds_b32(addr)));
                }),
                It::B(j, piece) => rb.read(b, |b| {
                    let addr = b.bind_i32((match sbs { Some(v) => ev(v[1]), None => rb.base() + ev(bbase) }) + (if pre3b_c { j * (1024 * sh.ks) + s * 1024 + piece * 512 } else { j * 16 * brow + s * 64 + piece * 32 }));
                    pd.pb[j as usize].push(Opnd::Val(b.load_lds_b128(addr)));
                }),
                It::Sb(p) => rsb.read(b, |b| {
                    let st = if scale_shuf_c { 128 * s } else { 4 * s };
                    let jt = if row1_c { p * 32 * srow_bytes } else if scale_shuf_c { (p / 2) * 32 * srow_bytes + (p % 2) * 64 } else { p * 16 * srow_bytes };
                    let addr = b.bind_i32((match sbs { Some(v) => ev(v[3]), None => rsb.base() + ev(sbbase) }) + jt + st);
                    pd.psb.push(Opnd::Val(b.load_lds_b32(addr)));
                }),
            }
        };
        let finish = |b: &mut FnBuilder, pd: Pend| -> Frag {
            let fa = pd.pa.iter().map(|p| Opnd::Val(b.frag_cat(p))).collect();
            let fb = pd.pb.iter().map(|p| Opnd::Val(b.frag_cat(p))).collect();
            Frag { fa, sa: pd.psa, fb, sb: pd.psb }
        };
        let nitems = items.len();
        let vl = self.vlite && self.carry && self.first_tile.is_some();
        let persist = self.carry && self.first_tile.is_some() && !self.vfour && !vl;
        let v4 = self.vfour && self.carry && self.first_tile.is_some();
        if self.vipf && persist {
            // the code of the tile that follows this point (the prologue, the special first edge): 16 KiB ahead of the program counter
            let pc = b.get_pc();
            for k in 0..4u32 {
                b.prefetch_inst_len(pc, k * 4096, Opnd::I32(0), 31);
            }
        }
        b.assume_trusted(nkv, amdgpu_dsl::Ext::c(if persist || self.zc { 12 } else if self.vnocarry2 || v4 || vl { 8 } else { 4 }), nkv_bound.clone(), "vloop launch contract: K a multiple of 1024 and at least 1024 (persistent / zc: at least 3072, the first and the last edge are peeled): nkv = K / 256 is a multiple of 4, >= 4 (12)");
        let ks_stage = 128 * sh.ks;
        // ---- prologue. Non-persistent: the four stages of the ring (stages 0 .. 3 into slots 0 .. 3). Persistent (carry): the first tile issues its stages 0 .. 3 (two top-level markers `if`: stages 0 + 2, 1 + 3), a later tile finds stages 0 and 1
        // carried (issued in steps 0 and 1 of the previous tile's last edge) and, behind them in the tensor queue, the previous tile's two bf16 store halves; either way `wait_tensor(2)` leaves two tensor operations of the wave in flight
        // (stage 3 of the first tile / the half-0 and half-1 stores of a later tile) and stages 0 and 1 have landed
        let v2 = self.vnocarry2;
        if vl {
            // two carried stages (0, 1: the last edge of the previous tile issued them behind its steps 0 / 1), then, behind them in the queue, the previous tile's two stores: [s0, s1, h0, h1]
            let first = self.first_tile.expect("first tile");
            for s_a in 0..2i32 {
                b.begin_if(Opnd::Val(first));
                self.stage_impl(b, role, &amdgpu_dsl::I32::c(s_a * ks_stage), &SlotIdx::new(Opnd::I32(s_a), Opnd::I32(0)));
                b.end_if();
            }
            // `tensorcnt 1` retires everything but the last store (the carried stages and the half-0 store: its slot 2 is free): stage 2; `tensorcnt 2` then retires the half-1 store: stage 3
            // (a workgroup barrier after each retirement publishes it to the other waves before the slot is rewritten: the tile protocol)
            b.wait_tensor(if self.disc >= 1 { 0 } else { 1 });
            b.barrier();
            if self.disc >= 2 {
                b.begin_if(Opnd::Val(leader));
                b.barrier_signal(-3);
                b.end_if();
                b.barrier_wait(-3);
            }
            self.stage_impl(b, role, &amdgpu_dsl::I32::c(2 * ks_stage), &SlotIdx::new(Opnd::I32(2), Opnd::I32(0)));
            // (the queue is [h1, stage 2]: retiring h1 leaves the stage's own operations - `ops_per_stage`, 1 with op1 / op1m - in flight)
            b.wait_tensor(if self.disc >= 1 { 0 } else if self.xmut_wait { 2 } else { self.ops_per_stage() });   // (`xmut_wait`: the former constant 2, mutation test only)
            b.barrier();
            if self.disc >= 2 {
                b.begin_if(Opnd::Val(leader));
                b.barrier_signal(-3);
                b.end_if();
                b.barrier_wait(-3);
            }
            self.stage_impl(b, role, &amdgpu_dsl::I32::c(3 * ks_stage), &SlotIdx::new(Opnd::I32(3), Opnd::I32(0)));
        } else if v4 {
            // persistent, four carried stages: the first tile issues stages 0 .. 3 (one top-level marker `if` each); a later tile finds them carried, behind them in the queue the previous tile's last chunk stores
            let first = self.first_tile.expect("first tile");
            for s_a in 0..4i32 {
                b.begin_if(Opnd::Val(first));
                self.stage_impl(b, role, &amdgpu_dsl::I32::c(s_a * ks_stage), &SlotIdx::new(Opnd::I32(s_a), Opnd::I32(0)));
                b.end_if();
            }
            // stage 0 landed: first tile [s0 .. s3] (8 operations of the wave): leave 6; later tile [s0 .. s3, last chunk stores (2)]: leave 8
            // (with `k` = the tensor operations of a stage per wave - 2, or 1 with op1: first tile 3 k, later tile 3 k + 2 (the two store halves are younger than the carried stages))
            let kops = self.ops_per_stage() as i64;
            b.begin_if(Opnd::Val(first));
            b.wait_tensor((3 * kops) as u8);
            b.else_();
            b.wait_tensor((3 * kops + 2) as u8);
            b.end_if();
        } else if v2 {
            // the queue of the wave at a tile start: [half-0 store, half-1 store] of the previous tile (none in the first tile: the waits are then no-ops); stage 0 / 1 go into the free slots 0 / 1,
            // stage 2 into the slot half 0 was staged in once `wait_tensor(5)` has retired that store (the oldest of 5 operations: [h0, h1, s0, s0, s1, s1] minus itself), stage 3 into half 1's slot once
            // `wait_tensor(6)` has retired the half-1 store; every wave refills the bytes its own store read (the staging slice of wave w is the half of the slot this wave loads)
            for st in 0..2i32 {
                self.stage_impl(b, role, &amdgpu_dsl::I32::c(st * ks_stage), &SlotIdx::new(Opnd::I32(st), Opnd::I32(0)));
            }
            b.wait_tensor(5);
            self.stage_impl(b, role, &amdgpu_dsl::I32::c(2 * ks_stage), &SlotIdx::new(Opnd::I32(2), Opnd::I32(0)));
            b.wait_tensor(6);
            self.stage_impl(b, role, &amdgpu_dsl::I32::c(3 * ks_stage), &SlotIdx::new(Opnd::I32(3), Opnd::I32(0)));
            b.wait_tensor(6);
        } else if persist {
            let first = self.first_tile.expect("first tile");
            for s_a in 0..2i32 {
                b.begin_if(Opnd::Val(first));
                self.stage_impl(b, role, &amdgpu_dsl::I32::c(s_a * ks_stage), &SlotIdx::new(Opnd::I32(s_a), Opnd::I32(0)));
                b.end_if();
            }
            // the first tile has no stores in flight: both its stages must have landed; a later tile's stages 0 and 1 are older than its two store halves
            b.begin_if(Opnd::Val(first));
            b.wait_tensor(0);
            b.else_();
            b.wait_tensor(2);
            b.end_if();
        } else {
            for st in 0..4i32 {
                self.stage_impl(b, role, &amdgpu_dsl::I32::c(st * ks_stage), &SlotIdx::new(Opnd::I32(st), Opnd::I32(0)));
            }
            b.wait_tensor(6);
        }
        b.wait_lds(0);
        b.barrier();
        b.begin_if(Opnd::Val(leader));
        b.barrier_signal(-3);
        b.end_if();
        b.barrier_wait(-3);
        let mut pd0 = new_pend();
        let slot00 = SlotIdx::new(Opnd::I32(0), Opnd::I32(0));
        for it in items.iter() {
            emit_item(b, &slot00, 0, *it, &mut pd0);
        }
        let f0 = finish(b, pd0);
        let (nfa, nsa_, nfb) = (tm as usize, tm as usize, tn as usize);
        let nacc = (tm * tn) as usize;
        let nst = if self.stamps { 6 } else { 0 };
        let mut state = self.loop_state(b);
        for (k, o) in f0.fa.iter().chain(f0.sa.iter()).chain(f0.fb.iter()).chain(f0.sb.iter()).enumerate() {
            state[nacc + nst + k].1 = *o;
        }
        let ns = state.len();
        let row1 = row1_c;
        // the order of the WMMAs of a sub-step (`_ord1`: 2 x 2 blocks, `_ord2`: j outer, `_ord3`: serpentine over 4 x 4 blocks, A held for 4 WMMAs and B reversed at every turn): the operand-reuse pairs follow it
        let order: Vec<(i32, i32)> = {
            let mut o: Vec<(i32, i32)> = Vec::new();
            match self.wmma_order {
                1 => {
                    for ip in (0..tm).step_by(2) {
                        for jp in (0..tn).step_by(2) {
                            o.extend([(ip, jp), (ip, jp + 1), (ip + 1, jp + 1), (ip + 1, jp)]);
                        }
                    }
                }
                2 => {
                    for j in 0..tn {
                        for i in 0..tm {
                            o.push((i, j));
                        }
                    }
                }
                3 => {
                    for jb in (0..tn).step_by(4) {
                        for i in 0..tm {
                            for k in 0..4.min(tn - jb) {
                                let j = if i % 2 == 0 { jb + k } else { jb + 3.min(tn - jb - 1) - k };
                                o.push((i, j));
                            }
                        }
                    }
                }
                4 => {
                    // Snake within each 8-accumulator VGPR window `i`: keeps all 8 WMMAs of `i` in one 256-VGPR window while reusing `B` at every `i -> i + 1` turn (`matrix_b_reuse`)
                    for i in 0..tm {
                        for k in 0..tn {
                            let j = if i % 2 == 0 { k } else { tn - 1 - k };
                            o.push((i, j));
                        }
                    }
                }
                _ => o.extend((0..tm).flat_map(|i| (0..tn).map(move |j| (i, j)))),
            }
            o
        };
        let nsteps_m1 = b.bind_i32(ev(nkv) - 1);
        let nb = b.bind_i32(ev(nkv).lshr(2));
        let kmax_h = if self.tdm_hoist {
            let kq = b.let_(Op::KernargI32 { offset: 40 });
            Some(b.bind_i32(ev(kq) - (ks_stage as i32)))
        } else {
            None
        };
        let ptile: [Option<ValueId>; 4] = if self.tdm_hoist && !self.op1 && self.stamp_vars.is_empty() && self.g1a_h.is_none() && self.g1b_h.is_none() {
            let (do_a, do_b) = match (self.roles, role) {
                (true, Role::A) => (true, false),
                (true, Role::B) => (false, true),
                _ => (true, true),
            };
            [
                do_a.then(|| b.let_(Op::PtrAdd { base: Opnd::Val(self.pa), byte_off: Opnd::Val(self.a_org) })),
                do_b.then(|| b.let_(Op::PtrAdd { base: Opnd::Val(self.pb), byte_off: Opnd::Val(self.b_org) })),
                (do_a && !self.noscale).then(|| b.let_(Op::PtrAdd { base: Opnd::Val(self.psa), byte_off: Opnd::Val(self.sa_org) })),
                (do_b && !self.noscale).then(|| b.let_(Op::PtrAdd { base: Opnd::Val(self.psb), byte_off: Opnd::Val(self.sb_org) })),
            ]
        } else {
            [None; 4]
        };
        // one back edge (4 steps of 64 WMMAs). kind: 0 = the special first edge of a persistent tile (straight-line code: the ring is refilled behind the carried stages and the stores), 1 = a steady edge (`e_op` is the
        // loop counter), 2 = the last edge of a persistent tile (carries the next tile's stages 0 and 1), 3 = a steady edge of a non-persistent kernel (stage indices clamped to the last stage)
        let edge = |this: &mut TdmF4Body, b: &mut FnBuilder, kind: u8, e_op: Opnd, e_x: amdgpu_dsl::I32| {
            let xvars = this.xvars.clone();
            let vrg = this.vrg;
            let (vy, vx) = (this.vrg_mode != 2, this.vrg_mode != 1);
            // the scale operands of a WMMA are read WITHOUT the VGPR MSBs: every scale register is in group 0 (v0..v255; the vendor's window 0 holds them too)
            let mark = |b: &mut FnBuilder, f: &Frag, ga: u8, gb: u8| {
                for o in f.fa.iter() {
                    if let Opnd::Val(v) = o {
                        b.reg_group(amdgpu_dsl::RegRef::Val(*v), ga);
                    }
                }
                for o in f.fb.iter() {
                    if let Opnd::Val(v) = o {
                        b.reg_group(amdgpu_dsl::RegRef::Val(*v), gb);
                    }
                }
                for o in f.sa.iter().chain(f.sb.iter()) {
                    if let Opnd::Val(v) = o {
                        b.reg_group(amdgpu_dsl::RegRef::Val(*v), 0);
                    }
                }
            };
            if vrg {
                // the 32 accumulator tiles, 8 per window (the vendor's layout: every window holds 128 accumulator registers)
                for (k, a) in this.acc.iter().enumerate() {
                    b.reg_group(amdgpu_dsl::RegRef::Var(*a), (k / 8) as u8 % 4);
                }
            }
            if vrg && vx {
                for (k, v) in xvars.iter().enumerate() {
                    b.reg_group(amdgpu_dsl::RegRef::Var(*v), if k < nfa { 1 } else if k < nfa + nsa_ { 0 } else if k < nfa + nsa_ + nfb { 3 } else { 0 });
                }
            }
            let accs = this.acc.clone();
            let op1_active = this.op1 && this.roles && !this.noscale && this.g1f.iter().all(|g| g.is_some());
            let hoist_edge = this.tdm_hoist && !op1_active && this.stamp_vars.is_empty() && matches!(kind, 1 | 3);
            let hoist_base = if hoist_edge {
                let gen1 = b.bind_i32(e_x.clone() + 1);
                let ek = b.bind_i32(ev(gen1) * (4 * ks_stage));
                Some((gen1, ek))
            } else {
                None
            };
            let mut carried: Option<Frag> = None;   // the next step's first set, as SSA values inside the edge (the loop-carried variables only at the edge boundary: no register copies)
            for j in 0..4i32 {
                let slot_j = SlotIdx::new(Opnd::I32(j), e_op);
                let cur = match carried.take() {
                    Some(f) => f,
                    None if this.vburst => {
                        let mut pd = new_pend();
                        let s0 = SlotIdx::new(Opnd::I32(0), e_op);
                        for it in items.iter() {
                            emit_item(b, &s0, 0, *it, &mut pd);
                        }
                        finish(b, pd)
                    }
                    None => Frag {
                        fa: (0..nfa).map(|k| Opnd::Var(xvars[k])).collect(),
                        sa: (nfa..nfa + nsa_).map(|k| Opnd::Var(xvars[k])).collect(),
                        fb: (nfa + nsa_..nfa + nsa_ + nfb).map(|k| Opnd::Var(xvars[k])).collect(),
                        sb: (nfa + nsa_ + nfb..xvars.len()).map(|k| Opnd::Var(xvars[k])).collect(),
                    },
                };
                let mut pend_y = new_pend();
                let mut y_next = 0usize;
                let half = nitems / 2;
                // sub-step 0: WMMAs 0 .. 31 on the carried set, the loads of sub-step 1 (set Y) spread: the first half over WMMAs 0 .. 7, the second over 16 .. 23
                if j == 3 {
                    b.begin_if(Opnd::Val(leader));
                    b.barrier_signal(-3);
                    b.end_if();
                }
                let do_prep = this.tdm_hoist && !op1_active && this.stamp_vars.is_empty() && matches!((kind, j), (1 | 3, _) | (0, 3));
                let mut prepped = None;
                let zfirst = this.zc_first && j == 0;
                for (wi, &(i, jj)) in order.iter().enumerate() {
                    if wi == 24 && do_prep {
                        // `tdmh`: prepare the step's SGPR descriptor words during the quiet 8-WMMA tail (`wi = 24..31`) of sub-step 0, hiding SALU latency behind WMMAs and leaving `s_barrier_signal -1 .. s_barrier_wait -1` SALU-free
                        let kmax = kmax_h.expect("kmax");
                        let (gen1, raw) = match hoist_base {
                            Some((g1v, ek)) => (g1v, if j == 0 { ek } else { b.bind_i32(ev(ek) + j * ks_stage) }),
                            None => (b.bind_i32(e_x.clone() + 1), b.bind_i32((e_x.clone() * 4 + (j + 4)) * ks_stage)),
                        };
                        let key = b.bind_i32(ev(raw).min(ev(kmax)).max(0));
                        let sj = SlotIdx::new(Opnd::I32(j), Opnd::Val(gen1));
                        let pr = this.stage_prep(b, role, &ev(key), &sj, ptile);
                        prepped = Some((sj, pr));
                    }
                    let acc = accs[(i * tn + jj) as usize];
                    let c_op = if zfirst { None } else { Some(Opnd::Var(acc)) };
                    let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, cur.fa[i as usize], cur.fb[jj as usize], c_op, WmmaScale { sa: cur.sa[i as usize], sb: cur.sb[if row1 { (jj / 2) as usize } else { jj as usize }], b_row1: row1 && jj % 2 == 1 });
                    b.set_var(acc, Opnd::Val(d));
                    let due = if wi < 8 { ((wi + 1) * half + 7) / 8 } else if wi < 16 { half } else if wi < 24 { half + ((wi + 1 - 16) * (nitems - half) + 7) / 8 } else { nitems };
                    while y_next < due.min(nitems) {
                        emit_item(b, &slot_j, 1, items[y_next], &mut pend_y);
                        y_next += 1;
                    }
                }
                while y_next < nitems {
                    emit_item(b, &slot_j, 1, items[y_next], &mut pend_y);
                    y_next += 1;
                }
                let fy = finish(b, pend_y);
                if vrg && vy {
                    mark(b, &fy, 2, 0);
                }
                // ---- the synchronisation in the middle of the step: the landing of stage k + 1 (two stages, 4 tensor operations, stay in flight), every wave's reads of this slot done, the workgroup arrival.
                // Special edge: step 0 retires the half-0 store (1 younger operation), step 1 the half-1 store and stage 2 (0), step 2 stage 3 (0); last edge, step 3: the carried stage 0 of the next tile has landed (only stage 1 younger: 2)
                let w: u8 = match (kind, j) {
                    (0, 0) => 1,
                    (0, 1) | (0, 2) => 0,
                    (2, 3) => this.ops_per_stage(),
                    (4, 1) => 2,
                    (6, 0) | (5, 0) => 0,   // vlite: drain everything of this tile before the carried stage is issued (the tile protocol: only the carried stages and the epilogue stores may be outstanding at the end of the body)
                    (4, 2) | (4, 3) => 0,
                    _ => 2 * this.ops_per_stage(),
                };
                if kind == 0 && j == 0 {
                    b.begin_if(Opnd::Val(this.first_tile.expect("first tile")));
                    b.wait_tensor(0);
                    b.else_();
                    b.wait_tensor(1);
                    b.end_if();
                } else {
                    b.wait_tensor(w);
                }
                b.wait_lds(0);
                b.barrier_signal(-1);
                let skip_next = (kind == 2 || kind == 4 || kind == 5 || kind == 6 || this.vburst) && j == 3;   // the last step of a persistent tile: the next tile's first fragments are read by the next tile (its prologue), nothing of this tile reads a carried stage
                let mut nextp = new_pend();
                let mut n_next = 0usize;
                let nxt_gen: Opnd = match (kind, j) {
                    (2, 3) => Opnd::I32(0),   // the next tile's stage 0 (carried, version 0)
                    (_, 3) => Opnd::Val(b.bind_i32(e_x.clone() + 1)),
                    _ => e_op,
                };
                let nxt_slot = SlotIdx::new(Opnd::I32((j + 1) % 4), nxt_gen);
                for (wi, &(i, jj)) in order.iter().enumerate() {
                    if wi == 4 {
                        b.barrier_wait(-1);
                        if let Some((ref sj, prep)) = prepped {
                            this.stage_fire(b, role, sj, prep);
                        } else {
                            // the step's stage issue right after the workgroup barrier
                            let first_c = this.first_tile;
                            let normal = |this: &mut TdmF4Body, b: &mut FnBuilder| {
                                let st = b.bind_i32(e_x.clone() * 4 + (j + 4));
                                // the stage index and its offset are CLAMPED into the tensor (GV-ASSUME-COMPUTED: no range claims about computed values; the steady edges of a persistent tile issue at most the last stage, so the clamp never fires there)
                                let stc = b.bind_i32(ev(st).min(ev(nsteps_m1)).max(0));
                                let kq = b.let_(Op::KernargI32 { offset: 40 });
                                let kmax = b.bind_i32(ev(kq) - (ks_stage as i32));
                                let key = b.bind_i32((ev(stc) * ks_stage).min(ev(kmax)).max(0));
                                let gen1 = b.bind_i32(e_x.clone() + 1);
                                this.stage_impl(b, role, &ev(key), &SlotIdx::new(Opnd::I32(j), Opnd::Val(gen1)));
                            };
                            match kind {
                                4 => {}   // the last edge of a vnocarry2 tile issues nothing (the next tile refills its own ring)
                                6 if j >= 2 => {}   // vlite: only the steps 0 and 1 of the last edge carry a stage
                                5 | 6 => {
                                    // vfour / vlite: the next tile's stage j (its origins) into the static slot j; behind the last tile a dummy (the origins are clamped to the last tile row), both arms issue it
                                    let n = this.next_orgs.expect("carry: the next tile's origins");
                                    let saved = (this.a_org, this.b_org, this.sa_org, this.sb_org);
                                    (this.a_org, this.b_org, this.sa_org, this.sb_org) = (n[0], n[1], n[2], n[3]);
                                    let gen_c = b.bind_i32(e_x.clone() + 1);
                                    let sj = SlotIdx::new(Opnd::I32(j), Opnd::Val(gen_c));
                                    let key = amdgpu_dsl::I32::c(j * ks_stage);
                                    if let Some(live) = this.next_live {
                                        b.begin_if(Opnd::Val(live));
                                        this.stage_impl(b, role, &key, &sj);
                                        b.else_();
                                        this.stage_impl(b, role, &key, &sj);
                                        b.end_if();
                                    } else {
                                        this.stage_impl(b, role, &key, &sj);
                                    }
                                    (this.a_org, this.b_org, this.sa_org, this.sb_org) = saved;
                                }
                                0 => match j {
                                    0 | 1 => {
                                        // stage 2 / 3 of this tile into the slot the previous tile's staging half used (every tile: the first tile has only stages 0 and 1 from its prologue)
                                        let _ = first_c;
                                        this.stage_impl(b, role, &amdgpu_dsl::I32::c((2 + j) * ks_stage), &SlotIdx::new(Opnd::I32(2 + j), Opnd::I32(0)));
                                    }
                                    2 => {
                                        for s4 in 0..3i32 {
                                            this.stage_impl(b, role, &amdgpu_dsl::I32::c((4 + s4) * ks_stage), &SlotIdx::new(Opnd::I32(s4), Opnd::I32(1)));
                                        }
                                    }
                                    _ => normal(this, b),
                                },
                                2 => {
                                    if j <= 1 {
                                        // the next tile's stage j (its origins) into the static slot j; behind the last tile a dummy (the origins are clamped to the last tile row); both arms issue it (the tensor-op counts the
                                        // following waits rely on are the same on every path)
                                        let n = this.next_orgs.expect("carry: the next tile's origins");
                                        let saved = (this.a_org, this.b_org, this.sa_org, this.sb_org);
                                        (this.a_org, this.b_org, this.sa_org, this.sb_org) = (n[0], n[1], n[2], n[3]);
                                        let gen_c = b.bind_i32(e_x.clone() + 1);
                                        let sj = SlotIdx::new(Opnd::I32(j), Opnd::Val(gen_c));
                                        let key = amdgpu_dsl::I32::c(j * ks_stage);
                                        if let Some(live) = this.next_live {
                                            b.begin_if(Opnd::Val(live));
                                            this.stage_impl(b, role, &key, &sj);
                                            b.else_();
                                            this.stage_impl(b, role, &key, &sj);
                                            b.end_if();
                                        } else {
                                            this.stage_impl(b, role, &key, &sj);
                                        }
                                        (this.a_org, this.b_org, this.sa_org, this.sb_org) = saved;
                                    }
                                }
                                _ => normal(this, b),
                            }
                        }
                    }
                    let acc = accs[(i * tn + jj) as usize];
                    let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, fy.fa[i as usize], fy.fb[jj as usize], Some(Opnd::Var(acc)), WmmaScale { sa: fy.sa[i as usize], sb: fy.sb[if row1 { (jj / 2) as usize } else { jj as usize }], b_row1: row1 && jj % 2 == 1 });
                    b.set_var(acc, Opnd::Val(d));
                    // the next stage's first fragments (slot (j + 1) % 4), after the barrier: spread over WMMAs 8 .. 31 of the sub-step (items due: (wi - 7) x nitems / 24)
                    if wi >= 8 && !skip_next {
                        let due = (((wi - 7) * nitems) + 23) / 24;
                        while n_next < due.min(nitems) {
                            emit_item(b, &nxt_slot, 0, items[n_next], &mut nextp);
                            n_next += 1;
                        }
                    }
                }
                while n_next < nitems && !skip_next {
                    emit_item(b, &nxt_slot, 0, items[n_next], &mut nextp);
                    n_next += 1;
                }
                if !skip_next {
                    let fx = finish(b, nextp);
                    if vrg && vx {
                        mark(b, &fx, 1, 3);
                    }
                    if j == 3 {
                        for (k, o) in fx.fa.iter().chain(fx.sa.iter()).chain(fx.fb.iter()).chain(fx.sb.iter()).enumerate() {
                            b.set_var(xvars[k], *o);
                        }
                    } else {
                        carried = Some(fx);
                    }
                }
            }
            b.barrier_wait(-3);
        };
        if v2 || v4 || vl {
            // ---- carry-less persistent, vendor-style boundary: the steady edges 0 .. nb - 2 (a loop of kind 1), then the last edge (straight-line, kind 4: no stage issue, no drain)
            if self.zc {
                // the peeled first steady edge (edge 0): straight-line, its first WMMAs with C = 0; the loop then runs the steady edges 1 .. nb - 2 in place on `vs0` (needs nb >= 3: K >= 3072)
                // the accumulators are declared WITHOUT an initial value (declare_vars_undef): the peeled edge defines every one with a zero-C WMMA before any read (no zeroing moves, no loop copies)
                let acc_tys: Vec<DType> = state[..nacc].iter().map(|s| s.0).collect();
                let mut vs0 = b.declare_vars_undef(&acc_tys);
                vs0.extend(b.declare_vars(&state[nacc..]));
                self.bind_state(&vs0);
                self.zc_first = true;
                edge(self, b, 1, Opnd::I32(0), amdgpu_dsl::I32::c(0));
                self.zc_first = false;
                let one = b.c_i32(1);
                let vars = b.begin_loop(&[(DType::I32, Opnd::Val(one))]);
                let ev_ = vars[0];
                b.assume_trusted(ev_, amdgpu_dsl::Ext::c(1), nkv_bound.clone(), "back-edge counter (vloop, zc): the steady edges 1 .. nkv / 4 - 2 (K >= 3072)");
                edge(self, b, 1, Opnd::Var(ev_), varx(ev_));
                let e1 = b.bind_i32(varx(ev_) + 1);
                b.set_var(ev_, Opnd::Val(e1));
                let nbm1 = b.bind_i32(ev(nb) - 1);
                let stop = b.bind_cond(!ev(e1).lt(ev(nbm1)));
                b.break_if(stop);
                b.end_loop();
                edge(self, b, if v4 { 5 } else if vl { 6 } else { 4 }, Opnd::Var(ev_), varx(ev_));
            } else {
                let z = b.c_i32(0);
                let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z))];
                inits.extend(state.iter().cloned());
                let vars = b.begin_loop(&inits);
                let ev_ = vars[0];
                self.bind_state(&vars[1..1 + ns]);
                b.assume_trusted(ev_, amdgpu_dsl::Ext::c(0), nkv_bound.clone(), "back-edge counter (vloop, vnocarry2): the steady edges 0 .. nkv / 4 - 2");
                edge(self, b, 1, Opnd::Var(ev_), varx(ev_));
                let e1 = b.bind_i32(varx(ev_) + 1);
                b.set_var(ev_, Opnd::Val(e1));
                let nbm1 = b.bind_i32(ev(nb) - 1);
                let stop = b.bind_cond(!ev(e1).lt(ev(nbm1)));
                b.break_if(stop);
                b.end_loop();
                let mut inits2: Vec<(DType, Opnd)> = Vec::new();
                for k in 0..ns {
                    inits2.push((state[k].0, Opnd::Var(vars[1 + k])));
                }
                let vs2 = b.declare_vars(&inits2);
                self.bind_state(&vs2);
                edge(self, b, if v4 { 5 } else if vl { 6 } else { 4 }, Opnd::Var(ev_), varx(ev_));
            }
        } else if !persist {
            // ---- the loop over back edges (a steady edge each; the dummy stages past the end are drained afterwards)
            let z = b.c_i32(0);
            let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z))];
            inits.extend(state);
            let vars = b.begin_loop(&inits);
            let ev_ = vars[0];
            self.bind_state(&vars[1..1 + ns]);
            b.assume_trusted(ev_, amdgpu_dsl::Ext::c(0), nkv_bound.clone(), "back-edge counter (vloop): starts at 0, the loop exits at e >= nkv / 4");
            edge(self, b, 3, Opnd::Var(ev_), varx(ev_));
            let e1 = b.bind_i32(varx(ev_) + 1);
            b.set_var(ev_, Opnd::Val(e1));
            let stop = b.bind_cond(!ev(e1).lt(ev(nb)));
            b.break_if(stop);
            b.end_loop();
            // the dummy stages past the end are still in flight (four per wave pair): drained before the LDS is reused
            b.wait_tensor(0);
        } else {
            // ---- persistent: the special first edge (straight-line), the steady edges 1 .. nb - 2 (a loop), the last edge (straight-line, carries the next tile's stages 0 and 1)
            let zc = self.zc;
            let vs = if zc {
                let acc_tys: Vec<DType> = state[..nacc].iter().map(|s| s.0).collect();
                let mut v = b.declare_vars_undef(&acc_tys);
                v.extend(b.declare_vars(&state[nacc..]));
                v
            } else {
                b.declare_vars(&state)
            };
            self.bind_state(&vs);
            self.zc_first = zc;
            edge(self, b, 0, Opnd::I32(0), amdgpu_dsl::I32::c(0));
            self.zc_first = false;
            if self.vipf {
                // the last edge and the epilogue come after the steady loop body (~9 KiB): 8 .. 40 KiB ahead of the program counter
                let pc = b.get_pc();
                for k in 2..6u32 {
                    b.prefetch_inst_len(pc, k * 4096, Opnd::I32(0), 31);
                }
            }
            let one = b.c_i32(1);
            if zc {
                let vars = b.begin_loop(&[(DType::I32, Opnd::Val(one))]);
                let ev_ = vars[0];
                b.assume_trusted(ev_, amdgpu_dsl::Ext::c(1), nkv_bound.clone(), "back-edge counter (vloop, persistent, zc): the steady edges 1 .. nkv / 4 - 2");
                edge(self, b, 1, Opnd::Var(ev_), varx(ev_));
                let e1 = b.bind_i32(varx(ev_) + 1);
                b.set_var(ev_, Opnd::Val(e1));
                let nbm1 = b.bind_i32(ev(nb) - 1);
                let stop = b.bind_cond(!ev(e1).lt(ev(nbm1)));
                b.break_if(stop);
                b.end_loop();
                edge(self, b, 2, Opnd::Var(ev_), varx(ev_));
            } else {
                let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(one))];
                for (k, v) in vs.iter().enumerate() {
                    inits.push((state[k].0, Opnd::Var(*v)));
                }
                let vars = b.begin_loop(&inits);
                let ev_ = vars[0];
                self.bind_state(&vars[1..1 + ns]);
                b.assume_trusted(ev_, amdgpu_dsl::Ext::c(1), nkv_bound.clone(), "back-edge counter (vloop, persistent): the steady edges 1 .. nkv / 4 - 2");
                edge(self, b, 1, Opnd::Var(ev_), varx(ev_));
                let e1 = b.bind_i32(varx(ev_) + 1);
                b.set_var(ev_, Opnd::Val(e1));
                let nbm1 = b.bind_i32(ev(nb) - 1);
                let stop = b.bind_cond(!ev(e1).lt(ev(nbm1)));
                b.break_if(stop);
                b.end_loop();
                let mut inits2: Vec<(DType, Opnd)> = Vec::new();
                for k in 0..ns {
                    inits2.push((state[k].0, Opnd::Var(vars[1 + k])));
                }
                let vs2 = b.declare_vars(&inits2);
                self.bind_state(&vs2);
                // the counter after the loop is nb - 1 (the loop leaves when e + 1 >= nb - 1 at e = nb - 2): the last edge's version is an affine function of the loop counter
                edge(self, b, 2, Opnd::Var(ev_), varx(ev_));
            }
        }
    }
}

impl PipeBody for TdmF4Body {
    fn set_first_window_cond(&mut self, c: Option<(ValueId, ValueId)>) {
        self.first_win = c;
    }

    fn stage_steady(&mut self, b: &mut FnBuilder, role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        if self.tdmq >= 0 && self.sh.lock && self.sh.split && !self.dov && !self.defer && self.spread {
            self.role_b = role == Role::B;
            self.pending_q = Some((key0.clone(), slot.clone(), role));
        } else {
            self.stage(b, role, key0, slot);
        }
    }

    fn stage(&mut self, b: &mut FnBuilder, role: Role, key0: &amdgpu_dsl::I32, slot: &SlotIdx) {
        self.role_b = role == Role::B;
        if self.dov && self.steady {
            if let Some((_, not_first)) = self.first_win {
                // a later window: the stage goes out now; the first window of the tile: in the middle of the window (see `window`)
                self.pending = Some((key0.clone(), slot.clone(), role));
                b.begin_if(Opnd::Val(not_first));
                self.stage_impl(b, role, key0, slot);
                b.end_if();
                return;
            }
        }
        if self.defer && self.steady && self.sh.lock {
            self.pending = Some((key0.clone(), slot.clone(), role));
            return;
        }
        self.stage_impl(b, role, key0, slot);
    }

    fn stage_tile0(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx) {
        self.role_b = role == Role::B;
        if self.carry {
            if let Some(first) = self.first_tile {
                b.begin_if(Opnd::Val(first));
                self.stage(b, role, &amdgpu_dsl::I32::c(0), slot);
                b.end_if();
                return;
            }
        }
        self.stage(b, role, &amdgpu_dsl::I32::c(0), slot);
    }

    fn stage_next_tile(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx) {
        self.role_b = role == Role::B;
        let n = self.next_orgs.expect("carry: the next tile's origins");
        let saved = (self.a_org, self.b_org, self.sa_org, self.sb_org);
        (self.a_org, self.b_org, self.sa_org, self.sb_org) = (n[0], n[1], n[2], n[3]);
        // the carried stage goes to the STATIC slot 0 (the prologue's slot): the host contract is an even tile count (K a multiple of two slots of K), so slot 0 is the free one at the last window
        let s0 = SlotIdx::new(Opnd::I32(0), slot.gen.clone());
        if let Some(live) = self.next_live {
            b.begin_if(Opnd::Val(live));
            self.stage(b, role, &amdgpu_dsl::I32::c(0), &s0);
            b.end_if();
        } else {
            self.stage(b, role, &amdgpu_dsl::I32::c(0), &s0);
        }
        (self.a_org, self.b_org, self.sa_org, self.sb_org) = saved;
    }

    fn stage_prologue_k(&mut self, b: &mut FnBuilder, role: Role, key: &amdgpu_dsl::I32, slot: &SlotIdx) {
        self.role_b = role == Role::B;
        // multi-stage carry: only the first tile of the loop stages its own prologue, the others find stages 1 .. slots - 2 carried
        if self.carry && self.rcarry {
            if let Some(first) = self.first_tile {
                b.begin_if(Opnd::Val(first));
                self.stage(b, role, key, slot);
                b.end_if();
                return;
            }
        }
        self.stage(b, role, key, slot)
    }

    fn stage_next_tile_j(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx, j: u8) {
        self.role_b = role == Role::B;
        let n = self.next_orgs.expect("carry: the next tile's origins");
        let saved = (self.a_org, self.b_org, self.sa_org, self.sb_org);
        (self.a_org, self.b_org, self.sa_org, self.sb_org) = (n[0], n[1], n[2], n[3]);
        // the carried stage j goes to the STATIC slot j (the prologue's slot j: nkv is a multiple of the slot count, the carried stages of the previous tile occupy slots 0 .. slots - 2)
        let sj = SlotIdx::new(Opnd::I32(j as i32), slot.gen.clone());
        let key = amdgpu_dsl::I32::c(j as i32 * 128 * self.sh.ks);
        // BOTH arms issue the stage: the stage after the last tile is a dummy (the next tile's origins are clamped to the last tile row; the loop exit drains it), so the tensor-op counts that the windows
        // wait on are the same on every path (a skipped carried stage would leave the following window's wait not covering the older stage); the if keeps the shape of a carry stage for the protocol
        if let Some(live) = self.next_live {
            b.begin_if(Opnd::Val(live));
            self.stage(b, role, &key, &sj);
            b.else_();
            self.stage(b, role, &key, &sj);
            b.end_if();
        } else {
            self.stage(b, role, &key, &sj);
        }
        (self.a_org, self.b_org, self.sa_org, self.sb_org) = saved;
    }

    fn stage_complete_keep(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx, keep: u8) {
        // tile 0 done, the `keep` later stages (this wave's tensor loads per stage each) still in flight
        let per_stage = self.ops_per_stage();
        b.wait_tensor(per_stage * keep);
        if self.xpipe {
            // the cluster rendezvous of stage 0 (every workgroup's copy has landed): the fragments of window 0 are read from it
            b.wait_lds(0);
            b.barrier();
            b.begin_if(Opnd::Val(self.leader));
            b.barrier_signal(-3);
            b.end_if();
            b.barrier_wait(-3);
        }
    }

    fn set_ring_depth(&mut self, slots: u8) {
        self.depth = slots;
    }

    fn set_window_parity(&mut self, p: u8) {
        self.xpar = p;
    }

    fn finish(&mut self, b: &mut FnBuilder, _role: Role) {
        if self.carry {
            return;   // the next tile's first stage is in flight; the tile loop's exit drains it
        }
        if self.defer {
            b.barrier_wait(-3);   // the signal of the last steady window
        }
        b.wait_tensor(0);   // the last steady iteration's clamped stage is still in flight
    }

    fn stage_complete(&mut self, b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {
        if self.xpipe && self.steady {
            return;   // the landing wait and the barriers are at the start of the next window
        }
        // (the stamps of the lock path: the tensor wait = window end -> data landed; the barrier phase = from there to the next stage, i.e. the workgroup and the cluster barriers)
        if self.sh.cx * self.sh.cy > 1 && self.sh.lock && self.sh.split && self.steady {
            // the signal went out in the window (every wave had read its fragments); our tensor wait, every wave done (the workgroup barrier), then the cluster wait
            b.wait_tensor(if self.sh.relax { self.ops_per_stage() * (self.depth - 2) } else { 0 });   // (relax: the stages after the next one stay in flight)
            b.wait_lds(0);
            self.lock_stamp(b);
            b.barrier();
            b.barrier_wait(-3);
            return;
        }
        if self.defer && self.steady && self.sh.lock {
            // relaxed: the stage of the next window has landed (the one just issued stays in flight); every wave done (the workgroup barrier); one wave signals the cluster barrier, the wait is in the next window
            let per_stage = self.ops_per_stage();
            b.wait_tensor(per_stage * (self.depth - 2));
            b.wait_lds(0);
            self.lock_stamp(b);
            b.barrier();
            b.begin_if(Opnd::Val(self.leader));
            b.barrier_signal(-3);
            b.end_if();
            return;
        }
        if self.dov && !self.steady && self.sh.cx * self.sh.cy > 1 && self.sh.lock {
            // the carried stage of this tile has landed (the stores of the previous tile may stay in flight: they were issued after the carried loads, which complete first)
            if let Some(first) = self.first_tile {
                b.begin_if(Opnd::Val(first));
                b.wait_tensor(0);
                b.else_();
                b.wait_tensor(self.dov_stores as u8);
                b.end_if();
            } else {
                b.wait_tensor(0);
            }
            b.wait_lds(0);
            b.barrier();
            b.begin_if(Opnd::Val(self.leader));
            b.barrier_signal(-3);
            b.end_if();
            b.barrier_wait(-3);
            return;
        }
        if self.sh.cx * self.sh.cy > 1 && self.sh.lock {
            // our own tensor wait, every wave of the workgroup done (reads of the previous tile included: the barrier), then one wave signals the cluster barrier and all wait
            b.wait_tensor(if self.sh.relax && self.steady { self.ops_per_stage() * (self.depth - 2) } else { 0 });   // (relax: the stages after the next one stay in flight)
            b.wait_lds(0);
            self.lock_stamp(b);
            b.barrier();
            b.begin_if(Opnd::Val(self.leader));
            b.barrier_signal(-3);
            b.end_if();
            b.barrier_wait(-3);
            return;
        }
        // the four loads of a stage (A, B and the two scale tiles) are the only operations a stage leaves outstanding: with `relax` the loads of the stage just issued may stay in flight
        // `depth - 2` stages (the next tiles' 4 loads each) stay in flight; the wait completes the one the next window reads
        let per_stage = self.ops_per_stage();   // tensor loads this wave issues per stage
        b.wait_tensor(if self.sh.relax && self.steady { per_stage * (self.depth - 2) } else { 0 });
        if self.stamps && self.steady {
            if let Some(t2) = self.st_t2.take() {
                b.wait_lds(0);
                let t3 = cyc(b);
                let d = b.bind_i32(ev(t3) - ev(t2));
                add_to(b, self.stamp_vars[2], d);
                b.set_var(self.stamp_vars[4], Opnd::Val(t3));
            }
        }
    }

    fn prologue_compute(&mut self, b: &mut FnBuilder, _role: Role, _t0: &TileIt) {
        if self.defer {
            // the first steady window waits for a signal: every workgroup has finished the prologue
            b.begin_if(Opnd::Val(self.leader));
            b.barrier_signal(-3);
            b.end_if();
        }
    }

    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)> {
        let n = (self.sh.tm * self.sh.tn) as usize;
        (0..n)
            .map(|_| {
                // a zero fragment value (the lowering's `zeroinit` writes the variable's own registers: no zero tuple kept live)
                let z = b.let_(Op::FragZero { ty: DType::Frag16 });
                (WmmaKind::ScaleF4_32x16x128.acc_ty(), Opnd::Val(z))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .chain(if self.stamps {
                let z = b.c_i32(0);
                let c0 = cyc(b);
                vec![(DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(z)), (DType::I32, Opnd::Val(c0)), (DType::I32, Opnd::Val(c0))]
            } else {
                Vec::new()
            })
            .chain(if self.xpipe || self.xbub || self.vloop {
                let (tm, tn) = (self.sh.tm, self.sh.tn);
                let nsb = if self.row1 { tn / 2 } else { tn };
                let mut v: Vec<(DType, Opnd)> = Vec::new();
                let z16 = b.let_(Op::FragZero { ty: DType::Frag16 });
                let z4 = b.let_(Op::FragZero { ty: DType::Frag4 });
                let z8 = b.frag_cat(&[Opnd::Val(z4), Opnd::Val(z4)]);
                let z1 = b.c_i32(0);
                for _ in 0..tm {
                    v.push((DType::Frag16, Opnd::Val(z16)));
                }
                for _ in 0..tm {
                    v.push((DType::I32, Opnd::Val(z1)));
                }
                for _ in 0..tn {
                    v.push((DType::Frag8, Opnd::Val(z8)));
                }
                for _ in 0..nsb {
                    v.push((DType::I32, Opnd::Val(z1)));
                }
                v
            } else {
                Vec::new()
            })
            .collect()
    }

    fn zc_peel(&self) -> bool {
        self.zc && !self.vloop
    }

    fn declare_state_undef(&mut self, b: &mut FnBuilder, state: &[(DType, Opnd)]) -> Vec<VarId> {
        // the accumulators (the first tm x tn entries) undefined: window 0 defines every one with a zero-C WMMA before any read
        let n = (self.sh.tm * self.sh.tn) as usize;
        let tys: Vec<DType> = state[..n].iter().map(|s| s.0).collect();
        let mut v = b.declare_vars_undef(&tys);
        v.extend(b.declare_vars(&state[n..]));
        v
    }

    fn set_zc_first(&mut self, on: bool) {
        self.zc_first = on;
    }

    fn bind_state(&mut self, vars: &[VarId]) {
        let n = (self.sh.tm * self.sh.tn) as usize;
        let ns = if self.stamps { 6 } else { 0 };
        self.acc = vars[..n].to_vec();
        self.stamp_vars = vars[n..n + ns].to_vec();
        self.xvars = vars[n + ns..].to_vec();
        self.steady = true;
    }

    fn window(&mut self, b: &mut FnBuilder, _role: Role, t: &TileIt) {
        let sh = self.sh;
        if self.nowin {
            return;
        }
        let (a_s, b_s, sa_s, sb_s) = (self.a.clone(), self.b.clone(), self.sa.clone(), self.sb.clone());
        let (ra, rb, rsa, rsb) = (a_s.at(&t.cur), b_s.at(&t.cur), sa_s.at(&t.cur), sb_s.at(&t.cur));
        let (perm_c, scale_shuf_c, pre3_c, row1_c, noscale_c, wsc_c) = (self.perm, self.scale_shuf, self.pre3, self.row1, self.noscale, self.wsc);
        let pre3b_c = self.pre3 && self.pre3b;
        let sb_static: Option<[ValueId; 4]> = match t.cur.slot {
            Opnd::I32(k) if (k as usize) < self.slot_bases.len() => Some(self.slot_bases[k as usize]),
            _ => None,
        };
        let (abase, bbase, sabase, sbbase) = (self.abase, self.bbase, self.sabase, self.sbbase);
        let (arow, brow) = (64 * sh.ks + self.row_pad, 64 * sh.ks + self.row_pad);   // bytes per A / B row of the slot (padding included)
        let (srow_bytes, _) = (4 * sh.ks, 0);          // bytes per scale row of the slot
        // the fragments of sub-step `s`: A (32 rows x 128): two ds_load_b128 per 16-row half, B (16 x 128): two; the scale words
        struct Frags {
            fa: Vec<Opnd>,
            sa: Vec<Opnd>,
            fb: Vec<Opnd>,
            sb: Vec<Opnd>,
        }
        let (nra, nrb, nrsa, nrsb) = (a_s.at(&t.next), b_s.at(&t.next), sa_s.at(&t.next), sb_s.at(&t.next));
        let wsc_v: Option<(Vec<ValueId>, Vec<ValueId>)> = if wsc_c && !noscale_c {
            assert!(!scale_shuf_c && sh.ks == 4, "wide scale loads: row-major scales, 512-K slots");
            let mut sa4: Vec<ValueId> = Vec::new();
            let mut sb4: Vec<ValueId> = Vec::new();
            rsa.read(b, |b| {
                for i in 0..sh.tm {
                    let addr = b.bind_i32((match sb_static { Some(v) => ev(v[2]), None => rsa.base() + ev(sabase) }) + i * 32 * srow_bytes);
                    sa4.push(b.load_lds_b128(addr));
                }
            });
            rsb.read(b, |b| {
                let n = if row1_c { sh.tn / 2 } else { sh.tn };
                for p in 0..n {
                    let step = if row1_c { 32 } else { 16 };
                    let addr = b.bind_i32((match sb_static { Some(v) => ev(v[3]), None => rsb.base() + ev(sbbase) }) + p * step * srow_bytes);
                    sb4.push(b.load_lds_b128(addr));
                }
            });
            Some((sa4, sb4))
        } else {
            None
        };
        let load = |b: &mut FnBuilder, s: i32| -> Frags {
            let mut f = Frags { fa: Vec::new(), sa: Vec::new(), fb: Vec::new(), sb: Vec::new() };
            ra.read(b, |b| {
                for i in 0..sh.tm {
                    let mut parts: Vec<Opnd> = Vec::new();
                    for half in 0..2 {
                        for piece in 0..2 {
                            let addr = b.bind_i32((match sb_static { Some(v) => ev(v[0]), None => ra.base() + ev(abase) }) + (if pre3_c { (i * 2 + half) * (1024 * sh.ks) + s * 1024 + piece * 512 } else { (i * 32 + half * if perm_c { 8 } else { 16 }) * arow + s * 64 + piece * 32 }));
                            parts.push(Opnd::Val(b.load_lds_b128(addr)));
                        }
                    }
                    f.fa.push(Opnd::Val(b.frag_cat(&parts)));
                }
            });
            if noscale_c {
                let c = b.c_i32(0x7f7f_7f7f);
                for _ in 0..sh.tm {
                    f.sa.push(Opnd::Val(c));
                }
                for _ in 0..sh.tn {
                    f.sb.push(Opnd::Val(c));
                }
            }
            if let Some((sa4, sb4)) = &wsc_v {
                for &v in sa4 {
                    f.sa.push(Opnd::Val(b.frag_slice(Opnd::Val(v), s as u8, 1)));
                }
                for &v in sb4 {
                    f.sb.push(Opnd::Val(b.frag_slice(Opnd::Val(v), s as u8, 1)));
                }
            }
            if !noscale_c && wsc_v.is_none() {
            rsa.read(b, |b| {
                for i in 0..sh.tm {
                    let st = if scale_shuf_c { 128 * s } else { 4 * s };
                    let addr = b.bind_i32((match sb_static { Some(v) => ev(v[2]), None => rsa.base() + ev(sabase) }) + i * 32 * srow_bytes + st);
                    f.sa.push(Opnd::Val(b.load_lds_b32(addr)));
                }
            });
            }
            rb.read(b, |b| {
                for j in 0..sh.tn {
                    let mut parts: Vec<Opnd> = Vec::new();
                    for piece in 0..2 {
                        let addr = b.bind_i32((match sb_static { Some(v) => ev(v[1]), None => rb.base() + ev(bbase) }) + (if pre3b_c { j * (1024 * sh.ks) + s * 1024 + piece * 512 } else { j * 16 * brow + s * 64 + piece * 32 }));
                        parts.push(Opnd::Val(b.load_lds_b128(addr)));
                    }
                    f.fb.push(Opnd::Val(b.frag_cat(&parts)));
                }
            });
            if !noscale_c && wsc_v.is_none() {
            rsb.read(b, |b| {
                if row1_c {
                    for p in 0..sh.tn / 2 {
                        let st = if scale_shuf_c { 128 * s } else { 4 * s };
                        let addr = b.bind_i32((match sb_static { Some(v) => ev(v[3]), None => rsb.base() + ev(sbbase) }) + p * 32 * srow_bytes + st);
                        f.sb.push(Opnd::Val(b.load_lds_b32(addr)));
                    }
                } else {
                for j in 0..sh.tn {
                    // preshuffled: B block j covers rows 16 j .. of the 32-row block j / 2 (lanes m at 16 (j % 2) + m)
                    let (jt, st) = if scale_shuf_c { ((j / 2) * 32 * srow_bytes + (j % 2) * 64, 128 * s) } else { (j * 16 * srow_bytes, 4 * s) };
                    let addr = b.bind_i32((match sb_static { Some(v) => ev(v[3]), None => rsb.base() + ev(sbbase) }) + jt + st);
                    f.sb.push(Opnd::Val(b.load_lds_b32(addr)));
                }
                }
            });
            }
            f
        };
        let load_next = |b: &mut FnBuilder, s: i32| -> Frags {
            let mut f = Frags { fa: Vec::new(), sa: Vec::new(), fb: Vec::new(), sb: Vec::new() };
            nra.read(b, |b| {
                for i in 0..sh.tm {
                    let mut parts: Vec<Opnd> = Vec::new();
                    for half in 0..2 {
                        for piece in 0..2 {
                            let addr = b.bind_i32((match sb_static { Some(v) => ev(v[0]), None => nra.base() + ev(abase) }) + (if pre3_c { (i * 2 + half) * (1024 * sh.ks) + s * 1024 + piece * 512 } else { (i * 32 + half * if perm_c { 8 } else { 16 }) * arow + s * 64 + piece * 32 }));
                            parts.push(Opnd::Val(b.load_lds_b128(addr)));
                        }
                    }
                    f.fa.push(Opnd::Val(b.frag_cat(&parts)));
                }
            });
            if noscale_c {
                let c = b.c_i32(0x7f7f_7f7f);
                for _ in 0..sh.tm {
                    f.sa.push(Opnd::Val(c));
                }
                for _ in 0..sh.tn {
                    f.sb.push(Opnd::Val(c));
                }
            }
            if let Some((sa4, sb4)) = &wsc_v {
                for &v in sa4 {
                    f.sa.push(Opnd::Val(b.frag_slice(Opnd::Val(v), s as u8, 1)));
                }
                for &v in sb4 {
                    f.sb.push(Opnd::Val(b.frag_slice(Opnd::Val(v), s as u8, 1)));
                }
            }
            if !noscale_c && wsc_v.is_none() {
            nrsa.read(b, |b| {
                for i in 0..sh.tm {
                    let st = if scale_shuf_c { 128 * s } else { 4 * s };
                    let addr = b.bind_i32((match sb_static { Some(v) => ev(v[2]), None => nrsa.base() + ev(sabase) }) + i * 32 * srow_bytes + st);
                    f.sa.push(Opnd::Val(b.load_lds_b32(addr)));
                }
            });
            }
            nrb.read(b, |b| {
                for j in 0..sh.tn {
                    let mut parts: Vec<Opnd> = Vec::new();
                    for piece in 0..2 {
                        let addr = b.bind_i32((match sb_static { Some(v) => ev(v[1]), None => nrb.base() + ev(bbase) }) + (if pre3b_c { j * (1024 * sh.ks) + s * 1024 + piece * 512 } else { j * 16 * brow + s * 64 + piece * 32 }));
                        parts.push(Opnd::Val(b.load_lds_b128(addr)));
                    }
                    f.fb.push(Opnd::Val(b.frag_cat(&parts)));
                }
            });
            if !noscale_c && wsc_v.is_none() {
            nrsb.read(b, |b| {
                if row1_c {
                    for p in 0..sh.tn / 2 {
                        let st = if scale_shuf_c { 128 * s } else { 4 * s };
                        let addr = b.bind_i32((match sb_static { Some(v) => ev(v[3]), None => nrsb.base() + ev(sbbase) }) + p * 32 * srow_bytes + st);
                        f.sb.push(Opnd::Val(b.load_lds_b32(addr)));
                    }
                } else {
                for j in 0..sh.tn {
                    // preshuffled: B block j covers rows 16 j .. of the 32-row block j / 2 (lanes m at 16 (j % 2) + m)
                    let (jt, st) = if scale_shuf_c { ((j / 2) * 32 * srow_bytes + (j % 2) * 64, 128 * s) } else { (j * 16 * srow_bytes, 4 * s) };
                    let addr = b.bind_i32((match sb_static { Some(v) => ev(v[3]), None => nrsb.base() + ev(sbbase) }) + jt + st);
                    f.sb.push(Opnd::Val(b.load_lds_b32(addr)));
                }
                }
            });
            }
            f
        };
        // the same loads as `load`, one item at a time (the `spread` schedule): item order = A (16), A scales (4), B (16), B scales (4 with ROW1, else 8)
        #[derive(Clone, Copy)]
        enum It {
            A(i32, i32, i32),
            Sa(i32),
            B(i32, i32),
            Sb(i32),
        }
        struct Pend {
            pa: Vec<Vec<Opnd>>,
            psa: Vec<Opnd>,
            pb: Vec<Vec<Opnd>>,
            psb: Vec<Opnd>,
        }
        let spread_ord = self.spread_ord;
        let skew_b = self.skew && self.role_b;
        let scf_c = self.scf;
        let scw_c = self.scw && self.sp3;
        let wmma_order0 = self.wmma_order == 0;
        let items_for = |_s: i32| -> Vec<It> {
            let mut v = Vec::new();
            for i in 0..sh.tm {
                for half in 0..2 {
                    for piece in 0..2 {
                        v.push(It::A(i, half, piece));
                    }
                }
            }
            for i in 0..sh.tm {
                v.push(It::Sa(i));
            }
            for j in 0..sh.tn {
                for piece in 0..2 {
                    v.push(It::B(j, piece));
                }
            }
            for p in 0..(if row1_c { sh.tn / 2 } else { sh.tn }) {
                v.push(It::Sb(p));
            }
            if scw_c && _s > 0 {
                v.retain(|it| !matches!(it, It::Sa(_) | It::Sb(_)));
            }
            if scf_c {
                v.sort_by_key(|it| match it { It::Sa(_) | It::Sb(_) => 0, _ => 1 });
            }
            if skew_b {
                // B first: the A fragments (tm x 4) and SA (tm) go last
                v.rotate_left((sh.tm * 4 + sh.tm) as usize);
            }
            if spread_ord && wmma_order0 {
                // earliest slot (after WMMA index e of the sub-step) at which the load of an item is free of WAR waits: e = last reader of its destination in the previous sub-step + 8 - N
                let n = sh.tm * sh.tn;
                let key = |it: &It| -> i32 {
                    let last = match *it {
                        It::A(i, _, _) | It::Sa(i) => i * sh.tn + sh.tn - 1,
                        It::B(j, _) => (sh.tm - 1) * sh.tn + j,
                        It::Sb(p) => (sh.tm - 1) * sh.tn + if row1_c { 2 * p + 1 } else { p },
                    };
                    (last + 8 - n).max(0)
                };
                v.sort_by_key(|it| key(it));
            }
            v
        };
        let emit_item = |b: &mut FnBuilder, s: i32, it: It, pd: &mut Pend| match it {
            It::A(i, half, piece) => ra.read(b, |b| {
                let addr = b.bind_i32((match sb_static { Some(v) => ev(v[0]), None => ra.base() + ev(abase) }) + (if pre3_c { (i * 2 + half) * (1024 * sh.ks) + s * 1024 + piece * 512 } else { (i * 32 + half * if perm_c { 8 } else { 16 }) * arow + s * 64 + piece * 32 }));
                pd.pa[i as usize].push(Opnd::Val(b.load_lds_b128(addr)));
            }),
            It::Sa(i) => rsa.read(b, |b| {
                let st = if scale_shuf_c { 128 * s } else { 4 * s };
                let addr = b.bind_i32((match sb_static { Some(v) => ev(v[2]), None => rsa.base() + ev(sabase) }) + i * 32 * srow_bytes + st);
                pd.psa.push(Opnd::Val(b.load_lds_b32(addr)));
            }),
            It::B(j, piece) => rb.read(b, |b| {
                let addr = b.bind_i32((match sb_static { Some(v) => ev(v[1]), None => rb.base() + ev(bbase) }) + (if pre3b_c { j * (1024 * sh.ks) + s * 1024 + piece * 512 } else { j * 16 * brow + s * 64 + piece * 32 }));
                pd.pb[j as usize].push(Opnd::Val(b.load_lds_b128(addr)));
            }),
            It::Sb(p) => rsb.read(b, |b| {
                let st = if scale_shuf_c { 128 * s } else { 4 * s };
                let (jt, step) = if row1_c { (p * 32 * srow_bytes, 0) } else if scale_shuf_c { ((p / 2) * 32 * srow_bytes + (p % 2) * 64, 0) } else { (p * 16 * srow_bytes, 0) };
                let _ = step;
                let addr = b.bind_i32((match sb_static { Some(v) => ev(v[3]), None => rsb.base() + ev(sbbase) }) + jt + st);
                pd.psb.push(Opnd::Val(b.load_lds_b32(addr)));
            }),
        };
        let finish = |b: &mut FnBuilder, pd: Pend| -> Frags {
            let fa = pd.pa.iter().map(|p| Opnd::Val(b.frag_cat(p))).collect();
            let fb = pd.pb.iter().map(|p| Opnd::Val(b.frag_cat(p))).collect();
            Frags { fa, sa: pd.psa, fb, sb: pd.psb }
        };
        // software pipeline inside the window: the loads of sub-step s + 1 are issued before the WMMAs of s
        if self.xpipe {
            assert!(sh.ks == 1 && sh.cx * sh.cy > 1 && sh.lock && self.slot_bases.is_empty() && !self.nowin, "xpipe: ks 1, lock cluster, dynamic slots");
            let par: u8 = if self.xpair { self.xpar } else { 2 };
            let (nfa, nsa_, nfb) = (sh.tm as usize, sh.tm as usize, sh.tn as usize);
            let first = b.bind_cond(amdgpu_dsl::ox(t.it.clone()).eq(0));
            if par != 1 {
                // window 0 of the tile: the fragments of slot 0 (stage 0 has landed and was published by the prologue)
                b.begin_if(first);
                let f0 = load(b, 0);
                for (k, o) in f0.fa.iter().chain(f0.sa.iter()).chain(f0.fb.iter()).chain(f0.sb.iter()).enumerate() {
                    b.set_var(self.xvars[k], *o);
                }
                b.end_if();
                // window 0: the stage 1 rendezvous the steady windows find done (a stage-1 landing wait, the workgroup barrier, the cluster signal and wait)
                b.begin_if(first);
                // (stages 1 .. slots - 2 of the tile are in flight behind stage 0: stage 1 has landed when at most slots - 3 stages remain)
                b.wait_tensor(self.ops_per_stage() * (self.depth - 3));
                b.wait_lds(0);
                b.barrier();
                b.begin_if(Opnd::Val(self.leader));
                b.barrier_signal(-3);
                b.end_if();
                b.barrier_wait(-3);
                b.end_if();
            }
            let (roles, depth, leader, xvars, staged) = (self.roles, self.depth, self.leader, self.xvars.clone(), t.staged);
            let xnext_in = self.xnext.clone();
            let accs = self.acc.clone();
            let mut produced: Vec<Opnd> = Vec::new();
            let cur = if par == 1 {
                Frags {
                    fa: xnext_in[..nfa].to_vec(),
                    sa: xnext_in[nfa..nfa + nsa_].to_vec(),
                    fb: xnext_in[nfa + nsa_..nfa + nsa_ + nfb].to_vec(),
                    sb: xnext_in[nfa + nsa_ + nfb..].to_vec(),
                }
            } else {
                Frags {
                    fa: (0..nfa).map(|k| Opnd::Var(xvars[k])).collect(),
                    sa: (nfa..nfa + nsa_).map(|k| Opnd::Var(xvars[k])).collect(),
                    fb: (nfa + nsa_..nfa + nsa_ + nfb).map(|k| Opnd::Var(xvars[k])).collect(),
                    sb: (nfa + nsa_ + nfb..xvars.len()).map(|k| Opnd::Var(xvars[k])).collect(),
                }
            };
            let xnowmma = self.xnowmma;
            let xnoload = self.xnoload;
            let ops_stage = self.ops_per_stage();
            let wm = |b: &mut FnBuilder, i: i32, j: i32| {
                if xnowmma {
                    return;
                }
                let acc = accs[(i * sh.tn + j) as usize];
                let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, cur.fa[i as usize], cur.fb[j as usize], Some(Opnd::Var(acc)), WmmaScale { sa: cur.sa[i as usize], sb: cur.sb[if row1_c { (j / 2) as usize } else { j as usize }], b_row1: row1_c && j % 2 == 1 });
                b.set_var(acc, Opnd::Val(d));
            };
            // the workgroup barrier is SPLIT and hidden under the first WMMA group (8 WMMAs on the current set): our landing wait of stage t + 2 (the later stages stay in flight), every wave has completed its
            // reads of this window's fragments (`wait_lds`), the arrival; the first group of WMMAs; then the wait
            b.wait_tensor(ops_stage * (depth - 3));
            b.wait_lds(0);
            b.barrier_signal(-1);
            // the next window's fragments read stage t + 1 (confirmed by the previous generation): issued before the first WMMA group (they need neither barrier), group 0 hides the workgroup barrier
            let mut next: Option<Vec<Opnd>> = None;
            b.weave_region("window", |b| {
                next = if !staged {
                    None
                } else if xnoload {
                    Some(cur.fa.iter().chain(cur.sa.iter()).chain(cur.fb.iter()).chain(cur.sb.iter()).copied().collect())
                } else {
                    let n = load_next(b, 0);
                    Some(n.fa.iter().chain(n.sa.iter()).chain(n.fb.iter()).chain(n.sb.iter()).copied().collect())
                };
                for j in 0..sh.tn {
                    wm(b, 0, j);
                }
            });
            b.barrier_wait(-1);
            // the cluster signal (one wave per workgroup: a branch); the wait is after the WMMAs
            b.begin_if(Opnd::Val(leader));
            b.barrier_signal(-3);
            b.end_if();
            b.weave_region("window2", |b| {
                for i in 1..sh.tm {
                    for j in 0..sh.tn {
                        wm(b, i, j);
                    }
                }
                b.barrier_wait(-3);
                if let Some(flat) = next.take() {
                    if par == 0 {
                        produced = flat;   // handed to the odd window (set 1)
                    } else {
                        for (k, o) in flat.iter().enumerate() {
                            b.set_var(xvars[k], *o);   // set 0 for the next pass (par 1) / the carried copy (single set)
                        }
                    }
                }
            });            if par == 0 {
                self.xnext = produced;
            }
            return;
        }
        let xbub = self.xbub;
        let mut cur = if xbub {
            let (nfa, nsa_, nfb) = (sh.tm as usize, sh.tm as usize, sh.tn as usize);
            let xv = self.xvars.clone();
            Frags {
                fa: (0..nfa).map(|k| Opnd::Var(xv[k])).collect(),
                sa: (nfa..nfa + nsa_).map(|k| Opnd::Var(xv[k])).collect(),
                fb: (nfa + nsa_..nfa + nsa_ + nfb).map(|k| Opnd::Var(xv[k])).collect(),
                sb: (nfa + nsa_ + nfb..xv.len()).map(|k| Opnd::Var(xv[k])).collect(),
            }
        } else if self.jit0 >= 0 && self.sp3 && self.spread && !self.ahead2 && !self.nopf && !self.hoist && !noscale_c && wsc_v.is_none() {
            // placeholders: every fragment is replaced by its loads before the first WMMA that reads it (the JIT loop below)
            Frags { fa: vec![Opnd::I32(0); sh.tm as usize], sa: vec![Opnd::I32(0); sh.tm as usize], fb: vec![Opnd::I32(0); sh.tn as usize], sb: vec![Opnd::I32(0); if row1_c { (sh.tn / 2) as usize } else { sh.tn as usize }] }
        } else {
            load(b, 0)
        };
        let jit_on = self.jit0 >= 0 && self.sp3 && self.spread && !self.ahead2 && !self.nopf && !self.hoist && !noscale_c && wsc_v.is_none() && !xbub;
        let mut scw_pre: Vec<(Vec<Opnd>, Vec<Opnd>)> = vec![(Vec::new(), Vec::new()); sh.ks as usize];
        if scw_c {
            for js in 1..sh.ks {
                let mut pd = Pend { pa: vec![Vec::new(); sh.tm as usize], psa: Vec::new(), pb: vec![Vec::new(); sh.tn as usize], psb: Vec::new() };
                for it in [(0..sh.tm).map(|i| It::Sa(i)).collect::<Vec<_>>(), (0..(if row1_c { sh.tn / 2 } else { sh.tn })).map(|p| It::Sb(p)).collect::<Vec<_>>()].concat() {
                    emit_item(b, js, it, &mut pd);
                }
                scw_pre[js as usize] = (pd.psa, pd.psb);
            }
        }
        let mut pre: Option<Frags> = if self.ahead2 && sh.ks > 1 { Some(load(b, 1)) } else { None };
        let mut sp3_ready: Vec<(i32, Frags)> = Vec::new();
        for s in 0..sh.ks {
            let use_spread = self.spread && !self.ahead2 && s + 1 < sh.ks && !self.nopf && !self.hoist && !noscale_c && wsc_v.is_none();
            let next = if use_spread {
                None
            } else if self.ahead2 {
                let n = pre.take();
                if s + 2 < sh.ks {
                    pre = Some(load(b, s + 2));
                }
                n
            } else if s + 1 < sh.ks && !self.nopf && !self.hoist {
                Some(load(b, s + 1))
            } else {
                None
            };
            if s + 1 == sh.ks && sh.split && sh.cx * sh.cy > 1 && sh.lock && t.staged && self.steady {
                // every fragment of the slot is read: complete this wave's reads, meet the workgroup, and one wave signals the cluster barrier (waited for in `stage_complete`)
                b.wait_lds(0);
                b.barrier();
                b.begin_if(Opnd::Val(self.leader));
                b.barrier_signal(-3);
                b.end_if();
            }
            let mut order: Vec<(i32, i32)> = Vec::new();
            match self.wmma_order {
                1 => {
                    for ip in (0..sh.tm).step_by(2) {
                        for jp in (0..sh.tn).step_by(2) {
                            order.extend([(ip, jp), (ip, jp + 1), (ip + 1, jp + 1), (ip + 1, jp)]);
                        }
                    }
                }
                2 => {
                    for j in 0..sh.tn {
                        for i in 0..sh.tm {
                            order.push((i, j));
                        }
                    }
                }
                3 => {
                    // serpentine over 4 x 4 (A block x B block) tiles: A held for 4 WMMAs, the B direction reverses at every A change (the WMMA after a turn reuses the B of the one before)
                    for jb in (0..sh.tn).step_by(4) {
                        for i in 0..sh.tm {
                            for k in 0..4.min(sh.tn - jb) {
                                let j = if i % 2 == 0 { jb + k } else { jb + 3.min(sh.tn - jb - 1) - k };
                                order.push((i, j));
                            }
                        }
                    }
                }
                _ => {
                    for i in 0..sh.tm {
                        for j in 0..sh.tn {
                            order.push((i, j));
                        }
                    }
                }
            }
            let mut spread_next: Option<Frags> = None;
            let mut sp_items: Vec<It> = Vec::new();
            let mut sp_pd = Pend { pa: vec![Vec::new(); sh.tm as usize], psa: Vec::new(), pb: vec![Vec::new(); sh.tn as usize], psb: Vec::new() };
            let mut sp_next = 0usize;
            // sp3: the sub-steps whose loads are issued during this sub-step (and the sub-step of each item)
            let sp3_jobs: Vec<i32> = if self.sp3 && self.spread && !self.ahead2 && !self.nopf && !self.hoist && !noscale_c && wsc_v.is_none() {
                if s == 0 { (1..3.min(sh.ks)).collect() } else if s + 2 < sh.ks { vec![s + 2] } else { Vec::new() }
            } else {
                Vec::new()
            };
            let mut sp3_items: Vec<(i32, It)> = Vec::new();
            let mut sp3_pds: Vec<(i32, Pend)> = Vec::new();
            if !sp3_jobs.is_empty() && !self.abl_l {
                for &js in &sp3_jobs {
                    for it in items_for(js) {
                        sp3_items.push((js, it));
                    }
                    sp3_pds.push((js, Pend { pa: vec![Vec::new(); sh.tm as usize], psa: Vec::new(), pb: vec![Vec::new(); sh.tn as usize], psb: Vec::new() }));
                }
            }
            if use_spread && !self.sp3 {
                sp_items = items_for(s + 1);
            }
            let nw_total = order.len();
            let mut sp3_next = 0usize;
            // jit: the items of sub-step 0 sorted by their first use in this order
            let mut jit_items: Vec<(usize, u8, It)> = Vec::new();
            let mut jit_next = 0usize;
            let mut jit_pd = Pend { pa: vec![Vec::new(); sh.tm as usize], psa: Vec::new(), pb: vec![Vec::new(); sh.tn as usize], psb: Vec::new() };
            if s == 0 && jit_on {
                for it in items_for(0) {
                    let (fu, rank) = match it {
                        It::A(i, _, _) => (order.iter().position(|&(oi, _)| oi == i).unwrap_or(0), 0u8),
                        It::Sa(i) => (order.iter().position(|&(oi, _)| oi == i).unwrap_or(0), 1u8),
                        It::B(j, _) => (order.iter().position(|&(_, oj)| oj == j).unwrap_or(0), 2u8),
                        It::Sb(p) => (order.iter().position(|&(_, oj)| if row1_c { oj / 2 == p } else { oj == p }).unwrap_or(0), 3u8),
                    };
                    jit_items.push((fu, rank, it));
                }
                jit_items.sort_by_key(|&(fu, rank, _)| (fu, rank));
            }
            let jit_look = self.jit0.max(0) as usize;
            for (wi, (i, j)) in order.into_iter().enumerate() {
                while s == 0 && jit_on && jit_next < jit_items.len() && jit_items[jit_next].0 <= wi + jit_look {
                    let it = jit_items[jit_next].2;
                    emit_item(b, 0, it, &mut jit_pd);
                    match it {
                        It::A(ia, _, _) => {
                            if jit_pd.pa[ia as usize].len() == 4 {
                                cur.fa[ia as usize] = Opnd::Val(b.frag_cat(&jit_pd.pa[ia as usize]));
                            }
                        }
                        It::B(jb, _) => {
                            if jit_pd.pb[jb as usize].len() == 2 {
                                cur.fb[jb as usize] = Opnd::Val(b.frag_cat(&jit_pd.pb[jb as usize]));
                            }
                        }
                        It::Sa(ia) => cur.sa[ia as usize] = *jit_pd.psa.last().expect("sa"),
                        It::Sb(pb_) => cur.sb[pb_ as usize] = *jit_pd.psb.last().expect("sb"),
                    }
                    jit_next += 1;
                }
                let acc = self.acc[(i * sh.tn + j) as usize];
                let c_op = if self.zc_first && s == 0 { None } else { Some(Opnd::Var(acc)) };
                let d = b.wmma_scaled(WmmaKind::ScaleF4_32x16x128, cur.fa[i as usize], cur.fb[j as usize], c_op, WmmaScale { sa: cur.sa[i as usize], sb: cur.sb[if row1_c { (j / 2) as usize } else { j as usize }], b_row1: row1_c && j % 2 == 1 });
                b.set_var(acc, Opnd::Val(d));
                if s == 0 && wi as i32 == self.tdmq {
                    if let Some((key, slot, role)) = self.pending_q.take() {
                        self.stage_impl(b, role, &key, &slot);
                    }
                }
                if !sp3_items.is_empty() {
                    // sp3: the loads that reuse the registers of the set read in the PREVIOUS sub-step (s >= 1: the set of sub-step s - 1) start after WMMA 7 of this sub-step (8 WMMAs aged); the first batch over WMMAs
                    // 8 .. 15, the second over 20 .. 27 (s = 0: the sets of sub-steps 1 and 2 are free registers: the vendor's 0 .. 7 / 16 .. 23)
                    let n = sp3_items.len();
                    let half = n / 2;
                    let (b0, b1) = if s == 0 { (0usize, 16usize) } else { (8usize, 20usize) };
                    let gl = nw_total / 4;
                    let due = if wi < b0 {
                        0
                    } else if wi < b0 + gl {
                        ((wi + 1 - b0) * half + gl - 1) / gl
                    } else if wi < b1 {
                        half
                    } else if wi < b1 + gl {
                        half + ((wi + 1 - b1) * (n - half) + gl - 1) / gl
                    } else {
                        n
                    };
                    while sp3_next < due.min(n) {
                        let (js, it) = sp3_items[sp3_next];
                        let pd = &mut sp3_pds.iter_mut().find(|(k, _)| *k == js).expect("sp3 pend").1;
                        emit_item(b, js, it, pd);
                        sp3_next += 1;
                    }
                }
                if use_spread && !self.sp3 {
                    // the vendor's pattern: the first half of the items over WMMAs 0 .. 7, the second half over WMMAs 16 .. 23 (of 32): proportionally for other tile shapes
                    let half = sp_items.len() / 2;
                    let (g0, g1) = (nw_total / 4, nw_total / 4);
                    // items due after WMMA wi: first batch (wi < g0): ceil((wi + 1) * half / g0); second batch (2 g0 <= wi < 3 g0): half + ceil((wi + 1 - 2 g0) * (len - half) / g1)
                    let due = if wi < g0 {
                        ((wi + 1) * half + g0 - 1) / g0
                    } else if wi >= 2 * g0 && wi < 2 * g0 + g1 {
                        half + ((wi + 1 - 2 * g0) * (sp_items.len() - half) + g1 - 1) / g1
                    } else if wi >= 2 * g0 + g1 {
                        sp_items.len()
                    } else {
                        half
                    };
                    while sp_next < due.min(sp_items.len()) {
                        emit_item(b, s + 1, sp_items[sp_next], &mut sp_pd);
                        sp_next += 1;
                    }
                }
            }
            if use_spread && !self.sp3 {
                while sp_next < sp_items.len() {
                    emit_item(b, s + 1, sp_items[sp_next], &mut sp_pd);
                    sp_next += 1;
                }
                spread_next = Some(finish(b, sp_pd));
            }
            if s == 0 {
                // (a stage still pending after the sub-step's WMMAs: issue it now)
                if let Some((key, slot, role)) = self.pending_q.take() {
                    self.stage_impl(b, role, &key, &slot);
                }
            }
            while sp3_next < sp3_items.len() {
                let (js, it) = sp3_items[sp3_next];
                let pd = &mut sp3_pds.iter_mut().find(|(k, _)| *k == js).expect("sp3 pend").1;
                emit_item(b, js, it, pd);
                sp3_next += 1;
            }
            for (js, pd) in sp3_pds.drain(..) {
                let mut f = finish(b, pd);
                if scw_c {
                    f.sa = scw_pre[js as usize].0.clone();
                    f.sb = scw_pre[js as usize].1.clone();
                }
                sp3_ready.push((js, f));
            }
            if self.abl_l && self.sp3 && s + 1 < sh.ks && use_spread {
                spread_next = Some(Frags { fa: cur.fa.clone(), sa: cur.sa.clone(), fb: cur.fb.clone(), sb: cur.sb.clone() });
            } else if self.sp3 && s + 1 < sh.ks && use_spread {
                let pos = sp3_ready.iter().position(|(k, _)| *k == s + 1).expect("sp3: the next sub-step's set is loaded");
                spread_next = Some(sp3_ready.remove(pos).1);
            }
            if s == 0 {
                if let (true, Some((first, _))) = (self.dov, self.first_win) {
                    if let Some((key, slot, role)) = self.pending.take() {
                        // window 0 of a tile: the previous tile''s stores have read the slot this stage overwrites once EVERY wave of EVERY workgroup of the cluster has drained them
                        b.begin_if(Opnd::Val(first));
                        b.wait_tensor(0);
                        b.barrier();
                        b.begin_if(Opnd::Val(self.leader));
                        b.barrier_signal(-3);
                        b.end_if();
                        b.barrier_wait(-3);
                        self.stage_impl(b, role, &key, &slot);
                        b.end_if();
                    }
                }
                if let Some((key, slot, role)) = self.pending.take() {
                    // the deferred stage: the cluster barrier signalled at the end of the previous window (every workgroup has read its slot) must have completed; then the multicast stage goes out
                    b.barrier_wait(-3);
                    self.stage_impl(b, role, &key, &slot);
                }
            }
            if let Some(n) = spread_next {
                cur = n;
            } else if let Some(n) = next {
                cur = n;
            } else if s + 1 < sh.ks && !self.hoist {
                cur = load(b, s + 1);
            }
        }
        if xbub {
            // the next window's sub-step-0 fragments: read now (before the window-end barrier), carried across it
            let f = load(b, 0);
            for (k, o) in f.fa.iter().chain(f.sa.iter()).chain(f.fb.iter()).chain(f.sb.iter()).enumerate() {
                b.set_var(self.xvars[k], *o);
            }
        }
        if let (Some(ovl), true) = (self.ovl.clone(), t.staged) {
            // the previous tile's packed accumulators go out 4 stores per iteration: group g in iteration g of this K loop (only when a previous tile exists)
            let sel = b.bind_i32(amdgpu_dsl::varx(ovl.hp).eq(1).select_i32(amdgpu_dsl::ox(t.it), 1000));
            if ovl.burst {
                let c = b.bind_cond(ev(sel).eq(0));
                b.begin_if(c);
                for g in 0..ovl.groups {
                    ovl.store_group(b, self.pc_c, sh.tm, g);
                }
                b.end_if();
            } else {
                for g in 0..ovl.groups {
                    let c = b.bind_cond(ev(sel).eq(g));
                    b.begin_if(c);
                    ovl.store_group(b, self.pc_c, sh.tm, g);
                    b.end_if();
                }
            }
        }
        if self.stamps && t.staged {
            let t2 = cyc(b);
            if let Some(t1) = self.st_t1.take() {
                let d = b.bind_i32(ev(t2) - ev(t1));
                add_to(b, self.stamp_vars[1], d);
            }
            self.st_t2 = Some(t2);
        }
    }
}
