//! L3b: the tile pipeline driver. The cadence (who stages which tile when, the waits, the barriers, the phase offset of the two wave groups, the peeled
//! last tile, the tile-counter contract) is data (`Cadence`); the kernel supplies only the work of each phase (`PipeBody`). Every (slot, generation) a body
//! sees comes from `TileIt`, so the protocol markers are consistent by construction.
//!
//! `Cadence::TwoPhaseOffset` (the `_vs128` / `_kvsplit` structure, kernels.rs `emit_fmha_vs128_role`):
//! ```text
//! prologue: stage(0) wait_vm(0) | stores | wait_vm(0) wait_lds(0) barrier | [B: barrier] | compute(0) wait_lds(0) barrier
//! loop t:   stage(t+1) | v_phase(t) | wait_vm(0) | wait_lds(0) barrier | m_phase(t) | wait_lds(0) barrier
//! tail:     if partial { iter(masked) } else { iter }  (no stage; the last barrier only in group A: equal barrier counts in both groups)
//! ```
//! `Cadence::OneWindow` (the `_t128` structure, `emit_fmha_t128_role`): a 3-slot ring, one group, one barrier per tile:
//! ```text
//! prologue: stage(0) wait_vm(0) | stage(1) wait_vm(0) | stores | wait_vm(0) wait_lds(0) barrier | compute(0) wait_lds(0)
//! loop t:   stage(t+2) | window(t) | wait_vm(0) wait_lds(0) barrier
//! tail:     if partial { window(masked) } else { window }   (no stage, no barrier)
//! ```

pub use amdgpu_tile::lane::TileIt;
use amdgpu_tile::lane::Role;
use amdgpu_tile::shared::SlotIdx;
use crate::weave::{rotate, Part, RotStage};

/// The `OneWindow` iteration: stage(t+2) | window(t) | complete(t+2) + wait + barrier.
const ONE_WINDOW_PARTS: [Part; 3] = [
    Part { name: "stage", iter: 2, anchor: false },
    Part { name: "window", iter: 0, anchor: false },
    Part { name: "complete_sync", iter: 2, anchor: true },
];

/// The `RegStaged` iteration: key(t+2) | pre_sync(t) | waits + post_wait(t) + barrier | stage(t+2) | M phase(t).
const REG_STAGED_PARTS: [Part; 5] = [
    Part { name: "key", iter: 2, anchor: false },
    Part { name: "pre_sync", iter: 0, anchor: false },
    Part { name: "sync", iter: 2, anchor: true },
    Part { name: "stage", iter: 2, anchor: false },
    Part { name: "m_phase", iter: 0, anchor: false },
];

/// The `TwoPhaseOffset` iteration as rotated parts: stage(t+1) | V phase(t) | complete(t+1) | wait + barrier | M phase(t) | wait (+ barrier).
const TWO_PHASE_PARTS: [Part; 6] = [
    Part { name: "stage", iter: 1, anchor: false },
    Part { name: "v_phase", iter: 0, anchor: false },
    Part { name: "complete", iter: 1, anchor: true },
    Part { name: "mid_sync", iter: 0, anchor: true },
    Part { name: "m_phase", iter: 0, anchor: false },
    Part { name: "end_sync", iter: 0, anchor: true },
];
use amdgpu_dsl::{ev, varx};
use amdgpu_dsl::{DType, Ext, FnBuilder, Opnd, ValueId, VarId, I32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cadence {
    TwoPhaseOffset,
    OneWindow,
    /// 2-slot ring with the operands staged through REGISTERS (the aiter 4-wave GEMM): the body keeps tile t in registers (loop state) and, while
    /// computing it, reloads them in place from the slot of tile t+1; one wait + barrier per tile publishes t+1 and frees the slot of t, which then
    /// receives tile t+2. Two tiles per loop pass with STATIC ring slots (0 then 1: the tile counter is even at the top; the vendor `u2`), the loop
    /// may exit between the two halves:
    /// ```text
    /// prologue: stage(0) | stores | stage(1) | wait_vm(tile1_vm) wait_lds(0) barrier | compute(0) = load tile 0 into registers
    /// loop t:   pre_sync(t) | wait_vm(0) wait_lds(0) post_wait(t) barrier | stage(t+2) -> slot(t) | m_phase(t): MMAs of t + in-place loads of t+1
    /// tail:     m_phase (no loads: `staged` = false)
    /// ```
    RegStaged,
}

/// What a kernel supplies to the pipeline. `role` is the compile-time group tag of the branch being emitted.
pub trait PipeBody {
    /// Issue the copies of tile `key0` (first row) into `slot` for the stages this role produces (e.g. `RowsCopy::issue` on `buf.at(slot)`).
    fn stage(&mut self, b: &mut FnBuilder, role: Role, key0: &I32, slot: &SlotIdx);
    /// The stage issue of a STEADY window of the carry form (`iter_static`: issued at the window start, before `window`). A body may defer it into the window (R-TDM-QUIET: a DS-quiet slot)
    /// and issue it there itself; the prologue / carry / tile-0 stage calls never go through this hook (they sit inside the tile loop's top-level `if`s). Default: `stage`.
    fn stage_steady(&mut self, b: &mut FnBuilder, role: Role, key0: &I32, slot: &SlotIdx) {
        self.stage(b, role, key0, slot)
    }
    /// Called right after the pipeline's `wait_vm(0)` that completes the stage of `slot` (e.g. the VGPR path of the K scales: `ds_write` them now).
    fn stage_complete(&mut self, _b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {}
    /// Constant LDS data written once before the first barrier (Q staging, ones block).
    fn prologue_stores(&mut self, _b: &mut FnBuilder, _role: Role) {}
    /// Work on tile 0 before the loop (e.g. QK(0)); its results usually become loop-state initial values.
    fn prologue_compute(&mut self, b: &mut FnBuilder, role: Role, t0: &TileIt);
    /// Initial values of the body's loop-carried state (called after `prologue_compute`).
    fn loop_state(&mut self, b: &mut FnBuilder) -> Vec<(DType, Opnd)>;
    /// The loop variables of that state, in the same order (called once, right after `begin_loop`).
    fn bind_state(&mut self, vars: &[VarId]);
    /// `zc` (carry form, 2-slot ring): the first window of the tile is PEELED (straight-line, before the loop) and defines every accumulator with a zero-C WMMA: the driver then declares the
    /// body's accumulators undefined (`declare_state_undef`), runs window 0 with `set_zc_first(true)` and starts the pair loop at window 1 (the rotated loop: the pairs (1, 2), (3, 4) .. (nkv - 3, nkv - 2),
    /// the last window peeled: the text does not grow). Default: no.
    fn zc_peel(&self) -> bool {
        false
    }
    /// Declare the loop state's variables; the body may leave some undefined (the accumulators of `zc_peel`). Default: all initialised.
    fn declare_state_undef(&mut self, b: &mut FnBuilder, state: &[(DType, Opnd)]) -> Vec<VarId> {
        b.declare_vars(state)
    }
    /// Told while the peeled first window is emitted (its first WMMAs take C = 0).
    fn set_zc_first(&mut self, _on: bool) {}
    /// `TwoPhaseOffset`: the VALU phase of tile t (between the stage and the first barrier).
    fn v_phase(&mut self, _b: &mut FnBuilder, _role: Role, _t: &TileIt) {}
    /// `TwoPhaseOffset`: the matrix phase (between the two barriers).
    fn m_phase(&mut self, _b: &mut FnBuilder, _role: Role, _t: &TileIt) {}
    /// `OneWindow`: the whole window of tile t.
    fn window(&mut self, _b: &mut FnBuilder, _role: Role, _t: &TileIt) {}
    /// `RegStaged`: register-only work of tile t issued BEFORE the iteration's wait + barrier (e.g. the first MMAs, which then run while the wave
    /// waits for the DMA / the other waves); it must not touch the LDS slots.
    fn pre_sync(&mut self, _b: &mut FnBuilder, _role: Role, _t: &TileIt) {}
    /// `RegStaged`: between the top-of-tile waits and the barrier (work that touches no LDS / VMEM, e.g. MMAs of the register tile)
    fn post_wait(&mut self, _b: &mut FnBuilder, _role: Role, _t: &TileIt) {}
    /// `RegStaged`: wait before the prologue barrier that publishes tile 0 (e.g. `wait_tensor` for TDM-backed bodies).
    fn prologue_rs_wait(&mut self, _b: &mut FnBuilder) {}
    /// `OneWindow` with `Pipeline::lazy_prologue`: complete the prologue's tile 0 while the stages of the next `keep` tiles stay in flight (the tiles after it complete at the end of the first
    /// window: the strict wait there covers them, the relaxed one leaves only the stage just issued). The default is the full completion (every tile), which is always safe.
    fn stage_complete_keep(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx, _keep: u8) {
        self.stage_complete(b, role, slot);
    }
    /// `OneWindow`: told right before every `stage` of the steady loop whether the tile it stages exists (`live`: the wave-uniform condition `t + slots - 1 < nkv`; false in the last `slots - 2`
    /// iterations, whose stage re-reads the clamped last tile). A body may give such a stage an EMPTY extent (a tensor extent of zero rows: the transfer reads nothing, the markers and the
    /// protocol stay unchanged) instead of re-reading the last tile; the default ignores it. The prologue's stages are always live.
    fn stage_live(&mut self, _b: &mut FnBuilder, _live: ValueId) {}
    /// Whether the body uses `stage_live` (the driver computes the condition only then: no cost, no IR change for the others).
    fn wants_stage_live(&self) -> bool {
        false
    }
    /// `OneWindow`: the ring depth the driver runs with (`Pipeline::slots`), told to the body before anything is emitted: a body that waits for "all but the stages still in flight" needs it
    /// (`slots - 2` stages stay in flight at the end of a window).
    fn set_ring_depth(&mut self, _slots: u8) {}
    /// `Pipeline::pair`: told before every window of a two-windows-per-pass loop which of the two fragment sets (0 / 1) the window reads (the peeled windows included).
    fn set_window_parity(&mut self, _p: u8) {}
    /// The prologue's stage of tile 0 into `slot` (default: `stage` of key 0). A body in carry mode (`Pipeline::carry`) issues it only for the first output tile of a persistent loop: later tiles find it already in flight.
    /// `dov`: the (first-window, not-first-window) conditions of the window about to be staged and computed (`it == 0`, `it != 0`), or None
    fn set_first_window_cond(&mut self, _c: Option<(amdgpu_dsl::ValueId, amdgpu_dsl::ValueId)>) {}
    fn stage_tile0(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx) {
        self.stage(b, role, &I32::c(0), slot);
    }
    /// Carry mode, `OneWindow`: at the start of the peeled last window, the free slot receives the first stage of the NEXT output tile (the tile loop's back edge then equals the state after its prologue).
    fn stage_next_tile(&mut self, _b: &mut FnBuilder, _role: Role, _slot: &SlotIdx) {}
    /// Carry with `slots - 1` carried stages (`Pipeline::carry` + `pair`): the prologue's stage `k` (1 .. slots - 2) of the FIRST tile (the other tiles find it carried); default = `stage`.
    fn stage_prologue_k(&mut self, b: &mut FnBuilder, role: Role, key: &I32, slot: &SlotIdx) {
        self.stage(b, role, key, slot)
    }
    /// Carry with `slots - 1` carried stages: the next output tile's stage `j` (its K slice `j`), issued in the tile's window `nkv - slots + 1 + j` into the STATIC slot `j`; default: the single-stage hook for j = 0.
    fn stage_next_tile_j(&mut self, b: &mut FnBuilder, role: Role, slot: &SlotIdx, j: u8) {
        assert!(j == 0, "stage_next_tile_j: a body with more than one carried stage must implement it");
        self.stage_next_tile(b, role, slot)
    }
    /// After the pipeline's last window: drain what the stages left in flight (the last steady iteration stages a clamped tile nothing waits for). A body whose stages are asynchronous writes
    /// into LDS (tensor loads) must wait for them here: a wave must not end with a copy into LDS outstanding (`GV-1250-TDM-DRAIN`).
    fn finish(&mut self, _b: &mut FnBuilder, _role: Role) {}
}

/// The pipeline over `nkv` tiles of `tile_rows` rows (the last one possibly partial: `kv_len` rows in total).
pub struct Pipeline {
    pub cadence: Cadence,
    /// number of tiles (>= 1), wave-uniform
    pub nkv: ValueId,
    /// valid rows in total (the last tile is partial when `kv_len < nkv * tile_rows`)
    pub kv_len: ValueId,
    pub tile_rows: i32,
    /// contract upper bound of the tile counter (e.g. `ceil(SK / 128)`)
    pub nkv_bound: Ext,
    /// ring slot strides whose `slot * stride` offsets (cur, next, n2) are bound at the TOP of every iteration, like the manual `ring()` (otherwise the
    /// first consumer binds them, possibly late in the window: `_t128` measured 4 `v_mul_lo_u32` at the window head). E.g. `vec![32768, 512]`.
    pub prebind: Vec<i64>,
    /// `OneWindow`: vector-memory operations allowed in flight at the end of a window (`s_waitcnt vmcnt(n)` instead of 0): the number of VMEM ops ONE
    /// stage issues per wave, so that the wait completes tile t+1 (published by the barrier) while tile t+2, issued at this window's start, keeps
    /// loading across the next window. Only valid when the body issues no other VMEM in the window and does not use `stage_complete` (the
    /// verifier checks the completion with the counted-vmcnt rule).
    pub vm_inflight: u8,
    /// `TwoPhaseOffset` + `unroll2`: the body stages tile t + 2 itself in its matrix phase (`TileIt::n2` = the static slot of t, generation
    /// t + 2; docs/fmha-replica.md R3 step 5, the vendor's copy distance); the prologue stages tiles 0 and 1, part 0 stages nothing
    pub ahead2: bool,
    /// `RegStaged`: the DMAs of tile 1 (staged after `prologue_stores`) that may still be in flight at the prologue barrier: tile 1 is first read after
    /// the loop's first top-of-tile wait + barrier
    pub late_tile1_vm: u8,
    /// loop-exit bound through read_first_lane (scalar compare)
    pub scalar_exit: bool,
    /// `RegStaged` ring depth: 2 (default) or 3. Depth 3 = a 3-slot ring, three tiles per loop pass with static slots 0 / 1 / 2: iteration t
    /// stages tile t + 3 into the slot of t and its top wait keeps the DMAs of tile t + 2 in flight (`s_waitcnt vmcnt(late_tile1_vm)`: the body
    /// issues exactly `late_tile1_vm` VMEM ops per stage and none elsewhere in the loop); for small tiles whose compute per tile is shorter than
    /// the memory latency.
    pub rs_depth: u8,
    /// `TwoPhaseOffset`: the next tile's key without the clamp to the last tile (inside the loop t + 1 <= nkv - 1 holds; valid only when
    /// every stage reads through a range-checked buffer descriptor, so the verifier needs no clamp for the bounds)
    pub key_unclamped: bool,
    /// `TwoPhaseOffset`: two tiles per loop pass with STATIC ring slots (0 then 1, the vendor kernel's unrolled pair; docs/fmha-replica.md R3 step
    /// 2): an exit after each tile, `idx` records which half the loop left from and the peeled last tile runs in slot `idx`
    pub unroll2: bool,
    /// `OneWindow`: the ring depth (>= 3, default 3). The producer runs `slots - 1` tiles ahead: iteration t stages tile t + slots - 1 into the slot of tile t - 1, and the prologue stages tiles
    /// 0 .. slots - 2. The body's ring must have `slots` slots (a deeper ring hides more tensor-load latency: `slots - 2` windows). The slot index cycles modulo `slots`.
    pub slots: u8,
    /// `OneWindow`: the loop runs TWO windows per pass (the second with a second static fragment set: `PipeBody::set_window_parity`); the number of windows must be even: the pairs cover windows 0 .. nkv - 3, the last two are peeled
    pub pair: bool,
    /// `OneWindow`: issue the prologue's stages back to back and wait only for tile 0 (`PipeBody::stage_complete_keep`): one serialized memory round trip fewer before the loop. The later
    /// prologue tiles are completed by the end of the first window, which waits for everything older than the stage it issued.
    pub lazy_prologue: bool,
    /// `OneWindow`: a persistent tile loop whose tile body starts with its first stage already in flight and ends by issuing the next tile's first stage in the peeled last window (`PipeBody::stage_tile0`, `stage_next_tile`)
    pub carry: bool,
    /// `OneWindow`: assume `0 <= slot counter < slots` at the loop top (a deep ring: the analyzer's widening does not close the cycle for more than 5 slots); off by default so existing certificates keep their facts
    pub bound_slot: bool,
    /// deletion profile (WRONG results): no workgroup barrier at the end of a `OneWindow` iteration
    pub nobar: bool,
    /// carry mode with the drain overlap: the epilogue's tensor stores stay in flight into the next tile; window 0 of the tile (the first of the pair loop, `it == 0`) issues the stage of window 1 in its MIDDLE,
    /// after a workgroup + cluster barrier that follows the drain of the stores (the stage overwrites the ring slot the stores read)
    pub dov: bool,
    /// `OneWindow` (the plain, non-carry loop): the BODY owns the completion of the next tile and the workgroup synchronisation inside its window (`MxGemmCfg::q4`: a split workgroup barrier mid-window, the
    /// next tile's first fragments read behind it), so the driver emits NO `wait + stage_complete + barrier` at the end of a window (the prologue's completions stay)
    pub body_sync: bool,
    /// `OneWindow` (non-carry): compile-time tile count (`nkv = ConstI32(N)`): unrolls the steady loop by `period = slots` (`pair`: `lcm(slots, 2)`) with STATIC ring slots `0 .. slots - 1` and peels the remaining tail windows.
    pub static_nkv: Option<i32>,
    /// `OneWindow` + `pair` (non-carry): `nkv` is a multiple of `slots` (even `slots`, e.g. 4): unrolls the steady loop by `slots` and peels the last `slots` windows, every window in a STATIC ring slot `0 .. slots - 1`.
    pub unroll_r: bool,
    /// Optional pre-declared loop-state variables mutated in place (avoids duplicating accumulator VGPRs when `Pipeline::run` is nested inside a conditional branch).
    pub external_state: Option<Vec<VarId>>,
}

impl Pipeline {
    pub fn new(cadence: Cadence, nkv: ValueId, kv_len: ValueId, tile_rows: i32, nkv_bound: Ext) -> Pipeline {
        assert!(tile_rows > 0 && (tile_rows as u32).is_power_of_two(), "Pipeline: tile rows must be a power of two");
        Pipeline { cadence, nkv, kv_len, tile_rows, nkv_bound, pair: false, bound_slot: false, prebind: Vec::new(), vm_inflight: 0, ahead2: false, late_tile1_vm: 0, scalar_exit: false, key_unclamped: false, rs_depth: 2, unroll2: false, slots: 3, lazy_prologue: false, carry: false, nobar: false, dov: false, body_sync: false, static_nkv: None, unroll_r: false, external_state: None }
    }
    fn lg(&self) -> i32 {
        self.tile_rows.trailing_zeros() as i32
    }

    /// Emits the whole pipeline for one role (call it inside `Roles::each`, or once with `Role::All`), then the body's drain (`PipeBody::finish`).
    pub fn run(&self, b: &mut FnBuilder, role: Role, body: &mut dyn PipeBody) {
        assert!(self.slots >= 2 || self.cadence != Cadence::OneWindow, "Pipeline: OneWindow needs at least 2 ring slots (2: the body reads only the current slot: tile t + 1 is staged into the slot of t - 1 and completed by the end of the window)");
        assert!(self.slots == 3 || self.cadence == Cadence::OneWindow, "Pipeline: `slots` is a OneWindow parameter");
        if self.cadence == Cadence::OneWindow {
            body.set_ring_depth(self.slots);
        } else if self.cadence == Cadence::RegStaged {
            body.set_ring_depth(self.rs_depth);
        }
        self.run_stages(b, role, body);
        body.finish(b, role);
    }

    fn run_stages(&self, b: &mut FnBuilder, role: Role, body: &mut dyn PipeBody) {
        let t0 = TileIt {
            it: Opnd::I32(0),
            cur: SlotIdx::new(0, 0),
            next: SlotIdx::new(1, 1),
            n2: match self.cadence {
                Cadence::OneWindow => Some(SlotIdx::new(self.slots as i32 - 1, self.slots as i32 - 1)),
                Cadence::RegStaged => Some(SlotIdx::new(0, self.rs_depth as i32)),
                Cadence::TwoPhaseOffset => None,
            },
            masked: false,
            staged: true,
            tile_rows: self.tile_rows,
        };
        // ---- prologue ----
        let s0 = SlotIdx::new(0, 0);
        body.stage_tile0(b, role, &s0);
        let lazy = self.lazy_prologue && self.cadence == Cadence::OneWindow;
        if self.cadence != Cadence::RegStaged && !lazy {
            // (RegStaged bodies do not use stage_complete: tile 0 completes at the prologue wait, overlapped with the stores)
            b.wait_vm(0);
            body.stage_complete(b, role, &s0);
        }
        if lazy {
            // tiles 1 .. slots - 2 issued back to back behind tile 0; only tile 0 is waited for here
            for k in 1..(self.slots as i32 - 1) {
                let key = b.let_i32(ev(self.nkv).gt(k).select_i32(k, ev(self.nkv) - 1) << self.lg());
                body.stage_prologue_k(b, role, &key, &SlotIdx::new(k, k));
            }
            b.wait_vm(0);
            body.stage_complete_keep(b, role, &s0, self.slots - 2);
        } else if self.cadence == Cadence::OneWindow {
            // tiles 1 .. slots - 2 (each clamped to the last tile: a one-tile sequence re-stages tile 0 as generation k)
            for k in 1..(self.slots as i32 - 1) {
                let key = b.let_i32(ev(self.nkv).gt(k).select_i32(k, ev(self.nkv) - 1) << self.lg());
                let sk = SlotIdx::new(k, k);
                body.stage(b, role, &key, &sk);
                b.wait_vm(0);
                body.stage_complete(b, role, &sk);
            }
        }
        if self.ahead2 {
            assert!(self.cadence == Cadence::TwoPhaseOffset && self.unroll2, "ahead2: TwoPhaseOffset with unroll2");
            // tile 1 as well (completed by the first iteration's wait: it is the first `next`)
            let key1 = b.let_i32(ev(self.nkv).gt(1).select_i32(1, ev(self.nkv) - 1) << self.lg());
            body.stage(b, role, &key1, &SlotIdx::new(1, 1));
        }
        body.prologue_stores(b, role);
        if self.cadence == Cadence::RegStaged {
            // tile 1 after the prologue stores; it lands behind the first tile and is published by the loop's first top barrier
            let key1 = b.let_i32(ev(self.nkv).gt(1).select_i32(1, ev(self.nkv) - 1) << self.lg());
            body.stage(b, role, &key1, &SlotIdx::new(1, 1));
            if self.rs_depth == 3 {
                // depth 3: tile 2 as well (clamped)
                let key2 = b.let_i32(ev(self.nkv).gt(2).select_i32(2, ev(self.nkv) - 1) << self.lg());
                body.stage(b, role, &key2, &SlotIdx::new(2, 2));
            }
            body.prologue_rs_wait(b);
        }
        // RegStaged: tile 1 (depth 3: and tile 2) is first read after the loop's top-of-tile wait + barrier, so its DMAs may stay in flight here
        let rs_late = if self.rs_depth == 3 { 2 * self.late_tile1_vm } else { self.late_tile1_vm };
        b.wait_vm(if self.cadence == Cadence::RegStaged { rs_late } else { 0 });
        b.wait_lds(0);
        b.barrier();
        if self.cadence == Cadence::TwoPhaseOffset && role == Role::B {
            b.barrier(); // group B runs one phase behind group A (A computes tile 0 before this barrier)
        }
        body.prologue_compute(b, role, &t0);
        b.wait_lds(0);
        if self.cadence == Cadence::TwoPhaseOffset {
            b.barrier();
        }
        // ---- steady loop ----
        let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::I32(0)), (DType::I32, Opnd::I32(0))];
        // the variable inits must be values (materialised before the loop)
        let z = b.c_i32(0);
        inits[0].1 = Opnd::Val(z);
        inits[1].1 = Opnd::Val(z);
        let full_state = body.loop_state(b);
        let state: Vec<(DType, Opnd)> = match &self.external_state {
            Some(ext) => full_state.into_iter().skip(ext.len()).collect(),
            None => full_state,
        };
        let ns = state.len();
        // loop-variable order [it, state.., idx] (the manual kernels' order: measured +2.3 % per-CU on the _vs128 port vs [it, idx, state..])
        let idx0 = inits.pop().expect("idx");
        inits.extend(state);
        inits.push(idx0);
        if self.carry && self.cadence == Cadence::OneWindow && self.slots == 2 {
            // carry mode, 2-slot ring, an even tile count (the host contract): the loop runs PAIRS of windows in the static slots 0 and 1 (tile it even in slot 0), then the steady window of tile nkv - 2 (slot 0) and
            // the last tile nkv - 1 (slot 1) are peeled: the slot of every window, of the carried stage (slot 0) and of the epilogue (slot 1) is static, whatever the tile count
            if body.zc_peel() {
                // the peeled window 0 (zero-C) + the rotated pair loop over the windows 1 .. nkv - 2 + the last window (needs an even nkv >= 4)
                let st: Vec<(DType, Opnd)> = inits[1..1 + ns].to_vec();
                let vs = body.declare_state_undef(b, &st);
                body.bind_state(&vs);
                body.set_zc_first(true);
                self.iter_static(b, role, body, Opnd::I32(0), 0, true);
                body.set_zc_first(false);
                let one = b.c_i32(1);
                let vars = b.begin_loop(&[(DType::I32, Opnd::Val(one))]);
                let it = vars[0];
                b.assume_trusted(
                    it,
                    Ext::c(1),
                    self.nkv_bound.clone(),
                    "tile counter (tile::Pipeline, zc rotated loop): starts at 1 and the loop exits at it >= nkv - 1, so the body only runs with it <= nkv - 3 (a pair (it, it + 1) of windows <= nkv - 2)",
                );
                self.iter_static(b, role, body, Opnd::Var(it), 1, true);
                let it1 = b.bind_i32(varx(it) + 1);
                self.iter_static(b, role, body, Opnd::Val(it1), 0, true);
                let it2 = b.bind_i32(varx(it) + 2);
                b.set_var(it, Opnd::Val(it2));
                let nkv_m2 = b.let_i32(ev(self.nkv) - 2);
                let stop = b.bind_cond(!ev(it2).lt(&nkv_m2));
                b.break_if(stop);
                b.end_loop();
                self.iter_static(b, role, body, Opnd::Var(it), 1, false);
                return;
            }
            let vars = b.begin_loop(&inits);
            let (it, _idx) = (vars[0], vars[1 + ns]);
            body.bind_state(&vars[1..1 + ns]);
b.assume_trusted(
            it,
            Ext::c(0),
            self.nkv_bound.clone(),
            "tile counter (tile::Pipeline): starts at 0 and the loop exits at it >= nkv - 1, so the body only runs with it <= nkv - 2 <= ceil(rows / tile_rows); the guard compares against a derived value the interval engine cannot relate to the bound",
        );
            self.iter_static(b, role, body, Opnd::Var(it), 0, true);
            let it1 = b.bind_i32(varx(it) + 1);
            self.iter_static(b, role, body, Opnd::Val(it1), 1, true);
            let it2 = b.bind_i32(varx(it) + 2);
            b.set_var(it, Opnd::Val(it2));
            let nkv_m2 = b.let_i32(ev(self.nkv) - 2);
            let stop = b.bind_cond(!ev(it2).lt(&nkv_m2));
            b.break_if(stop);
            b.end_loop();
            self.iter_static(b, role, body, Opnd::Var(it), 0, true);
            let itl = b.bind_i32(varx(it) + 1);
            self.iter_static(b, role, body, Opnd::Val(itl), 1, false);
            return;
        }
        if let Some(nkv_c) = self.static_nkv.filter(|_| self.cadence == Cadence::OneWindow && !self.carry) {
            let r = self.slots as i32;
            let peel_min = if self.pair { 2 } else { 1 };
            let period = if self.pair && r % 2 != 0 { 2 * r } else { r };
            if nkv_c >= peel_min + period {
                let full = ((nkv_c - peel_min) / period) * period;
                let vars = b.begin_loop(&inits);
                let (it, idx) = (vars[0], vars[1 + ns]);
                if let Some(ref ext) = self.external_state {
                    let mut bound = ext.clone();
                    bound.extend_from_slice(&vars[1..1 + ns]);
                    body.bind_state(&bound);
                } else {
                    body.bind_state(&vars[1..1 + ns]);
                }
                b.assume_trusted(
                    it,
                    Ext::c(0),
                    Ext::c((nkv_c - 1) as i64),
                    "tile counter (tile::Pipeline, static_nkv): ranges over 0 ..= nkv_c - 1 across the loop and peeled tail",
                );
                for p in 0..period {
                    body.set_window_parity((p % 2) as u8);
                    let _ = self.iter(b, role, body, it, idx, false, true, true, None, Some(p % r));
                    let it_x = b.bind_i32(varx(it) + 1);
                    b.set_var(it, it_x);
                }
                let stop_s = b.bind_cond(!varx(it).lt(full));
                b.break_if(stop_s);
                b.end_loop();
                for w in 0..(nkv_c - full) {
                    let step = full + w;
                    let is_last = step == nkv_c - 1;
                    body.set_window_parity((step % 2) as u8);
                    let last_barrier = !is_last || role != Role::B;
                    if is_last {
                        let is_tail = b.bind_cond(ev(self.kv_len).lt(nkv_c * self.tile_rows));
                        b.begin_if(is_tail);
                        let _ = self.iter(b, role, body, it, idx, true, false, last_barrier, None, Some(step % r));
                        b.else_();
                        let _ = self.iter(b, role, body, it, idx, false, false, last_barrier, None, Some(step % r));
                        b.end_if();
                    } else {
                        let _ = self.iter(b, role, body, it, idx, false, true, last_barrier, None, Some(step % r));
                        let it_w = b.bind_i32(varx(it) + 1);
                        b.set_var(it, it_w);
                    }
                }
                return;
            }
        }
        if let Some(nkv_c) = self.static_nkv.filter(|_| self.cadence == Cadence::RegStaged) {
            let period = self.rs_depth as i32;
            if nkv_c >= 1 + period {
                let full = ((nkv_c - 1) / period) * period;
                let vars = b.begin_loop(&inits);
                let it = vars[0];
                body.bind_state(&vars[1..1 + ns]);
                b.assume_trusted(
                    it,
                    Ext::c(0),
                    Ext::c(full as i64),
                    "tile counter (tile::Pipeline, static_nkv RegStaged): starts at 0, steps by period, and exits at it == full",
                );
                for p in 0..period {
                    let it_op = if p == 0 { Opnd::Var(it) } else { Opnd::Val(b.bind_i32(varx(it) + p)) };
                    self.iter_rs(b, role, body, it_op, Opnd::I32(p), false, true);
                }
                let it_nx = b.bind_i32(varx(it) + period);
                b.set_var(it, it_nx);
                let stop_s = b.bind_cond(!varx(it).lt(full));
                b.break_if(stop_s);
                b.end_loop();
                for w in 0..(nkv_c - full) {
                    let step = full + w;
                    let is_last = step == nkv_c - 1;
                    let it_op = if w == 0 { Opnd::Var(it) } else { Opnd::Val(b.bind_i32(varx(it) + w)) };
                    if is_last {
                        let is_tail = b.bind_cond(ev(self.kv_len).lt(nkv_c * self.tile_rows));
                        b.begin_if(is_tail);
                        self.iter_rs(b, role, body, it_op, Opnd::I32(step % period), true, false);
                        b.else_();
                        self.iter_rs(b, role, body, it_op, Opnd::I32(step % period), false, false);
                        b.end_if();
                    } else {
                        self.iter_rs(b, role, body, it_op, Opnd::I32(step % period), false, true);
                    }
                }
                return;
            }
        }
        let vars = b.begin_loop(&inits);
        let (it, idx) = (vars[0], vars[1 + ns]);
        if let Some(ref ext) = self.external_state {
            let mut bound = ext.clone();
            bound.extend_from_slice(&vars[1..1 + ns]);
            body.bind_state(&bound);
        } else {
            body.bind_state(&vars[1..1 + ns]);
        }
        b.assume_trusted(
            it,
            Ext::c(0),
            self.nkv_bound.clone(),
            "tile counter (tile::Pipeline): starts at 0 and the loop exits at it >= nkv - 1, so the body only runs with it <= nkv - 2 <= ceil(rows / tile_rows); the guard compares against a derived value the interval engine cannot relate to the bound",
        );
        if self.cadence == Cadence::OneWindow && !self.carry && self.bound_slot {
            // the ring slot counter cycles 0 .. slots - 1 (a deep ring: the analyzer's widening does not close the cycle for slots > 5)
            b.assume(Opnd::Var(idx), Ext::c(0), Ext::c(self.slots as i64 - 1));
        }
        // wave-uniform: read_first_lane keeps the loop-exit compare scalar (s_cmp + s_cbranch_scc instead of v_cmp -> vcc + hazard nops)
        let lim = if self.pair { if self.carry || self.unroll_r { self.slots as i32 } else { 2 } } else { 1 };
        let nkv_m1 = if self.scalar_exit {
            let v = b.bind_i32(ev(self.nkv) - lim);
            let s = b.read_first_lane(v);
            ev(s)
        } else {
            b.let_i32(ev(self.nkv) - lim)
        };
        let stop = b.bind_cond(!varx(it).lt(&nkv_m1));
        b.break_if(stop);
        if self.cadence == Cadence::RegStaged && self.rs_depth == 3 {
            // depth 3: tiles it, it + 1, it + 2 in slots 0, 1, 2; `idx` = the slot the loop left from
            self.iter_rs(b, role, body, Opnd::Var(it), Opnd::I32(0), false, true);
            let one = b.c_i32(1);
            b.set_var(idx, one);
            let mid = b.bind_i32(varx(it) + 1);
            let stop1 = b.bind_cond(!ev(mid).lt(&nkv_m1));
            b.break_if(stop1);
            self.iter_rs(b, role, body, Opnd::Val(mid), Opnd::I32(1), false, true);
            let two = b.c_i32(2);
            b.set_var(idx, two);
            let mid2 = b.bind_i32(varx(it) + 2);
            let stop2 = b.bind_cond(!ev(mid2).lt(&nkv_m1));
            b.break_if(stop2);
            self.iter_rs(b, role, body, Opnd::Val(mid2), Opnd::I32(2), false, true);
            let zero = b.c_i32(0);
            b.set_var(idx, zero);
            let it3 = b.bind_i32(varx(it) + 3);
            b.set_var(it, it3);
            let stop3 = b.bind_cond(!ev(it3).lt(&nkv_m1));
            b.break_if(stop3);
            b.end_loop();
            let it_t = b.bind_i32(varx(it) + varx(idx));
            let is_tail = b.bind_cond(ev(self.kv_len).lt((ev(it_t) << self.lg()) + self.tile_rows));
            b.begin_if(is_tail);
            self.iter_rs(b, role, body, Opnd::Val(it_t), Opnd::Var(idx), true, false);
            b.else_();
            self.iter_rs(b, role, body, Opnd::Val(it_t), Opnd::Var(idx), false, false);
            b.end_if();
            return;
        }
        if self.cadence == Cadence::RegStaged {
            // `it` steps by 2 per pass (an affine counter for the protocol model); `idx` = which half the loop left from (0: after the pass, 1:
            // between the halves) - the last tile is it + idx, in slot idx
            // first half: tile `it` (even) in slot 0
            self.iter_rs(b, role, body, Opnd::Var(it), Opnd::I32(0), false, true);
            let one = b.c_i32(1);
            b.set_var(idx, one);
            let mid = b.bind_i32(varx(it) + 1);
            let stop1 = b.bind_cond(!ev(mid).lt(&nkv_m1));
            b.break_if(stop1);
            // second half: tile it + 1 (odd) in slot 1
            self.iter_rs(b, role, body, Opnd::Val(mid), Opnd::I32(1), false, true);
            let zero = b.c_i32(0);
            b.set_var(idx, zero);
            let it2 = b.bind_i32(varx(it) + 2);
            b.set_var(it, it2);
            let stop2 = b.bind_cond(!ev(it2).lt(&nkv_m1));
            b.break_if(stop2);
            b.end_loop();
            let it_t = b.bind_i32(varx(it) + varx(idx));
            let is_tail = b.bind_cond(ev(self.kv_len).lt((ev(it_t) << self.lg()) + self.tile_rows));
            b.begin_if(is_tail);
            self.iter_rs(b, role, body, Opnd::Val(it_t), Opnd::Var(idx), true, false);
            b.else_();
            self.iter_rs(b, role, body, Opnd::Val(it_t), Opnd::Var(idx), false, false);
            b.end_if();
            return;
        }
        if self.cadence == Cadence::TwoPhaseOffset && self.unroll2 {
            // first half: tile `it` (even) in slot 0
            self.iter_tp2(b, role, body, Opnd::Var(it), Opnd::I32(0), false, true, true);
            let one = b.c_i32(1);
            b.set_var(idx, one);
            let mid = b.bind_i32(varx(it) + 1);
            let stop1 = b.bind_cond(!ev(mid).lt(&nkv_m1));
            b.break_if(stop1);
            // second half: tile it + 1 (odd) in slot 1
            self.iter_tp2(b, role, body, Opnd::Val(mid), Opnd::I32(1), false, true, true);
            let zero = b.c_i32(0);
            b.set_var(idx, zero);
            let it2 = b.bind_i32(varx(it) + 2);
            b.set_var(it, it2);
            let stop2 = b.bind_cond(!ev(it2).lt(&nkv_m1));
            b.break_if(stop2);
            b.end_loop();
            // the last tile: it + idx, in slot idx. One drain per exit with its STATIC slot (the vendor's drain1 / drain0): `if (idx == 1)
            // {drain in slot 1} else {drain in slot 0}`; the back-end Weaver threads each exit edge (known `idx`) straight to its drain
            let last_barrier = role != Role::B;
            // `0 < idx` (idx is 0 / 1): a less-than compare, which the back-end jump threading folds per edge (`jthread`)
            let which = b.bind_cond(I32::c(0).lt(varx(idx)));
            b.begin_if(which);
            for k in [1, 0] {
                let it_t = b.bind_i32(varx(it) + k);
                let is_tail = b.bind_cond(ev(self.kv_len).lt((ev(it_t) << self.lg()) + self.tile_rows));
                b.begin_if(is_tail);
                self.iter_tp2(b, role, body, Opnd::Val(it_t), Opnd::I32(k), true, false, last_barrier);
                b.else_();
                self.iter_tp2(b, role, body, Opnd::Val(it_t), Opnd::I32(k), false, false, last_barrier);
                b.end_if();
                if k == 1 {
                    b.else_();
                }
            }
            b.end_if();
            return;
        }
        if self.pair {
            // two windows per pass (fragment sets 0 and 1), then the two last windows peeled: nkv - 2 (set 0, a steady window) and nkv - 1 (set 1, the last)
            if !self.carry && !self.unroll_r {
                b.tile_trust_periodic("the ring slot of a window is (window mod slots) by construction: one cycling counter advanced by +1 (mod slots) twice per pass; the protocol repeats with the period lcm(slots, 2) windows, fully covered by the simulated iterations");
            }
            if self.carry || self.unroll_r {
                // carry / unroll_r (R-slot ring, nkv a multiple of R by construction: R windows per pass + R peeled): every window has a STATIC slot and parity
                let r = self.slots as i32;
                for p in 0..r {
                    body.set_window_parity((p % 2) as u8);
                    let _ = self.iter(b, role, body, it, idx, false, true, true, None, Some(p));
                    let it_x = b.bind_i32(varx(it) + 1);
                    b.set_var(it, it_x);
                }
            } else {
                for p in 0..2u8 {
                    body.set_window_parity(p);
                    let i_x = self.iter(b, role, body, it, idx, false, true, true, None, None);
                    b.set_var(idx, i_x);
                    let it_x = b.bind_i32(varx(it) + 1);
                    b.set_var(it, it_x);
                }
            }
            let stop_p = b.bind_cond(!varx(it).lt(&nkv_m1));
            b.break_if(stop_p);
            b.end_loop();
            if self.carry || self.unroll_r {
                // carry / unroll_r: the last `slots` windows are peeled (static parity 0, 1, 0, 1 ..) in STATIC slots 0 .. slots - 1
                let r = self.slots as i32;
                for w in 0..r {
                    body.set_window_parity((w % 2) as u8);
                    let cj = if !self.carry || w == 0 { None } else { Some((w - 1) as u8) };
                    let is_last = w == r - 1;
                    let last_b = self.carry || !is_last || role != Role::B;
                    let _ = self.iter(b, role, body, it, idx, false, !is_last, last_b, cj, Some(w));
                    if self.carry || !is_last {
                        let it_w = b.bind_i32(varx(it) + 1);
                        b.set_var(it, it_w);
                    }
                }
                return;
            }
            body.set_window_parity(0);
            let i_c = self.iter(b, role, body, it, idx, false, true, true, None, None);
            b.set_var(idx, i_c);
            let it_c = b.bind_i32(varx(it) + 1);
            b.set_var(it, it_c);
            body.set_window_parity(1);
            let last_barrier = role != Role::B;
            let is_tail = b.bind_cond(ev(self.kv_len).lt((varx(it) << self.lg()) + self.tile_rows));
            b.begin_if(is_tail);
            self.iter(b, role, body, it, idx, true, false, last_barrier, None, None);
            b.else_();
            self.iter(b, role, body, it, idx, false, false, last_barrier, None, None);
            b.end_if();
            return;
        }
        let i_next = self.iter(b, role, body, it, idx, false, true, true, None, None);
        b.set_var(idx, i_next);
        let it_next = b.bind_i32(varx(it) + 1);
        b.set_var(it, it_next);
        let stop2 = b.bind_cond(!ev(it_next).lt(&nkv_m1));
        b.break_if(stop2);
        b.end_loop();
        // ---- peeled last tile ----
        let is_tail = b.bind_cond(ev(self.kv_len).lt((varx(it) << self.lg()) + self.tile_rows));
        let last_barrier = role != Role::B;
        b.begin_if(is_tail);
        self.iter(b, role, body, it, idx, true, false, last_barrier, None, None);
        b.else_();
        self.iter(b, role, body, it, idx, false, false, last_barrier, None, None);
        b.end_if();
    }

    /// One `OneWindow` iteration of tile `it` in the STATIC ring slot `slot` of a 2-slot ring (carry mode); the peeled last window (`staged` = false) issues the next output tile's first stage.
    #[allow(clippy::too_many_arguments)]
    fn iter_static(&self, b: &mut FnBuilder, role: Role, body: &mut dyn PipeBody, it: Opnd, slot: i32, staged: bool) {
        let nkv = ev(self.nkv);
        let other = 1 - slot;
        let it_p1 = b.let_i32(amdgpu_dsl::ox(it) + 1);
        let t = TileIt { it, cur: SlotIdx::new(slot, it), next: SlotIdx::new(other, b.bind_opnd(&it_p1)), n2: Some(SlotIdx::new(other, b.bind_opnd(&it_p1))), masked: false, staged, tile_rows: self.tile_rows };
        self.prebind(b, &t);
        if !staged && self.carry {
            body.stage_next_tile(b, role, &t.next);
        }
        let n2 = t.n2.clone().expect("n2");
        let stage_sel = if staged { RotStage::Steady } else { RotStage::Epilogue };
        let (lg, vm) = (self.lg(), self.vm_inflight);
        let body_wants_live = body.wants_stage_live();
        if self.dov && staged && slot == 0 {
            let f = b.bind_cond(amdgpu_dsl::ox(it).eq(0));
            let nf = b.bind_cond(amdgpu_dsl::ox(it).ne(0));
            body.set_first_window_cond(Some((f, nf)));
        }
        rotate(b, &ONE_WINDOW_PARTS, stage_sel, None, &mut |b, i| match i {
            0 => {
                let key_n2 = b.let_i32(it_p1.lt(&nkv).select_i32(&it_p1, &nkv - 1) << lg);
                if body_wants_live {
                    let live = b.bind_cond(it_p1.lt(&nkv));
                    body.stage_live(b, live);
                }
                body.stage_steady(b, role, &key_n2, &n2);
            }
            1 => body.window(b, role, &t),
            2 => {
                b.wait_vm(vm);
                body.stage_complete(b, role, &n2);
                b.wait_lds(0);
                if !self.nobar {
                    b.barrier();
                }
            }
            _ => unreachable!(),
        });
        body.set_first_window_cond(None);
    }

    fn prebind(&self, b: &mut FnBuilder, t: &TileIt) {
        for s in &self.prebind {
            t.cur.off_v(b, *s);
            t.next.off_v(b, *s);
            if let Some(n2) = &t.n2 {
                n2.off_v(b, *s);
            }
        }
    }

    /// One `TwoPhaseOffset` iteration of tile `it` (a bound value) in the static ring slot `slot` (`unroll2`); the same rotated weave as `iter`.
    #[allow(clippy::too_many_arguments)]
    fn iter_tp2(&self, b: &mut FnBuilder, role: Role, body: &mut dyn PipeBody, it: Opnd, slot: Opnd, masked: bool, staged: bool, last_barrier: bool) {
        let nkv = ev(self.nkv);
        let other = match slot {
            Opnd::I32(k) => Opnd::I32(1 - k),
            o => b.bind_opnd(&(amdgpu_dsl::ox(o) ^ 1)),
        };
        let it_p1 = b.let_i32(amdgpu_dsl::ox(it) + 1);
        let nn = it_p1.lt(&nkv).select_i32(&it_p1, &nkv - 1);
        let n2 = if self.ahead2 { let it_p2 = b.let_i32(amdgpu_dsl::ox(it) + 2); Some(SlotIdx::new(slot, b.bind_opnd(&it_p2))) } else { None };
        let t = TileIt { it, cur: SlotIdx::new(slot, it), next: SlotIdx::new(other, b.bind_opnd(&it_p1)), n2, masked, staged, tile_rows: self.tile_rows };
        self.prebind(b, &t);
        let stage_sel = if staged { RotStage::Steady } else { RotStage::Epilogue };
        let (lg, unclamped, ahead2) = (self.lg(), self.key_unclamped, self.ahead2);
        rotate(b, &TWO_PHASE_PARTS, stage_sel, None, &mut |b, i| match i {
            0 if ahead2 => {}
            0 => {
                let k = if unclamped { b.let_i32((amdgpu_dsl::ox(it) + 1) << lg) } else { b.let_i32(nn.clone() << lg) };
                body.stage(b, role, &k, &t.next);
            }
            1 => body.v_phase(b, role, &t),
            2 => {
                b.wait_vm(0);
                body.stage_complete(b, role, &t.next);
            }
            3 => {
                b.wait_lds(0);
                b.barrier();
            }
            4 => body.m_phase(b, role, &t),
            5 => {
                b.wait_lds(0);
                if last_barrier {
                    b.barrier();
                }
            }
            _ => unreachable!(),
        });
    }

    /// One `RegStaged` iteration of tile `it` (a bound value) in the static ring slot `slot`.
    fn iter_rs(&self, b: &mut FnBuilder, role: Role, body: &mut dyn PipeBody, it: Opnd, slot: Opnd, masked: bool, staged: bool) {
        let nkv = ev(self.nkv);
        let it_p1 = b.let_i32(amdgpu_dsl::ox(it) + 1);
        let d3 = self.rs_depth == 3;
        // the tile staged in this iteration: t + depth, into the slot of t
        let it_p2 = b.let_i32(amdgpu_dsl::ox(it) + if d3 { 3 } else { 2 });
        let other = match (slot, d3) {
            (Opnd::I32(k), false) => Opnd::I32(1 - k),
            (Opnd::I32(k), true) => Opnd::I32((k + 1) % 3),
            (o, false) => b.bind_opnd(&(amdgpu_dsl::ox(o) ^ 1)),
            (o, true) => b.bind_opnd(&amdgpu_dsl::ox(o).lt(2).select_i32(amdgpu_dsl::ox(o) + 1, 0)),
        };
        let t = TileIt {
            it,
            cur: SlotIdx::new(slot, it),
            next: SlotIdx::new(other, b.bind_opnd(&it_p1)),
            n2: Some(SlotIdx::new(slot, b.bind_opnd(&it_p2))),
            masked,
            staged,
            tile_rows: self.tile_rows,
        };
        self.prebind(b, &t);
        // rotated weave: the t+2 key (scalar, before the waits: right after the barrier the stage's first DMA issues at once, the vendor order),
        // the sync with the work issued after the waits, and the staging of t+2 run two iterations ahead (`iter` +2)
        let stage_sel = if staged { RotStage::Steady } else { RotStage::Epilogue };
        let lg = self.lg();
        let mut key_n2: Option<I32> = None;
        rotate(b, &REG_STAGED_PARTS, stage_sel, None, &mut |b, i| match i {
            0 => key_n2 = Some(b.let_i32(it_p2.lt(&nkv).select_i32(&it_p2, &nkv - 1) << lg)),
            1 => body.pre_sync(b, role, &t),
            2 => {
                // (depth 3: the DMAs of t + 2, issued in the previous iteration, stay in flight)
                b.wait_vm(if d3 { self.late_tile1_vm } else { 0 });
                b.wait_lds(0);
                body.post_wait(b, role, &t);
                b.barrier();
            }
            3 => body.stage(b, role, key_n2.as_ref().expect("key"), t.n2.as_ref().expect("n2")),
            4 => body.m_phase(b, role, &t),
            _ => unreachable!(),
        });
    }

    /// One iteration; returns the next ring index.
    #[allow(clippy::too_many_arguments)]
    fn iter(&self, b: &mut FnBuilder, role: Role, body: &mut dyn PipeBody, it: VarId, idx: VarId, masked: bool, staged: bool, last_barrier: bool, carry_j: Option<u8>, static_slot: Option<i32>) -> ValueId {
        let nkv = ev(self.nkv);
        match self.cadence {
            Cadence::TwoPhaseOffset => {
                let i1 = b.bind_i32(varx(idx) ^ 1);
                let it_p1 = b.let_i32(varx(it) + 1);
                let nn = it_p1.lt(&nkv).select_i32(&it_p1, &nkv - 1);
                let t = TileIt {
                    it: Opnd::Var(it),
                    cur: SlotIdx::new(idx, it),
                    next: SlotIdx::new(i1, b.bind_opnd(&it_p1)),
                    n2: None,
                    masked,
                    staged,
                    tile_rows: self.tile_rows,
                };
                self.prebind(b, &t);
                // the iteration as a rotated weave: the staging of tile t+1 (and its completion) runs one iteration ahead (`iter` +1), so the
                // peeled last iteration (`staged` = false) is the epilogue of the rotation; waits and barriers are anchors
                let stage_sel = if staged { RotStage::Steady } else { RotStage::Epilogue };
                let (lg, unclamped) = (self.lg(), self.key_unclamped);
                rotate(b, &TWO_PHASE_PARTS, stage_sel, None, &mut |b, i| match i {
                    0 => {
                        let k = if unclamped { b.let_i32((varx(it) + 1) << lg) } else { b.let_i32(nn.clone() << lg) };
                        body.stage(b, role, &k, &t.next);
                    }
                    1 => body.v_phase(b, role, &t),
                    2 => {
                        b.wait_vm(0);
                        body.stage_complete(b, role, &t.next);
                    }
                    3 => {
                        b.wait_lds(0);
                        b.barrier();
                    }
                    4 => body.m_phase(b, role, &t),
                    5 => {
                        b.wait_lds(0);
                        if last_barrier {
                            b.barrier();
                        }
                    }
                    _ => unreachable!(),
                });
                i1
            }
            // RegStaged runs two tiles per pass with static slots (`iter_rs`)
            Cadence::RegStaged => unreachable!("Pipeline: RegStaged iterations are emitted by iter_rs"),
            Cadence::OneWindow => {
                let d = self.slots as i32;
                let it_p1 = b.let_i32(varx(it) + 1);
                // the tile staged in this iteration: t + slots - 1 (t + 2 in the default 3-slot ring), into the slot of t - 1
                let it_p2 = b.let_i32(varx(it) + (d - 1));
                let (t, i1) = if let Some(p) = static_slot {
                    // static slots (the carry / static_nkv forms): window slot p, next (p + 1) mod d, the staged tile (p + d - 1) mod d
                    (
                        TileIt {
                            it: Opnd::Var(it),
                            cur: SlotIdx::new(p, it),
                            next: SlotIdx::new((p + 1) % d, b.bind_opnd(&it_p1)),
                            n2: Some(SlotIdx::new((p + d - 1) % d, b.bind_opnd(&it_p2))),
                            masked,
                            staged,
                            tile_rows: self.tile_rows,
                        },
                        b.c_i32((p + 1) % d),
                    )
                } else {
                    let i1 = b.bind_i32(varx(idx).lt(d - 1).select_i32(varx(idx) + 1, 0));
                    let i2 = b.bind_i32(I32::c(0).lt(varx(idx)).select_i32(varx(idx) - 1, d - 1));
                    (
                        TileIt {
                            it: Opnd::Var(it),
                            cur: SlotIdx::new(idx, it),
                            next: SlotIdx::new(i1, b.bind_opnd(&it_p1)),
                            n2: Some(SlotIdx::new(i2, b.bind_opnd(&it_p2))),
                            masked,
                            staged,
                            tile_rows: self.tile_rows,
                        },
                        i1,
                    )
                };
                self.prebind(b, &t);
                if !staged && self.carry && carry_j.is_none() {
                    // the peeled last window: the free slot (the one the previous window read) takes the first stage of the next output tile
                    body.stage_next_tile(b, role, &t.next);
                }
                if let (Some(j), false) = (carry_j, staged) {
                    // the last window of a multi-stage carry: stage `j` of the next tile (the window loads no fragments, so the stage part of the rotated weave is skipped)
                    body.stage_next_tile_j(b, role, t.n2.as_ref().expect("n2"), j);
                }
                let n2 = t.n2.clone().expect("n2");
                // rotated weave: the staging of tile t+2 and its completion run two iterations ahead (`iter` +2)
                let stage_sel = if staged { RotStage::Steady } else { RotStage::Epilogue };
                let (lg, vm) = (self.lg(), self.vm_inflight);
                let body_wants_live = body.wants_stage_live();
                rotate(b, &ONE_WINDOW_PARTS, stage_sel, None, &mut |b, i| match i {
                    0 => {
                        if let Some(j) = carry_j {
                            // a window of the multi-stage carry: the next tile's stage j instead of this tile's clamped stage
                            body.stage_next_tile_j(b, role, &n2, j);
                        } else {
                            let key_n2 = b.let_i32(it_p2.lt(&nkv).select_i32(&it_p2, &nkv - 1) << lg);
                            if body_wants_live {
                                let live = b.bind_cond(it_p2.lt(&nkv));
                                body.stage_live(b, live);
                            }
                            body.stage(b, role, &key_n2, &n2);
                        }
                    }
                    1 => body.window(b, role, &t),
                    2 => {
                        if !self.body_sync {
                            b.wait_vm(vm);
                            body.stage_complete(b, role, &n2);
                            b.wait_lds(0);
                            if !self.nobar {
                                b.barrier();
                            }
                        }
                    }
                    _ => unreachable!(),
                });
                i1
            }
        }
    }
}
