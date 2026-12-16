//! BM128 W16 scheduling and placement. `aid_control` packs b[29:28], F[27:20]
//! and page phases [19:0] (zero for route-only). `aid_hw` instead takes
//! `hw_placement` with reverse[20] and the same phases; `route_hw` takes no
//! extra argument. `woa_w_hw` keeps `route_hw` routing and A/SA layout.
//! Its `woa_weight_map` selects W pages [15:0] and SW [16]. For opposite
//! placement the host complements all 17 bits both when packing and at launch.
//! `wqb_w_hw` and `wob_w_hw` likewise map only their own W/SW pair, with
//! 20 W page bits and one SW bit. Opposite placement complements all 21
//! bits at packing and launch; bit 20 never reverses the route here.
//! `pv_hi_hw` uses `route_hw` routing and maps only upper S3 PV. The host
//! complements phases [15:0] for reverse; bit 16 selects linear addressing.
//! Joint modes keep the forward route and index a 32-byte scratch record:
//! WQ_B, WO_A, WO_B, arena, auxiliary phases, then three reserved words.
//! Complement placement at both endpoints, never the task direction.

use amdgpu_dsl::{ev, DType, FnBuilder, MemTy, Op, ValueId, I32};

use super::{scr_load_c, scr_store_c, MonoCtx, COLD_NT, OOB_OFF, RW_DEV};

const KA_AID_CONTROL: u32 = 284;

#[derive(Clone, Copy)]
pub enum WoaMode {
    Baseline,
    Route,
    Aid,
    Gl2,
    AidGl2,
    S5,
    AidS5,
    RouteHw,
    AidHw,
    WeightHw,
    WqbWeightHw,
    WobWeightHw,
    PvHiHw,
    JointHw,
    /// Split Q/Y multicast candidate for static verification only. Never launch.
    JointQyHw,
}

impl WoaMode {
    pub fn uses_hw(self) -> bool {
        matches!(self, Self::RouteHw | Self::AidHw | Self::PvHiHw) || self.weight_only().is_some() || self.joint()
    }

    pub(super) fn joint(self) -> bool {
        matches!(self, Self::JointHw | Self::JointQyHw)
    }

    pub(super) fn weight_only(self) -> Option<Weight> {
        match self {
            Self::WeightHw => Some(Weight::Woa),
            Self::WqbWeightHw => Some(Weight::Wqb),
            Self::WobWeightHw => Some(Weight::Wob),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Weight {
    Woa,
    Wqb,
    Wob,
}

impl Weight {
    pub(super) fn k_cols(self) -> i32 {
        match self {
            Self::Woa => 4096,
            Self::Wqb => 1280,
            Self::Wob => 8192,
        }
    }

    pub(super) fn scale_bytes(self, mode: WoaMode) -> u32 {
        match self {
            Self::Woa => 8 * 32 * 128,
            Self::Wqb | Self::Wob if mode.joint() || mode.weight_only() == Some(self) => 65536,
            _ => 40960,
        }
    }

    pub(super) fn joint_index(self) -> u32 {
        match self {
            Self::Wqb => 0,
            Self::Woa => 1,
            Self::Wob => 2,
        }
    }

    pub(super) fn load_map(self, b: &mut FnBuilder) -> ValueId {
        let (name, bits) = match self {
            Self::Woa => ("woa_weight_map", 17),
            Self::Wqb => ("wqb_weight_map", 21),
            Self::Wob => ("wob_weight_map", 21),
        };
        b.arg(name, DType::I32, KA_AID_CONTROL, 4);
        b.ka_range(KA_AID_CONTROL, 0, (1 << bits) - 1);
        b.let_(Op::KernargI32 { offset: KA_AID_CONTROL })
    }
}

// For six-bit v, only 16, 32 and 48 use -pipe mod 8 (v=0 also gives zero).
// The only tested odd queue is v=1, with rotation -4 mod 8.
fn hw_tag(v: ValueId) -> I32 {
    let pipe_rotation = (-ev(v).lshr(4)) & 7;
    let rotation = (ev(v) & 15).eq(0).select_i32(pipe_rotation, ev(v).eq(1).select_i32(4, 0));
    0x400 + 8 * ev(v) + rotation
}

fn hw_store_offset(lane: ValueId, v: ValueId) -> I32 {
    let history = ev(lane).eq(1).select_i32(4 * (1 + ev(v)), OOB_OFF);
    ev(lane).eq(0).select_i32(0, history)
}

// For any common rotation, c and c ^ 4 have equal rank and opposite domains.
fn hw_task_cluster(c: ValueId, rotation: ValueId, placement: Option<ValueId>) -> I32 {
    let rank = (ev(c) & 3) + (ev(c).lshr(1) & 4);
    let reverse = placement.map_or(I32::c(0), |p| ev(p).lshr(20));
    let domain = ((ev(c) + ev(rotation)).lshr(2) ^ reverse) & 1;
    8 * domain + rank
}

/// Delete bit b to rank each pair. F swaps the two members' domains,
/// never their rank, so each half always has exactly eight leaders.
fn task_cluster(c: ValueId, control: ValueId) -> I32 {
    let bit = ev(control).lshr(28) & 3;
    let flips = ev(control).lshr(20) & 255;
    let low = (1i32 << &bit) - 1;
    let hi = ev(c).lshr(1);
    let rank = (&hi ^ ((ev(c) ^ &hi) & low)) & 7;
    let domain = (ev(c).lshr(bit) ^ flips.lshr(&rank)) & 1;
    (domain << 3) + rank
}

/// Physical quad q stays intact. Only its logical position within the half moves.
pub(super) fn balanced_quad(cluster: ValueId, q: ValueId) -> I32 {
    // Mask after the XOR to extract the three rank bits and bound the result.
    let rank = (ev(cluster) ^ ((ev(q) & 1) << 2)) & 7;
    8 * ev(q) + rank
}

pub(super) fn quad_task(j: ValueId, w: ValueId) -> I32 {
    4 * ev(j) + (ev(w) & 3)
}

/// j is the high part of u = 4*j + (w & 3), so u/40 = j/10.
/// Clamp both dummy quads to the last legal slab.
pub(super) fn quad_split(j: ValueId) -> I32 {
    (ev(j) * 205).lshr(11).min(2)
}

impl MonoCtx {
    fn hw_route_desc(&self, b: &mut FnBuilder) -> ValueId {
        assert!(self.cfg.bm == 128 && !self.cfg.w8 && !self.cfg.stamps && !self.kcluster);
        let off = self.workspace.bytes - 512;
        assert!(off >= self.workspace.stamps); // Reserved tail beyond all live tensors.
        self.scratch_desc(b, off, 65 * 4)
    }

    /// Before S0, raw WG0 wave0 publishes the current tag and marks its replay history slot.
    pub fn publish_hw_route(&self, b: &mut FnBuilder) {
        let first = b.bind_cond((ev(self.wg) + ev(self.wave)).eq(0));
        let leader = b.any_lane(first);
        b.begin_if(leader);
        let desc = self.hw_route_desc(b);
        let hw = b.let_(Op::SysVal { op: amdgpu_dsl::SysValOp::GetReg, imm: 0x2818 });
        let v = b.bind_i32(ev(hw) & 63);
        let tag = b.bind_i32(hw_tag(v));
        let off = b.bind_i32(hw_store_offset(self.lane, v));
        scr_store_c(b, desc, Some(off.into()), 0, tag, MemTy::B32);
        b.end_if();
    }

    /// The existing full S0→1 rendezvous makes word zero common to all waves.
    pub fn load_hw_rotation(&mut self, b: &mut FnBuilder) {
        let desc = self.hw_route_desc(b);
        let tag = scr_load_c(b, desc, None, 0, MemTy::B32);
        let tag = b.read_first_lane(tag);
        self.hw_rotation = Some(b.bind_i32(ev(tag) & 7));
    }

    pub(super) fn joint_qy(&self) -> bool {
        matches!(self.prelude_mode, WoaMode::JointQyHw)
    }

    /// Rematerialize the short descriptor at each use, not across stage barriers.
    pub(super) fn joint_word(&self, b: &mut FnBuilder, idx: u32) -> ValueId {
        assert!(idx < 5);
        let slot_off = self.joint_slot_off.expect("joint stages not entered");
        let r_meta = self.scratch_desc(b, self.workspace.bytes - 2048, 1024);
        let word = scr_load_c(b, r_meta, Some(slot_off.into()), 4 * idx, MemTy::B32);
        b.read_first_lane(word)
    }

    pub(super) fn arena_phases(&self, b: &mut FnBuilder) -> Option<ValueId> {
        self.joint_slot_off.map(|_| self.joint_word(b, 3))
    }

    pub(super) fn partial_desc(&self, b: &mut FnBuilder) -> ValueId {
        self.scratch_desc(b, self.workspace.partial, 2 * self.workspace.half_bytes)
    }

    pub(super) fn wob_desc(&self, b: &mut FnBuilder) -> ValueId {
        if self.joint_slot_off.is_some() {
            self.partial_desc(b)
        } else {
            self.scratch_desc(b, self.workspace.partial + super::WOA_BYTES, self.workspace.half_bytes + super::WOB_BYTES)
        }
    }

    /// Enter after the full S1→2 rendezvous. Only the logical cluster changes;
    /// TTMP6 still selects the same leader, quad, and multicast destinations.
    pub fn begin_woa_stages(&mut self, b: &mut FnBuilder, mode: WoaMode) {
        // Legacy callers can select WO_A here; padded scales must match the prelude.
        for w in [Weight::Wqb, Weight::Wob] {
            assert_eq!(w.scale_bytes(self.prelude_mode), w.scale_bytes(mode));
        }
        assert_eq!(self.joint_qy(), matches!(mode, WoaMode::JointQyHw));
        self.weight_only = mode.weight_only();
        if matches!(mode, WoaMode::Baseline) {
            return;
        }
        assert!(self.cfg.bm == 128 && !self.cfg.w8 && !self.cfg.stamps && self.cfg.inst_prefetch);
        if matches!(mode, WoaMode::Gl2 | WoaMode::AidGl2) {
            self.woa_policy = RW_DEV;
        }
        if mode.joint() {
            let name = if self.joint_qy() { "joint_qy_slot" } else { "joint_slot" };
            b.arg(name, DType::I32, KA_AID_CONTROL, 4);
            b.ka_range(KA_AID_CONTROL, 0, 31);
            let slot = b.let_(Op::KernargI32 { offset: KA_AID_CONTROL });
            self.joint_slot_off = Some(b.bind_i32(ev(slot) << 5));
        }
        self.pv_hi = matches!(mode, WoaMode::PvHiHw);
        self.balance_s5 = matches!(mode, WoaMode::S5 | WoaMode::AidS5);
        let placed = matches!(mode, WoaMode::Aid | WoaMode::AidGl2 | WoaMode::AidS5);
        let task = if mode.uses_hw() {
            let rotation = self.hw_rotation.expect("missing S0→1 rotation");
            self.woa_phases = matches!(mode, WoaMode::AidHw).then(|| {
                b.arg("hw_placement", DType::I32, KA_AID_CONTROL, 4);
                b.ka_range(KA_AID_CONTROL, 0, (1 << 21) - 1);
                b.let_(Op::KernargI32 { offset: KA_AID_CONTROL })
            });
            hw_task_cluster(self.cluster_id, rotation, self.woa_phases)
        } else if placed || matches!(mode, WoaMode::Route) {
            b.arg("aid_control", DType::I32, KA_AID_CONTROL, 4);
            b.ka_range(KA_AID_CONTROL, 0, (1 << 30) - 1);
            let control = b.let_(Op::KernargI32 { offset: KA_AID_CONTROL });
            // Each placement lookup extracts just its own bit in [0, 19].
            self.woa_phases = placed.then_some(control);
            task_cluster(self.cluster_id, control)
        } else {
            return;
        };
        self.raw_ids = Some([self.cluster_id, self.wg, self.half_id, self.wg_in_half]);
        self.cluster_id = b.bind_i32(task);
        self.wg = b.bind_i32(ev(self.cluster_id) * 16 + ev(self.wg_in_cluster));
        self.half_id = b.bind_i32(ev(self.wg).lshr(7));
        self.wg_in_half = b.bind_i32(ev(self.wg) & 127);
    }

    /// Leave after S5, before the full S5→6 rendezvous. S6 still needs joint_slot_off.
    pub fn end_woa_stages(&mut self) {
        if let Some(raw) = self.raw_ids.take() {
            [self.cluster_id, self.wg, self.half_id, self.wg_in_half] = raw;
        }
        self.hw_rotation = None;
        self.pv_hi = false;
        self.woa_phases = None;
        self.weight_only = None;
        self.balance_s5 = false;
        self.woa_policy = COLD_NT;
    }
}

// Slot parity uses the absolute scratch pair. For the arena the origin is
// pair 512, which affects neither parity bit; w3 starts at its first page.
fn paired_slot(phase: I32, d: I32, u: I32) -> I32 {
    let sel = (d ^ phase ^ u.lshr(2) ^ u.lshr(5)) & 1;
    (2 * u + sel) << 14
}

/// Relative to the full 64 MiB arena. Include the producer split in x before mapping.
pub(super) fn arena_off(d: I32, x: ValueId, phases: ValueId) -> I32 {
    let g = ev(x).lshr(14);
    paired_slot(ev(phases).lshr(g.lshr(6)), d, g) + (ev(x) & 16383)
}

// Absolute scratch pair indices. Only Q crosses a page boundary.
pub(super) const Q_PAIR: i32 = 204;
pub(super) const ML_PAIR: i32 = 460;
pub(super) const Y_PAIR: i32 = 468;
pub(super) const YS_PAIR: i32 = 504;
pub(super) const PAIR_BYTES: i32 = 32768;

pub(super) fn qy_slot(phases_3_7: ValueId, d: I32, u: I32) -> I32 {
    paired_slot(ev(phases_3_7).lshr(u.lshr(6) - 3), d, u)
}

pub(super) fn qy_slot_p7(p7: ValueId, d: ValueId, u: I32) -> I32 {
    paired_slot(ev(p7), ev(d), u)
}

pub(super) fn ml_off(p7: ValueId, d: ValueId, x: ValueId) -> I32 {
    let u = ML_PAIR + ev(x).lshr(14);
    qy_slot_p7(p7, d, u) - ML_PAIR * PAIR_BYTES + (ev(x) & 16383)
}

pub(super) fn y_off(p7: ValueId, d: ValueId, slab: ValueId, x: ValueId) -> I32 {
    let u = Y_PAIR + 12 * ev(slab) + ev(x).lshr(14);
    qy_slot_p7(p7, d, u) - Y_PAIR * PAIR_BYTES + (ev(x) & 16383)
}

/// Absolute base: keep each 6 KiB scale slab contiguous, including the padded tail.
pub(super) fn ys_base(p7: ValueId, d: ValueId, slab: ValueId) -> I32 {
    qy_slot_p7(p7, d, YS_PAIR + ev(slab).lshr(1)) + (ev(slab) & 1) * 6144
}

/// S3 offsets relative to r_o. Split and row fields combine by XOR: their
/// only shared bit is the mapped 16 KiB slot. The lane term is disjoint.
pub(super) struct PvLayout {
    hg: ValueId,
    arena_base: Option<I32>,
    shift: I32,
    slot: I32,
    phases: I32,
    parity: I32,
}

impl PvLayout {
    /// For m = 8*seq + k, g>>6 = 16*hg_local + 4*s + (seq>>2).
    /// Fold d and bit 5 of g here; only bit 2 (m[1]) depends on the row.
    pub(super) fn arena(word: ValueId, hg: ValueId, seq: ValueId, mut bind: impl FnMut(I32) -> I32) -> Self {
        let local = bind(ev(hg) & 1);
        Self {
            hg,
            arena_base: Some(bind(&local << 25)),
            shift: I32::c(16),
            slot: I32::c(16384),
            phases: bind(ev(word).lshr((local << 4) + ev(seq).lshr(2))),
            parity: bind(ev(hg).lshr(1) ^ ev(seq).lshr(1)),
        }
    }

    pub(super) fn load(b: &mut FnBuilder, hg: ValueId, seq: ValueId) -> Self {
        b.arg("pv_hi_map", DType::I32, KA_AID_CONTROL, 4);
        b.ka_range(KA_AID_CONTROL, 0, 0x1_ffff);
        let word = b.let_(Op::KernargI32 { offset: KA_AID_CONTROL });
        Self::layout(word, hg, seq, |e| b.let_i32(e))
    }

    fn layout(word: ValueId, hg: ValueId, seq: ValueId, mut bind: impl FnMut(I32) -> I32) -> Self {
        let mapped = bind((ev(hg) & 1) & (ev(word).lshr(16) ^ 1));
        // m = 8*seq + k. Pre-shift all four split phases by m>>5 and
        // fold d ^ (m>>4) into the parity once, before the pass loop.
        Self {
            hg,
            arena_base: None,
            shift: bind(15 + &mapped),
            slot: bind(mapped << 14),
            phases: bind(ev(word).lshr(ev(seq).lshr(2))),
            parity: bind(ev(hg).lshr(1) ^ ev(seq).lshr(1)),
        }
    }

    pub(super) fn split(&self, s: I32) -> I32 {
        if let Some(base) = &self.arena_base {
            let sel = (self.phases.lshr(&s << 2) ^ &self.parity) & 1;
            return base + (s << 23) + (sel << 14);
        }
        let linear = (ev(self.hg) << 24) + (&s << 22);
        // Producer splits 0/1 and 2/3 fill the two unaliased 16 MiB windows.
        let paired = (1 << 24) + (s.lshr(1) << 25) + ((&s & 1) << 23);
        let sel = (self.phases.lshr(s << 2) ^ &self.parity) & 1;
        self.slot.ge(1).select_i32(paired + (sel << 14), linear)
    }

    pub(super) fn lane(&self, chunk: I32, hd: ValueId) -> I32 {
        let lane = (chunk << 9) + (ev(hd) << 5);
        // Adding bit 14 to itself moves chunk bit 5 up one place when mapped.
        &lane + (&lane & &self.slot)
    }

    pub(super) fn row(&self, m: ValueId, rp: Option<i32>) -> I32 {
        let row = ev(m) << &self.shift;
        // The writer may start on an odd row. Only the reader knows m[1] at build time.
        match rp {
            None => row + ((ev(m) << 13) & &self.slot),
            Some(i) if i & 1 != 0 => row + &self.slot,
            Some(_) => row,
        }
    }
}

// Since u = 64*p + q, (2*u + flag) << 14 includes p << 21. Only bits
// 2 and 5 of u enter the flag, so neither needs a separate q mask.
fn granule_base(phases: ValueId, g: I32, granules: u32, field: i32) -> I32 {
    assert!(granules >= 2 && granules.is_power_of_two());
    let half = granules / 2;
    let u = &g & (half as i32 - 1);
    let d = g.lshr(half.trailing_zeros() as i32);
    let flag = if half <= 4 {
        // SA: one 16 KiB granule per group, p = q>>2 = q>>5 = 0.
        (ev(phases).lshr(field) ^ d) & 1
    } else {
        let page = u.lshr(6);
        let bit = if field == 0 { page } else { page + field };
        (ev(phases).lshr(bit) ^ d ^ u.lshr(2) ^ u.lshr(5)) & 1
    };
    (u * 2 + flag) << 14
}

/// [8, 4, 128, 1024]. S3 and S4 map the same aligned 8 KiB row group.
pub(super) fn activation(b: &mut FnBuilder, phases: ValueId, logical: ValueId, span: i32) -> ValueId {
    let base = granule_base(phases, ev(logical).lshr(14), 256, 17);
    b.bind_i32(base + (ev(logical) & (16384 - span)))
}

/// [8, 128, 128]. S3 maps 1024 B. S4 starts at wave*1024 + ks*32,
/// so 16384 - (7*128 + 32) = 0x3c60 retains exactly those fields.
pub(super) fn scale(b: &mut FnBuilder, phases: ValueId, logical: ValueId, span: i32) -> ValueId {
    let base = granule_base(phases, ev(logical).lshr(14), 8, 19);
    b.bind_i32(base + (ev(logical) & (16384 - span)))
}

#[derive(Clone, Copy)]
pub(super) enum WeightBases {
    Woa { w: ValueId, sw: ValueId },
    Wqb { head: ValueId, tail: ValueId, sw: ValueId },
    Wob { w: ValueId, sw: ValueId, k_start: ValueId },
}

/// One preshuffled 16-output × 1024-K granule and one 32-byte E8M0
/// segment per split. All four load steps stay inside these two ranges.
pub(super) fn weight_bases(
    b: &mut FnBuilder, phases: ValueId, n_sub: ValueId, k_start: ValueId, sb_row: ValueId, scale_stride: i32,
) -> WeightBases {
    let g = ev(n_sub) * 4 + ev(k_start).lshr(3);
    let w = b.bind_i32(granule_base(phases, g, 2048, 0));
    // SW has only two granules: map bit 16 flips byte bit 14.
    let sw = b.bind_i32(ev(sb_row) * scale_stride + ev(k_start) * 4);
    let flip = b.bind_i32((ev(phases).lshr(16) & 1) << 14);
    let sw = b.bind_i32((ev(sw) ^ ev(flip)) & (32768 - 32));
    WeightBases::Woa { w, sw }
}

// Insert the mapped domain at byte bit 14 of a padded 32 KiB half.
// Keeping only bits below 15 also drops WQ_B's domain bit from sb_row.
fn b_scale_base(phases: ValueId, d: ValueId, sb_row: ValueId, stride: i32) -> I32 {
    let s = ev(sb_row) * stride;
    let slot = (ev(d) ^ ev(phases).lshr(20)) & 1;
    ((&s & 16384) << 1) + (slot << 14) + (s & (16384 - stride))
}

// The 1280 granules per domain aren't a power of two. Take d separately.
fn wqb_granule(phases: ValueId, d: ValueId, u: I32) -> I32 {
    let slot = (ev(d) ^ ev(phases).lshr(u.lshr(6)) ^ u.lshr(2) ^ u.lshr(5)) & 1;
    (2 * u + slot) << 14
}

pub(super) fn wqb_bases(b: &mut FnBuilder, phases: ValueId, n: ValueId, sb_row: ValueId) -> WeightBases {
    let d = b.bind_i32(ev(n).lshr(10));
    let j = b.bind_i32(ev(n) & 1023);
    let head = b.bind_i32(wqb_granule(phases, d, ev(j)));
    // Four 4 KiB tails share each granule in pages 16..19.
    let tail = wqb_granule(phases, d, 1024 + ev(j).lshr(2));
    let tail = b.bind_i32(tail + ((ev(j) & 3) << 12));
    let sw = b.bind_i32(b_scale_base(phases, d, sb_row, 64));
    WeightBases::Wqb { head, tail, sw }
}

// u = 4*n + (kl >> 3): all four granules have the same page and parity.
fn wob_base(phases: ValueId, d: ValueId, n: ValueId) -> I32 {
    let slot = (ev(d) ^ ev(phases).lshr(ev(n).lshr(4)) ^ ev(n) ^ ev(n).lshr(3)) & 1;
    (ev(n) << 17) + (slot << 14)
}

pub(super) fn wob_bases(
    b: &mut FnBuilder, phases: ValueId, n: ValueId, k_start: ValueId, sb_row: ValueId,
) -> WeightBases {
    let d = b.bind_i32(ev(k_start).lshr(5));
    let w = b.bind_i32(wob_base(phases, d, n));
    let sw = b.bind_i32(b_scale_base(phases, d, sb_row, 128));
    WeightBases::Wob { w, sw, k_start }
}

impl WeightBases {
    pub(super) fn offsets(
        self, b: &mut FnBuilder, t: usize, wave_k: ValueId, step: ValueId, lane_off: ValueId,
    ) -> (ValueId, ValueId) {
        let (w, kw, sw, ks) = match self {
            Self::Woa { w, sw } => (w, step, sw, step),
            // The tail starts at k=8 for W only. SW still indexes the full row.
            Self::Wqb { tail, sw, .. } if t == 4 => (tail, wave_k, sw, step),
            Self::Wqb { head, sw, .. } => (head, step, sw, step),
            Self::Wob { w, sw, k_start } => {
                let kl = b.bind_i32((ev(k_start) + ev(step)) & 31);
                let kw = b.bind_i32(ev(kl) + (ev(kl) & 24));
                (w, kw, sw, kl)
            }
        };
        let w_off = b.bind_i32(ev(w) + ev(kw) * 2048 + ev(lane_off));
        let sw_off = b.bind_i32(ev(sw) + ev(ks) * 4);
        (w_off, sw_off)
    }
}

#[test]
fn hw_tags_and_history_cover_all_queue_ids() {
    let tag = hw_tag(0);
    let offset = hw_store_offset(0, 1);
    for v in 0..64 {
        let rotation = match v {
            1 => 4,
            16 => 7,
            32 => 6,
            48 => 5,
            _ => 0,
        };
        assert_eq!(tag.eval(&|_| v), 0x400 + 8 * v + rotation);
        for lane in 0..32 {
            let expected = match lane {
                0 => 0,
                1 => 4 * (1 + v),
                _ => OOB_OFF,
            };
            assert_eq!(offset.eval(&|id| [lane, v][id as usize]), expected);
        }
    }
}

#[test]
fn hw_routes_are_permutations_in_both_directions() {
    let route = hw_task_cluster(0, 1, None);
    let placed = hw_task_cluster(0, 1, Some(2));
    for rotation in 0..8 {
        for reverse in 0..=1 {
            let mut hits = [0; 16];
            for c in 0..16 {
                let rank = c % 4 + 4 * (c / 8);
                let forward = 8 * (((c + rotation) / 4) % 2) + rank;
                assert_eq!(route.eval(&|id| [c, rotation][id as usize]), forward);
                let expected = forward ^ (reverse << 3);
                for phases in [0, 0xf_ffff] {
                    let control = (reverse << 20) | phases;
                    let task = placed.eval(&|id| [c, rotation, control][id as usize]);
                    assert_eq!(task, expected);
                }
                hits[expected as usize] += 1;
            }
            assert_eq!(hits, [1; 16]);
        }
    }
}

#[test]
fn all_route_keys_are_distinct_paired_permutations() {
    let expr = task_cluster(0, 1);
    let route = |key: i32, c: i32, phases: i32| expr.eval(&|id| if id == 0 { c } else { (key << 20) | phases });
    let mut permutations = std::collections::HashSet::new();
    for key in 0..1024 {
        let (bit, flips) = (key >> 8, key & 255);
        let tasks: [i32; 16] = std::array::from_fn(|c| route(key, c as i32, 0));
        let mut leaders = [0; 2];
        for c in 0..16i32 {
            let t = tasks[c as usize];
            let rank = (c & ((1 << bit) - 1)) | ((c >> (bit + 1)) << bit);
            let domain = ((c >> bit) ^ (flips >> rank)) & 1;
            assert_eq!(t, 8 * domain + rank);
            assert_eq!(tasks[(c ^ (1 << bit)) as usize], t ^ 8);
            assert_eq!(route(key ^ 255, c, 0), t ^ 8);
            assert_eq!(route(key, c, 0xf_ffff), t);
            if bit == 3 && flips == 0 {
                assert_eq!(t, c);
            }
            leaders[(t >> 3) as usize] += 1;
        }
        assert_eq!(leaders, [8, 8]);
        assert!(permutations.insert(tasks), "duplicate route for key {key}");
        let mut sorted = tasks;
        sorted.sort_unstable();
        assert_eq!(sorted, std::array::from_fn(|i| i as i32));
    }
    assert_eq!(permutations.len(), 1024);
}

#[test]
fn balanced_s5_covers_each_half_by_whole_quads() {
    let quad = balanced_quad(0, 1);
    let task = quad_task(0, 1);
    let split = quad_split(0);
    for half in 0..2 {
        let mut hits = [0; 128];
        let mut blocks = [0; 8];
        let mut dummy_quads = 0;
        for (rank, work) in blocks.iter_mut().enumerate() {
            let cluster = half * 8 + rank as i32;
            for q in 0..4 {
                let j = quad.eval(&|id| if id == 0 { cluster } else { q });
                assert_eq!(j, 8 * q + (rank as i32 ^ (q % 2) * 4));
                let ks = split.eval(&|_| j);
                let slab = half * 3 + ks;
                assert!((0..6).contains(&slab));
                if j >= 30 {
                    dummy_quads += 1;
                    assert_eq!(ks, 2);
                }
                for w in 4 * q..4 * q + 4 {
                    let u = task.eval(&|id| if id == 0 { j } else { w });
                    assert_eq!(u, 4 * j + w % 4);
                    assert_eq!(slab, half * 3 + (u / 40).min(2));
                    hits[u as usize] += 1;
                    if u < 120 {
                        *work += if ks < 2 { 12 } else { 8 };
                    }
                }
            }
        }
        assert_eq!(hits, [1; 128]); // 120 outputs and eight masked slots
        assert_eq!(dummy_quads, 2);
        assert_eq!(blocks, [176, 176, 144, 144, 160, 160, 160, 160]);
    }
}

#[test]
fn pv_hi_both_ends_match_absolute_scratch_pairs() {
    const MIB: i32 = 1 << 20;
    const SLOT: i32 = 1 << 14;
    let p = PvLayout::layout(0, 1, 2, |e| e);
    let store = (p.split(ev(3)) + p.lane(ev(5) & !2, 6)) ^ p.row(4, None);
    let reads = [0, 1, 2, 3].map(|s| {
        let base = p.split(I32::c(s));
        [0, 1, 2, 3].map(|rp| &base ^ (p.row(4, Some(rp)) + p.lane(ev(5), 6)))
    });
    for hg in 0..4 {
        let d = hg / 2;
        for s in 0..4 {
            for m in 0..128 {
                // First and last 32 bytes of both granules in every logical row.
                for chunk in [0, 31, 32, 63] {
                    for hd in [0, 15] {
                        let x = (((hg % 2 * 4 + s) * 128 + m) * 64 + chunk) * 512 + hd * 32;
                        let linear = (16 + 32 * d) * MIB + x;
                        let address = |word| {
                            let input = [word, hg, m / 8, s, m, chunk, hd];
                            let value = |id: ValueId| input[id as usize];
                            let wr = store.eval(&value) + (chunk & 2) * 512;
                            let rd = reads[s as usize][(m % 8 / 2) as usize].eval(&value);
                            assert_eq!(wr, rd);
                            16 * MIB + wr
                        };
                        for phases in [0, 0xaaaa, 0xcccc, 0xf0f0, 0xff00] {
                            let local = address(phases);
                            let reverse = address(phases ^ 0xffff);
                            assert_eq!(address(phases | 0x1_0000), linear);
                            assert_eq!(address((phases ^ 0xffff) | 0x1_0000), linear);
                            if x < 16 * MIB {
                                assert_eq!((local, reverse), (linear, linear));
                                continue;
                            }
                            // Independent absolute U formula, not the kernel's split/row fields.
                            let u = (x - 16 * MIB) >> 14;
                            let pair = 1024 + 1024 * (u >> 9) + (u & 511);
                            let slot = (d ^ (phases >> (u >> 6)) ^ (pair >> 2) ^ (pair >> 5)) & 1;
                            let expected = (2 * pair + slot) * SLOT + (x & (SLOT - 1));
                            assert_eq!(local, expected);
                            assert_eq!(reverse, expected ^ SLOT);
                            for a in [local, reverse] {
                                assert!((32 * MIB..=48 * MIB - 32).contains(&a) || (64 * MIB..=80 * MIB - 32).contains(&a));
                            }
                            if linear == 80 * MIB - 32 && phases == 0 {
                                assert_eq!(local + 16 + 16, 80 * MIB);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod joint_tests {
    use super::*;

    const SLOT: i32 = 16 * 1024;
    const MIB: i32 = 1024 * 1024;

    // Decode home from the physical scratch address, independently of the
    // producer's pair/split decomposition and the descriptor's origin.
    fn home(addr: i32, phases: i32, first_page: i32) -> i32 {
        let page = addr / (2 * MIB);
        let phase = (phases as u32 >> (page - first_page)) as i32;
        ((addr >> 14) ^ (addr >> 17) ^ (addr >> 20) ^ phase) & 1
    }

    #[test]
    fn arena_is_bijective_and_pv_matches_both_ends() {
        let off = arena_off(ev(0), 1, 2);
        let pv = PvLayout::arena(0, 1, 2, |e| e);
        let store = (pv.split(ev(3)) + pv.lane(ev(5) & !2, 6)) ^ pv.row(4, None);
        let reads = [0, 1, 2, 3].map(|s| {
            let base = pv.split(I32::c(s));
            [0, 1, 2, 3].map(|rp| &base ^ (pv.row(4, Some(rp)) + pv.lane(ev(5), 6)))
        });
        for phases in [0, -1, 0x5555_5555, 0x6d39_24ab, !0x6d39_24ab] {
            let mut hits = [0u8; 4096];
            for g in 0..2048 {
                // Each PV row has two granules; every split has 128 rows.
                let s = (g / 256) % 4;
                let m = (g / 2) % 128;
                for d in 0..2 {
                    let hg = 2 * d + g / 1024;
                    let map = |d, x, word| off.eval(&|id| [d, x, word][id as usize]);
                    let base = map(d, g * SLOT, phases);
                    assert!((0..=64 * MIB - SLOT).contains(&base));
                    assert_eq!(base % SLOT, 0);
                    assert_eq!(base / (2 * SLOT), g);
                    assert_eq!(home(16 * MIB + base, phases, 8), d);
                    assert_eq!(map(d ^ 1, g * SLOT, phases), base ^ SLOT);
                    assert_eq!(map(d, g * SLOT, !phases), base ^ SLOT);
                    hits[(base / SLOT) as usize] += 1;
                    for within in [0, SLOT - 32] {
                        let chunk = (g % 2) * 32 + within / 512;
                        let hd = (within / 32) % 16;
                        let inputs = [phases, hg, m / 8, s, m, chunk, hd];
                        let value = |id: ValueId| inputs[id as usize];
                        let wr = store.eval(&value) + (chunk & 2) * 512;
                        let rd = reads[s as usize][(m % 8 / 2) as usize].eval(&value);
                        assert_eq!(wr, base + within);
                        assert_eq!(rd, wr);
                        assert_eq!(map(d, g * SLOT + within, phases), wr);
                    }
                }
            }
            assert_eq!(hits, [1; 4096]);
        }
    }

    #[test]
    fn projection_partials_stay_in_their_producer_slots() {
        let store = arena_off(ev(0), 1, 2);
        let read0 = arena_off(I32::c(0), 1, 2);
        for phases in [0x35a9_864c, !0x35a9_864c] {
            // WO_A uses exactly one granule per row. WO_B rows straddle
            // granules, so check every aligned pair of B128 accesses.
            for (start, splits, cols) in [(0, 4, 4096), (8 * MIB, 3, 5120)] {
                let end = start + splits * 128 * cols * 4;
                let mut hits = vec![0u8; ((end - start) * 2 / 32) as usize];
                for ks in 0..2 * splits {
                    let d = ks / splits;
                    for row in 0..128 {
                        for col in (0..cols).step_by(8) {
                            let x = start + (((ks % splits) * 128 + row) * cols + col) * 4;
                            let value = |id: ValueId| [d, x, phases][id as usize];
                            let wr = store.eval(&value);
                            let rd = read0.eval(&value) ^ (d * SLOT);
                            assert_eq!(rd, wr);
                            assert!((2 * start..=2 * end - 32).contains(&wr));
                            assert_eq!(wr % SLOT, x % SLOT);
                            assert_eq!(wr / (2 * SLOT), x / SLOT);
                            assert_eq!(home(16 * MIB + wr, phases, 8), d);
                            hits[((wr - 2 * start) / 32) as usize] += 1;
                        }
                    }
                }
                assert!(hits.iter().all(|&count| count == 1));
            }
        }
    }

    #[test]
    fn qy_slots_are_disjoint_and_scales_are_contiguous() {
        let slot = qy_slot(0, ev(1), ev(2));
        let ml = ml_off(0, 1, 2);
        let y = y_off(0, 1, 2, 3);
        let ys = ys_base(0, 1, 2);
        for phases in 0..32 {
            let p7 = phases >> 4;
            let mut hits = [0u8; 604];
            for d in 0..2 {
                let base = |u, word| slot.eval(&|id| [word, d, u][id as usize]);
                for (first, end) in [(204, 460), (460, 468), (468, 504), (504, 506)] {
                    for u in first..end {
                        let addr = base(u, phases);
                        assert!((first * 32768..=end * 32768 - SLOT).contains(&addr));
                        assert_eq!(addr % SLOT, 0);
                        assert_eq!(addr / 32768, u);
                        assert_eq!(home(addr, phases, 3), d);
                        assert_eq!(base(u, phases ^ 31), addr ^ SLOT);
                        hits[(addr / SLOT - 408) as usize] += 1;
                        for byte in [0, SLOT - 8] {
                            if first == 460 {
                                let x = (u - first) * SLOT + byte;
                                let off = ml.eval(&|id| [p7, d, x][id as usize]);
                                assert_eq!(460 * 32768 + off, addr + byte);
                            } else if first == 468 {
                                let slab = (u - first) / 12;
                                let x = ((u - first) % 12) * SLOT + byte;
                                let off = y.eval(&|id| [p7, d, slab, x][id as usize]);
                                assert_eq!(468 * 32768 + off, addr + byte);
                            }
                        }
                    }
                }
                for (slab, u, within) in [(0, 504, 0), (1, 504, 6144), (2, 505, 0)] {
                    let start = ys.eval(&|id| [p7, d, slab][id as usize]);
                    assert_eq!(start, base(u, phases) + within);
                    assert_eq!(start / SLOT, (start + 128 * 48 - 1) / SLOT);
                }
            }
            assert_eq!(hits, [1; 604]);
        }
    }
}

#[test]
fn granule_expression_matches_host_pages() {
    for (count, field) in [(2048, 0), (256, 17), (8, 19)] {
        let expr = granule_base(0, ev(1), count, field);
        for phases in [0, 0x5_aaaa, 0xa_5555, 0xf_ffff] {
            let half = count as i32 / 2;
            for g in 0..2 * half {
                let (d, u) = (g / half, g % half);
                let (p, q) = (u / 64, u % 64);
                let flag = ((phases >> (field + p)) ^ d ^ (q >> 2) ^ (q >> 5)) & 1;
                let expected = (p << 21) + ((2 * q + flag) << 14);
                for control in [phases, phases | (1023 << 20)] {
                    assert_eq!(expr.eval(&|id| if id == 0 { control } else { g }), expected);
                }
            }
        }
    }
}
