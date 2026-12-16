//! Read-only checks for the four BM128 W16 hardware-routed layouts. Domains are
//! logical ownership labels, not observations of physical AID or HBM traffic.
//! The WG model is exhaustive; integer address probes are boundary witnesses,
//! not a general-purpose proof of arbitrary IR.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use amdgpu_dsl::{CmpPred, CmpTy, Ext, Function, MemTy, Op, Opnd, Stmt, SysValOp, TdmCpol, ValueId};
use amdgpu_graph::opgraph::{roofline::HwRates, Graph, SyncTier};
use amdgpu_stage::g1250_attn_mono::{
    KA_SCRATCH, KA_SYNC_CTR, OOB_OFF, RW_DEV, RW_SE, SCR_QR_FP8, SCR_QR_SCALE, SCR_Q_ROPED, SCR_X_FP8, SCR_X_SCALE,
    SCR_Y_WOA_FP8, SCR_Y_WOA_SCALE,
};

const MIB: u32 = 1 << 20;
const META: u32 = 90 * MIB - 2048;
const ROUTE: u32 = 90 * MIB - 512;
const ARENA: u32 = 16 * MIB;
const LINEAR_WOB: u32 = ARENA + 8 * MIB;
const SLOT: u32 = 16384;
const QY: [(usize, u32, u32); 4] = [(2, 204, 256), (3, 460, 8), (4, 468, 36), (4, 504, 2)];
const KEYS: [i32; 5] = [0, 1, 16, 32, 48];

#[derive(Debug, PartialEq, Eq)]
pub struct AidIrCert {
    pub static_logical_model_only: bool,
    pub kernel: String,
    pub sync_tiers: Vec<SyncTier>,
    pub tdm_count: usize,
    pub meta_loads: usize,
    pub arena_descriptors: usize,
    pub qy_descriptors: usize,
    pub has_half_local_arena_conflict: bool,
    /// One result per edge, required to agree across all five queue keys.
    pub logical_edges: Vec<EdgeAffinity>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct EdgeAffinity {
    pub name: &'static str,
    pub useful_pairs: usize,
    pub cross_domain_pairs: usize,
}

impl EdgeAffinity {
    fn pair(&mut self, writer: usize, reader: usize) {
        self.useful_pairs += 1;
        self.cross_domain_pairs += usize::from(writer != reader);
    }
}

// task[physical WG] is the routed WG used in S2..S5. S1 and S6 use raw
// coordinates, but their domain is still that of the same physical cluster.
fn edges(task: &[usize; 256], rotation: usize) -> Result<Vec<EdgeAffinity>, String> {
    let expected = [
        ("QR_S1_S2", 32768, 16384), ("Q_S2_S3", 16384, 0), ("PV_internal", 1024, 0),
        ("O_S3_S4", 16384, 0), ("WO_A_internal", 4096, 0), ("Y_S4_S5", 10240, 0), ("P_S5_S6", 960, 480),
    ];
    let mut counts = expected.map(|(name, _, _)| EdgeAffinity { name, useful_pairs: 0, cross_domain_pairs: 0 });
    let raw_domain = |raw: usize| (raw / 16 + rotation) / 4 % 2;
    let mut owner = [usize::MAX; 256];
    for (raw, &wg) in task.iter().enumerate() {
        if wg >= 256 || wg % 16 != raw % 16 || owner[wg] != usize::MAX {
            return Err("non-bijective cluster route".into());
        }
        owner[wg] = raw;
    }
    let domain = |wg: usize| raw_domain(owner[wg]);
    for (raw, &wg) in task.iter().enumerate() {
        let d = raw_domain(raw);
        let w = wg % 16;
        // One striped S1 row per useful WG. Every projection reads all rows.
        if w < 8 {
            for reader in 0..256 { counts[0].pair(d, domain(reader)); }
        }
        // S3 consumes one 16-head group from 64 S2 tiles and reduces its quad.
        let hg = 2 * d + w / 4 % 2;
        for writer in 64 * hg..64 * (hg + 1) { counts[1].pair(domain(writer), d); }
        for writer in (wg & !3)..(wg & !3) + 4 { counts[2].pair(domain(writer), d); }
        // S3 emits two groups; each feeds all 32 WO_A WGs of that group.
        for reader in 64 * hg..64 * (hg + 1) { counts[3].pair(d, domain(reader)); }
        for reader in (wg & !15)..(wg & !15) + 16 { counts[4].pair(d, domain(reader)); }
        // S4's 512-column stripe lies in one 1536-column slab (last is short).
        let slab = (wg / 16 % 8) / 3;
        for n in 0..40 { counts[5].pair(d, domain(128 * d + 40 * slab + n)); }
        // Each useful raw S6 WG covers 32 columns in one 128-column tile.
        if w < 10 {
            let tile = (raw / 16 * 10 + w) / 4;
            for ks in 0..6 { counts[6].pair(domain(128 * (ks / 3) + 40 * (ks % 3) + tile), d); }
        }
    }
    for (edge, (_, total, cross)) in counts.iter().zip(expected) {
        if (edge.useful_pairs, edge.cross_domain_pairs) != (total, cross) {
            return Err(format!("unexpected logical affinity: {edge:?}"));
        }
    }
    Ok(counts.into())
}

#[derive(Default)]
struct Trace<'a> {
    defs: HashMap<ValueId, &'a Op>,
    tag: Option<ValueId>,
    words: HashMap<ValueId, usize>,
    pv_hi: bool,
}

#[derive(Clone, Copy, Default)]
struct Probe {
    wg: i32,
    tid: i32,
    key: i32,
    tag: i32,
    arena: i32,
    aux: i32,
}

impl Trace<'_> {
    fn op(&self, x: Opnd) -> Result<&Op, String> {
        if let Opnd::Val(v) = x {
            if let Some(op) = self.defs.get(&v) { return Ok(op); }
        }
        Err(format!("missing definition for {x:?}"))
    }

    // Only follow address expressions. Never evaluate loaded tensor data. The PV
    // witness uses the first pass and row of the all-shared (zero flags) window.
    fn eval(&self, x: Opnd, p: Probe) -> Result<i32, String> {
        fn go(ir: &Trace<'_>, x: Opnd, p: Probe, depth: u8) -> Result<i32, String> {
            if depth == 0 { return Err("cyclic or excessively deep address".into()); }
            if let Opnd::I32(i) = x { return Ok(i); }
            if let Opnd::Val(id) = x {
                if Some(id) == ir.tag { return Ok(p.tag); }
                if let Some(index) = ir.words.get(&id) {
                    return match index {
                        3 => Ok(p.arena), 4 => Ok(p.aux), _ => Err("weight word in scratch address".into()),
                    };
                }
            }
            let e = |v| go(ir, v, p, depth - 1);
            Ok(match *ir.op(x)? {
                Op::ConstI32(i) => i,
                Op::WorkitemId => p.tid,
                Op::ReadTtmp { idx: 6 } => p.wg % 16,
                Op::ReadTtmp { idx: 9 } => p.wg / 16,
                Op::SysVal { op: SysValOp::GetReg, imm: 0x2818 } => p.key,
                Op::KernargI32 { offset: 264 } => 128,
                Op::KernargI32 { offset: 284 } if ir.pv_hi => p.arena,
                Op::ReadFirstLane(a) => go(ir, a, Probe { tid: p.tid & !31, ..p }, depth - 1)?,
                Op::LoadLdsB32 { .. } | Op::AddI32(Opnd::Var(_), Opnd::I32(0)) => 0,
                Op::AddI32(a, b) => e(a)?.wrapping_add(e(b)?),
                Op::MulI32(a, b) => e(a)?.wrapping_mul(e(b)?),
                Op::AndI32(a, b) => e(a)? & e(b)?,
                Op::XorI32(a, b) => e(a)? ^ e(b)?,
                Op::ShlI32(a, b) => e(a)?.wrapping_shl(e(b)? as u32),
                Op::LshrI32(a, b) => (e(a)? as u32).wrapping_shr(e(b)? as u32) as i32,
                Op::MinI32(a, b) => e(a)?.min(e(b)?),
                Op::CmpLtI32(a, b) | Op::Cmp { pred: CmpPred::Lt, ty: CmpTy::I32, a, b } => i32::from(e(a)? < e(b)?),
                Op::CmpGeI32(a, b) | Op::Cmp { pred: CmpPred::Ge, ty: CmpTy::I32, a, b } => i32::from(e(a)? >= e(b)?),
                Op::Cmp { pred: CmpPred::Eq, ty: CmpTy::I32, a, b } => i32::from(e(a)? == e(b)?),
                Op::NotI1(a) => i32::from(e(a)? == 0),
                Op::Select { cond, a, b, .. } => e(if e(cond)? != 0 { a } else { b })?,
                _ => return Err(format!("unsupported address input {x:?}")),
            })
        }
        go(self, x, p, 96)
    }

    fn scratch_base(&self, base: Opnd) -> Result<Option<u32>, String> {
        let (ptr, off) = match *self.op(base)? {
            Op::PtrAdd { base, byte_off: Opnd::I32(n) } if n >= 0 => (base, n as u32),
            Op::KernargPtr { .. } => (base, 0),
            _ => return Err("unresolved buffer base".into()),
        };
        match self.op(ptr)? {
            Op::KernargPtr { offset: KA_SCRATCH } => Ok(Some(off)),
            Op::KernargPtr { .. } => Ok(None),
            _ => Err("buffer is not rooted at a kernarg".into()),
        }
    }

    fn routes(&self, publish: (Opnd, Opnd), tickets: &[Opnd]) -> Result<Vec<EdgeAffinity>, String> {
        if tickets.len() != 27 || self.tag.is_none() { return Err("missing route or tickets".into()); }
        let mut routed = None;
        for (step, group) in tickets.chunks_exact(3).enumerate() {
            let Op::Select { a: base, b: Opnd::I32(OOB_OFF), .. } = *self.op(group[0])? else {
                return Err("unmasked arrival".into());
            };
            if group[0] != group[1] { return Err("arrival and poll disagree".into()); }
            let offset = if (4..7).contains(&step) {
                let Op::ShlI32(word, shift) = *self.op(base)? else { return Err("not a half ticket".into()) };
                let Op::AddI32(half, index) = *self.op(word)? else { return Err("missing half".into()) };
                let Op::LshrI32(wg, bit) = *self.op(half)? else { return Err("missing routed WG".into()) };
                if self.op(shift)? != &Op::ConstI32(2) || self.op(bit)? != &Op::ConstI32(7)
                    || routed.replace(wg).is_some_and(|old| old != wg) {
                    return Err("inconsistent half tickets".into());
                }
                index
            } else { base };
            let stride = if (4..7).contains(&step) { 2 } else { 8 };
            if self.op(offset)? != &Op::ConstI32(stride * step as i32) { return Err("bad ticket index".into()); }
        }
        let wg = routed.ok_or("missing half-local route")?;
        let mut result = Vec::new();
        for (key, rotation) in KEYS.into_iter().zip([0, 4, 7, 6, 5]) {
            let mut p = Probe { key, ..Probe::default() };
            p.tag = self.eval(publish.1, p)?;
            if p.tag != 0x400 + 8 * key + rotation { return Err("bad HW route tag".into()); }
            for (tid, off) in [(0, 0), (1, 4 * (key + 1)), (31, OOB_OFF)] {
                if self.eval(publish.0, Probe { tid, ..p })? != off { return Err("bad route history".into()); }
            }
            let mut task = [0; 256];
            for (raw, t) in task.iter_mut().enumerate() {
                let c = raw / 16;
                let d = (c + rotation as usize) / 4 % 2;
                *t = self.eval(wg, Probe { wg: raw as i32, ..p })? as usize;
                if *t != (8 * d + c % 4 + 4 * (c / 8)) * 16 + raw % 16 {
                    return Err(format!("wrong task at key {key}, WG {raw}"));
                }
            }
            result = edges(&task, rotation as usize)?;
        }
        Ok(result)
    }
}

// Each TDM must point at scratch through BOTH halves of the same PtrAdd.
// Return the actual source, destination and packed geometry, not tile annotations.
fn tensor(ir: &Trace<'_>, stmt: &Stmt) -> Result<(Opnd, Opnd, [Opnd; 8]), String> {
    let Stmt::TensorLoadToLds { g0, g1, g2: None, g3: None, raw: None,
        cpol: TdmCpol { th: 0, scope: 2, nv: false } } = stmt else { return Err("invalid TDM policy or form".into()) };
    let Op::RsrcCat { words: [Opnd::I32(1), dst, lo, top] } = *ir.op(*g0)? else { return Err("bad TDM g0".into()) };
    let Op::PtrLo(ptr) = *ir.op(lo)? else { return Err("bad TDM pointer".into()) };
    let Op::AddI32(masked, Opnd::I32(i32::MIN)) = *ir.op(top)? else { return Err("bad TDM type".into()) };
    let Op::AndI32(hi, Opnd::I32(0x01ff_ffff)) = *ir.op(masked)? else { return Err("bad TDM mask".into()) };
    let Op::PtrAdd { base, byte_off } = *ir.op(ptr)? else { return Err("missing TDM offset".into()) };
    if ir.op(hi)? != &Op::PtrHi(ptr) || ir.op(base)? != &(Op::KernargPtr { offset: KA_SCRATCH }) {
        return Err("TDM address is not a scratch pointer".into());
    }
    let Op::SgprCat8 { words } = *ir.op(*g1)? else { return Err("bad TDM g1".into()) };
    Ok((byte_off, dst, words))
}

fn check_tensor(ir: &Trace<'_>, stmt: &Stmt, stage: usize, piece: usize, qy: bool, joint: bool) -> Result<(), String> {
    let (src, dst, words) = tensor(ir, stmt)?;
    let pad = |interval, amount| (1 << 20) | (interval << 22) | (amount << 25);
    let standard = pad(4, 1);
    // width, height, source pitch, padding, first scratch byte, allocation size
    let (w, h, pitch, flags, start, bytes) = match (stage, piece) {
        (1, 0) => (512, 8, 5120, standard, SCR_X_FP8, 128 * 5120),
        (1, 1) => (16, 8, 160, 0, SCR_X_SCALE, 128 * 160),
        (2, 0) => (1280, 128, 1280, standard, SCR_QR_FP8, 128 * 1280),
        (2, 1) => (40, 128, 40, 0, SCR_QR_SCALE, 128 * 40),
        (3, 0..=7) if qy => (1024, 16, 1024, pad(7, 3), 204 * 32768, 8 * MIB),
        (3, 0) => (1024, 128, 1024, pad(7, 3), SCR_Q_ROPED, 8 * MIB),
        (4, 0) => (1024, 8, if joint { 1024 } else { 4096 }, pad(7, 7), 80 * MIB, 4 * MIB),
        (4, 1) => (32, 8, 128, 0, 84 * MIB, MIB / 8),
        (5, 0..=11) if qy => (128, 128, 128, standard, 468 * 32768, 36 * 32768),
        (5, 12) if qy => (48, 128, 48, 0, 504 * 32768, 2 * 32768),
        (5, 0) => (1536, 128, 1536, standard, SCR_Y_WOA_FP8, 6 * 128 * 1536),
        (5, 1) => (48, 128, 48, 0, SCR_Y_WOA_SCALE, 6 * 128 * 48),
        _ => return Err(format!("unexpected S{stage} TDM {piece}")),
    };
    if words[1..] != [w << 16, h << 16, w << 16, h, pitch, 0, 0].map(Opnd::I32) {
        return Err(format!("wrong S{stage} TDM geometry"));
    }
    for (wg, tid, aux) in [(0, 0, 0x55), (39, 480, 0xaa), (159, 0, 0xaa), (255, 480, 0x55)] {
        let p = Probe { wg, tid, aux, tag: 0x585, ..Probe::default() };
        let mask = if matches!(stage, 2 | 3 | 5) { 15 << (wg & 12) } else { 0 };
        let a = i64::from(ir.eval(src, p)?);
        let lds = i64::from(ir.eval(dst, p)?);
        let padded_pitch = match (stage, piece) {
            (3, _) => 1040,
            (4, 0) => 1056,
            _ if flags == standard => w / 128 * 136,
            _ => w,
        };
        if ir.eval(words[0], p)? != (flags | mask) || a < i64::from(start)
            || a + i64::from((h - 1) * pitch + w) > i64::from(start + bytes)
            || lds < 0 || lds + i64::from(padded_pitch * h) > 320 * 1024 {
            return Err(format!("S{stage} TDM {piece}: invalid mask or footprint"));
        }
    }
    Ok(())
}

#[derive(Default)]
struct ArenaUses {
    // (vector offset, scalar offset) per adjacent pair of B128 operations
    pairs: Vec<(Opnd, Opnd)>,
    ops: usize,
}

impl ArenaUses {
    fn record(&mut self, ir: &Trace<'_>, stage: usize, joint: bool, stmt: &Stmt) -> Result<(), String> {
        let (load, v, s, imm, policy) = match *stmt {
            Stmt::Let { op: Op::BufferLoadN { voff: Some(v), soff, imm, ty: MemTy::B128, cache, .. }, .. } =>
                (true, v, soff, imm, cache),
            Stmt::BufferStoreN { voff: Some(v), soff, imm, ty: MemTy::B128, cache, hi: false, .. } =>
                (false, v, soff, imm, cache),
            _ => return Err("unexpected arena access".into()),
        };
        let split_load = !joint && load && stage != 3;
        let oob = if split_load { 0x7000_0000 } else { OOB_OFF };
        if !matches!(ir.op(v)?, Op::Select { b: Opnd::I32(n), .. } if *n == oob)
            || (!split_load && s != Opnd::I32(0)) || imm != (self.ops % 2) as u32 * 16
            || load != (stage == 6 || stage != 5 && self.ops >= 8)
            || policy != if stage <= 4 { RW_SE } else { RW_DEV } {
            return Err(format!("S{stage}: bad partial mask, policy or split"));
        }
        if imm == 0 { self.pairs.push((v, s)); }
        else {
            let &(first, scalar) = self.pairs.last().ok_or("missing first partial")?;
            // Legacy reductions rematerialize the same constant scalar split.
            if first != v || ir.eval(scalar, Probe::default())? != ir.eval(s, Probe::default())? {
                return Err("torn partial pair".into());
            }
        }
        self.ops += 1;
        Ok(())
    }

    // Invert each observed placement. In the joint layout the pair index
    // recovers x, and bit 14 must decode to the *producer* half. In the two
    // older layouts only PV may enter the upper, otherwise unused windows.
    fn check(&self, ir: &Trace<'_>, stage: usize, joint: bool, hi: bool) -> Result<(), String> {
        if self.ops != [40, 16, 8, 12][stage - 3] { return Err(format!("missing S{stage} partial access")); }
        for wg in [0, 7, 15, 64, 71, 79, 128, 191, 240, 247, 255] {
            let half = ((wg / 16 + 5) / 4 % 2) as u32;
            let local = (wg / 128 * 4 + wg / 16 % 4) * 16 + wg % 16;
            let inactive = (stage == 5 && local >= 120) || (stage == 6 && wg % 16 >= 10);
            for tid in [0, 511] {
                for word in [0x6d39_24ab, !0x6d39_24ab] {
                    let arena = if hi { word & 0xffff } else { word };
                    let p = Probe { wg, tid, tag: 0x585, arena, ..Probe::default() };
                    for (i, &(v, s)) in self.pairs.iter().enumerate() {
                        let vec = ir.eval(v, p)?;
                        if inactive {
                            let mask = if !joint && stage == 6 { 0x7000_0000 } else { OOB_OFF };
                            if vec != mask { return Err(format!("S{stage}: unmasked inactive WG")); }
                            continue;
                        }
                        let mut off = vec.wrapping_add(ir.eval(s, p)?) as u32;
                        if !joint && stage >= 5 { off = off.wrapping_add(LINEAR_WOB - ARENA); }
                        if off >= 64 * MIB || off % 32 != 0 { return Err("partial outside arena".into()); }
                        let d = if stage == 6 { (i / 3) as u32 } else { half };
                        let (owner, x) = if joint {
                            let g = off >> 15;
                            let owner = ((off >> 14) ^ ((word as u32) >> (g >> 6)) ^ (g >> 2) ^ (g >> 5)) & 1;
                            (owner, g * SLOT + off % SLOT)
                        } else if hi && stage == 3 && off % (32 * MIB) >= 16 * MIB {
                            let u = (off / (32 * MIB)) * 512 + (off % (16 * MIB)) / (2 * SLOT);
                            let owner = ((off >> 14) ^ ((arena as u32) >> (u >> 6)) ^ (u >> 2) ^ (u >> 5)) & 1;
                            (owner, 16 * MIB + u * SLOT + off % SLOT)
                        } else { (off / (32 * MIB), off % (32 * MIB)) };
                        let live = match stage {
                            3 if wg / 4 % 2 == 0 => 0..16 * MIB,
                            3 => 16 * MIB..32 * MIB,
                            4 => 0..8 * MIB,
                            _ => 8 * MIB..(8 * MIB + 3 * 128 * 5120 * 4),
                        };
                        if owner != d || !live.contains(&x) {
                            return Err(format!("S{stage}: half-local arena conflict WG={wg} offset={off}"));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum Region {
    Metadata,
    Route,
    Partial,
    Split(usize),
}

#[derive(Default)]
struct Layout {
    tail: [usize; 2],
    arena: [usize; 4],
    split: [usize; 4],
    split_uses: [usize; 4],
}

impl Layout {
    // Classify by interval intersection, not just the starting address. S1's
    // large QKV partial is dead at the full S1->2 handoff; S6 can likewise
    // reuse the Q/Y space only after the full S5->6 handoff.
    fn descriptor(&mut self, stage: usize, off: u32, size: u32, joint: bool, qy: bool) -> Result<Option<Region>, String> {
        let end = off.checked_add(size).ok_or("overflowing scratch interval")?;
        let region = if off == META && joint && size == 1024 {
            self.tail[0] += 1;
            Region::Metadata
        } else if off == ROUTE && size == 260 {
            self.tail[1] += 1;
            Region::Route
        } else if end > 89 * MIB {
            // Stamps occupy [89 MiB, 89 MiB + 2048); reserve the whole tail.
            return Err("scratch overlaps stamps or reserved tail".into());
        } else if stage >= 2 && off < 80 * MIB && end > ARENA {
            let expected = match stage {
                2 => return Err("S2 overlaps partial arena".into()),
                4 if !joint => (ARENA, 40 * MIB),
                5 | 6 if !joint => (LINEAR_WOB, 32 * MIB + 3 * 128 * 5120 * 4),
                _ => (ARENA, 64 * MIB),
            };
            if (off, size) != expected { return Err(format!("S{stage}: mixed partial layouts")); }
            self.arena[stage - 3] += 1;
            Region::Partial
        } else if qy && (2..=5).contains(&stage) && off < ARENA && end > 204 * 32768 {
            let i = QY.iter().position(|&(s, u, n)| (stage, off, size) == (s, u * 32768, n * 32768))
                .ok_or("unexpected Q/ML/Y/YS range")?;
            self.split[i] += 1;
            Region::Split(i)
        } else { return Ok(None); };
        Ok(Some(region))
    }

    fn split_access(&mut self, ir: &Trace<'_>, i: usize, operand: Opnd, stmt: &Stmt) -> Result<(), String> {
        let ty = [MemTy::B128, MemTy::B64, MemTy::B64, MemTy::U8][i];
        // Only ML is read via MUBUF. Q, Y and YS consumers use TDM.
        let expected_load = i == 1 && self.split_uses[i] > 0;
        let (load, r, v, width) = match *stmt {
            Stmt::Let { op: Op::BufferLoadN { rsrc, voff: Some(v), soff: Opnd::I32(0), imm: 0, ty, .. }, .. } =>
                (true, rsrc, v, ty),
            Stmt::BufferStoreN { rsrc, voff: Some(v), soff: Opnd::I32(0), imm: 0, ty, hi: false, .. } =>
                (false, rsrc, v, ty),
            _ => return Err("QY descriptor escaped".into()),
        };
        if r != operand || load != expected_load || width != ty
            || !matches!(ir.op(v)?, Op::Select { b: Opnd::I32(OOB_OFF), .. }) {
            return Err(format!("bad QY access to range {i}"));
        }
        self.split_uses[i] += 1;
        Ok(())
    }
}

/// Audit the unlowered function. Reject unknown layouts, mixed arena lifetimes
/// and malformed accesses rather than returning a partially verified certificate.
pub fn audit_bm128_w16_aid(f: &Function, g: &Graph) -> Result<AidIrCert, String> {
    use SyncTier::{FullChipGlobal as Full, HalfChipLocal as Half};
    let mode = f.name.strip_prefix("dsv41_attn_mono_g1250_bm128_").ok_or("not BM128")?;
    let joint = matches!(mode, "joint_hw" | "joint_qy_hw");
    let qy = mode == "joint_qy_hw";
    let hi = mode == "pv_hi_hw";
    if (!joint && !hi && mode != "route_hw") || f.workgroup_size != 512
        || !f.kd.iter().any(|(k, n)| k == "cluster_dims" && *n == 16)
        || f.contract.grid_defs != [(0, Ext::c(256)), (1, Ext::c(1)), (2, Ext::c(1))]
        || !f.contract.extents.iter().any(|e| e.arg == "scratch" && e.alloc == Ext::c(90 << 20)) {
        return Err("unsupported BM128 W16 layout".into());
    }
    let roof = g.evaluate_mono_roofline(Some(128), HwRates::gfx1250_calibrated())?;
    let sync_tiers: Vec<_> = roof.sync_windows.iter().map(|w| w.tier).collect();
    if sync_tiers != [Full, Full, Half, Half, Half, Full] || !g.nodes.iter().map(|n| n.id.as_str()).eq([
        "attn_mhc", "wqkv_a_norm", "wq_b_rope", "mla_h64_bf16", "wo_a_quant", "wo_b_split", "ffn_mhc",
    ]) { return Err("unexpected mono stages or sync tiers".into()); }

    let mut ir = Trace { pv_hi: hi, ..Trace::default() };
    let mut tickets = Vec::new();
    let mut control = None;
    let mut publish = None;
    let mut metadata = Vec::new();
    let mut tdms = [0usize; 7];
    let mut descriptors = HashMap::new();
    let mut layout = Layout::default();
    let mut uses: [ArenaUses; 4] = std::array::from_fn(|_| ArenaUses::default());
    for stmt in f.stmts() {
        // The first, third and last rendezvous are internal to S0, S1 and S6.
        let stage = match tickets.len() / 3 { 0 | 1 => 0, 2 | 3 => 1, n => (n - 2).min(6) };
        if let Stmt::Let { dst, op } = stmt {
            if ir.defs.insert(*dst, op).is_some() { return Err("duplicate SSA definition".into()); }
            match *op {
                Op::BufferAtomicRet { op: amdgpu_dsl::AtomicOp::AddU32, rsrc, voff: Some(v), soff: Opnd::I32(0),
                    imm: 0, cache: RW_DEV, .. } => {
                    let Op::BufferRsrc { base, num_records: 256 } = *ir.op(rsrc)? else {
                        return Err("bad sync descriptor".into());
                    };
                    if ir.op(base)? != &(Op::KernargPtr { offset: KA_SYNC_CTR }) { return Err("bad sync base".into()); }
                    tickets.push(v);
                }
                Op::BufferAtomicRet { .. } => return Err("unexpected atomic".into()),
                Op::KernargI32 { offset: 284 } => {
                    if control.replace(Opnd::Val(*dst)).is_some() || stage != if hi { 3 } else { 2 } {
                        return Err("unexpected control read".into());
                    }
                }
                Op::KernargPtr { offset: 284 } | Op::KernargF32 { offset: 284 } | Op::KernargPreload { dword: 71 } =>
                    return Err("alternate control read".into()),
                Op::BufferRsrcDyn { base, .. } if ir.scratch_base(base)?.is_some() =>
                    return Err("dynamic scratch bound".into()),
                Op::BufferRsrc { base, num_records: size } => {
                    if let Some(off) = ir.scratch_base(base)? {
                        if let Some(region) = layout.descriptor(stage, off, size, joint, qy)? {
                            descriptors.insert(*dst, (stage, region));
                        }
                    }
                }
                _ => {}
            }
        }
        match stmt {
            Stmt::TensorLoadToLds { .. } => {
                check_tensor(&ir, stmt, stage, tdms[stage], qy, joint)?;
                tdms[stage] += 1;
            }
            Stmt::TensorStoreFromLds { .. } | Stmt::BufferAtomicNoRet { .. } => return Err("unexpected write".into()),
            _ => {}
        }
        for operand in amdgpu_dsl::stmt_operands(stmt) {
            let Opnd::Val(id) = operand else { continue };
            let Some(&(decl, region)) = descriptors.get(&id) else { continue };
            if decl != stage { return Err("descriptor escaped its stage".into()); }
            match (region, stmt) {
                (Region::Metadata, Stmt::Let { dst, op: Op::BufferLoadN { rsrc, voff: Some(v), soff: Opnd::I32(0), imm,
                    ty: MemTy::B32, cache, .. } }) if *rsrc == operand && *cache == RW_DEV && [0, 4, 8, 12, 16].contains(imm) => {
                    let Op::ShlI32(slot, five) = *ir.op(*v)? else { return Err("bad metadata stride".into()) };
                    if Some(slot) != control || ir.op(five)? != &Op::ConstI32(5) { return Err("bad metadata slot".into()); }
                    metadata.push((stage, *imm));
                    ir.words.insert(*dst, (*imm / 4) as usize);
                }
                (Region::Route, Stmt::BufferStoreN { rsrc, voff: Some(v), soff: Opnd::I32(0), imm: 0, ty: MemTy::B32,
                    hi: false, value, cache }) if *rsrc == operand && *cache == RW_DEV && tickets.is_empty() => {
                    if publish.replace((*v, *value)).is_some() { return Err("duplicate HW publication".into()); }
                }
                (Region::Route, Stmt::Let { dst, op: Op::BufferLoadN { rsrc, voff: None, soff: Opnd::I32(0), imm: 0,
                    ty: MemTy::B32, cache } }) if *rsrc == operand && *cache == RW_DEV && tickets.len() == 6 => {
                    if ir.tag.replace(*dst).is_some() { return Err("duplicate HW broadcast".into()); }
                }
                (Region::Partial, _) => uses[stage - 3].record(&ir, stage, joint, stmt)?,
                (Region::Split(i), _) => layout.split_access(&ir, i, operand, stmt)?,
                _ => return Err(format!("unexpected {region:?} access")),
            }
        }
    }
    let expected_meta: &[(usize, u32)] = if qy {
        &[(2, 0), (2, 16), (3, 16), (3, 12), (4, 16), (4, 4), (4, 12), (5, 16), (5, 8), (5, 12), (6, 12)]
    } else if joint {
        &[(2, 0), (3, 12), (3, 16), (4, 16), (4, 4), (4, 12), (5, 8), (5, 12), (6, 12)]
    } else { &[] };
    let Layout { tail, arena, split, split_uses } = layout;
    if control.is_some() != (joint || hi) || metadata != expected_meta || tail != [metadata.len(), 2]
        || joint && !f.contract.ka_ranges.iter().filter(|r| r.0 == 284).copied().eq([(284, 0, 31)]) {
        return Err(format!("invalid metadata reads: {metadata:?}"));
    }
    if arena != [1; 4] || split != [usize::from(qy); 4] || (qy && split_uses != [4, 17, 1, 1])
        || tdms != [0, 2, 2, if qy { 8 } else { 1 }, 2, if qy { 13 } else { 2 }, 0] {
        return Err(format!("unexpected arena {arena:?}, QY {split:?} or TDM {tdms:?}"));
    }
    let logical_edges = ir.routes(publish.ok_or("missing HW publication")?, &tickets)?;
    for (i, accesses) in uses.iter().enumerate() { accesses.check(&ir, i + 3, joint, hi)?; }
    Ok(AidIrCert {
        static_logical_model_only: true, kernel: f.name.clone(), sync_tiers, tdm_count: tdms.iter().sum(),
        meta_loads: metadata.len(), arena_descriptors: if joint { arena.iter().sum() } else { arena[0] },
        qy_descriptors: split.iter().sum(), has_half_local_arena_conflict: false, logical_edges,
    })
}
