//! gfx1250 assembly emission (G1). The instruction selection is the shared one (the MIR of `lower` / `regalloc`); this emitter spells it in the
//! gfx12 / gfx1250 assembler syntax: the gfx950 spelling of an instruction is re-spelled through a table checked against the node's
//! `llvm-mc -mcpu=gfx1250` (docs/gfx1250-plan.md), and the ops whose meaning differs on gfx1250 (the ABI registers, the waits, the barrier)
//! are emitted directly. Anything outside the table is a compile error naming the instruction, never a guess.

use crate::mir::*;
use crate::regalloc::Alloc;
use amdgpu_dsl::DType;

fn round_up(v: u32, m: u32) -> u32 {
    if m <= 1 {
        v
    } else {
        v.div_ceil(m) * m
    }
}

pub struct ClusterBarGuard(u64);

impl Drop for ClusterBarGuard {
    fn drop(&mut self) {
        CLUSTER_BAR_N.with(|c| c.set(self.0));
    }
}

pub fn scope_cluster_bar_counter() -> ClusterBarGuard {
    ClusterBarGuard(CLUSTER_BAR_N.with(|c| c.replace(0)))
}

thread_local! {
    static CLUSTER_BAR_N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// the verbatim instruction texts of the function being emitted (`RegHints::raw_texts`; `inst_lines` sees one instruction only)
    static RAW_TEXTS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    /// a released register assignment: per vreg (views included) the author's SGPR base and width (the cleared exact pins)
    static RELEASED_PINS: std::cell::RefCell<std::collections::HashMap<u32, (u32, u32)>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// A verbatim SCALAR instruction of an exact kernel whose register assignment is released: its words name the author's SGPRs; every SGPR
/// field is re-encoded to the register the allocator gave the operand the author had there. A field naming an SGPR that is not one of the
/// instruction's declared operands is an error (the words would read a register the compiler knows nothing about).
fn reencode_raw_salu(text: &str, a: &Alloc, inst: &MInst) -> Result<String, String> {
    let (words_part, comment) = match text.split_once("//") {
        Some((w, c)) => (w.trim(), c.trim()),
        None => (text.trim(), ""),
    };
    let ws = words_part.strip_prefix(".long").ok_or_else(|| format!("verbatim instruction `{text}`: not a .long"))?;
    let mut words: Vec<u32> = ws.split(',').map(|x| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).map_err(|e| format!("`{text}`: {e}"))).collect::<Result<_, _>>()?;
    // author SGPR -> allocated SGPR, separately for the destination and the sources (an in-place author form - `s_max_i32 s26, s26, 0`,
    // `s_cselect_b64 s[34:35], s[34:35], ..` - names one author register for two values the allocator may place apart)
    let mut smap: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut dmap: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let srcs: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(*r) } else { None }).collect();
    RELEASED_PINS.with(|p| {
        let p = p.borrow();
        let mut add = |m: &mut std::collections::HashMap<u32, u32>, r: u32| {
            if let Some(&(base, w)) = p.get(&r) {
                let new = a.phys[r as usize];
                for k in 0..w {
                    m.insert(base + k, new + k);
                }
            }
        };
        for r in &srcs {
            add(&mut smap, *r);
        }
        if let Some(d) = inst.dst {
            add(&mut dmap, d);
        }
    });
    let w0 = words[0];
    // the SGPR operand fields of the scalar formats: (shift, is a destination)
    let fields: &[u32] = if w0 >> 23 == 0b1_0111_1101 {
        &[0, 16] // SOP1: ssrc0, sdst
    } else if w0 >> 23 == 0b1_0111_1110 {
        &[0, 8] // SOPC: ssrc0, ssrc1
    } else if w0 >> 23 == 0b1_0111_1111 {
        &[] // SOPP: no register
    } else if w0 >> 28 == 0b1011 {
        &[16] // SOPK: sdst
    } else if w0 >> 30 == 0b10 {
        &[0, 8, 16] // SOP2: ssrc0, ssrc1, sdst
    } else {
        return Err(format!("verbatim instruction `{text}`: not a scalar format the released assignment can re-encode"));
    };
    let has_dst = fields.contains(&16);
    for &sh in fields {
        let f = (w0 >> sh) & if sh == 16 { 0x7f } else { 0xff };
        // (a destination field whose IR result is not a register - the instruction's value is its SCC, e.g. a borrow - stays on the
        // author's choice: the register of the source the author named there, which dies here)
        let map = if sh == 16 { if dmap.contains_key(&f) { &dmap } else { &smap } } else { &smap };
        if f < 106 {
            let n = *map.get(&f).ok_or_else(|| format!("verbatim instruction `{text}`: its words read / write s{f}, which is none of its declared operands' registers (released assignment)"))?;
            let mask = if sh == 16 { 0x7fu32 } else { 0xff } << sh;
            words[0] = (words[0] & !mask) | ((n << sh) & mask);
        }
    }
    let w: Vec<String> = words.iter().map(|x| format!("{x:#010x}")).collect();
    // the disassembly comment names the NEW registers (tools read it: the replica emulator)
    let mut out = String::new();
    let cs: Vec<char> = comment.chars().collect();
    let mut k = 0usize;
    let mut nth_reg = 0usize;
    while k < cs.len() {
        let pick = |n: u32| -> Option<u32> { if has_dst && nth_reg == 0 { dmap.get(&n).or(smap.get(&n)).copied() } else { smap.get(&n).copied() } };
        let boundary = k == 0 || !(cs[k - 1].is_ascii_alphanumeric() || cs[k - 1] == '_');
        if cs[k] == 's' && boundary {
            // s<N> or s[<a>:<b>]
            if k + 1 < cs.len() && cs[k + 1].is_ascii_digit() {
                let mut e = k + 1;
                while e < cs.len() && cs[e].is_ascii_digit() {
                    e += 1;
                }
                let n: u32 = cs[k + 1..e].iter().collect::<String>().parse().unwrap_or(u32::MAX);
                if e >= cs.len() || !(cs[e].is_ascii_alphanumeric() || cs[e] == '_') {
                    out.push_str(&format!("s{}", pick(n).unwrap_or(n)));
                    nth_reg += 1;
                    k = e;
                    continue;
                }
            } else if k + 1 < cs.len() && cs[k + 1] == '[' {
                if let Some(close) = cs[k..].iter().position(|c| *c == ']') {
                    let inner: String = cs[k + 2..k + close].iter().collect();
                    if let Some((x, y)) = inner.split_once(':') {
                        if let (Ok(x), Ok(y)) = (x.trim().parse::<u32>(), y.trim().parse::<u32>()) {
                            let nx = pick(x).unwrap_or(x);
                            out.push_str(&format!("s[{}:{}]", nx, nx + (y - x)));
                            nth_reg += 1;
                            k += close + 1;
                            continue;
                        }
                    }
                }
            }
        }
        out.push(cs[k]);
        k += 1;
    }
    Ok(format!(".long {} // {out} (registers re-encoded)", w.join(", ")))
}

fn a_raw_text(k: i64) -> Result<String, String> {
    RAW_TEXTS.with(|r| r.borrow().get(k as usize).cloned()).ok_or_else(|| format!("raw instruction #{k}: no text"))
}

/// The gfx1250 assembly of an allocated function.
pub fn emit(m: &MFunction, a: &Alloc) -> Result<String, String> {
    emit_kd(m, a, &[])
}

/// The kernel-descriptor directives an exact kernel may set (`Function::kd`).
pub const KD_DIRECTIVES: &[&str] = &[
    "user_sgpr_kernarg_preload_length", "user_sgpr_kernarg_preload_offset", "inst_pref_size", "system_vgpr_workitem_id",
    "system_sgpr_workgroup_id_x", "system_sgpr_workgroup_id_y", "system_sgpr_workgroup_id_z", "next_free_vgpr", "next_free_sgpr",
    "memory_ordered", "forward_progress", "float_denorm_mode_32", "float_denorm_mode_16_64", "named_barrier_count", "round_robin_scheduling",
    "fp16_overflow", "group_segment_fixed_size", "kernarg_size",
    // not a descriptor field: the `s_code_end` words after the kernel's code (an exact replay's padding, as the author's toolchain wrote it)
    "code_end_pad",
    // a launch fact for the hang-safety verifier (workgroups per cluster; `gpu_verify_1250`): accepted, not a descriptor field, never printed
    "cluster_dims",
    // launch-ABI facts for the hosts (custom metadata keys, never descriptor fields): the ABI class (1 = KV split + combine kernel, 2 = KV
    // split with the fused last-arriver combine, 3 = the combine kernel of class 1) and the per-buffer extents of its host contract
    "launch_abi", "split_ws_bytes", "split_ctr_bytes", "b_preshuffle", "scale_preshuffle", "persistent_grid", "split_k",
    // the element type of the output matrix C (1 = f32, 2 = bf16): emitted as `.amdc_out_type: f32 | bf16`; a host passing the other
    // output layout would write past (or only half of) its C buffer
    "out_type",
    "text_align",
    "dynamic_cluster",
];

/// The line indices of the loop heads (labels targeted by a branch below them), in text order.
fn loop_heads(lines: &[&str]) -> Vec<usize> {
    let mut heads = std::collections::BTreeSet::new();
    let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (i, l) in lines.iter().enumerate() {
        let s = l.trim();
        if let Some(lab) = s.strip_suffix(':') {
            if !lab.contains(' ') {
                seen.insert(lab, i);
            }
            continue;
        }
        if s.starts_with("s_cbranch_") || s.starts_with("s_branch ") {
            if let Some(&h) = s.split_whitespace().nth(1).and_then(|tgt| seen.get(tgt)) {
                heads.insert(h);
            }
        }
    }
    heads.into_iter().collect()
}

/// The loop heads of emitted gfx1250 text: (label, byte offset from the function start, loop length in bytes up to its last back edge),
/// in text order (index = the `loop_pad:<i>` / `AMDC_LOOP_PAD` index).
pub fn loop_head_report(asm: &str) -> Result<Vec<(String, usize, usize)>, String> {
    let (offs, _) = amdgpu_target::gfx1250_co::label_offsets(asm)?;
    let lines: Vec<&str> = asm.lines().collect();
    let heads = loop_heads(&lines);
    let mut out = Vec::new();
    for h in heads {
        let lab = lines[h].trim().trim_end_matches(':').to_string();
        // the last back edge to this head: the latest branch line naming it
        let last = lines.iter().enumerate().rev().find(|(_, l)| {
            let s = l.trim();
            (s.starts_with("s_cbranch_") || s.starts_with("s_branch ")) && s.split_whitespace().nth(1) == Some(lab.as_str())
        });
        let at = offs.get(&lab).copied().unwrap_or(0);
        // the branch's own offset: the label offsets of the text up to it (an anchor label right after it is not available: use the next label)
        let end = last.and_then(|(i, _)| lines[i + 1..].iter().find_map(|l| l.trim().strip_suffix(':').and_then(|x| offs.get(x).copied()))).unwrap_or(at);
        out.push((lab, at, end.saturating_sub(at)));
    }
    Ok(out)
}

/// `s_nop 0` padding of `pads` = (loop-head index, bytes, jumped over) before those loop heads.
pub fn loop_pad(asm: &str, pads: &[(usize, usize, bool)]) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let heads = loop_heads(&lines);
    let mut out = String::with_capacity(asm.len() + 64);
    for (i, l) in lines.iter().enumerate() {
        if let Some(k) = heads.iter().position(|&h| h == i) {
            for &(_, p, jump) in pads.iter().filter(|(j, _, _)| *j == k) {
                // (the jump itself is 4 bytes of the padding)
                let n = if jump { p.saturating_sub(4) / 4 } else { p / 4 };
                if jump {
                    out.push_str(&format!("    s_branch .Lpad{k}\n"));
                }
                for _ in 0..n {
                    out.push_str("    s_nop 0\n");
                }
                if jump {
                    out.push_str(&format!(".Lpad{k}:\n"));
                }
            }
        }
        out.push_str(l);
        out.push('\n');
    }
    out
}

/// Loop-head alignment: `.p2align n` before every label targeted by a branch BELOW it (a back edge).
pub fn loop_align(asm: &str, n: u32) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut heads = std::collections::HashSet::new();
    let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (i, l) in lines.iter().enumerate() {
        let s = l.trim();
        if let Some(lab) = s.strip_suffix(':') {
            if !lab.contains(' ') {
                seen.insert(lab, i);
            }
            continue;
        }
        if s.starts_with("s_cbranch_") || s.starts_with("s_branch ") {
            if let Some(tgt) = s.split_whitespace().nth(1) {
                if seen.contains_key(tgt) {
                    heads.insert(seen[tgt]);
                }
            }
        }
    }
    let mut out = String::with_capacity(asm.len() + heads.len() * 16);
    for (i, l) in lines.iter().enumerate() {
        if heads.contains(&i) {
            out.push_str(&format!("    .p2align {n}\n"));
        }
        out.push_str(l);
        out.push('\n');
    }
    out
}

/// Marks a line whose instruction is printed as the author's verbatim words: `<text> ##words <w0>,<w1>,..` (windowed like any line, then
/// rewritten to `.long <words> // <text>`).
const VERBATIM_TAG: &str = " ##words ";

/// `emit` with the author's descriptor directives (`kd`) replacing the emitter's.
pub fn emit_kd(m: &MFunction, a: &Alloc, kd: &[(String, i64)]) -> Result<String, String> {
    for (k, _) in kd {
        if !KD_DIRECTIVES.contains(&k.as_str()) && !k.starts_with("g5:") && k != "xnack" && k != "wmma_reuse" && k != "wmma_wait_batch" && k != "sched_xdl_nostall" && k != "cfclean" && k != "msblive" && k != "clause" && k != "preload_max" && k != "interleave_density" && k != "loop_align" && !k.starts_with("loop_pad:") && k != "exact_release" && !k.starts_with("pramp_") {
            return Err(format!("{}: kernel-descriptor directive `{k}` is not settable (known: {})", m.name, KD_DIRECTIVES.join(", ")));
        }
    }
    let kdv = |k: &str| kd.iter().rev().find(|x| x.0 == k).map(|x| x.1);
    let t = &amdgpu_target::gfx1250::GFX1250;
    RAW_TEXTS.with(|r| *r.borrow_mut() = m.reg_hints.raw_texts.clone());
    RELEASED_PINS.with(|p| {
        let mut p = p.borrow_mut();
        p.clear();
        if !m.reg_hints.released_pins_s.is_empty() {
            let pins: std::collections::HashMap<u32, u32> = m.reg_hints.released_pins_s.iter().copied().collect();
            for r in 0..m.vregs.len() as u32 {
                // the vreg, or a view of a pinned tuple
                let (root, off) = { let mut t = r; let mut o = 0u32; for _ in 0..16 { match m.alias.get(&t) { Some(&(u, k)) => { o += k as u32; t = u; } None => break } } (t, o) };
                if let Some(&b) = pins.get(&r).or(pins.get(&root).map(|x| x)) {
                    let base = if pins.contains_key(&r) { b } else { b + off };
                    p.insert(r, (base, m.vreg_class(r).dwords() as u32));
                }
            }
        }
    });
    if crate::regalloc::agpr_count(m, a) > 0 {
        return Err(format!("{}: gfx1250 has no AGPRs (the allocation used some)", m.name));
    }
    let mut out = String::new();
    out.push_str("// Generated by amdc (AMDGPU_RustDSL), target gfx1250. Do not edit.\n");
    out.push_str(".text\n");
    out.push_str(&format!(".globl {}\n", m.name));
    let ta = kdv("text_align").filter(|&n| (2..=14).contains(&n)).unwrap_or(8);
    out.push_str(&format!(".p2align {ta}\n"));
    out.push_str(&format!(".type {},@function\n", m.name));
    out.push_str(&format!("{}:\n", m.name));
    // the kernel prologue the gfx1250 assembler requires (s_mov_b64 / v_nop / global_prefetch_b8 first) and LLVM emits for every kernel, in
    // LLVM's form, v0 the packed workitem ids (read only). Its scratch SGPR pair is the first even pair after the kernarg pointer and the
    // preloaded kernarg dwords (s[2 .. 2 + n) hold the preload until their copies: writing one of them here would replace a kernel argument;
    // nothing else is live at entry). Exact mode: the author's instructions are the prologue (none added).
    if !m.exact {
        let p = (2 + super::preload_n()).next_multiple_of(2).max(6);
        abi_inputs_intact(m, a, p, super::preload_n())?;
        // MODE bit 25 = REPLAY_MODE (multi-group XNACK replay, the mode the s_wait_xcnt placement assumes): public LLVM sets it at the
        // entry of every gfx1250 kernel with XNACK (llvm/lib/Target/AMDGPU/SIInsertWaitcnts.cpp, `if (ST.hasWaitXcnt() &&
        // ST.isXNACKEnabled())` in the entry-function block); the ROCm clang emits it for every gfx1250 kernel
        out.push_str("    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1\n");
        out.push_str(&format!("    s_mov_b64 s[{p}:{}], 0\n", p + 1));
        out.push_str("    v_nop\n");
        out.push_str(&format!("    global_prefetch_b8 v0, s[{p}:{}] scope:SCOPE_SE\n", p + 1));
        // the relaxed scheduling mode 2 (token `mode2` / AMDC_MODE2): the program owns the va_vdst / vm_vsrc waits (check.rs mode2_plan)
        if super::mode2_enabled(m) {
            out.push_str("    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n");
            if kdv("sched_xdl_nostall").unwrap_or(0) != 0 {
                out.push_str("    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1\n");
            }
        }
        // EXPERIMENT (opt-in, never default): extra mode-register writes at the entry of every wave, `AMDC_SETREG_EXTRA=REG:off:size:value[,..]`
        // with REG = SCHED_MODE | MODE (e.g. `SCHED_MODE:2:1:1` = the vendor GEMM's scheduling-mode bit 2): for power / energy A/B runs.
        // The text goes through the same asm rules as every kernel (GV-1250-SCHED-MODE / PRIV / SETREG-MSB)
        if let Ok(spec) = std::env::var("AMDC_SETREG_EXTRA") {
            for item in spec.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                let f: Vec<&str> = item.split(':').collect();
                let reg = match f.first().copied() {
                    Some("SCHED_MODE") => "HW_REG_WAVE_SCHED_MODE",
                    Some("MODE") => "HW_REG_WAVE_MODE",
                    _ => return Err(format!("AMDC_SETREG_EXTRA: `{item}`: REG must be SCHED_MODE or MODE")),
                };
                let n = |k: usize| f.get(k).and_then(|x| x.parse::<u32>().ok());
                match (n(1), n(2), n(3)) {
                    (Some(o), Some(s), Some(v)) if o < 32 && (1..=32).contains(&s) && o + s <= 32 => out.push_str(&format!("    s_setreg_imm32_b32 hwreg({reg}, {o}, {s}), {v}\n")),
                    _ => return Err(format!("AMDC_SETREG_EXTRA: `{item}`: expected REG:offset:size:value")),
                }
            }
        }
    }
    // the split-counter waits (gfx1250 waits.rs): the shared pass's waits re-expressed, plus XCNT
    // exact mode: the author's waits and padding are verified (check.rs), never added to
    use crate::exact::release as rel;
    let plan = if m.exact && !rel::released(rel::WAITS) { super::waits::Plan::default() } else { super::waits::plan(m, a) };
    // the gfx1250 software hazards (hazards.rs); the shared pass's s_nop wait states are not needed on gfx1250 (all other VALU dependencies
    // interlock) and are dropped, except the author's in exact mode
    let hz = if m.exact && !rel::released(rel::HAZARDS) { super::hazards::Plan::default() } else { super::hazards::plan(m, a) };
    // mode 2: the s_wait_alu waits, planned and independently checked (an unsound plan is a compile error)
    let alu: std::collections::HashMap<(usize, usize), u32> = if super::mode2_enabled(m) {
        super::check::mode2_plan(m, a, &plan).map_err(|e| format!("{}: mode-2 wait self-check: {} missing wait(s)\n  {}", m.name, e.len(), e.join("\n  ")))?
    } else {
        Default::default()
    };
    // VGPRs above v255: the MSB window (msb.rs); 0 at every block start
    let windowed = a.max_v > 256 || m.blocks.iter().any(|b| b.insts.iter().any(|i| i.op == MOp::SSetVgprMsb));
    // (exact mode: the author's MSBs carry along the layout, as the author's code runs; the compiler's are 0 at every block start)
    let mut msb = super::msb::Msb::default();
    // `msblive` (opt-in, not exact): the windows are resolved over the CFG after the blocks are written (`msb::live_resolve`): instruction lines
    // go out unwindowed (`msb::RAW`), the default block-end reset is a marker (`msb::END`)
    let msblive = !m.exact && windowed && kdv("msblive").unwrap_or(0) != 0;
    // exact mode: the author's block order (`Stmt::LayoutKey`); an unkeyed block stays right after the block before it
    let order: Vec<usize> = if m.exact && !m.reg_hints.layout_keys.is_empty() && !rel::released(rel::LAYOUT) {
        let key: std::collections::HashMap<u32, u32> = m.reg_hints.layout_keys.iter().map(|(l, k)| (*l, *k)).collect();
        let mut cur = (0u32, 0u32);
        let mut ks: Vec<((u32, u32), usize)> = Vec::new();
        for (i, b) in m.blocks.iter().enumerate() {
            cur = match key.get(&b.label) {
                // (sub-key 1: an unkeyed block before it - the entry - stays first; the unkeyed blocks after it follow with 2, 3, ..)
                Some(k) => (*k, 1),
                None => (cur.0, cur.1 + 1),
            };
            ks.push((cur, i));
        }
        ks.sort_by_key(|x| x.0);
        ks.into_iter().map(|x| x.1).collect()
    } else {
        (0..m.blocks.len()).collect()
    };
    let keyed = order.len() == m.blocks.len() && m.exact && !m.reg_hints.layout_keys.is_empty() && !rel::released(rel::LAYOUT);
    let cfclean = !m.exact && kdv("cfclean").unwrap_or(0) != 0;
    // keyed layout / `cfclean`: blocks without instructions (and no block-end waits) that only jump on are not laid out; every edge goes to its final block
    let thru: std::collections::HashMap<u32, u32> = if keyed || cfclean {
        let has_key: std::collections::HashSet<u32> = m.reg_hints.author_branches.iter().copied().collect();
        m.blocks
            .iter()
            .enumerate()
            .filter_map(|(bi, b)| {
                let no_end = plan.end.get(&bi).map_or(true, |v| v.is_empty());
                match (&b.term, b.insts.is_empty() && no_end && !has_key.contains(&b.label)) {
                    (Term::Goto(t), true) => Some((b.label, *t)),
                    _ => None,
                }
            })
            .collect()
    } else {
        Default::default()
    };
    let fin = |mut l: u32| {
        for _ in 0..64 {
            match thru.get(&l) {
                Some(&n) if n != l => l = n,
                _ => break,
            }
        }
        l
    };
    let order: Vec<usize> = order.into_iter().filter(|&i| !thru.contains_key(&m.blocks[i].label)).collect();
    let pos: std::collections::HashMap<u32, usize> = order.iter().enumerate().map(|(k, &i)| (m.blocks[i].label, k)).collect();
    // keyed layout: `A: if c goto T (backward); B: goto E (forward)` with B the author's branch-only block right after A and reached only
    // from A is the same control flow as the author's latch `A: if !c goto E; B: goto T` - written the author's way
    let mut latch_a: std::collections::HashMap<u32, (Pred, u32, u32)> = Default::default();
    let mut latch_b: std::collections::HashMap<u32, u32> = Default::default();
    // (the second shape: `A: if c goto B; else goto H (backward)` with B next, empty, `goto E` (forward; B may be a shared exit): the
    // author's `A: if c goto E; B: goto H`, every other edge into B going straight to E)
    let mut redirect: std::collections::HashMap<u32, u32> = Default::default();
    if keyed {
        let mut preds: std::collections::HashMap<u32, usize> = Default::default();
        for b in &m.blocks {
            match &b.term {
                Term::Goto(t) => *preds.entry(fin(*t)).or_default() += 1,
                Term::CondGoto { target, fall, .. } => {
                    *preds.entry(fin(*target)).or_default() += 1;
                    *preds.entry(fin(*fall)).or_default() += 1;
                }
                Term::Endpgm => {}
            }
        }
        for (k, &bi) in order.iter().enumerate() {
            let b = &m.blocks[bi];
            let Term::CondGoto { on, target, fall } = &b.term else { continue };
            let (tg, fl) = (fin(*target), fin(*fall));
            let Some(&nb) = order.get(k + 1) else { continue };
            let nbk = &m.blocks[nb];
            let keyed_b = m.reg_hints.layout_keys.iter().any(|(l, _)| *l == fl);
            let Term::Goto(e) = &nbk.term else { continue };
            let e = fin(*e);
            if tg == nbk.label && nbk.insts.is_empty() && keyed_b {
                let (pf, pe) = (pos.get(&fl).copied().unwrap_or(usize::MAX), pos.get(&e).copied().unwrap_or(0));
                if pf <= k && pe > k + 1 {
                    latch_a.insert(b.label, (*on, e, tg));
                    latch_b.insert(tg, fl);
                    redirect.insert(tg, e);
                }
                continue;
            }
            if fl != nbk.label || !nbk.insts.is_empty() || !keyed_b || preds.get(&fl) != Some(&1) {
                continue;
            }
            let Term::Goto(e) = &nbk.term else { continue };
            let e = fin(*e);
            let (pt, pe) = (pos.get(&tg).copied().unwrap_or(usize::MAX), pos.get(&e).copied().unwrap_or(0));
            if pt <= k && pe > k + 1 {
                let inv = match on {
                    Pred::Scc0 => Pred::Scc1,
                    Pred::Scc1 => Pred::Scc0,
                    Pred::Vccnz => Pred::Vccz,
                    Pred::Vccz => Pred::Vccnz,
                };
                latch_a.insert(b.label, (inv, e, fl));
                latch_b.insert(fl, tg);
            }
        }
    }
    for (oi, &bi) in order.iter().enumerate() {
        let b = &m.blocks[bi];
        let next_label = order.get(oi + 1).map(|&n| m.blocks[n].label);
        out.push_str(&format!("BB{}:\n", b.label));
        if !m.exact {
            msb = super::msb::Msb::default();
        }
        let mut skip_next = false;
        for (ii, inst) in b.insts.iter().enumerate() {
            if skip_next {
                skip_next = false;
                continue;
            }
            let lines = match plan.replace.get(&(bi, ii)) {
                Some(r) => r.clone(),
                None if inst.op == MOp::SNop && !m.exact => Vec::new(),
                None => {
                    let mut v = plan.before.get(&(bi, ii)).cloned().unwrap_or_default();
                    v.extend(hz.before.get(&(bi, ii)).cloned().unwrap_or_default());
                    if let Some(d) = alu.get(&(bi, ii)) {
                        v.push(format!("s_wait_alu {d:#x}"));
                    }
                    v.extend(inst_lines(a, inst).map_err(|e| format!("{}: block {}: {e}", m.name, b.label))?);
                    v
                }
            };
            // VOPD: the pair's two instructions as one dual line when the final text meets every rule and nothing lands between them
            let mut lines = lines;
            if super::vopd::is_first(bi, ii) && ii + 1 < b.insts.len() && !plan.replace.contains_key(&(bi, ii + 1)) && !plan.before.contains_key(&(bi, ii + 1)) && !hz.before.contains_key(&(bi, ii + 1)) && !alu.contains_key(&(bi, ii + 1)) && b.insts[ii + 1].op != MOp::SNop {
                if let Ok(l2) = inst_lines(a, &b.insts[ii + 1]) {
                    if l2.len() == 1 {
                        if let Some(d) = lines.last().and_then(|l1| super::vopd::merge(l1, &l2[0])) {
                            *lines.last_mut().unwrap() = d;
                            skip_next = true;
                        }
                    }
                }
            }
            let n_lines = lines.len();
            for (li, line) in lines.into_iter().enumerate() {
                let mut ls = if msblive { vec![format!("{}{line}", super::msb::RAW)] } else if windowed { super::msb::window(&line, &mut msb, m.exact && !rel::released(rel::MSB)).map_err(|e| format!("{}: block {}: {e}", m.name, b.label))? } else { vec![line] };
                for l in ls.iter_mut() {
                    if let Some((text, w)) = l.split_once(VERBATIM_TAG) {
                        let words = w.split(',').map(|x| x.trim()).collect::<Vec<_>>().join(", ");
                        *l = format!(".long {words} // {} (verbatim words)", text.trim());
                    }
                }
                // the author's words for this instruction (exact replay): its line, checked by the window above, becomes their comment
                if let (Some(w), true) = (&inst.words, li + 1 == n_lines) {
                    if let Some(last) = ls.last_mut() {
                        *last = format!(".long {} // {}", w.iter().map(|x| format!("{x:#010x}")).collect::<Vec<_>>().join(", "), last.trim());
                    }
                }
                for l in ls {
                    out.push_str("    ");
                    out.push_str(&l);
                    out.push('\n');
                }
            }
        }
        if msblive {
            if !matches!(b.term, Term::Endpgm) {
                out.push_str(&format!("    {}\n", super::msb::END));
            }
        } else if windowed && (!m.exact || rel::released(rel::MSB)) && msb != super::msb::Msb::default() && !matches!(b.term, Term::Endpgm) {
            out.push_str("    s_set_vgpr_msb 0\n");
        }
        for line in plan.end.get(&bi).into_iter().flatten() {
            out.push_str(&format!("    {line}\n"));
        }

        let redir = |l: u32| redirect.get(&l).copied().unwrap_or(l);
        let term = match &b.term {
            // an author's latch block (only its branch) whose terms were swapped by the structure: see `latch` above
            Term::Goto(_) if latch_b.contains_key(&b.label) => Term::Goto(latch_b[&b.label]),
            Term::CondGoto { .. } if latch_a.contains_key(&b.label) => {
                let (p, e, f) = latch_a[&b.label];
                Term::CondGoto { on: p, target: e, fall: f }
            }
            Term::Goto(t) => Term::Goto(redir(fin(*t))),
            Term::CondGoto { on, target, fall } => {
                let (tg, fl) = (redir(fin(*target)), redir(fin(*fall)));
                if tg == fl {
                    Term::Goto(tg)
                } else {
                    Term::CondGoto { on: *on, target: tg, fall: fl }
                }
            }
            x => x.clone(),
        };
        match &term {
            Term::Goto(t) => {
                // (an author's block that is only its branch keeps it, even to the next block: the author wrote it)
                // (the author's own branch - `Stmt::Goto` - is written even to the next block)
                let only_branch = keyed && m.reg_hints.author_branches.contains(&b.label);
                if only_branch || !((m.elide_fallthrough || keyed) && next_label == Some(*t)) {
                    out.push_str(&format!("    s_branch BB{t}\n"))
                }
            }
            Term::CondGoto { on, target, fall } => {
                let br = match on {
                    Pred::Scc0 => "s_cbranch_scc0",
                    Pred::Scc1 => "s_cbranch_scc1",
                    Pred::Vccnz => "s_cbranch_vccnz",
                    Pred::Vccz => "s_cbranch_vccz",
                };
                // (keyed layout, neither side next: the conditional branch goes forward and the unconditional one back, as an author
                // writes a loop latch - `s_cbranch_<inv> exit; s_branch header`)
                let backward = |l: u32| pos.get(&l).map_or(false, |&p| p <= oi);
                let flip = keyed && next_label != Some(*target) && next_label != Some(*fall) && backward(*target) && !backward(*fall);
                if flip {
                    let inv = match on {
                        Pred::Scc0 => "s_cbranch_scc1",
                        Pred::Scc1 => "s_cbranch_scc0",
                        Pred::Vccnz => "s_cbranch_vccz",
                        Pred::Vccz => "s_cbranch_vccnz",
                    };
                    out.push_str(&format!("    {inv} BB{fall}\n"));
                    out.push_str(&format!("    s_branch BB{target}\n"));
                } else if (keyed || (cfclean && m.elide_fallthrough)) && next_label == Some(*target) && next_label != Some(*fall) {
                    // the layout puts the taken side next: the inverse branch to the other side, nothing else
                    let inv = match on {
                        Pred::Scc0 => "s_cbranch_scc1",
                        Pred::Scc1 => "s_cbranch_scc0",
                        Pred::Vccnz => "s_cbranch_vccz",
                        Pred::Vccz => "s_cbranch_vccnz",
                    };
                    out.push_str(&format!("    {inv} BB{fall}\n"));
                } else {
                    out.push_str(&format!("    {br} BB{target}\n"));
                    if !((m.elide_fallthrough || keyed) && next_label == Some(*fall)) {
                        out.push_str(&format!("    s_branch BB{fall}\n"));
                    }
                }
            }
            Term::Endpgm => out.push_str("    s_endpgm\n"),
        }
    }
    if msblive {
        out = super::msb::live_resolve(&out).map_err(|e| format!("{}: msblive: {e}", m.name))?;
    }
    // mode 2: the waits of the emitter's own multi-instruction expansions (invisible to the MIR plan), completed on the text
    if super::mode2_enabled(m) {
        out = crate::gpu_verify_1250::mode2_complete(&out);
    }
    // WMMA wait batching (opt-in `AMDC_WMMA_WAIT_BATCH`, kd `wmma_wait_batch` = 1): inside a run of WMMAs interleaved only with
    // `s_wait_dscnt` / `s_set_vgpr_msb`, the per-WMMA LDS waits become one wait before the run with the smallest count (a stronger wait:
    // always sound), so the WMMAs issue back to back and the reuse bits can chain
    if !m.exact && (kdv("wmma_wait_batch").unwrap_or(0) != 0 || std::env::var("AMDC_WMMA_WAIT_BATCH").is_ok()) {
        out = wmma_wait_batch(&out);
    }
    // operand reuse, default on (kd entry `wmma_reuse` = 0 or `AMDC_NO_WMMA_REUSE` turn it off): a WMMA whose very next instruction is a
    // WMMA of the same opcode reading the same A (B) register text - no line in between, so no window change and no write between -
    // tells the matrix core to keep them (`matrix_a_reuse` / `matrix_b_reuse`, as the vendor kernels do; LLVM exposes the bits as operands
    // of the WMMA intrinsics). After the mode-2 completion, so no inserted wait can separate a flagged pair. Not in exact mode (the
    // author's bits). Measured (MI450 node, 2026-11-21, paired): the persistent-cluster GEMM 8192^3 -0.4 % us in 3 of 3 short-run pairs, neutral
    // under sustained load at the power cap (2.5 kW, ~1.52 GHz either way); the MLA has no adjacent WMMA pair.
    if !m.exact && kdv("wmma_reuse").unwrap_or(1) != 0 && std::env::var("AMDC_NO_WMMA_REUSE").is_err() {
        // `wide` (kd `wmma_reuse` = 2 or AMDC_WMMA_REUSE=wide; opt-in, the A/B power experiment): every pair the vendor flags - the next
        // matrix instruction of the same opcode reading the same absolute A / B registers with only LDS loads (not of those registers),
        // `s_set_vgpr_msb` and scalar instructions between (super::reuse)
        let wide = kdv("wmma_reuse") == Some(2) || std::env::var("AMDC_WMMA_REUSE").map_or(false, |v| v == "wide");
        out = if wide { super::reuse::apply(&out, true) } else { wmma_reuse(&out) };
    }
    // the packed lookup-table converts: a safe instruction must issue right after each (public LLVM fixVPermPk16Hazard): a `v_nop` unless
    // the next instruction in program order is one (G5 GV-1250-PERMPK16 checks the result)
    if !m.exact {
        out = permpk16_pad(&out);
    }
    // instruction clauses (opt-in: kd `clause` = 1): runs of 2..=16 back-to-back loads of one kind get an `s_clause`
    if !m.exact && kdv("clause").unwrap_or(0) != 0 {
        out = clause_form(&out);
    }
    // loop-head alignment (opt-in: kd `loop_align` = N or `AMDC_LOOP_ALIGN=N`, N = log2 bytes, 2..=8): every label that a LATER branch
    // targets starts on a 2^N-byte boundary (`.p2align N`: the assembler pads with `s_nop 0`, executed once on the fall-through entry)
    let la = kdv("loop_align").or_else(|| std::env::var("AMDC_LOOP_ALIGN").ok().and_then(|v| v.parse().ok())).unwrap_or(0);
    if !m.exact && (2..=8).contains(&la) {
        out = loop_align(&out, la as u32);
    }
    // loop placement experiments (opt-in `AMDC_LOOP_PAD=i:P[,j:Q..]`): P bytes of `s_nop 0` (P a multiple of 4) before the i-th loop head
    // (back-edge target, in text order; executed once per entry on the fall-through path)
    // (a kernel pins its placement with kd entries `loop_pad:<i>` = bytes: jumped-over padding before loop head i; the env spec wins)
    let kd_pads: Vec<String> = kd.iter().filter_map(|(k, v)| k.strip_prefix("loop_pad:").map(|i| format!("{i}:{v}j"))).collect();
    let pad_spec = std::env::var("AMDC_LOOP_PAD").ok().or_else(|| (!kd_pads.is_empty()).then(|| kd_pads.join(",")));
    if let (false, Some(spec)) = (m.exact, pad_spec) {
        // (`i:Pj`: the padding is jumped over - `s_branch` around it - so it moves the code without delaying the waves)
        let pads: Vec<(usize, usize, bool)> = spec
            .split(',')
            .filter_map(|x| {
                let (i, p) = x.split_once(':')?;
                let j = p.trim().ends_with('j');
                Some((i.trim().parse().ok()?, p.trim().trim_end_matches('j').parse().ok()?, j))
            })
            .collect();
        out = loop_pad(&out, &pads);
    }
    for _ in 0..kdv("code_end_pad").unwrap_or(0) {
        out.push_str("    s_code_end\n");
    }
    out.push_str(&format!(".size {}, .-{}\n", m.name, m.name));

    let vgpr = kdv("next_free_vgpr").map(|v| v as u32).unwrap_or_else(|| round_up(a.max_v.max(1), t.emit.vgpr_granule));
    let sgpr = kdv("next_free_sgpr").map(|v| v as u32).unwrap_or(a.max_s.max(1));
    let preload = kdv("user_sgpr_kernarg_preload_length").unwrap_or(super::preload_n() as i64);
    let d = |k: &str, dflt: i64| kdv(k).unwrap_or(dflt);
    // (the kernel descriptor's alignment padding goes into .text; an exact replay pads with the author's s_code_end instead)
    out.push_str(if kdv("code_end_pad").is_some() { "\n" } else { "\n.p2align 6\n" });
    out.push_str(&format!(".amdhsa_kernel {}\n", m.name));
    out.push_str(&format!("    .amdhsa_group_segment_fixed_size {}\n", d("group_segment_fixed_size", m.lds_bytes as i64)));
    out.push_str("    .amdhsa_private_segment_fixed_size 0\n");
    out.push_str(&format!("    .amdhsa_kernarg_size {}\n", d("kernarg_size", round_up(m.kernarg_size, 8) as i64)));
    // the kernarg segment pointer in s[0:1] (then the preloaded kernarg dwords); the workgroup ids are architected (TTMP9 / TTMP7), the
    // workitem ids packed in v0
    out.push_str(&format!("    .amdhsa_user_sgpr_count {}\n", 2 + preload));
    out.push_str("    .amdhsa_user_sgpr_kernarg_segment_ptr 1\n");
    if preload > 0 {
        out.push_str(&format!("    .amdhsa_user_sgpr_kernarg_preload_length {preload}\n"));
        out.push_str(&format!("    .amdhsa_user_sgpr_kernarg_preload_offset {}\n", d("user_sgpr_kernarg_preload_offset", 0)));
    }
    out.push_str("    .amdhsa_wavefront_size32 1\n");
    for k in ["x", "y", "z"] {
        out.push_str(&format!("    .amdhsa_system_sgpr_workgroup_id_{k} {}\n", d(&format!("system_sgpr_workgroup_id_{k}"), 1)));
    }
    out.push_str(&format!("    .amdhsa_system_vgpr_workitem_id {}\n", d("system_vgpr_workitem_id", 2)));
    out.push_str(&format!("    .amdhsa_next_free_vgpr {vgpr}\n"));
    out.push_str(&format!("    .amdhsa_next_free_sgpr {sgpr}\n"));
    let named = m.blocks.iter().flat_map(|b| b.insts.iter()).filter_map(|i| match i.op {
        MOp::SBarrierInit | MOp::SBarrierJoin | MOp::SBarrierSignal | MOp::SBarrierSignalSkip | MOp::SBarrierWait => Some((i.imm & 0xffff) as i16 as i64),
        _ => None,
    }).filter(|id| *id > 0).max().unwrap_or(0);
    out.push_str(&format!("    .amdhsa_named_barrier_count {}\n", d("named_barrier_count", named)));
    let (d32, d64, _ieee) = m.fp_mode.unwrap_or((3, 3, false));
    out.push_str(&format!("    .amdhsa_float_denorm_mode_32 {}\n", d("float_denorm_mode_32", d32 as i64)));
    out.push_str(&format!("    .amdhsa_float_denorm_mode_16_64 {}\n", d("float_denorm_mode_16_64", d64 as i64)));
    for k in ["inst_pref_size", "memory_ordered", "forward_progress", "round_robin_scheduling", "fp16_overflow"] {
        if let Some(mut v) = kdv(k) {
            if k == "inst_pref_size" && v < 0 {
                // Auto-size instruction prefetch (in 128-byte lines) to a strict lower bound of `.text` so hardware never prefetches past `.text`.
                v = ((text_min_bytes(&out) / 128) as i64).min(255);
            }
            out.push_str(&format!("    .amdhsa_{k} {v}\n"));
        }
    }
    out.push_str(".end_amdhsa_kernel\n");

    out.push_str("\n.amdgpu_metadata\n---\namdhsa.kernels:\n");
    out.push_str(&format!("  - .name: {}\n", m.name));
    out.push_str(&format!("    .symbol: {}.kd\n", m.name));
    out.push_str(&format!("    .kernarg_segment_size: {}\n", round_up(m.kernarg_size, 8)));
    out.push_str("    .kernarg_segment_align: 8\n");
    out.push_str(&format!("    .group_segment_fixed_size: {}\n", m.lds_bytes));
    out.push_str("    .private_segment_fixed_size: 0\n");
    out.push_str(&format!("    .wavefront_size: {}\n", t.wave.lanes));
    out.push_str(&format!("    .max_flat_workgroup_size: {}\n", m.workgroup_size));
    out.push_str(&format!("    .sgpr_count: {sgpr}\n"));
    out.push_str(&format!("    .vgpr_count: {vgpr}\n"));
    out.push_str("    .sgpr_spill_count: 0\n");
    out.push_str("    .vgpr_spill_count: 0\n");
    // the work-groups per cluster the launch must use (a custom metadata key: the runtime ignores it, the hosts read it and refuse another launch shape; 0 / absent = no cluster)
    if let Some(c) = kdv("cluster_dims") {
        if c > 1 {
            out.push_str(&format!("    .cluster_workgroups: {c}\n"));
        }
    }
    // the launch ABI class and its buffer extents (custom keys: the runtime ignores them, the hosts refuse a launch that does not match)
    for (k, key) in [("launch_abi", "amdc_launch_abi"), ("split_ws_bytes", "amdc_split_ws_bytes"), ("split_ctr_bytes", "amdc_split_ctr_bytes"), ("b_preshuffle", "amdc_b_preshuffle"), ("scale_preshuffle", "amdc_scale_preshuffle"), ("persistent_grid", "amdc_persistent_grid"), ("split_k", "amdc_split_k"), ("dynamic_cluster", "amdc_dynamic_cluster")] {
        if let Some(v) = kdv(k) {
            out.push_str(&format!("    .{key}: {v}\n"));
        }
    }
    match kdv("out_type") {
        Some(1) => out.push_str("    .amdc_out_type: f32\n"),
        Some(2) => out.push_str("    .amdc_out_type: bf16\n"),
        Some(v) => return Err(format!("{}: kd out_type {v} (1 = f32, 2 = bf16)", m.name)),
        None => {}
    }
    out.push_str("    .args:\n");
    // every kernarg byte must be covered by an `.args` entry: the runtime copies a launch's arguments entry by entry (a word read only through
    // the kernarg preload, or skipped by the DSL's args, would otherwise arrive as garbage): gaps get by-value padding entries
    let ksize = round_up(m.kernarg_size.max(kdv("kernarg_size").unwrap_or(0) as u32), 4);
    let mut cover: Vec<(u32, u32)> = m.args.iter().map(|x| (x.offset, x.offset + x.size)).collect();
    cover.sort();
    let mut gaps = Vec::new();
    let mut at = 0u32;
    for (s, e) in &cover {
        if *s > at {
            gaps.push((at, *s));
        }
        at = at.max(*e);
    }
    if at < ksize {
        gaps.push((at, ksize));
    }
    for (k, (s, e)) in gaps.iter().enumerate() {
        out.push_str(&format!("      - .name: \"pad{k}\"\n        .offset: {s}\n        .size: {}\n        .value_kind: by_value\n", e - s));
    }
    for arg in &m.args {
        out.push_str(&format!("      - .name: \"{}\"\n", arg.name));
        out.push_str(&format!("        .offset: {}\n", arg.offset));
        out.push_str(&format!("        .size: {}\n", arg.size));
        match arg.dsl_ty {
            DType::Ptr => out.push_str("        .value_kind: global_buffer\n        .address_space: global\n"),
            DType::F32 => out.push_str("        .value_kind: by_value\n        .value_type: f32\n"),
            _ => out.push_str("        .value_kind: by_value\n        .value_type: i32\n"),
        }
    }
    out.push_str(&format!("amdhsa.target: amdgcn-amd-amdhsa--{}\n", t.name));
    out.push_str("amdhsa.version:\n  - 1\n  - 2\n...\n");
    out.push_str(".end_amdgpu_metadata\n");
    if std::env::var("AMDC_DSCNT_MERGE").map_or(false, |v| v == "1") {
        out = merge_dscnt(&out);
    }
    // the power ramp (opt-in: kd `pramp_*` or AMDC_POWER_RAMP; no-effect fillers at the entry / the first WMMAs / the end, a staggered
    // start; every inserted line tagged and checked by GV-1250-POWER-RAMP): see super::pramp
    if !m.exact {
        let sp = super::pramp::Spec::from(&kdv).map_err(|e| format!("{}: {e}", m.name))?;
        if !sp.is_empty() {
            out = super::pramp::apply(&out, &sp).map_err(|e| format!("{}: {e}", m.name))?;
        }
    }
    Ok(out)
}

/// (`AMDC_DSCNT_MERGE=1`, the replica-release factor study) Consecutive `s_wait_dscnt` with no LDS instruction issued between them (and no
/// label): one wait, at the first position, for the smaller count. Waiting earlier for more is always correct (no LDS operation was added
/// in between, so the later wait is implied); it trades an earlier stall for fewer wait instructions - the author's grouping.
fn merge_dscnt(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut keep: Vec<Option<String>> = lines.iter().map(|l| Some(l.to_string())).collect();
    let mut last: Option<(usize, u32)> = None;
    for (i, l) in lines.iter().enumerate() {
        let s = l.trim();
        if s.ends_with(':') || s.starts_with('.') || s.starts_with("s_branch") || s.starts_with("s_cbranch") || s.starts_with("s_endpgm") {
            last = None;
            continue;
        }
        if let Some(n) = s.strip_prefix("s_wait_dscnt") {
            let n = n.trim();
            let v = if let Some(h) = n.strip_prefix("0x") { u32::from_str_radix(h, 16).ok() } else { n.parse().ok() };
            let Some(v) = v else {
                last = None;
                continue;
            };
            if let Some((j, w)) = last {
                let m = v.min(w);
                keep[j] = Some(format!("  s_wait_dscnt {m:#x}"));
                keep[i] = None;
                last = Some((j, m));
            } else {
                last = Some((i, v));
            }
            continue;
        }
        if s.starts_with("ds_") {
            last = None;
        }
    }
    let mut out = String::with_capacity(text.len());
    for l in keep.into_iter().flatten() {
        out.push_str(&l);
        out.push('\n');
    }
    out
}

/// The gfx1250 lines of one instruction.
pub fn inst_lines(a: &Alloc, inst: &MInst) -> Result<Vec<String>, String> {
    let d_s = || inst.dst.map(|r| format!("s{}", a.phys[r as usize])).unwrap_or_default();
    let d_v = || inst.dst.map(|r| format!("v{}", a.phys[r as usize])).unwrap_or_default();
    let lines = match inst.op {
        // the ABI registers: s[0:1] the kernarg segment pointer (user SGPRs); the workgroup ids are architected: x = TTMP9, y = TTMP7[15:0],
        // z = TTMP7[31:16] (no workgroup clusters in G1)
        // (the workgroup ids lower to SReadTtmp on gfx1250; s2.. hold the preloaded kernarg dwords: `Op::KernargPreload`)
        MOp::SReadPhys => {
            if inst.dst.map(|r| a.phys[r as usize] as i64) == Some(inst.imm) {
                vec![]
            } else {
                vec![format!("s_mov_b32 {}, s{}", d_s(), inst.imm)]
            }
        }
        // the workitem ids are packed in v0 (x = v0[9:0])
        MOp::VReadPhys => match inst.imm {
            0 => vec![format!("v_and_b32_e32 {}, 0x3ff, v0", d_v())],
            k => return Err(format!("v{k} is not an ABI register on gfx1250")),
        },
        // gfx950 vmcnt counts loads and stores, lgkmcnt LDS and scalar memory: a wait for n of them is a wait for n of each split counter
        // (at most n younger operations of the class remain, so the target operation has completed); conservative until G2's per-counter
        // scoreboard
        MOp::SWaitVm => vec![format!("s_wait_loadcnt {:#x}", inst.imm), format!("s_wait_storecnt {:#x}", inst.imm)],
        MOp::SWaitLgkm => vec![format!("s_wait_dscnt {:#x}", inst.imm), format!("s_wait_kmcnt {:#x}", inst.imm.min(31))],
        MOp::SWaitCnt => {
            let (vm, lg) = (inst.imm & 0xff, inst.imm >> 8);
            vec![
                format!("s_wait_loadcnt {vm:#x}"),
                format!("s_wait_storecnt {vm:#x}"),
                format!("s_wait_dscnt {lg:#x}"),
                format!("s_wait_kmcnt {:#x}", lg.min(31)),
            ]
        }
        // the split barrier of the workgroup (id -1)
        MOp::SBarrier => vec!["s_barrier_signal -1".to_string(), "s_barrier_wait -1".to_string()],
        MOp::SWaitTensor => vec![format!("s_wait_tensorcnt {:#x}", inst.imm)],
        // the gfx1250 V#: base [56:0], num_records [101:57] (bytes, 45 bits), stride 0, type 0 (buffer)
        MOp::SBufferRsrc | MOp::SBufferRsrcDyn => {
            let d = a.phys[inst.dst.ok_or("dst")? as usize];
            let src = |k: usize| -> Result<u32, String> {
                match inst.srcs.get(k) {
                    Some(Src::Reg(r)) => Ok(a.phys[*r as usize]),
                    _ => Err("buffer descriptor operand".into()),
                }
            };
            let b = src(0)?;
            let mut v = vec![format!("s_mov_b32 s{d}, s{b}"), format!("s_and_b32 s{}, s{}, 0x1ffffff", d + 1, b + 1)];
            if inst.op == MOp::SBufferRsrc {
                let n = inst.imm as u32 as u64;
                if n & 0x7f != 0 {
                    v.push(format!("s_or_b32 s{}, s{}, {:#x}", d + 1, d + 1, ((n & 0x7f) << 25) as u32));
                }
                v.push(format!("s_mov_b32 s{}, {:#x}", d + 2, (n >> 7) as u32));
            } else {
                let n = src(1)?;
                v.push(format!("s_lshl_b32 s{}, s{n}, 25", d + 3));
                v.push(format!("s_or_b32 s{}, s{}, s{}", d + 1, d + 1, d + 3));
                v.push(format!("s_lshr_b32 s{}, s{n}, 7", d + 2));
            }
            v.push(format!("s_mov_b32 s{}, 0", d + 3));
            v
        }
        MOp::SWaitCtr => {
            const MN: [&str; 7] = ["s_wait_loadcnt", "s_wait_storecnt", "s_wait_dscnt", "s_wait_kmcnt", "s_wait_xcnt", "s_wait_asynccnt", "s_wait_tensorcnt"];
            let c = (inst.imm >> 8) as usize;
            let mn = MN.get(c).ok_or("bad counter")?;
            let n = inst.imm & 0xff;
            if let Some(mx) = amdgpu_target::gfx1250_co::enc::wait_counter_max(mn) {
                if n > mx as i64 {
                    return Err(format!("{mn} {n}: exceeds the counter's maximum {mx} (a wait that never blocks)"));
                }
            }
            vec![format!("{} {:#x}", mn, n)]
        }
        MOp::SBarrierSignal => vec![format!("s_barrier_signal {}", inst.imm)],
        MOp::SBarrierSignalSkip => {
            let id = (inst.imm & 0xffff) as i16;
            let br = ["s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccz", "s_cbranch_vccnz"][((inst.imm >> 16) & 3) as usize];
            let ck = ((inst.imm >> 20) & 7) as usize;
            let lab = inst.imm >> 32;
            let mut out = Vec::with_capacity(4);
            if ck > 0 && inst.srcs.len() == 2 {
                let sop = |x: &Src| match x {
                    Src::Reg(r) => sgpr_name(a.phys[*r as usize]),
                    Src::Imm(k) if (-16..=64).contains(k) => format!("{k}"),
                    Src::Imm(k) => format!("{:#x}", *k as u32),
                };
                let cmn = ["", "s_cmp_lt_i32", "s_cmp_eq_u32", "s_cmp_ge_u32", "s_cmp_le_u32"][ck];
                out.push(format!("{cmn} {}, {}", sop(&inst.srcs[0]), sop(&inst.srcs[1])));
            }
            out.push(format!("{br} .Lsk{lab}"));
            out.push(format!("s_barrier_signal {id}"));
            out.push(format!(".Lsk{lab}:"));
            out
        }
        MOp::SBarrierWait => vec![format!("s_barrier_wait {}", inst.imm)],
        MOp::SBarrierInit => vec![format!("s_mov_b32 m0, {:#x}", inst.imm), "s_barrier_init m0".to_string()],
        MOp::SBarrierJoin => vec![format!("s_barrier_join {}", inst.imm)],
        MOp::SSetSchedMode => vec![format!("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), {}", inst.imm)],
        MOp::SWaitAlu => vec![format!("s_wait_alu {:#x}", inst.imm)],
        MOp::SBarrierLeave => vec!["s_barrier_leave".to_string(), "s_wait_kmcnt 0x0".to_string()],
        // the cluster barrier (CDNA5 ISA section 5.6.6; LLVM's lowering): the first wave of each workgroup (isfirst on the workgroup barrier, SCC
        // via KMcnt, read after the wait) signals the cluster barrier; every wave waits on it
        MOp::SClusterBarrier => {
            if inst.imm != 0 {
                vec!["s_barrier_signal -3".to_string(), "s_barrier_wait -3".to_string()]
            } else {
                let id = CLUSTER_BAR_N.with(|c| {
                    let v = c.get();
                    c.set(v + 1);
                    v
                });
                let l = format!(".Lcluster_bar_{id}");
                vec![
                    "s_barrier_signal_isfirst -1".to_string(),
                    "s_barrier_wait -1".to_string(),
                    "s_wait_kmcnt 0x0".to_string(),
                    format!("s_cbranch_scc0 {l}"),
                    "s_barrier_signal -3".to_string(),
                    format!("{l}:"),
                    "s_barrier_wait -3".to_string(),
                ]
            }
        }
        MOp::SSetVgprMsb => vec![format!("s_set_vgpr_msb {:#x}", inst.imm)],
        MOp::SReadTtmp => vec![format!("s_mov_b32 {}, ttmp{}", d_s(), inst.imm)],
        MOp::VWmmaF32_16x16x64Fp8
        | MOp::VWmmaF32_16x16x64Fp8Z
        | MOp::VWmmaF32_16x16x128Fp8
        | MOp::VWmmaF32_16x16x128Fp8Z
        | MOp::VWmmaScaleF32_32x16x128F4
        | MOp::VWmmaScaleF32_32x16x128F4Z
        | MOp::VWmmaF32_16x16x32Bf16
        | MOp::VWmmaF32_16x16x32Bf16Z
        | MOp::VWmmaScaleF32_16x16x128F8F8
        | MOp::VWmmaScaleF32_16x16x128F8F8Z
        | MOp::VWmmaScaleF32_16x16x128F8F4
        | MOp::VWmmaScaleF32_16x16x128F8F4Z
        | MOp::VWmmaScaleF32_16x16x128F4F8
        | MOp::VWmmaScaleF32_16x16x128F4F8Z
        | MOp::VWmmaScaleF32_16x16x128F4F4
        | MOp::VWmmaScaleF32_16x16x128F4F4Z
        | MOp::VWmmaScale16F32_16x16x128F8F8
        | MOp::VWmmaScale16F32_16x16x128F8F8Z
        | MOp::VWmmaScale16F32_16x16x128F8F4
        | MOp::VWmmaScale16F32_16x16x128F8F4Z
        | MOp::VWmmaScale16F32_16x16x128F4F8
        | MOp::VWmmaScale16F32_16x16x128F4F8Z
        | MOp::VWmmaScale16F32_16x16x128F4F4
        | MOp::VWmmaScale16F32_16x16x128F4F4Z => {
            let (mn, na, nb, nc, ns, zero) = match inst.op {
                MOp::VWmmaF32_16x16x32Bf16 => ("v_wmma_f32_16x16x32_bf16", 8, 8, 8, 0, false),
                MOp::VWmmaF32_16x16x32Bf16Z => ("v_wmma_f32_16x16x32_bf16", 8, 8, 8, 0, true),
                MOp::VWmmaScaleF32_16x16x128F8F8 => ("v_wmma_scale_f32_16x16x128_f8f6f4", 16, 16, 8, 1, false),
                MOp::VWmmaScaleF32_16x16x128F8F8Z => ("v_wmma_scale_f32_16x16x128_f8f6f4", 16, 16, 8, 1, true),
                MOp::VWmmaScaleF32_16x16x128F8F4 => ("v_wmma_scale_f32_16x16x128_f8f6f4", 16, 8, 8, 1, false),
                MOp::VWmmaScaleF32_16x16x128F8F4Z => ("v_wmma_scale_f32_16x16x128_f8f6f4", 16, 8, 8, 1, true),
                MOp::VWmmaScaleF32_16x16x128F4F8 => ("v_wmma_scale_f32_16x16x128_f8f6f4", 8, 16, 8, 1, false),
                MOp::VWmmaScaleF32_16x16x128F4F8Z => ("v_wmma_scale_f32_16x16x128_f8f6f4", 8, 16, 8, 1, true),
                MOp::VWmmaScaleF32_16x16x128F4F4 => ("v_wmma_scale_f32_16x16x128_f8f6f4", 8, 8, 8, 1, false),
                MOp::VWmmaScaleF32_16x16x128F4F4Z => ("v_wmma_scale_f32_16x16x128_f8f6f4", 8, 8, 8, 1, true),
                MOp::VWmmaScale16F32_16x16x128F8F8 => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 16, 16, 8, 2, false),
                MOp::VWmmaScale16F32_16x16x128F8F8Z => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 16, 16, 8, 2, true),
                MOp::VWmmaScale16F32_16x16x128F8F4 => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 16, 8, 8, 2, false),
                MOp::VWmmaScale16F32_16x16x128F8F4Z => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 16, 8, 8, 2, true),
                MOp::VWmmaScale16F32_16x16x128F4F8 => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 8, 16, 8, 2, false),
                MOp::VWmmaScale16F32_16x16x128F4F8Z => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 8, 16, 8, 2, true),
                MOp::VWmmaScale16F32_16x16x128F4F4 => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 8, 8, 8, 2, false),
                MOp::VWmmaScale16F32_16x16x128F4F4Z => ("v_wmma_scale16_f32_16x16x128_f8f6f4", 8, 8, 8, 2, true),
                MOp::VWmmaF32_16x16x64Fp8 => ("v_wmma_f32_16x16x64_fp8_fp8", 8, 8, 8, 0, false),
                MOp::VWmmaF32_16x16x64Fp8Z => ("v_wmma_f32_16x16x64_fp8_fp8", 8, 8, 8, 0, true),
                MOp::VWmmaF32_16x16x128Fp8 => ("v_wmma_f32_16x16x128_fp8_fp8", 16, 16, 8, 0, false),
                MOp::VWmmaF32_16x16x128Fp8Z => ("v_wmma_f32_16x16x128_fp8_fp8", 16, 16, 8, 0, true),
                MOp::VWmmaScaleF32_32x16x128F4 => ("v_wmma_scale_f32_32x16x128_f4", 16, 8, 16, 1, false),
                _ => ("v_wmma_scale_f32_32x16x128_f4", 16, 8, 16, 1, true),
            };
            if inst.imm & 2 != 0 {
                // the author's words, verbatim (an exact replay): the instruction's own text goes through the VGPR-window pass and every
                // checker like any line (the words then replace it, its text becomes their comment: `VERBATIM_TAG`)
                let w: Vec<String> = inst.srcs.iter().filter_map(|s| if let Src::Imm(x) = s { Some(format!("{:#010x}", *x as u32)) } else { None }).collect();
                let mut plain = inst.clone();
                plain.imm &= !2;
                plain.srcs.retain(|s| !matches!(s, Src::Imm(_)));
                let mut ls = inst_lines(a, &plain)?;
                if let Some(last) = ls.last_mut() {
                    *last = format!("{last}{VERBATIM_TAG}{}", w.join(","));
                }
                return Ok(ls);
            }
            let regs: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(a.phys[*r as usize]) } else { None }).collect();
            let t = |p: u32, n: u32| format!("v[{}:{}]", p, p + n - 1);
            let d = a.phys[inst.dst.ok_or("wmma without a destination")? as usize];
            let mut ops = vec![t(d, nc), t(regs[0], na), t(regs[1], nb)];
            let mut k = 2;
            if zero {
                ops.push("0".to_string());
            } else {
                ops.push(t(regs[2], nc));
                k = 3;
            }
            if ns == 2 {
                ops.push(t(regs[k], 2));
                ops.push(t(regs[k + 1], 2));
            } else if ns == 1 {
                ops.push(format!("v{}", regs[k]));
                ops.push(format!("v{}", regs[k + 1]));
            }
            let mut l = format!("{mn} {}", ops.join(", "));
            // the operand formats of `v_wmma_scale*_f32_16x16x128_f8f6f4` (default FP8 x FP8)
            if matches!(
                inst.op,
                MOp::VWmmaScaleF32_16x16x128F4F8
                    | MOp::VWmmaScaleF32_16x16x128F4F8Z
                    | MOp::VWmmaScaleF32_16x16x128F4F4
                    | MOp::VWmmaScaleF32_16x16x128F4F4Z
                    | MOp::VWmmaScale16F32_16x16x128F4F8
                    | MOp::VWmmaScale16F32_16x16x128F4F8Z
                    | MOp::VWmmaScale16F32_16x16x128F4F4
                    | MOp::VWmmaScale16F32_16x16x128F4F4Z
            ) {
                l.push_str(" matrix_a_fmt:MATRIX_FMT_FP4");
            }
            if matches!(
                inst.op,
                MOp::VWmmaScaleF32_16x16x128F8F4
                    | MOp::VWmmaScaleF32_16x16x128F8F4Z
                    | MOp::VWmmaScaleF32_16x16x128F4F4
                    | MOp::VWmmaScaleF32_16x16x128F4F4Z
                    | MOp::VWmmaScale16F32_16x16x128F8F4
                    | MOp::VWmmaScale16F32_16x16x128F8F4Z
                    | MOp::VWmmaScale16F32_16x16x128F4F4
                    | MOp::VWmmaScale16F32_16x16x128F4F4Z
            ) {
                l.push_str(" matrix_b_fmt:MATRIX_FMT_FP4");
            }
            if ns > 0 {
                let smod = (inst.imm >> 2) & 0xff;
                if smod & 1 != 0 {
                    l.push_str(" matrix_a_scale:MATRIX_SCALE_ROW1");
                }
                if inst.imm & 1 != 0 {
                    l.push_str(" matrix_b_scale:MATRIX_SCALE_ROW1");
                }
                const SFMT: [&str; 4] = ["", "MATRIX_SCALE_FMT_E5M3", "MATRIX_SCALE_FMT_E4M3", ""];
                let af = ((smod >> 1) & 3) as usize;
                let bf = ((smod >> 3) & 3) as usize;
                if !SFMT[af].is_empty() {
                    l.push_str(&format!(" matrix_a_scale_fmt:{}", SFMT[af]));
                }
                if !SFMT[bf].is_empty() {
                    l.push_str(&format!(" matrix_b_scale_fmt:{}", SFMT[bf]));
                }
            }
            vec![l]
        }
        MOp::SAddCoI32 | MOp::SSubCoI32 | MOp::SBfeU32 | MOp::SBitset0 | MOp::SBitset1 | MOp::SAddNcU64 | MOp::SMovB64Pair => {
            let s = |x: &Src| -> Result<String, String> {
                match x {
                    Src::Reg(r) => {
                        let p = a.phys[*r as usize];
                        Ok(if matches!(inst.op, MOp::SAddNcU64 | MOp::SMovB64Pair) { format!("s[{}:{}]", p, p + 1) } else { sgpr_name(p) })
                    }
                    Src::Imm(k) => Ok(format!("{:#x}", *k as u32)),
                    _ => Err("scalar form: register or constant operands".into()),
                }
            };
            let d = a.phys[inst.dst.ok_or("scalar form without a destination")? as usize];
            let dn = if matches!(inst.op, MOp::SAddNcU64 | MOp::SMovB64Pair) { format!("s[{}:{}]", d, d + 1) } else { format!("s{d}") };
            let mn = crate::op_attrs::attrs(inst.op).mnemonic;
            match inst.op {
                // in place on the destination (= a's register): only the bit operand is written
                MOp::SBitset0 | MOp::SBitset1 => vec![format!("{mn} {dn}, {}", s(&inst.srcs[1])?)],
                MOp::SMovB64Pair => vec![format!("{mn} {dn}, {}", s(&inst.srcs[0])?)],
                _ => vec![format!("{mn} {dn}, {}, {}", s(&inst.srcs[0])?, s(&inst.srcs[1])?)],
            }
        }
        MOp::VNop => vec!["v_nop".to_string()],
        MOp::VCvtPkFp8F32Half => {
            let p = |s: &Src| -> String {
                match s {
                    Src::Reg(r) if a.scalar.get(*r as usize).copied().unwrap_or(false) => sgpr_name(a.phys[*r as usize]),
                    Src::Reg(r) => format!("v{}", a.phys[*r as usize]),
                    Src::Imm(k) => format!("{:#x}", *k as u32),
                    _ => "?".into(),
                }
            };
            let d = a.phys[inst.dst.ok_or("v_cvt_pk_fp8_f32 without a destination")? as usize];
            let hi = inst.imm & 1 != 0;
            let n = inst.srcs.len();
            vec![format!("v_cvt_pk_fp8_f32 v{d}.{}, {}, {}{}", if hi { "h" } else { "l" }, p(&inst.srcs[n - 2]), p(&inst.srcs[n - 1]), if hi { " op_sel:[0,0,1]" } else { "" })]
        }
        MOp::VCvtScalePk8Bf16Fp4 | MOp::VCvtScalePk8Bf16Fp8 => {
            let regs: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(a.phys[*r as usize]) } else { None }).collect();
            if regs.len() != 2 {
                return Err("v_cvt_scale_pk8_bf16: a source and a scale register".into());
            }
            let d = a.phys[inst.dst.ok_or("v_cvt_scale_pk8_bf16 without a destination")? as usize];
            let s0 = if inst.op == MOp::VCvtScalePk8Bf16Fp8 { format!("v[{}:{}]", regs[0], regs[0] + 1) } else { format!("v{}", regs[0]) };
            let sel = inst.imm & 7;
            let tail = if sel != 0 { format!(" scale_sel:{sel}") } else { String::new() };
            vec![format!("{} v[{d}:{}], {s0}, v{}{tail}", crate::op_attrs::attrs(inst.op).mnemonic, d + 3, regs[1])]
        }
        MOp::VPkMulBf16 => {
            let d = a.phys[inst.dst.ok_or("v_pk_mul_bf16 without a destination")? as usize];
            let p = |s: &Src| -> String {
                match s {
                    Src::Reg(r) if a.scalar.get(*r as usize).copied().unwrap_or(false) => sgpr_name(a.phys[*r as usize]),
                    Src::Reg(r) => format!("v{}", a.phys[*r as usize]),
                    Src::Imm(k) => format!("{:#x}", *k as u32),
                }
            };
            let sel = inst.imm & 0xf;
            let (s0, s1, h0, h1) = (sel & 1, (sel >> 1) & 1, (sel >> 2) & 1, (sel >> 3) & 1);
            let mut l = format!("v_pk_mul_bf16 v{d}, {}, {}", p(&inst.srcs[0]), p(&inst.srcs[1]));
            if (s0, s1) != (0, 0) {
                l.push_str(&format!(" op_sel:[{s0},{s1}]"));
            }
            if (h0, h1) != (1, 1) {
                l.push_str(&format!(" op_sel_hi:[{h0},{h1}]"));
            }
            vec![l]
        }
        // `v_cvt_scalef32_pk8_*`: vD (FP4) / v[D:D+1] (FP8), the eight values as a 8- / 4-dword tuple, the scale in a VGPR
        MOp::VCvtScalePk8Fp4F32 | MOp::VCvtScalePk8Fp4Bf16 | MOp::VCvtScalePk8Fp8F32 | MOp::VCvtScalePk8Fp8Bf16 => {
            let (nd, ns) = match inst.op {
                MOp::VCvtScalePk8Fp4F32 => (1, 8),
                MOp::VCvtScalePk8Fp4Bf16 => (1, 4),
                MOp::VCvtScalePk8Fp8F32 => (2, 8),
                _ => (2, 4),
            };
            let regs: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(a.phys[*r as usize]) } else { None }).collect();
            if regs.len() != 2 {
                return Err("v_cvt_scalef32_pk8: a source tuple and a scale register".into());
            }
            let d = a.phys[inst.dst.ok_or("v_cvt_scalef32_pk8 without a destination")? as usize];
            let dn = if nd == 1 { format!("v{d}") } else { format!("v[{}:{}]", d, d + nd - 1) };
            vec![format!("{} {dn}, v[{}:{}], v{}", crate::op_attrs::attrs(inst.op).mnemonic, regs[0], regs[0] + ns - 1, regs[1])]
        }
        MOp::VAddNcI32 | MOp::VSubrevU32 | MOp::VRcpIflagF32 | MOp::VAddNcU64 | MOp::GlobalLoadAsyncLds | MOp::GlobalStoreAsyncLds | MOp::SBufferLoadB32 => {
            let wide = inst.op == MOp::VAddNcU64;
            let v = |x: &Src, pair: bool| -> String {
                match x {
                    Src::Reg(r) => {
                        let p = a.phys[*r as usize];
                        if a.scalar.get(*r as usize).copied().unwrap_or(false) {
                            if pair { format!("s[{}:{}]", p, p + 1) } else { sgpr_name(p) }
                        } else if pair {
                            format!("v[{}:{}]", p, p + 1)
                        } else {
                            format!("v{p}")
                        }
                    }
                    Src::Imm(k) => format!("{:#x}", *k as u32),
                    _ => "?".into(),
                }
            };
            let mn = crate::op_attrs::attrs(inst.op).mnemonic;
            let line = match inst.op {
                MOp::GlobalLoadAsyncLds => {
                    let off = if inst.imm != 0 { format!(" offset:{}", inst.imm) } else { String::new() };
                    format!("{mn} {}, {}, off{off}", v(&inst.srcs[0], false), v(&inst.srcs[1], true))
                }
                // (the store form names the 64-bit address first, then the LDS source)
                MOp::GlobalStoreAsyncLds => {
                    let off = if inst.imm != 0 { format!(" offset:{}", inst.imm) } else { String::new() };
                    format!("{mn} {}, {}, off{off}", v(&inst.srcs[1], true), v(&inst.srcs[0], false))
                }
                MOp::SBufferLoadB32 => {
                    let d = a.phys[inst.dst.ok_or("s_buffer_load without a destination")? as usize];
                    let rs = match inst.srcs[0] { Src::Reg(r) => a.phys[r as usize], _ => 0 };
                    let so = match &inst.srcs[1] {
                        Src::Imm(0) => "null".to_string(),
                        x => v(x, false),
                    };
                    format!("{mn} s{d}, s[{}:{}], {so} offset:{:#x}", rs, rs + 3, inst.imm)
                }
                _ => {
                    let d = a.phys[inst.dst.ok_or("VALU form without a destination")? as usize];
                    let dn = if wide { format!("v[{}:{}]", d, d + 1) } else { format!("v{d}") };
                    let ops: Vec<String> = inst.srcs.iter().map(|s| v(s, wide)).collect();
                    format!("{mn} {dn}, {}", ops.join(", "))
                }
            };
            vec![line]
        }
        MOp::SExecFromMask | MOp::SExecSelect => {
            let s = |x: &Src| -> String {
                match x {
                    Src::Reg(r) => {
                        let p = a.phys[*r as usize];
                        if p == crate::mir::VCC_PIN { "vcc_lo".to_string() } else { sgpr_name(p) }
                    }
                    Src::Imm(k) => format!("{:#x}", *k as u32),
                    _ => "?".to_string(),
                }
            };
            if inst.op == MOp::SExecFromMask {
                vec![format!("s_mov_b32 exec_lo, {}", s(&inst.srcs[0]))]
            } else {
                vec![format!("s_cselect_b32 exec_lo, {}, {}", s(&inst.srcs[1]), s(&inst.srcs[2]))]
            }
        }
        MOp::SSys | MOp::SSysVal => {
            let (op, k, k2) = (inst.imm & 0xff, ((inst.imm >> 8) & 0xffff) as u32, ((inst.imm >> 24) & 0xffff_ffff) as u32);
            let hw = |s: u32| format!("hwreg({}, {}, {})", s & 0x3f, (s >> 6) & 0x1f, ((s >> 11) & 0x1f) + 1);
            let regs: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(a.phys[*r as usize]) } else { None }).collect();
            let line = if inst.op == MOp::SSysVal {
                let d = a.phys[inst.dst.ok_or("a wave-state read without a destination")? as usize];
                match op {
                    0 => format!("s_getreg_b32 s{d}, {}", hw(k)),
                    2 => format!("s_get_shader_cycles_u64 s[{}:{}]", d, d + 1),
                    _ => format!("s_get_pc_i64 s[{}:{}]", d, d + 1),
                }
            } else {
                match op {
                    0 => format!("s_version {k:#x}"),
                    1 => format!("s_setreg_imm32_b32 {}, {k2:#x}", hw(k)),
                    2 => "s_wait_idle".to_string(),
                    // (soffset: the register, or `null` when the program gave the constant 0)
                    3 => format!("s_prefetch_inst s[{}:{}], {k:#x}, {}, {k2}", regs[0], regs[0] + 1, regs.get(1).map_or("null".to_string(), |r| format!("s{r}"))),
                    5 => "v_nop".to_string(),
                    6 => format!("s_sleep {k}"),
                    _ => format!("global_prefetch_b8 v{}, s[{}:{}]{}", regs[0], regs[1], regs[1] + 1, if k != 0 { format!(" offset:{k}") } else { String::new() }),
                }
            };
            vec![line]
        }
        MOp::VSwapB32 => {
            let r: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(a.phys[*r as usize]) } else { None }).collect();
            if r.len() != 2 {
                return Err("v_swap_b32: two register operands".into());
            }
            vec![format!("v_swap_b32 v{}, v{}", r[0], r[1])]
        }
        // exact mode: the author's instruction, verbatim
        // (an empty text: the ghost definition of a register the previous verbatim instruction wrote too; no line)
        MOp::RawInst => {
            let x = a_raw_text(inst.imm)?;
            if x.is_empty() {
                vec![]
            } else if RELEASED_PINS.with(|p| !p.borrow().is_empty()) {
                vec![reencode_raw_salu(&x, a, inst)?]
            } else {
                vec![x]
            }
        }
        MOp::TensorLoadToLds | MOp::TensorStoreFromLds => {
            let mn = if inst.op == MOp::TensorLoadToLds { "tensor_load_to_lds" } else { "tensor_store_from_lds" };
            let regs: Vec<u32> = inst.srcs.iter().filter_map(|s| if let Src::Reg(r) = s { Some(a.phys[*r as usize]) } else { None }).collect();
            if inst.imm & crate::lower::RAW_TDM != 0 {
                // the author's / another assembler's words, verbatim (an exact replay)
                let w: Vec<String> = inst.srcs.iter().filter_map(|s| if let Src::Imm(x) = s { Some(format!("{:#010x}", *x as u32)) } else { None }).collect();
                vec![format!(".long {} // {mn} (verbatim words)", w.join(", "))]
            } else {
                let g = |r: u32, n: u32| format!("s[{}:{}]", r, r + n - 1);
                let mut ops = vec![g(regs[0], 4), g(regs[1], 8)];
                if regs.len() == 4 {
                    ops.push(g(regs[2], 4));
                    ops.push(g(regs[3], 4));
                }
                // (llvm-mc: NT_RT encodes as 4, RT_NT as 5; LU is the same code as BYPASS, 3)
                const TH: [&str; 8] = ["", "TH_LOAD_NT", "TH_LOAD_HT", "TH_LOAD_BYPASS", "TH_LOAD_NT_RT", "TH_LOAD_RT_NT", "TH_LOAD_NT_HT", "TH_LOAD_NT_HT"];
                const TH_ST: [&str; 8] = ["", "TH_STORE_NT", "TH_STORE_HT", "TH_STORE_BYPASS", "TH_STORE_LU", "TH_STORE_NT_RT", "TH_STORE_RT_NT", "TH_STORE_NT_HT"];
                const SCOPE: [&str; 4] = ["", "SCOPE_SE", "SCOPE_DEV", "SCOPE_SYS"];
                let th = (inst.imm & 7) as usize;
                let scope = ((inst.imm >> 3) & 3) as usize;
                let mut l = format!("{mn} {}", ops.join(", "));
                if th != 0 {
                    l.push_str(&format!(" th:{}", if inst.op == MOp::TensorLoadToLds { TH[th] } else { TH_ST[th] }));
                }
                if scope != 0 {
                    l.push_str(&format!(" scope:{}", SCOPE[scope]));
                }
                if inst.imm & 32 != 0 {
                    l.push_str(" nv");
                }
                vec![l]
            }
        }
        _ => {
            let mut v = Vec::new();
            for l in crate::target::gfx950::emit::inst_lines(a, inst) {
                // (the XCNT waits: waits.rs)
                v.extend(respell(&l)?);
            }
            v
        }
    };
    Ok(lines)
}

/// gfx950 mnemonics whose gfx1250 spelling differs only in the name.
const RENAMES: &[(&str, &str)] = &[
    ("s_load_dword", "s_load_b32"),
    ("s_load_dwordx2", "s_load_b64"),
    ("s_load_dwordx4", "s_load_b128"),
    ("s_load_dwordx8", "s_load_b256"),
    ("s_load_dwordx16", "s_load_b512"),
    ("global_load_dword", "global_load_b32"),
    ("global_load_dwordx2", "global_load_b64"),
    ("global_load_tr8_b64", "global_load_tr8_b64"),
    ("global_load_dwordx3", "global_load_b96"),
    ("global_load_dwordx4", "global_load_b128"),
    ("global_load_ushort", "global_load_u16"),
    ("global_load_sshort", "global_load_i16"),
    ("global_load_ubyte", "global_load_u8"),
    ("global_load_sbyte", "global_load_i8"),
    ("global_store_dword", "global_store_b32"),
    ("global_store_dwordx2", "global_store_b64"),
    ("global_store_dwordx3", "global_store_b96"),
    ("global_store_dwordx4", "global_store_b128"),
    ("global_store_short", "global_store_b16"),
    ("global_store_byte", "global_store_b8"),
    ("ds_read_b32", "ds_load_b32"),
    ("ds_read_b64", "ds_load_b64"),
    ("ds_read_b128", "ds_load_b128"),
    ("ds_read_u16", "ds_load_u16"),
    ("ds_read_u8", "ds_load_u8"),
    ("ds_write_b32", "ds_store_b32"),
    ("ds_write_b64", "ds_store_b64"),
    ("ds_write_b128", "ds_store_b128"),
    ("ds_write_b16", "ds_store_b16"),
    ("ds_write_b8", "ds_store_b8"),
    ("buffer_load_dword", "buffer_load_b32"),
    ("buffer_load_dwordx2", "buffer_load_b64"),
    ("buffer_load_dwordx3", "buffer_load_b96"),
    ("buffer_load_dwordx4", "buffer_load_b128"),
    ("buffer_load_ushort", "buffer_load_u16"),
    ("buffer_load_sshort", "buffer_load_i16"),
    ("buffer_load_ubyte", "buffer_load_u8"),
    ("buffer_load_sbyte", "buffer_load_i8"),
    ("buffer_store_dword", "buffer_store_b32"),
    ("buffer_store_dwordx2", "buffer_store_b64"),
    ("buffer_store_dwordx3", "buffer_store_b96"),
    ("buffer_store_dwordx4", "buffer_store_b128"),
    ("buffer_store_short", "buffer_store_b16"),
    ("buffer_store_byte", "buffer_store_b8"),
    ("buffer_atomic_add", "buffer_atomic_add_u32"),
    // LDS atomics: the same spelling on gfx1250 (llvm-mc)
    ("ds_add_f32", "ds_add_f32"),
    ("ds_add_rtn_f32", "ds_add_rtn_f32"),
    ("ds_add_u32", "ds_add_u32"),
    ("ds_add_rtn_u32", "ds_add_rtn_u32"),
    ("buffer_atomic_add_f32", "buffer_atomic_add_f32"),
    ("v_add_u32_e32", "v_add_nc_u32_e32"),
    ("v_add_u32_e64", "v_add_nc_u32_e64"),
    ("v_sub_u32_e32", "v_sub_nc_u32_e32"),
    ("v_sub_u32_e64", "v_sub_nc_u32_e64"),
    ("v_subrev_u32_e32", "v_subrev_nc_u32_e32"),
    ("v_max_f32_e32", "v_max_num_f32_e32"),
    ("v_min_f32_e32", "v_min_num_f32_e32"),
    ("v_max_f32_e64", "v_max_num_f32_e64"),
    ("v_min_f32_e64", "v_min_num_f32_e64"),
    ("v_addc_co_u32", "v_add_co_ci_u32"),
    ("v_subb_co_u32", "v_sub_co_ci_u32"),
    ("s_add_u32", "s_add_co_u32"),
    ("s_addc_u32", "s_add_co_ci_u32"),
    ("s_sub_u32", "s_sub_co_u32"),
    ("s_subb_u32", "s_sub_co_ci_u32"),
    ("s_addk_i32", "s_addk_co_i32"),
    ("ds_read_b64_tr_b8", "ds_load_tr8_b64"),
    ("ds_load_tr16_b128", "ds_load_tr16_b128"),
    ("ds_load_tr4_b64", "ds_load_tr4_b64"),
    ("global_load_tr4_b64", "global_load_tr4_b64"),
    ("global_load_tr16_b128", "global_load_tr16_b128"),
    ("global_atomic_add_f32", "global_atomic_add_f32"),
    ("global_atomic_pk_add_bf16", "global_atomic_pk_add_bf16"),
    ("v_max3_f32", "v_max3_num_f32"),
    ("v_min3_f32", "v_min3_num_f32"),
];

/// gfx950 mnemonics (exact or by prefix) whose gfx1250 spelling is the same text: the VALU / SALU families the G1 kernels use, checked with
/// the node's assembler (crates/amdgpu-kernels/tests/gfx1250_emit.rs assembles the probes).
const SAME_PREFIX: &[&str] = &[
    // (the packed f32 forms are spelled alike on gfx1250: MC gfx1250_asm_vop3p.s)
    "v_pk_add_f32", "v_pk_mul_f32", "v_pk_fma_f32",
    "v_mov_b32", "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_fma_f32", "v_fmac_f32", "v_mul_lo_u32", "v_mul_hi_u32", "v_mad_u32_u24",
    "v_mul_u32_u24", "v_mul_i32_i24", "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_not_b32", "v_bfe_u32", "v_bfe_i32",
    "v_lshl_add_u32", "v_add_lshl_u32", "v_lshl_or_b32", "v_and_or_b32", "v_or3_b32", "v_xad_u32", "v_add3_u32", "v_exp_f32", "v_log_f32",
    "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32", "v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_i32_f32", "v_cvt_u32_f32",
    "v_cvt_f32_f16", "v_cvt_f16_f32", "v_cvt_pk_bf16_f32", "v_readfirstlane_b32", "v_readlane_b32", "v_med3_f32", "v_med3_i32", "v_min_i32", "v_max_i32",
    "v_min_u32", "v_max_u32", "v_min3_i32", "v_max3_i32", "v_perm_b32", "v_alignbit_b32", "v_bfi_b32", "v_cndmask_b32_e64", "v_mbcnt_lo_u32_b32", "v_bcnt_u32_b32", "s_bcnt1_i32_b32", "s_mov_b32",
    "s_mov_b64", "s_lshl_b32", "s_lshr_b32", "s_ashr_i32", "s_and_b32", "s_or_b32", "s_xor_b32", "s_mul_i32", "s_mul_hi_u32", "s_min_i32",
    "s_max_i32", "s_min_u32", "s_max_u32", "s_cmp_", "s_cselect_b32", "s_cselect_b64", "s_bfe_u32", "s_bfe_i32", "s_lshl_b64", "s_lshr_b64", "s_nop",
    "s_endpgm", "s_branch", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccz", "s_cbranch_vccnz", "s_setprio", "s_sleep", "v_nop",
    "ds_bpermute_b32", "ds_permute_b32", "v_mad_u64_u32", "v_permlane16_swap_b32", "v_permlane16_b32", "v_permlanex16_b32", "v_permlane16_var_b32", "v_permlanex16_var_b32", "v_permlane_bcast_b32", "v_permlane_up_b32", "v_permlane_down_b32", "v_permlane_xor_b32", "v_permlane_idx_gen_b32", "v_perm_pk16_b4_u4", "v_perm_pk16_b8_u4", "v_pk_add_f32", "v_pk_fma_f32", "v_pk_mul_f32", "v_rcp_iflag_f32",
];

/// The gfx1250 spelling of one gfx950 line (`mnemonic operands...`).
/// An SGPR operand's name: s<n>, or ttmp<n - 108> for the trap temporaries an exact kernel reads in place (`mir::TTMP_PIN`).
fn sgpr_name(p: u32) -> String {
    if (crate::mir::TTMP_PIN..crate::mir::TTMP_PIN + 16).contains(&p) {
        format!("ttmp{}", p - crate::mir::TTMP_PIN)
    } else {
        format!("s{p}")
    }
}

/// `s108`..`s123` operands (the shared emitter's spelling of a ttmp pin) as `ttmp0`..`ttmp15`.
fn ttmp_names(line: &str) -> String {
    let Some(i) = line.find(' ') else { return line.to_string() };
    let ops: Vec<String> = line[i + 1..]
        .split(", ")
        .map(|o| match o.strip_prefix('s').and_then(|n| n.parse::<u32>().ok()) {
            Some(n) if (crate::mir::TTMP_PIN..crate::mir::TTMP_PIN + 16).contains(&n) => sgpr_name(n),
            _ => o.to_string(),
        })
        .collect();
    format!("{} {}", &line[..i], ops.join(", "))
}

/// The clause kind of an instruction line: LDS loads, global loads (not the async copies) and scalar loads each form their own kind; None for
/// every other line (stores, atomics, the tensor and async copies, waits, labels, `s_set_vgpr_msb`, ...), which ends a run.
fn clause_kind(line: &str) -> Option<u8> {
    let mn = line.trim().split_whitespace().next()?;
    if mn.starts_with("ds_load") {
        Some(1)
    } else if mn.starts_with("global_load") && !mn.contains("async") {
        Some(2)
    } else if mn.starts_with("s_load") {
        Some(3)
    } else {
        None
    }
}

/// `s_clause N` (N + 1 instructions follow) in front of every run of 2..=16 consecutive loads of one kind (`clause_kind`); longer runs are
/// cut into clauses of at most 16 (never leaving a single load behind). Text pass after every other placement (windows, waits, hazard
/// padding), so a run is exactly what the hardware sees; GV-1250-CLAUSE-TYPE checks the result.
pub fn clause_form(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out = String::with_capacity(asm.len() + 256);
    let mut k = 0;
    while k < lines.len() {
        let Some(kind) = clause_kind(lines[k]) else {
            out.push_str(lines[k]);
            out.push('\n');
            k += 1;
            continue;
        };
        let mut e = k;
        while e + 1 < lines.len() && clause_kind(lines[e + 1]) == Some(kind) {
            e += 1;
        }
        let mut left = e - k + 1;
        while left > 0 {
            let take = if left > 16 { if left - 16 == 1 { 15 } else { 16 } } else { left };
            if take >= 2 {
                out.push_str(&format!("    s_clause {:#x}\n", take - 1));
            }
            for _ in 0..take {
                out.push_str(lines[k]);
                out.push('\n');
                k += 1;
            }
            left -= take;
        }
    }
    out
}

/// A `v_nop` after every `v_perm_pk16_*` whose next instruction line (labels and directives are not instructions) is not a safe follower
/// (`gpu_verify_1250::permpk16_safe_follower`); the last instruction of the text gets one too.
fn permpk16_pad(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let is_inst = |l: &str| {
        let t = l.trim();
        !t.is_empty() && !t.ends_with(':') && !t.starts_with('.') && !t.starts_with("//")
    };
    let mut out = String::with_capacity(text.len() + 64);
    for (k, l) in lines.iter().enumerate() {
        out.push_str(l);
        out.push('\n');
        let t = l.trim();
        if t.starts_with("v_perm_pk16_") {
            let next = lines[k + 1..].iter().find(|x| is_inst(x)).map(|x| x.trim());
            let safe = next.map_or(false, |n| {
                let (mn, ops) = n.split_once(char::is_whitespace).unwrap_or((n, ""));
                crate::gpu_verify_1250::permpk16_safe_follower(mn, ops.trim())
            });
            if !safe {
                out.push_str("    v_nop\n");
            }
        }
    }
    out
}

pub fn respell(line: &str) -> Result<Vec<String>, String> {
    let owned = ttmp_names(line.trim());
    let line = owned.as_str();
    if line.is_empty() || line.starts_with("//") || line.starts_with(';') {
        return Ok(vec![line.to_string()]);
    }
    let (mn, rest) = match line.find(' ') {
        Some(i) => (&line[..i], line[i..].trim()),
        None => (line, ""),
    };
    // DPP (gfx950 text -> gfx1250): the base mnemonic re-spelled (`v_max_f32` -> `v_max_num_f32`, `v_add_u32` -> `v_add_nc_u32`, ...), the
    // controls kept (quad_perm, row_shl / shr / ror, row_mirror, row_half_mirror, row_share, row_xmask, dpp8, the masks, bound_ctrl:1, fi:1);
    // the wave-wide and broadcast controls of gfx9 do not exist on gfx1250 (a compile error, never a guess)
    if let Some(b) = mn.strip_suffix("_dpp") {
        if ["wave_shl", "wave_shr", "wave_rol", "wave_ror", "row_bcast"].iter().any(|k| rest.contains(k)) {
            return Err(format!("`{line}`: a gfx9 DPP control without a gfx1250 form (row_share / row_xmask / dpp8 / permlane instead)"));
        }
        let nb = match b {
            "v_max_f32" => "v_max_num_f32",
            "v_min_f32" => "v_min_num_f32",
            "v_add_u32" => "v_add_nc_u32",
            "v_sub_u32" => "v_sub_nc_u32",
            x => x,
        };
        return Ok(vec![format!("{nb}_dpp {rest}")]);
    }
    // v_cvt_pk_fp8_f32 (a 16-bit half write: op_sel:[0,0,1] = the high half) keeps the 32-bit operand spelling the assembler accepts
    if mn == "v_cvt_pk_fp8_f32" {
        return Ok(vec![line.to_string()]);
    }
    // a 64-bit lane mask is a 32-bit one on wave32: vcc -> vcc_lo, exec -> exec_lo
    let wave32 = |s: &str| -> String {
        s.split(", ")
            .map(|o| match o {
                "vcc" => "vcc_lo".to_string(),
                "exec" => "exec_lo".to_string(),
                x => x.to_string(),
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    // wave32 lane masks are one SGPR: an SGPR pair in a mask position is its low register; exec moves are 32-bit
    let lo = |o: &str| -> String {
        match o.strip_prefix("s[").and_then(|r| r.strip_suffix(']')).and_then(|r| r.split_once(':')) {
            Some((a, _)) => format!("s{a}"),
            None => o.to_string(),
        }
    };
    let ops: Vec<&str> = if rest.is_empty() { vec![] } else { rest.split(", ").collect() };
    if mn == "s_mov_b64" && ops.len() == 2 && (ops[0] == "exec" || ops[1] == "exec") {
        let f = |o: &str| if o == "exec" { "exec_lo".to_string() } else { lo(o) };
        return Ok(vec![format!("s_mov_b32 {}, {}", f(ops[0]), f(ops[1]))]);
    }
    if mn.starts_with("v_cmp_") && mn.ends_with("_e64") && !ops.is_empty() {
        let mut o: Vec<String> = ops.iter().map(|x| x.to_string()).collect();
        o[0] = if o[0] == "vcc" { "vcc_lo".into() } else { lo(&o[0]) };
        return Ok(vec![format!("{mn} {}", o.join(", "))]);
    }
    if mn == "v_cndmask_b32_e64" && ops.len() == 4 {
        let mut o: Vec<String> = ops.iter().map(|x| x.to_string()).collect();
        o[3] = if o[3] == "vcc" { "vcc_lo".into() } else { lo(&o[3]) };
        return Ok(vec![format!("{mn} {}", o.join(", "))]);
    }
    // memory operands: gfx950 cache-policy bits have no gfx1250 spelling yet (only an atomic's return); a buffer's immediate soffset 0 is
    // NULL; the LDS-DMA forms do not exist (async loads instead)
    // cache maintenance of release / acquire fences (LLVM SIGfx12CacheControl):
    // `sc0 sc1` (FenceSystem) -> SCOPE_SYS (cross-GPU xGMI / host DMA); plain / `sc1` -> SCOPE_DEV (device-wide across L2 slices).
    if mn == "buffer_wbl2" {
        let sys = rest.split_whitespace().any(|x| x == "sc0");
        return Ok(vec![if sys { "global_wb scope:SCOPE_SYS" } else { "global_wb scope:SCOPE_DEV" }.to_string()]);
    }
    if mn == "buffer_inv" {
        let sys = rest.split_whitespace().any(|x| x == "sc0");
        return Ok(vec![if sys { "global_inv scope:SCOPE_SYS" } else { "global_inv scope:SCOPE_DEV" }.to_string()]);
    }
    // global atomics (gfx950 `sc0` -> TH_ATOMIC_RETURN; device-coherent `scope:SCOPE_DEV` across multi-L2 gfx1250)
    if mn == "global_atomic_add" {
        let r = wave32(rest).replace(" sc0", " th:TH_ATOMIC_RETURN");
        return Ok(vec![format!("global_atomic_add_u32 {r} scope:SCOPE_DEV")]);
    }
    if mn == "global_atomic_swap" {
        let r = wave32(rest).replace(" sc0", " th:TH_ATOMIC_RETURN");
        return Ok(vec![format!("global_atomic_swap_b32 {r} scope:SCOPE_DEV")]);
    }
    if mn == "global_atomic_add_x2" {
        let r = wave32(rest).replace(" sc0", " th:TH_ATOMIC_RETURN");
        return Ok(vec![format!("global_atomic_add_u64 {r} scope:SCOPE_DEV")]);
    }
    // a global atomic with a float / packed payload: the same return spelling
    if mn == "global_atomic_add_f32" || mn == "global_atomic_pk_add_bf16" {
        let r = wave32(rest).replace(" sc0", " th:TH_ATOMIC_RETURN");
        return Ok(vec![format!("{mn} {r}")]);
    }
    // a device-coherent global access (gfx950 `sc1`: agent scope) is `scope:SCOPE_DEV` on gfx1250 (LLVM SIGfx12CacheControl)
    let line_dev;
    let (line, rest) = if (mn.starts_with("global_load") || mn.starts_with("global_store")) && rest.split_whitespace().any(|x| x == "sc1") && !rest.split_whitespace().any(|x| x == "sc0" || x == "nt") {
        line_dev = format!("{mn} {}", rest.split_whitespace().map(|x| if x == "sc1" { "scope:SCOPE_DEV" } else { x }).collect::<Vec<_>>().join(" "));
        (line_dev.as_str(), &line_dev[mn.len() + 1..])
    } else {
        (line, rest)
    };
    // the other cache-policy forms of a load / store (`nt`, `sc0`, `sc1`): `nt` is the non-temporal hint (`th:TH_LOAD_NT` / `th:TH_STORE_NT`),
    // the scope bits `sc0` / `sc1` are the scope: sc0 SCOPE_SE, sc1 SCOPE_DEV, both SCOPE_SYS (gfx1250 cache scopes are cumulative)
    let line_pol;
    let is_ld = mn.starts_with("global_load") || mn.starts_with("buffer_load");
    let is_st = mn.starts_with("global_store") || mn.starts_with("buffer_store");
    let (line, rest) = if (is_ld || is_st) && rest.split_whitespace().any(|x| matches!(x, "sc0" | "sc1" | "nt")) && !rest.split_whitespace().any(|x| x == "lds") {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        let (sc0, sc1, nt) = (toks.contains(&"sc0"), toks.contains(&"sc1"), toks.contains(&"nt"));
        let mut t: Vec<String> = toks.iter().filter(|x| !matches!(**x, "sc0" | "sc1" | "nt")).map(|x| x.to_string()).collect();
        if nt {
            t.push(if is_ld { "th:TH_LOAD_NT" } else { "th:TH_STORE_NT" }.to_string());
        }
        match (sc0, sc1) {
            (false, false) => {}
            (true, false) => t.push("scope:SCOPE_SE".to_string()),
            (false, true) => t.push("scope:SCOPE_DEV".to_string()),
            (true, true) => t.push("scope:SCOPE_SYS".to_string()),
        }
        line_pol = format!("{mn} {}", t.join(" "));
        (line_pol.as_str(), &line_pol[mn.len() + 1..])
    } else {
        (line, rest)
    };
    let mem = mn.starts_with("buffer_") || mn.starts_with("global_");
    if mem {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.iter().any(|x| matches!(*x, "sc0" | "sc1" | "nt" | "lds")) && !(mn.starts_with("buffer_atomic") && toks.contains(&"sc0")) {
            return Err(format!("`{line}`: a gfx950 cache policy / LDS-DMA form (no gfx1250 spelling in G1)"));
        }
    }
    if let Some((_, to)) = RENAMES.iter().find(|(f, _)| *f == mn) {
        let mut rest = wave32(rest);
        if mn.starts_with("buffer_") {
            let mut ops: Vec<String> = rest.split(", ").map(|s| s.to_string()).collect();
            if ops.len() >= 4 {
                let mut tail: Vec<String> = ops[3].split_whitespace().map(|s| s.to_string()).collect();
                if tail.first().map(|s| s == "0") == Some(true) {
                    tail[0] = "null".into();
                }
                // an atomic with return: gfx950 sc0 (glc) -> TH_ATOMIC_RETURN
                for x in tail.iter_mut() {
                    if x == "sc0" || x == "glc" {
                        *x = "th:TH_ATOMIC_RETURN".into();
                    } else if x == "sc1" && mn.starts_with("buffer_atomic") {
                        // the device-coherent form (`MInst::cpol` sc1): `scope:SCOPE_DEV` (LLVM SIGfx12CacheControl agent scope; `mega_mhc_gfx1250.cu`: `DEV = 2 << 3`)
                        *x = "scope:SCOPE_DEV".into();
                    }
                }
                ops[3] = tail.join(" ");
            }
            rest = ops.join(", ");
        }
        return Ok(vec![if rest.is_empty() { to.to_string() } else { format!("{to} {rest}") }]);
    }
    // VOPC e32 writes vcc (vcc_lo on wave32); v_add_co / v_sub_co carry through vcc
    if (mn.starts_with("v_cmp_") && mn.ends_with("_e32")) || mn.starts_with("v_add_co_u32") || mn.starts_with("v_sub_co_u32") || mn == "v_cndmask_b32_e32" {
        return Ok(vec![format!("{mn} {}", wave32(rest))]);
    }
    if mn.ends_with("_b64") && (rest.contains("exec") || mn.contains("saveexec")) {
        return Err(format!("`{line}`: a 64-bit lane-mask operation (G1 has no divergent control flow on wave32 yet)"));
    }
    if SAME_PREFIX.iter().any(|p| mn.starts_with(p)) {
        if rest.split(", ").any(|o| o == "vcc" || o == "exec") {
            return Ok(vec![format!("{mn} {}", wave32(rest))]);
        }
        return Ok(vec![line.to_string()]);
    }
    Err(format!("`{line}`: no gfx1250 spelling (G1 re-spelling table)"))
}

/// Strict lower bound on encoded `.text` byte size: counts only real machine instructions (`>= 4` bytes each) and `.long` word lists inside `.text`,
/// excluding `//` and `;` comments, labels (`foo:`), and non-encoding directives.
fn text_min_bytes(asm: &str) -> usize {
    let mut in_text = false;
    let mut bytes = 0usize;
    for raw in asm.lines() {
        let code = raw.split("//").next().unwrap_or("").split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        if code == ".text" {
            in_text = true;
            continue;
        }
        if code.starts_with(".rodata") || code.starts_with(".amdhsa_kernel") || code.starts_with(".amdgpu_metadata") || code.starts_with(".Lfunc_end") {
            in_text = false;
            continue;
        }
        if !in_text || code.ends_with(':') {
            continue;
        }
        if let Some(rest) = code.strip_prefix(".long") {
            if rest.starts_with(char::is_whitespace) {
                bytes += rest.split(',').filter(|w| !w.trim().is_empty()).count() * 4;
            }
            continue;
        }
        if code.starts_with('.') {
            continue;
        }
        bytes += 4;
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Released register assignment: a verbatim scalar instruction's SGPR fields re-encoded per operand. The regs_v1 miscompile: an in-place
    /// author form names ONE author register for the destination and a source, which the allocator placed apart; one shared map gave the
    /// source the destination's register.
    fn reencode(text: &str, pins: &[(u32, u32, u32)], phys: &[u32], srcs: &[u32], dst: Option<u32>) -> Result<String, String> {
        RELEASED_PINS.with(|p| {
            let mut p = p.borrow_mut();
            p.clear();
            for &(r, base, w) in pins {
                p.insert(r, (base, w));
            }
        });
        let a = Alloc { phys: phys.to_vec(), max_v: 0, max_s: 0, scalar: vec![true; phys.len()] };
        let mut inst = MInst::new(MOp::RawInst);
        for s in srcs {
            inst = inst.srcreg(*s);
        }
        inst.dst = dst;
        reencode_raw_salu(text, &a, &inst)
    }

    #[test]
    fn in_place_verbatim_forms_take_each_operands_own_register() {
        // s_max_i32 s26, s26, 0: source r0 (author s26) now in s3, destination r1 (author s26) now in s2
        let l = reencode(".long 0x8a1a801a // s_max_i32 s26, s26, 0", &[(0, 26, 1), (1, 26, 1)], &[3, 2], &[0], Some(1)).unwrap();
        assert!(l.starts_with(".long 0x8a028003") && l.contains("s_max_i32 s2, s3, 0"), "{l}");
        // s_cselect_b64 s[34:35], s[34:35], s[62:63]: pair sources r0 -> s[2:3], r1 -> s[4:5]; destination r2 -> s[6:7]
        let l = reencode(".long 0x98a23e22 // s_cselect_b64 s[34:35], s[34:35], s[62:63]", &[(0, 34, 2), (1, 62, 2), (2, 34, 2)], &[2, 4, 6], &[0, 1], Some(2)).unwrap();
        assert!(l.starts_with(".long 0x98860402") && l.contains("s_cselect_b64 s[6:7], s[2:3], s[4:5]"), "{l}");
        // a borrow whose value is the SCC: the destination field stays on the dying source's register
        let l = reencode(".long 0x8299191b // s_sub_co_ci_u32 s25, s27, s25", &[(0, 27, 1), (1, 25, 1)], &[2, 3], &[0, 1], None).unwrap();
        assert!(l.starts_with(".long 0x82830302") && l.contains("s_sub_co_ci_u32 s3, s2, s3"), "{l}");
        // a field naming a register that is none of the declared operands is refused
        assert!(reencode(".long 0x8a1a801b // s_max_i32 s26, s27, 0", &[(0, 26, 1)], &[3], &[0], None).is_err());
    }

    #[test]
    fn the_renames_are_one_to_one() {
        let mut seen = std::collections::HashSet::new();
        for (f, _) in RENAMES {
            assert!(seen.insert(*f), "{f} twice");
        }
    }

    #[test]
    fn respelling() {
        assert_eq!(respell("s_load_dwordx2 s[8:9], s[0:1], 0").unwrap(), vec!["s_load_b64 s[8:9], s[0:1], 0"]);
        assert_eq!(respell("v_add_co_u32 v6, vcc, v4, v3").unwrap(), vec!["v_add_co_u32 v6, vcc_lo, v4, v3"]);
        assert_eq!(respell("v_addc_co_u32 v7, vcc, v5, 0, vcc").unwrap(), vec!["v_add_co_ci_u32 v7, vcc_lo, v5, 0, vcc_lo"]);
        assert_eq!(respell("global_store_short v[8:9], v1, off").unwrap(), vec!["global_store_b16 v[8:9], v1, off"]);
        assert!(respell("v_mfma_f32_32x32x16_bf16 a[0:15], v[0:3], v[4:7], a[0:15]").is_err());
        assert!(respell("s_and_saveexec_b64 s[10:11], vcc").is_err());
    }

    #[test]
    fn text_min_bytes_ignores_comments_labels_and_directives_at_128b_boundary() {
        let mut s = String::from("    .text\nkern:\n    // exact-mode comment\n    ; asm comment\n    inner_label:\n    .p2align 8\n");
        for _ in 0..31 {
            s.push_str("    s_nop 0 // trailing comment\n");
        }
        assert_eq!(text_min_bytes(&s), 31 * 4);
        assert_eq!(text_min_bytes(&s) / 128, 0, "31 dwords (124 B) + comments/labels must stay at 0 x 128B lines");
        s.push_str("    s_endpgm\n.Lfunc_end0:\n    .amdhsa_kernel kern\n    s_nop 0\n");
        assert_eq!(text_min_bytes(&s), 32 * 4);
        assert_eq!(text_min_bytes(&s) / 128, 1, "32 dwords (128 B) reaches exactly 1 x 128B line, ignoring post-.Lfunc_end0 lines");
        let tdm_raw = "    .text\nk2:\n    .long 0x00000001, 0x00000002, 0x00000003, 0x00000004 // raw words\n.Lfunc_end0:\n";
        assert_eq!(text_min_bytes(tdm_raw), 16);
    }
}

/// The kernel's ABI input registers - the kernarg pointer s[0:1], the preloaded kernarg dwords s[2 .. 2 + preload) - hold their launch
/// values until the copies that read them (`SReadPhys`): neither the start sequence's scratch pair s[pair : pair + 1] nor any instruction
/// before such a copy (layout order, which is the execution order up to the copies at the entry) writes one of them. A write there replaces
/// a kernel argument (the hang of 2026-11-18: the start sequence's `s_mov_b64 s[6:7], 0` zeroed preloaded dwords 4-5).
pub fn abi_inputs_intact(m: &MFunction, a: &Alloc, pair: u32, preload: u32) -> Result<(), String> {
    let abi = 0..2 + preload;
    let reads: Vec<u32> = m.blocks.iter().flat_map(|b| b.insts.iter()).filter(|i| i.op == MOp::SReadPhys).map(|i| i.imm as u32).collect();
    for r in [pair, pair + 1] {
        if abi.contains(&r) && reads.contains(&r) {
            return Err(format!("{}: the kernel start sequence writes s{r}, an ABI input (kernarg pointer / preloaded kernarg dword) read later", m.name));
        }
    }
    let mut written: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for b in &m.blocks {
        for i in &b.insts {
            if i.op == MOp::SReadPhys && written.contains(&(i.imm as u32)) {
                return Err(format!("{}: s{} (an ABI input) is overwritten before its copy", m.name, i.imm));
            }
            if let Some(d) = i.dst {
                let (t, off) = { let mut t = d; let mut off = 0u32; while let Some(&(u, k)) = m.alias.get(&t) { off += k as u32; t = u; } (t, off) };
                if a.scalar.get(t as usize).copied().unwrap_or(false) {
                    if let Some(&ph) = a.phys.get(t as usize) {
                        let w = m.vreg_class(d).dwords() as u32;
                        for k in 0..w {
                            if abi.contains(&(ph + off + k)) {
                                written.insert(ph + off + k);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The A / B operand texts of a WMMA line (operands 1 and 2), None for other lines.
fn wmma_ab(line: &str) -> Option<(&str, String, String)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !mn.starts_with("v_wmma_") || mn.starts_with("v_wmma_ld_") {
        return None;
    }
    let ops: Vec<&str> = rest.split(", ").collect();
    if ops.len() < 3 {
        return None;
    }
    Some((mn, ops[1].trim().to_string(), ops[2].split_whitespace().next().unwrap_or("").to_string()))
}

/// Sets `matrix_a_reuse` / `matrix_b_reuse` on every WMMA whose immediately following line is a WMMA of the same kind reading the same A /
/// B registers (the same text: no `s_set_vgpr_msb` or other line in between, so the registers are the same).
pub fn wmma_reuse(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out = String::with_capacity(asm.len() + 1024);
    for (k, l) in lines.iter().enumerate() {
        let mut s = l.to_string();
        if let (Some((mn, a, b)), Some(next)) = (wmma_ab(l), lines.get(k + 1)) {
            if let Some((mn2, a2, b2)) = wmma_ab(next) {
                // (the operand-format modifiers of `v_wmma_scale_f32_16x16x128_f8f6f4` must agree: one mnemonic, several kinds)
                fn fmts(s: &str) -> Vec<&str> {
                    s.split_whitespace().filter(|x| x.contains("_fmt:")).collect()
                }
                if mn == mn2 && fmts(l) == fmts(next) {
                    if a == a2 {
                        s.push_str(" matrix_a_reuse");
                    }
                    if b == b2 {
                        s.push_str(" matrix_b_reuse");
                    }
                }
            }
        }
        out.push_str(&s);
        out.push('\n');
    }
    out
}

/// See `AMDC_WMMA_WAIT_BATCH` in `emit_kd`.
pub fn wmma_wait_batch(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let kind = |l: &str| -> u8 {
        let t = l.trim();
        if t.starts_with("v_wmma") {
            1
        } else if t.starts_with("s_wait_dscnt") {
            2
        } else if t.starts_with("s_set_vgpr_msb") {
            3
        } else {
            0
        }
    };
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut k = 0;
    while k < lines.len() {
        if kind(lines[k]) != 1 {
            out.push(lines[k].to_string());
            k += 1;
            continue;
        }
        // the run: from this WMMA while lines are WMMA / dscnt waits / MSB settings (a trailing wait / MSB setting stays after it)
        let mut e = k;
        let mut last_wmma = k;
        while e < lines.len() && kind(lines[e]) != 0 {
            if kind(lines[e]) == 1 {
                last_wmma = e;
            }
            e += 1;
        }
        let run = &lines[k..=last_wmma];
        let waits: Vec<u32> = run
            .iter()
            .filter(|l| kind(l) == 2)
            .filter_map(|l| {
                let v = l.trim().trim_start_matches("s_wait_dscnt").trim();
                u32::from_str_radix(v.trim_start_matches("0x"), if v.starts_with("0x") { 16 } else { 10 }).ok()
            })
            .collect();
        if waits.len() >= 2 {
            let n = waits.iter().copied().min().unwrap_or(0);
            // the wait goes before the run's first WMMA (after any MSB setting already in front of it, which stays where it is)
            out.push(format!("    s_wait_dscnt {n:#x}"));
            for l in run {
                if kind(l) != 2 {
                    out.push(l.to_string());
                }
            }
        } else {
            out.extend(run.iter().map(|l| l.to_string()));
        }
        k = last_wmma + 1;
    }
    let mut s = out.join("\n");
    s.push('\n');
    s
}
