//! gfx1250 VGPR MSB windowing (docs/target-gfx1250.md section 3.3.2.3): an instruction encodes VGPR numbers 0..255; register bits [9:8] of
//! each operand slot (dst, src0, src1, src2) come from the MODE MSBs that `s_set_vgpr_msb imm` (imm[1:0] src0, [3:2] src1, [5:4] src2,
//! [7:6] dst) sets. The emitter writes the instruction with the low numbers and puts an `s_set_vgpr_msb` before it when a slot it uses
//! needs other MSBs than the current ones. Convention (as LLVM's): all MSBs are 0 at entry and at every block start; a block whose MSBs
//! are not 0 resets them before its terminator. Slots per encoding (checked against the node disassembler's annotations): VOP*: vdst /
//! src0..2; VGLOBAL: vdst (loads), addr src0, store data src1; VDS: vdst, addr src0, data0 src1, data1 src2; VBUFFER: vdata (loads and
//! stores) dst, vaddr src0. Operands the hardware reads without MSBs (the WMMA scale sources) must be v0..v255.

use amdgpu_target::gfx1250_co::tables::OPS;

/// One VGPR operand: (first register, last register) or None.
fn vgpr_of(tok: &str) -> Option<(u32, u32)> {
    let t = tok.trim().trim_start_matches('-');
    let r = t.strip_prefix('v')?;
    if let Some(inner) = r.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        let (a, b) = inner.split_once(':')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    } else {
        let n: u32 = r.parse().ok()?;
        Some((n, n))
    }
}

fn low(tok: &str, lo: u32, hi: u32) -> String {
    let neg = if tok.trim().starts_with('-') { "-" } else { "" };
    let base = lo % 256;
    if lo == hi {
        format!("{neg}v{base}")
    } else {
        format!("{neg}v[{base}:{}]", base + (hi - lo))
    }
}

/// Slot index (0 dst, 1 src0, 2 src1, 3 src2) of each operand position of an instruction, None = no VGPR slot (SGPR, constant, or an
/// operand the hardware reads without MSBs: Some(4)).
pub(crate) fn slots(mn: &str, n_ops: usize) -> Option<Vec<Option<usize>>> {
    // a DPP form has the slots of its base encoding (the DPP word's source 0 is the src0 slot)
    let mn = mn.strip_suffix("_dpp").unwrap_or(mn);
    let base = mn.strip_suffix("_e32").or_else(|| mn.strip_suffix("_e64")).unwrap_or(mn);
    let fmt = OPS.iter().find(|(m, _, _)| *m == base).map(|x| x.1)?;
    if n_ops == 0 {
        return Some(Vec::new());
    }
    let mut v = vec![None; n_ops];
    match fmt {
        "VOPC" => {
            for (k, s) in v.iter_mut().enumerate().skip(1) {
                *s = Some(k).filter(|k| *k <= 3);
            }
        }
        "VOP1" | "VOP2" | "VOP3" | "VOP3P" | "VOP3PX2" => {
            let carry = matches!(base, "v_add_co_u32" | "v_sub_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32");
            if base != "v_readfirstlane_b32" {
                v[0] = Some(0);
            }
            let mut src = 1;
            for (k, s) in v.iter_mut().enumerate().skip(1) {
                if carry && k == 1 {
                    continue;
                }
                *s = if src <= 3 { Some(src) } else { Some(4) };
                src += 1;
            }
        }
        "VGLOBAL" => {
            if base.starts_with("global_store") {
                v[0] = Some(1);
                if n_ops > 1 {
                    v[1] = Some(2);
                }
            } else if base.starts_with("global_prefetch") {
                v[0] = Some(1);
            } else {
                v[0] = Some(0);
                if n_ops > 1 {
                    v[1] = Some(1);
                }
            }
        }
        "VDS" => {
            if base.starts_with("ds_store") {
                for (k, s) in v.iter_mut().enumerate() {
                    *s = Some(k + 1).filter(|x| *x <= 3);
                }
            } else {
                v[0] = Some(0);
                if n_ops > 1 {
                    v[1] = Some(1);
                }
            }
        }
        "VBUFFER" => {
            v[0] = Some(0);
            if n_ops > 1 {
                v[1] = Some(1);
            }
        }
        _ => {}
    }
    Some(v)
}

/// The window state of the emitter: the MSBs of the four slots (dst, src0, src1, src2).
#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub struct Msb(pub [u8; 4]);

impl Msb {
    pub fn imm(&self) -> u32 {
        (self.0[1] as u32) | (self.0[2] as u32) << 2 | (self.0[3] as u32) << 4 | (self.0[0] as u32) << 6
    }
}

/// The line rewritten to low VGPR numbers, preceded by an `s_set_vgpr_msb` when its slots need other MSBs than `cur` (updated). `exact`:
/// the author sets the MSBs; a mismatch is an error instead of an insertion.
pub fn window(line: &str, cur: &mut Msb, exact: bool) -> Result<Vec<String>, String> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("s_set_vgpr_msb") {
        let imm = rest.trim().trim_start_matches("0x");
        let v = u32::from_str_radix(imm, if rest.trim().starts_with("0x") { 16 } else { 10 }).map_err(|_| format!("`{t}`"))?;
        *cur = Msb([((v >> 6) & 3) as u8, (v & 3) as u8, ((v >> 2) & 3) as u8, ((v >> 4) & 3) as u8]);
        return Ok(vec![line.to_string()]);
    }
    // a VOPD pair: slot 0 = the two destinations, slot 1 = the two src0, slot 2 = the two vsrc1 (one MSB setting for both components;
    // the pairing checked that they agree)
    if let Some((xs, ys)) = t.split_once(" :: ") {
        let mut need: [Option<u8>; 4] = [None; 4];
        let mut halves = Vec::new();
        for h in [xs, ys] {
            let (mn, rest) = h.split_once(' ').ok_or_else(|| format!("`{t}`"))?;
            let mut ops: Vec<String> = rest.split(", ").map(|s| s.to_string()).collect();
            for (k, o) in ops.iter_mut().enumerate() {
                let Some((lo, hi)) = vgpr_of(o) else { continue };
                let w = (hi / 256) as u8;
                if lo / 256 != hi / 256 || k > 2 {
                    return Err(format!("`{t}`: VOPD operand {o}"));
                }
                match need[k] {
                    Some(x) if x != w => return Err(format!("`{t}`: the VOPD components need different VGPR windows in slot {k}")),
                    _ => need[k] = Some(w),
                }
                *o = low(o, lo, hi);
            }
            halves.push(format!("{mn} {}", ops.join(", ")));
        }
        let want = Msb([need[0].unwrap_or(cur.0[0]), need[1].unwrap_or(cur.0[1]), need[2].unwrap_or(cur.0[2]), cur.0[3]]);
        let mut out = Vec::new();
        if want != *cur {
            if exact {
                return Err(format!("`{t}`: the VGPR MSBs in effect do not match the operands"));
            }
            *cur = want;
            out.push(format!("s_set_vgpr_msb {:#x}", want.imm()));
        }
        out.push(format!("{} :: {}", halves[0], halves[1]));
        return Ok(out);
    }
    // raw instruction words (`.long`) carry the VGPR fields as encoded for the MSBs the author had in effect: the compiler's windows
    // cannot re-target them, so a raw word naming a VGPR (its disassembly comment) under the compiler's windows is an error
    if !exact && t.starts_with(".long") && t.split("//").nth(1).map_or(false, |c| c.split(|ch: char| !ch.is_ascii_alphanumeric()).any(|w| w.len() > 1 && w.starts_with('v') && w[1..].chars().all(|d| d.is_ascii_digit()))) {
        return Err(format!("`{t}`: a raw-encoded instruction with VGPR operands under compiler-set VGPR windows (release the encoding too)"));
    }
    let (mn, rest) = match t.find(' ') {
        Some(i) => (&t[..i], &t[i + 1..]),
        None => return Ok(vec![line.to_string()]),
    };
    if !(mn.starts_with("v_") || mn.starts_with("global_") || mn.starts_with("ds_") || mn.starts_with("buffer_")) {
        return Ok(vec![line.to_string()]);
    }
    // operands are ", "-separated; trailing modifiers follow the last operand after a blank
    let mut ops: Vec<String> = rest.split(", ").map(|s| s.to_string()).collect();
    let mut tail = String::new();
    if let Some(last) = ops.last_mut() {
        if let Some(i) = last.find(' ') {
            tail = last[i..].to_string();
            last.truncate(i);
        }
    }
    if !ops.iter().any(|o| vgpr_of(o).map_or(false, |(_, hi)| hi >= 256)) && cur.0 == [0; 4] {
        return Ok(vec![line.to_string()]);
    }
    let Some(sl) = slots(mn, ops.len()) else { return Err(format!("`{t}`: VGPRs above v255 in an instruction the MSB table does not know")) };
    let mut need: [Option<u8>; 4] = [None; 4];
    for (k, o) in ops.iter_mut().enumerate() {
        let Some((lo, hi)) = vgpr_of(o) else { continue };
        if lo / 256 != hi / 256 {
            return Err(format!("`{t}`: the tuple v[{lo}:{hi}] crosses a 256-register window"));
        }
        match sl.get(k).copied().flatten() {
            Some(s @ 0..=3) => {
                let m = (lo / 256) as u8;
                if need[s].map_or(false, |x| x != m) {
                    return Err(format!("`{t}`: two operands of one slot in different VGPR windows"));
                }
                need[s] = Some(m);
            }
            _ => {
                if lo >= 256 {
                    return Err(format!("`{t}`: operand {k} is read without the VGPR MSBs and must be in v0..v255"));
                }
            }
        }
        *o = low(o, lo, hi);
    }
    let mut out = Vec::new();
    let mut want = *cur;
    for s in 0..4 {
        if let Some(m) = need[s] {
            want.0[s] = m;
        }
    }
    if want != *cur {
        if exact {
            return Err(format!("`{t}`: the VGPR MSBs in effect ({:#x}) do not select its registers (needs {:#x})", cur.imm(), want.imm()));
        }
        out.push(format!("s_set_vgpr_msb {:#x}", want.imm()));
        *cur = want;
    }
    let indent = &line[..line.len() - line.trim_start().len()];
    out.push(format!("{indent}{mn} {}{tail}", ops.join(", ")));
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------------------------------ cross-block liveness (`msblive`)

/// Prefix (after the 4-space indent) of an instruction line the emitter wrote UNWINDOWED (opt-in `msblive`): `live_resolve` windows it.
pub const RAW: char = '\u{1}';
/// The marker line where the default convention resets the windows before a block's terminator.
pub const END: char = '\u{2}';

struct LBlk {
    label: u32,
    lines: Vec<String>,
    succ: Vec<usize>,
}

fn find_root(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// One block windowed from the entry state `entry`: its lines (the END marker kept as the single line `\u{2}`) and the state before the marker.
fn run_lblk(b: &LBlk, entry: Msb) -> Result<(Vec<String>, Msb), String> {
    let mut cur = entry;
    let mut out = Vec::with_capacity(b.lines.len() + 4);
    let mut at_end = None;
    for l in &b.lines {
        if let Some(raw) = l.strip_prefix("    ").and_then(|x| x.strip_prefix(RAW)) {
            for w in window(raw, &mut cur, false).map_err(|e| format!("block BB{}: {e}", b.label))? {
                out.push(format!("    {w}"));
            }
        } else if l.trim() == END.to_string() {
            at_end = Some(cur);
            out.push(END.to_string());
        } else {
            out.push(l.clone());
        }
    }
    Ok((out, at_end.unwrap_or(cur)))
}

fn count_msb(lines: &[String]) -> usize {
    lines.iter().filter(|l| l.trim().starts_with("s_set_vgpr_msb")).count()
}

/// Resolves the VGPR windows of the unwindowed block text (`RAW` lines, one `END` marker per non-`s_endpgm` block) over the control-flow graph read
/// off the text (`BB<n>:` labels, `s_branch` / `s_cbranch_*` targets, the fall-through): the entry state of every block, instead of the
/// convention "0 at every block start, reset before the terminator". All the edges into one block - and all the edges out of one block - carry
/// the same state (one class per connected group); a predecessor whose own exit state differs gets one `s_set_vgpr_msb` before its terminator.
/// The state of a class is the common exit state of its predecessors, else (disagreement) that of its back-edge predecessors (the loop keeps its
/// windows; the preheader sets them once), else 0. The result is the cheaper (loop-weighted `s_set_vgpr_msb` count) of this and the default
/// convention, so `msblive` never adds switches. Any assignment is sound by construction (the fix-up at the end of a predecessor).
pub fn live_resolve(text: &str) -> Result<String, String> {
    let lines: Vec<&str> = text.lines().collect();
    let is_label = |l: &str| l.strip_prefix("BB").and_then(|r| r.strip_suffix(':')).map_or(false, |d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()));
    let starts: Vec<usize> = (0..lines.len()).filter(|&i| is_label(lines[i])).collect();
    if starts.is_empty() {
        return Ok(text.to_string());
    }
    let mut blks: Vec<LBlk> = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let e = starts.get(k + 1).copied().unwrap_or(lines.len());
        let label: u32 = lines[s][2..lines[s].len() - 1].parse().unwrap_or(u32::MAX);
        blks.push(LBlk { label, lines: lines[s + 1..e].iter().map(|x| x.to_string()).collect(), succ: Vec::new() });
    }
    let by_label: std::collections::HashMap<u32, usize> = blks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let nb = blks.len();
    for i in 0..nb {
        let mut succ: Vec<usize> = Vec::new();
        let mut last: &str = "";
        for l in &blks[i].lines {
            let t = l.trim();
            if t.is_empty() {
                continue;
            }
            last = t;
            if t.starts_with("s_branch ") || t.starts_with("s_cbranch_") {
                if let Some(tg) = t.split_whitespace().nth(1).and_then(|x| x.strip_prefix("BB")).and_then(|x| x.parse::<u32>().ok()) {
                    if let Some(&j) = by_label.get(&tg) {
                        if !succ.contains(&j) {
                            succ.push(j);
                        }
                    }
                }
            }
        }
        let falls = !(last.starts_with("s_branch ") || last == "s_endpgm");
        if falls && i + 1 < nb && !succ.contains(&(i + 1)) {
            succ.push(i + 1);
        }
        blks[i].succ = succ;
    }
    // classes: the successors of one block share one entry state
    let mut par: Vec<usize> = (0..nb).collect();
    for i in 0..nb {
        let s = blks[i].succ.clone();
        for w in s.windows(2) {
            let (a, b) = (find_root(&mut par, w[0]), find_root(&mut par, w[1]));
            if a != b {
                par[a] = b;
            }
        }
    }
    let root: Vec<usize> = (0..nb).map(|i| find_root(&mut par, i)).collect();
    let r0 = root[0];
    // the loop depth of every block (the blocks of a back edge's range)
    let mut depth = vec![0usize; nb];
    for i in 0..nb {
        for &s in &blks[i].succ {
            if s <= i {
                for d in depth.iter_mut().take(i + 1).skip(s) {
                    *d += 1;
                }
            }
        }
    }
    let build = |v: &[Option<Msb>]| -> Result<(Vec<String>, Vec<Msb>, usize), String> {
        let mut out: Vec<String> = Vec::new();
        let mut exit = vec![Msb::default(); nb];
        let mut cost = 0usize;
        for i in 0..nb {
            let entry = if i == 0 { Msb::default() } else { v[root[i]].unwrap_or_default() };
            let (ls, x) = run_lblk(&blks[i], entry)?;
            exit[i] = x;
            let z = blks[i].succ.first().map(|&s| v[root[s]].unwrap_or_default());
            let body: Vec<String> = ls
                .into_iter()
                .filter_map(|l| {
                    if l == END.to_string() {
                        match z {
                            Some(z) if z != x => Some(format!("    s_set_vgpr_msb {}", if z == Msb::default() { "0".to_string() } else { format!("{:#x}", z.imm()) })),
                            _ => None,
                        }
                    } else {
                        Some(l)
                    }
                })
                .collect();
            cost += count_msb(&body) * 8usize.pow(depth[i].min(6) as u32);
            out.push(format!("BB{}:", blks[i].label));
            out.extend(body);
        }
        Ok((out, exit, cost))
    };
    // the default convention: every state 0
    let zero: Vec<Option<Msb>> = vec![Some(Msb::default()); nb];
    let (base_out, _, base_cost) = build(&zero)?;
    // the live assignment: iterate the exit states to a (bounded) fixed point
    let mut v: Vec<Option<Msb>> = vec![None; nb];
    v[r0] = Some(Msb::default());
    let mut class_min: Vec<usize> = vec![usize::MAX; nb];
    for i in 0..nb {
        let r = root[i];
        class_min[r] = class_min[r].min(i);
    }
    for _ in 0..16 {
        let mut exit: Vec<Option<Msb>> = vec![None; nb];
        for i in 0..nb {
            let entry = if i == 0 { Some(Msb::default()) } else { v[root[i]] };
            if let Some(e) = entry {
                exit[i] = Some(run_lblk(&blks[i], e)?.1);
            }
        }
        let mut next = v.clone();
        for r in 0..nb {
            if root[r] != r || r == r0 {
                continue;
            }
            let preds: Vec<usize> = (0..nb).filter(|&p| blks[p].succ.first().map_or(false, |&s| root[s] == r)).collect();
            let known: Vec<(usize, Msb)> = preds.iter().filter_map(|&p| exit[p].map(|x| (p, x))).collect();
            if known.is_empty() {
                continue;
            }
            let first = known[0].1;
            next[r] = Some(if known.iter().all(|k| k.1 == first) {
                first
            } else {
                let back: Vec<Msb> = known.iter().filter(|(p, _)| *p >= class_min[r]).map(|k| k.1).collect();
                match back.first() {
                    Some(b) if back.iter().all(|x| x == b) => *b,
                    _ => Msb::default(),
                }
            });
        }
        if next == v {
            break;
        }
        v = next;
    }
    let v: Vec<Option<Msb>> = v.into_iter().map(|x| Some(x.unwrap_or_default())).collect();
    let (live_out, _, live_cost) = build(&v)?;
    let body = if live_cost < base_cost { live_out } else { base_out };
    let mut res: Vec<String> = lines[..starts[0]].iter().map(|x| x.to_string()).collect();
    res.extend(body);
    Ok(res.join("\n") + "\n")
}

#[cfg(test)]
mod raw_word_tests {
    /// A raw-encoded instruction naming VGPRs (its disassembly comment) cannot be re-windowed by the compiler's MSB pass: refused (the
    /// MSB-release miscompile of the f4ps replica: verbatim WMMAs kept the author's windows while the compiler moved them).
    #[test]
    fn a_raw_vgpr_word_under_compiler_windows_is_refused() {
        let mut cur = super::Msb::default();
        assert!(super::window(".long 0x12345678, 0x9abcdef0 // v_cvt_pk_bf16_f32 v300, v1, v2", &mut cur, false).is_err());
        // a raw SALU word (no VGPR) passes
        let mut cur = super::Msb::default();
        assert!(super::window(".long 0x96990c11 // s_mul_hi_u32 s25, s17, s12", &mut cur, false).is_ok());
    }
}