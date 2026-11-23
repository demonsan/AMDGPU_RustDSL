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