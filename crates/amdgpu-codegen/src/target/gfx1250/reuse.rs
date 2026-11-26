//! WMMA operand reuse (`matrix_a_reuse` / `matrix_b_reuse`, VOP3P bits 13 / 14) on the final gfx1250 text.
//!
//! Semantics used (CDNA5 ISA section 7.12 + the vendor kernels' practice; public LLVM leaves the bits to the intrinsic user and checks
//! nothing): the bit on a WMMA says that the NEXT matrix instruction reads the same A (B) data, so the matrix core keeps the operand.
//! The vendor's f4 GEMM (counted on its disassembly: 432 / 768 WMMAs carry `matrix_a_reuse`, 240 `matrix_b_reuse`) sets it on every such
//! WMMA - always matching the next WMMA (never the previous one only), with `ds_load_*`, `s_set_vgpr_msb` and scalar instructions allowed
//! in between (no VALU). This module finds those pairs: the next matrix instruction of the same opcode reads the same ABSOLUTE registers
//! (VGPR windows tracked through `s_set_vgpr_msb`), and nothing between is a VALU, a label / branch / barrier / end, a vector-memory access,
//! or an LDS load writing one of the reused registers.

/// The absolute VGPR range of a `v[a:b]` / `vN` operand in window `w`.
fn range(tok: &str, w: u32) -> Option<(u32, u32)> {
    let t = tok.split_whitespace().next()?;
    if let Some(r) = t.strip_prefix("v[").and_then(|x| x.strip_suffix(']')) {
        let (a, b) = r.split_once(':')?;
        return Some((a.parse::<u32>().ok()? + 256 * w, b.parse::<u32>().ok()? + 256 * w));
    }
    let n: u32 = t.strip_prefix('v')?.parse().ok()?;
    Some((n + 256 * w, n + 256 * w))
}

fn split(line: &str) -> (&str, Vec<&str>) {
    let t = line.split("//").next().unwrap_or("").trim();
    match t.split_once(char::is_whitespace) {
        Some((mn, rest)) => (mn, rest.split(',').map(|s| s.trim()).collect()),
        None => (t, Vec::new()),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    /// the line of the first WMMA and of the next matrix instruction it may flag
    pub at: usize,
    pub next: usize,
    pub a_same: bool,
    pub b_same: bool,
}

/// For every WMMA line (not the `_ld_` scale loads): the next matrix instruction and whether A / B may be flagged for reuse
/// (`wide`: across allowed instructions; else only when the next line is the WMMA). WMMAs with no eligible next matrix op are omitted.
pub fn pairs(lines: &[&str], wide: bool) -> Vec<Pair> {
    let mut out = Vec::new();
    let mut msb_at: Vec<u32> = Vec::with_capacity(lines.len());
    let mut msb = 0u32;
    for l in lines {
        let (mn, ops) = split(l);
        if l.trim_end().ends_with(':') {
            msb = 0;
        }
        if mn == "s_set_vgpr_msb" {
            if let Some(x) = ops.first().and_then(|s| {
                let s = s.trim();
                if let Some(h) = s.strip_prefix("0x") {
                    u32::from_str_radix(h, 16).ok()
                } else {
                    s.parse().ok()
                }
            }) {
                msb = x & 0xff;
            }
        }
        msb_at.push(msb);
    }
    let is_wmma = |mn: &str| mn.starts_with("v_wmma_") && !mn.starts_with("v_wmma_ld_");
    for k in 0..lines.len() {
        let (mn, ops) = split(lines[k]);
        if !is_wmma(mn) || ops.len() < 3 {
            continue;
        }
        let m = msb_at[k];
        let (Some(a), Some(b)) = (range(ops[1], m & 3), range(ops[2], (m >> 2) & 3)) else { continue };
        // the next matrix instruction, over the allowed lines
        let mut j = k + 1;
        let mut clobber_a = false;
        let mut clobber_b = false;
        let mut found = None;
        while j < lines.len() {
            let l = lines[j];
            let (mn2, ops2) = split(l);
            if mn2.is_empty() || mn2.starts_with('.') || mn2.starts_with(';') {
                j += 1;
                continue;
            }
            if is_wmma(mn2) {
                found = Some(j);
                break;
            }
            if !wide {
                break;
            }
            let ends = l.trim_end().ends_with(':');
            let control = mn2.starts_with("s_branch") || mn2.starts_with("s_cbranch") || mn2.starts_with("s_barrier") || mn2 == "s_endpgm" || mn2.starts_with("s_setpc") || mn2.starts_with("s_swappc");
            let valu = mn2.starts_with("v_");
            let vmem = mn2.starts_with("global_") || mn2.starts_with("buffer_") || mn2.starts_with("flat_") || mn2.starts_with("scratch_");
            if ends || control || valu || vmem {
                break;
            }
            if mn2.starts_with("ds_") && !mn2.starts_with("ds_store") && !mn2.starts_with("ds_write") {
                // an LDS load writes its first operand (window: the destination field)
                let mw = msb_at[j];
                if let Some((d0, d1)) = ops2.first().and_then(|o| range(o, (mw >> 6) & 3)) {
                    clobber_a |= d0 <= a.1 && a.0 <= d1;
                    clobber_b |= d0 <= b.1 && b.0 <= d1;
                }
            }
            j += 1;
        }
        let Some(n) = found else { continue };
        let (mn2, ops2) = split(lines[n]);
        if mn2 != mn || ops2.len() < 3 {
            continue;
        }
        let m2 = msb_at[n];
        let a_same = !clobber_a && range(ops2[1], m2 & 3) == Some(a);
        let b_same = !clobber_b && range(ops2[2], (m2 >> 2) & 3) == Some(b);
        if a_same || b_same {
            out.push(Pair { at: k, next: n, a_same, b_same });
        }
    }
    out
}

/// Sets the reuse bits on every eligible pair (see `pairs`); existing bits are kept only where still valid.
pub fn apply(asm: &str, wide: bool) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let ps = pairs(&lines, wide);
    let mut flags: std::collections::HashMap<usize, (bool, bool)> = std::collections::HashMap::new();
    for p in &ps {
        flags.insert(p.at, (p.a_same, p.b_same));
    }
    let mut out = String::with_capacity(asm.len() + 4096);
    for (k, l) in lines.iter().enumerate() {
        let mut s = l.replace(" matrix_a_reuse", "").replace(" matrix_b_reuse", "");
        if let Some(&(a, b)) = flags.get(&k) {
            if a {
                s.push_str(" matrix_a_reuse");
            }
            if b {
                s.push_str(" matrix_b_reuse");
            }
        }
        out.push_str(&s);
        out.push('\n');
    }
    out
}

/// GV-1250-WMMA-REUSE: every reuse bit must be backed by a valid pair (the next matrix instruction, over allowed lines only, is the same
/// opcode reading the same absolute registers, with no write of them between). Returns (line index, message) per violation.
pub fn check(asm: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = asm.lines().collect();
    let ps = pairs(&lines, true);
    let ok: std::collections::HashMap<usize, (bool, bool)> = ps.iter().map(|p| (p.at, (p.a_same, p.b_same))).collect();
    let mut out = Vec::new();
    for (k, l) in lines.iter().enumerate() {
        let t = l.split("//").next().unwrap_or("");
        let (ra, rb) = (t.contains("matrix_a_reuse"), t.contains("matrix_b_reuse"));
        if !ra && !rb {
            continue;
        }
        let (va, vb) = ok.get(&k).copied().unwrap_or((false, false));
        if (ra && !va) || (rb && !vb) {
            out.push((k, format!("line {}: `{}` sets {}{}but the next matrix instruction does not read the same {} (or a VALU / control-flow / memory write of it lies between)", k + 1, t.trim(), if ra && !va { "matrix_a_reuse " } else { "" }, if rb && !vb { "matrix_b_reuse " } else { "" }, if ra && !va { "A" } else { "B" })));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: &str = "v_wmma_scale_f32_32x16x128_f4";
    #[test]
    fn adjacent_and_wide_pairs() {
        let asm = format!("{W} v[32:47], v[0:15], v[16:23], v[32:47], v24, v25\n{W} v[48:63], v[0:15], v[64:71], v[48:63], v24, v25\nds_load_b128 v[100:103], v200\ns_set_vgpr_msb 0x0\n{W} v[80:95], v[0:15], v[64:71], v[80:95], v24, v25\n");
        let l: Vec<&str> = asm.lines().collect();
        assert_eq!(pairs(&l, false), vec![Pair { at: 0, next: 1, a_same: true, b_same: false }]);
        assert_eq!(pairs(&l, true), vec![Pair { at: 0, next: 1, a_same: true, b_same: false }, Pair { at: 1, next: 4, a_same: true, b_same: true }]);
    }
    #[test]
    fn a_load_into_the_operand_or_a_valu_between_breaks_it() {
        let asm = format!("{W} v[32:47], v[0:15], v[16:23], v[32:47], v24, v25\nds_load_b128 v[0:3], v200\n{W} v[48:63], v[0:15], v[16:23], v[48:63], v24, v25\n");
        let l: Vec<&str> = asm.lines().collect();
        assert_eq!(pairs(&l, true), vec![Pair { at: 0, next: 2, a_same: false, b_same: true }]);
        let asm2 = format!("{W} v[32:47], v[0:15], v[16:23], v[32:47], v24, v25\nv_mov_b32_e32 v200, 0\n{W} v[48:63], v[0:15], v[16:23], v[48:63], v24, v25\n");
        let l2: Vec<&str> = asm2.lines().collect();
        assert!(pairs(&l2, true).is_empty());
    }
    #[test]
    fn a_window_change_changes_the_register() {
        // the same text after s_set_vgpr_msb moving the A window is another register
        let asm = format!("{W} v[32:47], v[0:15], v[16:23], v[32:47], v24, v25\ns_set_vgpr_msb 0x1\n{W} v[48:63], v[0:15], v[16:23], v[48:63], v24, v25\n");
        let l: Vec<&str> = asm.lines().collect();
        assert_eq!(pairs(&l, true), vec![Pair { at: 0, next: 2, a_same: false, b_same: true }]);
    }
    #[test]
    fn the_checker_rejects_an_unbacked_bit() {
        let bad = format!("{W} v[32:47], v[0:15], v[16:23], v[32:47], v24, v25 matrix_a_reuse\n{W} v[48:63], v[100:115], v[16:23], v[48:63], v24, v25\n");
        assert_eq!(check(&bad).len(), 1);
        let good = apply(&bad, true);
        assert!(check(&good).is_empty(), "{good}");
        assert!(good.lines().next().unwrap().ends_with("matrix_b_reuse"), "{good}");
    }
}
