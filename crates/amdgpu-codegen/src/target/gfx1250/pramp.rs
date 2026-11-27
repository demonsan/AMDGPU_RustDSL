//! Power ramp (opt-in, gfx1250): no-effect instructions that shape the current draw of a kernel's start and end, for sustained-power A/B
//! experiments. Applied to the final text (after the descriptor), every inserted line tagged `// pramp`; `check` (the text rule
//! GV-1250-POWER-RAMP) proves each tagged line touches no live state.
//!
//! Spec (`AMDC_POWER_RAMP=k=v,..` or kd entries `pramp_<k>`):
//!  * `pre=N`     N filler ops at the kernel entry (the end of the entry prologue: before the first label after the kernel label);
//!  * `kind=K`    filler: `vnop` (`v_nop`, default), `snop` (`s_nop 0`), `vmov` (`v_mov_b32 vD, 0` into a VGPR that is dead there: entry only;
//!                elsewhere `v_nop`);
//!  * `up=MxK`    K filler ops after each of the first M WMMAs of the ENTRY region (before the first loop head: the ramp-up of the peeled
//!                prologue; WMMAs inside loops are not touched). A VALU filler after a WMMA clears its reuse bits (a reuse pair allows no
//!                VALU between);
//!  * `down=N`    N filler ops before every `s_endpgm` (the ramp-down);
//!  * `stagger=S` a per-wave staggered start: wave w of the workgroup (ttmp8[29:25]) sleeps w x S `s_sleep 1` units at the entry, through
//!                one scratch SGPR above the kernel's (`.amdhsa_next_free_sgpr` + 1).
//! Filler ops in kd form: `pramp_pre`, `pramp_kind` (0 vnop, 1 snop, 2 vmov), `pramp_up_m`, `pramp_up_k`, `pramp_down`, `pramp_stagger`.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spec {
    pub pre: usize,
    /// 0 vnop, 1 snop, 2 vmov
    pub kind: u8,
    pub up_m: usize,
    pub up_k: usize,
    pub down: usize,
    pub stagger: usize,
}

impl Spec {
    pub fn is_empty(&self) -> bool {
        self.pre == 0 && self.up_m * self.up_k == 0 && self.down == 0 && self.stagger == 0
    }

    pub fn parse(s: &str) -> Result<Spec, String> {
        let mut sp = Spec::default();
        for kv in s.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("power ramp: `{kv}` is not k=v"))?;
            let num = |v: &str| v.parse::<usize>().map_err(|_| format!("power ramp: `{kv}`: not a number"));
            match k {
                "pre" => sp.pre = num(v)?,
                "down" => sp.down = num(v)?,
                "stagger" => sp.stagger = num(v)?,
                "kind" => {
                    sp.kind = match v {
                        "vnop" => 0,
                        "snop" => 1,
                        "vmov" => 2,
                        _ => return Err(format!("power ramp: kind `{v}` (vnop | snop | vmov)")),
                    }
                }
                "up" => {
                    let (m, kk) = v.split_once('x').ok_or_else(|| format!("power ramp: up=`{v}` (MxK)"))?;
                    sp.up_m = num(m)?;
                    sp.up_k = num(kk)?;
                }
                _ => return Err(format!("power ramp: unknown key `{k}` (pre, kind, up, down, stagger)")),
            }
        }
        if sp.pre + sp.up_m * sp.up_k + sp.down > 100_000 || sp.stagger > 64 {
            return Err("power ramp: implausibly large spec".to_string());
        }
        Ok(sp)
    }

    /// From the environment (`AMDC_POWER_RAMP`, wins) or the kernel's kd entries.
    pub fn from(kdv: &dyn Fn(&str) -> Option<i64>) -> Result<Spec, String> {
        if let Some(s) = std::env::var("AMDC_POWER_RAMP").ok().filter(|s| !s.is_empty()) {
            return Spec::parse(&s);
        }
        let g = |k: &str| kdv(k).unwrap_or(0).max(0) as usize;
        Ok(Spec { pre: g("pramp_pre"), kind: g("pramp_kind").min(2) as u8, up_m: g("pramp_up_m"), up_k: g("pramp_up_k"), down: g("pramp_down"), stagger: g("pramp_stagger") })
    }
}

const TAG: &str = " // pramp";

fn mnem(l: &str) -> &str {
    l.split("//").next().unwrap_or("").trim().split_whitespace().next().unwrap_or("")
}

fn is_label(l: &str) -> bool {
    let t = l.trim();
    t.ends_with(':') && !t.starts_with('.') && !t.contains(' ')
}

fn vreg_range(tok: &str) -> Option<(u32, u32)> {
    let t = tok.trim().split_whitespace().next()?;
    if let Some(r) = t.strip_prefix("v[").and_then(|x| x.strip_suffix(']')) {
        let (a, b) = r.split_once(':')?;
        return Some((a.parse().ok()?, b.parse().ok()?));
    }
    let n: u32 = t.strip_prefix('v')?.parse().ok()?;
    Some((n, n))
}

fn operands(l: &str) -> Vec<String> {
    let t = l.split("//").next().unwrap_or("").trim();
    let rest = t.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
    rest.split("::").next().unwrap_or("").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

/// Is VGPR `r` (window 0) dead at line `at`: on the straight-line code from `at` (no label / branch before the decision), the first
/// instruction referencing it writes it (a VALU whose first operand covers it, not also reading it) before any read; the VGPR windows
/// must stay 0 until then.
pub fn vgpr_dead_at(lines: &[&str], at: usize, r: u32) -> bool {
    for l in &lines[at..] {
        let mn = mnem(l);
        if mn.is_empty() || mn.starts_with('.') {
            continue;
        }
        // (a label is entered by fall-through on this path: it does not end it; a branch does)
        if is_label(l) {
            continue;
        }
        if mn.starts_with("s_branch") || mn.starts_with("s_cbranch") || mn == "s_endpgm" || mn.starts_with("s_setpc") {
            return false;
        }
        if mn == "s_set_vgpr_msb" {
            return false;
        }
        if l.contains("::") {
            // a dual-issue line: both halves - be conservative
            if l.contains(&format!("v{r},")) || l.contains(&format!("v{r} ")) || l.split("::").any(|h| operands(h).iter().any(|o| vreg_range(o).map_or(false, |(a, b)| a <= r && r <= b))) {
                return false;
            }
            continue;
        }
        let ops = operands(l);
        let hit = |o: &String| vreg_range(o).map_or(false, |(a, b)| a <= r && r <= b);
        let writes_first = mn.starts_with("v_") && !mn.starts_with("v_cmp") && !mn.starts_with("v_readfirstlane") && !mn.starts_with("v_readlane") && !mn.starts_with("v_wmma") && !mn.starts_with("v_fmac") && !mn.starts_with("v_nop");
        let reads = ops.iter().skip(if writes_first { 1 } else { 0 }).any(hit);
        if reads {
            return false;
        }
        if writes_first && ops.first().map_or(false, hit) {
            return true;
        }
        if !mn.starts_with("v_") && !mn.starts_with("s_") && ops.iter().any(hit) {
            // a memory instruction referencing it (a load destination or a source): treat as a use
            return false;
        }
    }
    false
}

/// Applies the spec to the final text. Errors when a part cannot be placed safely.
pub fn apply(asm: &str, sp: &Spec) -> Result<String, String> {
    if sp.is_empty() {
        return Ok(asm.to_string());
    }
    let lines: Vec<&str> = asm.lines().collect();
    // the kernel label: the first label after `.type <name>,@function`
    let ty = lines.iter().position(|l| l.trim_start().starts_with(".type ") && l.contains("@function")).ok_or("power ramp: no kernel label")?;
    let klabel = (ty + 1..lines.len()).find(|&i| is_label(lines[i])).ok_or("power ramp: no kernel label")?;
    let end_of_code = lines.iter().position(|l| l.trim_start().starts_with(".rodata") || l.trim_start().starts_with(".amdhsa_kernel") || l.trim_start().starts_with(".size ")).unwrap_or(lines.len());
    // the entry point of the ramp: the first label after the kernel label (the end of the entry prologue), else right after the kernel label
    let entry = (klabel + 1..end_of_code).find(|&i| is_label(lines[i])).unwrap_or(klabel + 1);
    // the first loop head (a label targeted by a LATER branch): the entry region ends there
    let mut first_loop = end_of_code;
    for i in klabel + 1..end_of_code {
        if is_label(lines[i]) {
            let name = lines[i].trim().trim_end_matches(':');
            if lines[i + 1..end_of_code].iter().any(|l| (mnem(l).starts_with("s_branch") || mnem(l).starts_with("s_cbranch")) && operands(l).first().map_or(false, |t| t == name)) {
                first_loop = i;
                break;
            }
        }
    }
    let filler = |entry_line: Option<usize>| -> String {
        match sp.kind {
            1 => format!("    s_nop 0{TAG}\n"),
            2 => {
                // a dead VGPR at the entry point; else a `v_nop`
                if let Some(at) = entry_line {
                    for r in 1..256u32 {
                        if vgpr_dead_at(&lines, at, r) {
                            return format!("    v_mov_b32_e32 v{r}, 0{TAG}\n");
                        }
                    }
                }
                format!("    v_nop{TAG}\n")
            }
            _ => format!("    v_nop{TAG}\n"),
        }
    };
    // the scratch SGPR of the stagger: one above the kernel's
    let nfs = lines.iter().find_map(|l| l.trim().strip_prefix(".amdhsa_next_free_sgpr ").and_then(|v| v.trim().parse::<u32>().ok()));
    let scratch = if sp.stagger > 0 {
        let n = nfs.ok_or("power ramp: stagger needs .amdhsa_next_free_sgpr")?;
        if n + 1 > 104 {
            return Err(format!("power ramp: stagger needs a scratch SGPR above s{} (limit 104)", n - 1));
        }
        Some(n)
    } else {
        None
    };
    let entry_filler = filler(Some(entry));
    let mut wmma_seen = 0usize;
    let mut out = String::with_capacity(asm.len() + 64 * (sp.pre + sp.down + sp.up_m * sp.up_k) + 512);
    for (i, l) in lines.iter().enumerate() {
        // the entry ramp and the stagger: before the entry point's line
        if i == entry {
            if let Some(s) = scratch {
                // wave w (ttmp8[29:25]) sleeps w x stagger units: SALU only, its own SGPR, SCC rewritten before any later reader (checked)
                out.push_str(&format!("    s_bfe_u32 s{s}, ttmp8, 0x50019{TAG}\n"));
                out.push_str(&format!("    s_mul_i32 s{s}, s{s}, {}{TAG}\n", sp.stagger));
                out.push_str(&format!("PRAMP_STAGGER:{TAG}\n"));
                out.push_str(&format!("    s_cmp_eq_u32 s{s}, 0{TAG}\n"));
                out.push_str(&format!("    s_cbranch_scc1 PRAMP_GO{TAG}\n"));
                out.push_str(&format!("    s_sleep 1{TAG}\n"));
                out.push_str(&format!("    s_sub_co_u32 s{s}, s{s}, 1{TAG}\n"));
                out.push_str(&format!("    s_branch PRAMP_STAGGER{TAG}\n"));
                out.push_str(&format!("PRAMP_GO:{TAG}\n"));
            }
            for _ in 0..sp.pre {
                out.push_str(&entry_filler);
            }
        }
        let mn = mnem(l);
        if mn == "s_endpgm" {
            for _ in 0..sp.down {
                out.push_str(&if sp.kind == 1 { format!("    s_nop 0{TAG}\n") } else { format!("    v_nop{TAG}\n") });
            }
        }
        let is_wmma = mn.starts_with("v_wmma_") && !mn.starts_with("v_wmma_ld_");
        let ramp_here = is_wmma && i < first_loop && i > klabel && wmma_seen < sp.up_m && sp.up_k > 0;
        if ramp_here && sp.kind != 1 {
            // a VALU filler after a WMMA: the reuse bits of this WMMA no longer have their pair adjacent
            out.push_str(&l.replace(" matrix_a_reuse", "").replace(" matrix_b_reuse", ""));
        } else {
            out.push_str(l);
        }
        out.push('\n');
        if is_wmma && i < first_loop && i > klabel {
            if ramp_here {
                for _ in 0..sp.up_k {
                    out.push_str(&if sp.kind == 1 { format!("    s_nop 0{TAG}\n") } else { format!("    v_nop{TAG}\n") });
                }
            }
            wmma_seen += 1;
        }
    }
    // the scratch SGPR in the descriptor
    if let (Some(s), Some(n)) = (scratch, nfs) {
        out = out.replace(&format!(".amdhsa_next_free_sgpr {n}\n"), &format!(".amdhsa_next_free_sgpr {}\n", s + 1));
    }
    Ok(out)
}

/// GV-1250-POWER-RAMP: every line tagged `// pramp` touches no live state. Returns the violations (line, message).
pub fn check(asm: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out = Vec::new();
    let tagged: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].trim_end().ends_with("// pramp")).collect();
    if tagged.is_empty() {
        return out;
    }
    let nfs = lines.iter().find_map(|l| l.trim().strip_prefix(".amdhsa_next_free_sgpr ").and_then(|v| v.trim().parse::<u32>().ok())).unwrap_or(0);
    let sgpr_of = |l: &str| -> Vec<u32> {
        operands(l).iter().filter_map(|o| o.strip_prefix('s').and_then(|x| x.parse::<u32>().ok())).collect()
    };
    let stagger_sgprs: Vec<u32> = tagged.iter().flat_map(|&i| sgpr_of(lines[i])).collect();
    for &i in &tagged {
        let l = lines[i];
        let mn = mnem(l);
        let ok = match mn {
            "v_nop" | "s_nop" | "s_sleep" => true,
            "v_mov_b32_e32" | "v_mov_b32" => {
                let ops = operands(l);
                let r = ops.first().and_then(|o| vreg_range(o)).map(|x| x.0);
                // the destination dead after this line (the next tagged / untagged code)
                r.map_or(false, |r| vgpr_dead_at(&lines, i + 1, r) && ops.get(1).map_or(false, |s| s == "0"))
            }
            "s_bfe_u32" | "s_mul_i32" | "s_cmp_eq_u32" | "s_sub_co_u32" | "s_cbranch_scc1" | "s_branch" => true,
            _ if is_label(l.split("//").next().unwrap_or("")) => true,
            _ => false,
        };
        if !ok {
            out.push((i, format!("line {}: `{}` is not a no-effect power-ramp instruction", i + 1, l.trim())));
        }
    }
    // the stagger's SGPRs: none used by untagged code, and below the descriptor's next_free_sgpr
    for s in stagger_sgprs.iter().copied().collect::<std::collections::BTreeSet<u32>>() {
        if s >= nfs {
            out.push((0, format!("power ramp: s{s} beyond .amdhsa_next_free_sgpr {nfs}")));
        }
        let pat = format!("s{s}");
        if let Some(j) = (0..lines.len()).find(|&j| !lines[j].trim_end().ends_with("// pramp") && operands(lines[j]).iter().any(|o| o == &pat)) {
            out.push((j, format!("power ramp: the stagger's s{s} is also used by the kernel (line {})", j + 1)));
        }
    }
    // SCC: after the last tagged SCC writer, the next untagged SCC reader must come after an untagged SCC writer
    if let Some(&last) = tagged.iter().rev().find(|&&i| matches!(mnem(lines[i]), "s_cmp_eq_u32" | "s_sub_co_u32" | "s_bfe_u32" | "s_mul_i32")) {
        for l in &lines[last + 1..] {
            if l.trim_end().ends_with("// pramp") {
                continue;
            }
            let mn = mnem(l);
            let reads_scc = mn.starts_with("s_cbranch_scc") || mn.starts_with("s_cselect") || mn.starts_with("s_addc") || mn.starts_with("s_subb") || mn.starts_with("s_add_co_ci") || mn.starts_with("s_sub_co_ci") || mn.starts_with("s_cmov");
            let writes_scc = mn.starts_with("s_cmp") || mn.starts_with("s_add") || mn.starts_with("s_sub") || mn.starts_with("s_and") || mn.starts_with("s_or") || mn.starts_with("s_xor") || mn.starts_with("s_lshl") || mn.starts_with("s_lshr") || mn.starts_with("s_ashr") || mn.starts_with("s_bfe") || mn.starts_with("s_min") || mn.starts_with("s_max") || mn.starts_with("s_not") || mn.starts_with("s_bitcmp");
            if reads_scc {
                out.push((0, format!("power ramp: the stagger's SCC may reach `{}`", l.trim())));
                break;
            }
            if writes_scc || is_label(l) || mn.starts_with("s_branch") || mn == "s_endpgm" {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel() -> String {
        [
            "    .text",
            "    .type k,@function",
            "k:",
            "    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1",
            "BB0:",
            "    v_and_b32_e32 v1, 0x3ff, v0",
            "    v_wmma_scale_f32_32x16x128_f4 v[32:47], v[0:15], v[16:23], v[32:47], v24, v25 matrix_a_reuse",
            "    v_wmma_scale_f32_32x16x128_f4 v[48:63], v[0:15], v[64:71], v[48:63], v24, v25",
            "BB1:",
            "    v_wmma_scale_f32_32x16x128_f4 v[48:63], v[0:15], v[64:71], v[48:63], v24, v25",
            "    s_cbranch_scc1 BB1",
            "    s_endpgm",
            "    .amdhsa_next_free_sgpr 40",
        ]
        .join("\n")
            + "\n"
    }

    #[test]
    fn a_full_spec_is_placed_and_checks_clean() {
        let sp = Spec::parse("pre=3,kind=vmov,up=1x2,down=2,stagger=2").unwrap();
        let out = apply(&kernel(), &sp).unwrap();
        assert!(check(&out).is_empty(), "{:?}\n{out}", check(&out));
        // v1 is written before it is read at the entry: the dead-VGPR filler
        assert!(out.contains("v_mov_b32_e32 v1, 0 // pramp"), "{out}");
        assert_eq!(out.matches("v_nop // pramp").count(), 2 + 2, "{out}");
        // the loop's WMMA is not touched; the first WMMA lost its reuse bit (a VALU follows it)
        assert!(!out.contains("matrix_a_reuse"), "{out}");
        assert!(out.contains(".amdhsa_next_free_sgpr 41"), "{out}");
        assert!(out.contains("s_bfe_u32 s40, ttmp8, 0x50019 // pramp"), "{out}");
    }

    #[test]
    fn the_checker_rejects_live_state() {
        // a `v_mov` into a register read later
        let bad = kernel().replace("BB0:\n", "BB0:\n    v_mov_b32_e32 v24, 0 // pramp\n");
        assert_eq!(check(&bad).len(), 1, "{:?}", check(&bad));
        // an arbitrary instruction tagged as ramp
        let bad2 = kernel().replace("BB0:\n", "BB0:\n    s_mov_b32 s2, 0 // pramp\n");
        assert!(!check(&bad2).is_empty());
        // a stagger SGPR the kernel uses
        let bad3 = kernel().replace("BB0:\n", "    s_sleep 1 // pramp\n    s_bfe_u32 s5, ttmp8, 0x50019 // pramp\nBB0:\n    s_mov_b32 s6, s5\n");
        assert!(!check(&bad3).is_empty());
    }

    #[test]
    fn an_empty_spec_changes_nothing() {
        assert_eq!(apply(&kernel(), &Spec::default()).unwrap(), kernel());
    }
}
