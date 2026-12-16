//! In-process gfx1250 instruction encoder (docs/gfx1250-plan.md G1): the gfx1250 emitter's assembly text -> instruction bytes. Formats are
//! the gfx12 encodings of the public LLVM AMDGPU backend; opcodes come from `tables` (generated from the pinned llvm-mc). Every encoding is
//! checked byte for byte against that llvm-mc (crates/amdgpu-kernels/tests/gfx1250_encoder.rs).

use super::tables::OPS;

#[derive(Debug, Clone, PartialEq)]
enum Op {
    /// first register, count
    S(u32, u32),
    V(u32, u32),
    /// a special scalar operand by its 8-bit encoding (vcc_lo 106, ttmp 108.., null 124, m0 125, exec_lo 126)
    Special(u32),
    Imm(i64),
    Label(String),
}

struct Inst {
    mn: String,
    ops: Vec<(Op, bool)>, // (operand, negated)
    mods: Vec<(String, String)>,
}

fn parse_reg(t: &str) -> Option<Op> {
    let t = t.trim();
    let named = |n: &str| -> Option<u32> {
        Some(match n {
            "vcc_lo" | "vcc" => 106,
            "vcc_hi" => 107,
            "null" => 124,
            "m0" => 125,
            "exec_lo" | "exec" => 126,
            "exec_hi" => 127,
            // the DPP source markers of the VOP word (encode_dpp): DPP16, DPP8, DPP8 with fetch-inactive
            "__dpp16" => 0xFA,
            "__dpp8" => 0xE9,
            "__dpp8fi" => 0xEA,
            _ => {
                let k = n.strip_prefix("ttmp")?.parse::<u32>().ok()?;
                if k > 15 {
                    return None;
                }
                108 + k
            }
        })
    };
    if let Some(n) = named(t) {
        return Some(Op::Special(n));
    }
    let (kind, rest) = (t.chars().next()?, &t[1..]);
    if kind != 's' && kind != 'v' {
        return None;
    }
    let (a, n) = if let Some(r) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let (lo, hi) = r.split_once(':')?;
        let (lo, hi) = (lo.parse::<u32>().ok()?, hi.parse::<u32>().ok()?);
        (lo, hi.checked_sub(lo)? + 1)
    } else {
        (rest.parse::<u32>().ok()?, 1)
    };
    Some(if kind == 's' { Op::S(a, n) } else { Op::V(a, n) })
}

fn parse_num(t: &str) -> Option<i64> {
    let t = t.trim();
    let (neg, b) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t),
    };
    if let Some(h) = b.strip_prefix("0x") {
        let v = i64::from_str_radix(h, 16).ok()?;
        return Some(if neg { -v } else { v });
    }
    if let Ok(v) = b.parse::<i64>() {
        return Some(if neg { -v } else { v });
    }
    // a float operand: its f32 bit pattern
    let f = b.parse::<f32>().ok()?;
    Some((if neg { -f } else { f }).to_bits() as i64)
}

fn parse_inst(line: &str) -> Result<Inst, String> {
    let line = line.split("//").next().unwrap_or("").split(';').next().unwrap_or("").trim();
    let (mn, rest) = match line.find(char::is_whitespace) {
        Some(i) => (&line[..i], line[i..].trim()),
        None => (line, ""),
    };
    let mut ops = Vec::new();
    let mut mods = Vec::new();
    // operands are comma separated; trailing modifiers (`off`, `offset:N`, `th:X`, `scope:Y`, `nv`) are blank separated after the last one
    // (commas inside a bracketed modifier value - `op_sel:[0,0,1]` - do not separate operands)
    let mut parts: Vec<String> = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in rest.chars() {
        match ch {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ => {}
        }
        if ch == ',' && depth == 0 {
            parts.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    parts.push(cur.trim().to_string());
    parts.retain(|s| !s.is_empty());
    if let Some(last) = parts.pop() {
        let mut toks = last.split_whitespace().peekable();
        // (an instruction without operands may start with a modifier: `global_wb scope:SCOPE_DEV`)
        if let Some(first) = toks.peek().copied() {
            if !(first.contains(':') && parse_reg(first).is_none()) {
                parts.push(first.to_string());
                toks.next();
            }
        }
        for m in toks {
            let (k, v) = m.split_once(':').unwrap_or((m, ""));
            mods.push((k.to_string(), v.to_string()));
        }
    }
    for p in parts {
        if p == "off" {
            ops.push((Op::Special(124), false));
            continue;
        }
        let (neg, body) = match p.strip_prefix('-') {
            Some(b) if parse_reg(b).is_some() => (true, b),
            _ => (false, p.as_str()),
        };
        let o = if let Some(r) = parse_reg(body) {
            r
        } else if let Some(n) = parse_num(body) {
            Op::Imm(n)
        } else if body.starts_with("BB") || body.starts_with(".L") {
            Op::Label(body.to_string())
        } else {
            return Err(format!("`{line}`: operand `{p}`"));
        };
        ops.push((o, neg));
    }
    Ok(Inst { mn: mn.to_string(), ops, mods })
}

fn lookup(mn: &str) -> Option<(&'static str, u32)> {
    OPS.iter().find(|(m, _, _)| *m == mn).map(|(_, f, o)| (*f, *o as u32))
}

fn d32(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

/// The 32-bit inline constants (integers -16..64 and the float constants by their bit pattern).
fn inline32(v: i64) -> Option<u32> {
    if (0..=64).contains(&v) {
        return Some(128 + v as u32);
    }
    if (-16..=-1).contains(&v) {
        return Some((192 - v) as u32);
    }
    let bits = v as u32;
    Some(match bits {
        0x3f00_0000 => 240,
        0xbf00_0000 => 241,
        0x3f80_0000 => 242,
        0xbf80_0000 => 243,
        0x4000_0000 => 244,
        0xc000_0000 => 245,
        0x4080_0000 => 246,
        0xc080_0000 => 247,
        0x3e22_f983 => 248,
        _ => return None,
    })
}

/// A source operand: (9-bit VOP encoding, the literal dword it needs).
fn src9(o: &Op) -> Result<(u32, Option<u32>), String> {
    Ok(match o {
        Op::V(r, _) => (256 + r, None),
        Op::S(r, _) => (*r, None),
        Op::Special(c) => (*c, None),
        Op::Imm(v) => match inline32(*v) {
            Some(c) => (c, None),
            None => (255, Some(*v as u32)),
        },
        Op::Label(l) => return Err(format!("label {l} as a source")),
    })
}

fn sdst(o: &Op) -> Result<u32, String> {
    match o {
        Op::S(r, _) => Ok(*r),
        Op::Special(c) => Ok(*c),
        x => Err(format!("{x:?} is not a scalar destination")),
    }
}

fn vreg(o: &Op) -> Result<u32, String> {
    match o {
        Op::V(r, _) => Ok(*r),
        x => Err(format!("{x:?} is not a VGPR")),
    }
}

fn op_at<'a>(i: &'a Inst, k: usize) -> Result<&'a Op, String> {
    i.ops.get(k).map(|x| &x.0).ok_or_else(|| format!("{}: operand {k} missing", i.mn))
}

fn modv<'a>(i: &'a Inst, k: &str) -> Option<&'a str> {
    i.mods.iter().find(|(m, _)| m == k).map(|(_, v)| v.as_str())
}

/// A DPP instruction (`<op>_dpp` / `<op>_e64_dpp`): the base VOP1 / VOP2 / VOP3 encoding with the source-0 field set to the DPP marker
/// (0xFA DPP16, 0xE9 DPP8, 0xEA DPP8 + fi), followed by the DPP word. DPP16 word: src0 VGPR [7:0], dpp_ctrl [16:8] (quad_perm
/// p0 | p1 << 2 | p2 << 4 | p3 << 6; row_shl 0x100 + n, row_shr 0x110 + n, row_ror 0x120 + n, row_mirror 0x140, row_half_mirror 0x141,
/// row_share 0x150 + n, row_xmask 0x160 + n), fi [18], bound_ctrl [19], src0 neg / abs [20] / [21], src1 neg / abs [22] / [23] (VOP1 / VOP2;
/// VOP3 keeps its own modifier fields), bank_mask [27:24], row_mask [31:28]. DPP8 word: src0 VGPR [7:0], 8 lane selectors x 3 bits [31:8].
/// Checked byte for byte against llvm-mc (tools/mi450/dpp_samples.txt, crates/amdgpu-kernels/tests/gfx1250_encoder.rs).
fn encode_dpp(t: &str, pc: usize, label: &dyn Fn(&str) -> Option<usize>) -> Result<Vec<u8>, String> {
    let line = t.split("//").next().unwrap_or("").split(';').next().unwrap_or("").trim();
    let (mn, rest) = line.split_once(char::is_whitespace).ok_or_else(|| format!("`{t}`: operands"))?;
    let base = mn.strip_suffix("_dpp").unwrap();
    let vop3 = base.ends_with("_e64");
    // operands (comma separated, bracket aware) and the trailing DPP modifiers
    let mut parts: Vec<String> = Vec::new();
    let (mut depth, mut cur) = (0i32, String::new());
    for ch in rest.chars() {
        match ch {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ => {}
        }
        if ch == ',' && depth == 0 {
            parts.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    parts.push(cur.trim().to_string());
    let last = parts.pop().unwrap_or_default();
    let mut toks = last.split_whitespace();
    parts.push(toks.next().unwrap_or("").to_string());
    let mods: Vec<(String, String)> = toks.map(|m| m.split_once(':').map(|(k, v)| (k.to_string(), v.to_string())).unwrap_or((m.to_string(), String::new()))).collect();
    let modv = |k: &str| mods.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str());
    let num = |v: &str| -> Result<u32, String> { parse_num(v).map(|x| x as u32).ok_or_else(|| format!("`{t}`: `{v}`")) };
    let list = |v: &str| -> Result<Vec<u32>, String> { v.trim_start_matches('[').trim_end_matches(']').split(',').map(|x| num(x.trim())).collect() };
    // source modifiers of the VOP1 / VOP2 form go into the DPP word
    let (mut neg, mut abs) = ([false; 2], [false; 2]);
    if parts.len() < 2 {
        return Err(format!("`{t}`: a DPP instruction needs a source"));
    }
    for k in 0..2.min(parts.len() - 1) {
        let mut s = parts[k + 1].clone();
        if !vop3 {
            if let Some(x) = s.strip_prefix('-') {
                neg[k] = true;
                s = x.to_string();
            }
            if let Some(x) = s.strip_prefix('|').and_then(|x| x.strip_suffix('|')) {
                abs[k] = true;
                s = x.to_string();
            }
        }
        parts[k + 1] = s;
    }
    let src0_txt = parts[1].trim_start_matches('-').to_string();
    let src0 = match parse_reg(&src0_txt) {
        Some(Op::V(r, 1)) if r < 256 => r,
        _ => return Err(format!("`{t}`: the DPP source 0 must be a VGPR v0..v255 (the window MSBs extend it)")),
    };
    let fi = modv("fi").map_or(Ok(0), num)? & 1;
    let (marker, word) = if let Some(sel) = modv("dpp8") {
        let s = list(sel)?;
        if s.len() != 8 || s.iter().any(|x| *x > 7) {
            return Err(format!("`{t}`: dpp8 needs 8 lane selectors 0..7"));
        }
        let w = s.iter().enumerate().fold(src0, |w, (k, x)| w | x << (8 + 3 * k));
        (if fi != 0 { "__dpp8fi" } else { "__dpp8" }, w)
    } else {
        let ctrl = if let Some(q) = modv("quad_perm") {
            let q = list(q)?;
            if q.len() != 4 || q.iter().any(|x| *x > 3) {
                return Err(format!("`{t}`: quad_perm needs 4 selectors 0..3"));
            }
            q[0] | q[1] << 2 | q[2] << 4 | q[3] << 6
        } else if modv("row_mirror").is_some() {
            0x140
        } else if modv("row_half_mirror").is_some() {
            0x141
        } else {
            let (key, base_ctrl) = [("row_shl", 0x100u32), ("row_shr", 0x110), ("row_ror", 0x120), ("row_share", 0x150), ("row_xmask", 0x160)]
                .into_iter()
                .find(|(k, _)| modv(k).is_some())
                .ok_or_else(|| format!("`{t}`: no DPP control"))?;
            let n = num(modv(key).unwrap())?;
            let lo = if matches!(key, "row_shl" | "row_shr" | "row_ror") { 1 } else { 0 };
            if n < lo || n > 15 {
                return Err(format!("`{t}`: {key}:{n} out of range"));
            }
            base_ctrl + n
        };
        let rm = modv("row_mask").map_or(Ok(0xf), num)? & 0xf;
        let bm = modv("bank_mask").map_or(Ok(0xf), num)? & 0xf;
        let bc = modv("bound_ctrl").map_or(Ok(0), num)? & 1;
        let w = src0 | ctrl << 8 | fi << 18 | bc << 19 | (neg[0] as u32) << 20 | (abs[0] as u32) << 21 | (neg[1] as u32) << 22 | (abs[1] as u32) << 23 | bm << 24 | rm << 28;
        ("__dpp16", w)
    };
    // the base instruction with source 0 replaced by the marker (a VOP3 keeps a negation on it)
    let neg0 = if vop3 && parts[1].starts_with('-') { "-" } else { "" };
    parts[1] = format!("{neg0}{marker}");
    let body = format!("{base} {}", parts.join(", "));
    let mut out = encode_line(&body, pc, label)?;
    // a VOP3 DPP form leaves its unused source fields 0 (the plain VOP3 holds the inline constant 0 = 128 there)
    if vop3 && out.len() == 8 {
        let mut w1 = u32::from_le_bytes([out[4], out[5], out[6], out[7]]);
        for k in (parts.len() - 1)..3 {
            w1 &= !(0x1ff << (9 * k));
        }
        out[4..8].copy_from_slice(&d32(w1));
    }
    out.extend_from_slice(&d32(word));
    Ok(out)
}

/// The VOPD opcode of a dual component (gfx1250 X set; the Y set adds the integer forms), public LLVM VOPDInstructions.td, numbers
/// checked against llvm-mc (tools/mi450/vopd_ops.txt).
fn vopd_op(m: &str, y: bool) -> Option<u32> {
    Some(match m {
        "v_dual_fmac_f32" => 0,
        "v_dual_mul_f32" => 3,
        "v_dual_add_f32" => 4,
        "v_dual_sub_f32" => 5,
        "v_dual_subrev_f32" => 6,
        "v_dual_mul_dx9_zero_f32" => 7,
        "v_dual_mov_b32" => 8,
        "v_dual_cndmask_b32" => 9,
        "v_dual_max_num_f32" => 10,
        "v_dual_min_num_f32" => 11,
        "v_dual_add_nc_u32" if y => 16,
        "v_dual_lshlrev_b32" if y => 17,
        "v_dual_sub_nc_u32" if y => 20,
        "v_dual_lshrrev_b32" if y => 21,
        "v_dual_ashrrev_i32" if y => 22,
        "v_dual_max_i32" if y => 23,
        "v_dual_min_i32" if y => 24,
        _ => return None,
    })
}

/// A VOPD dual-issue pair `v_dual_<x> vdx, src0x[, vsrc1x] :: v_dual_<y> vdy, src0y[, vsrc1y]` (VOPD, 64-bit): word 0 = src0X [8:0],
/// vsrc1X [16:9], opY [21:17], opX [25:22], 0b110010 [31:26]; word 1 = src0Y [8:0], vsrc1Y [16:9], vdstY >> 1 [23:17], vdstX [31:24]. The
/// destinations differ in parity, the vsrc1 are VGPRs, no literal (not formed by the compiler). Checked against llvm-mc
/// (tools/mi450/vopd_samples.txt).
fn encode_vopd(t: &str) -> Result<Vec<u8>, String> {
    let line = t.split("//").next().unwrap_or("").split(';').next().unwrap_or("").trim();
    let (xs, ys) = line.split_once(" :: ").ok_or_else(|| format!("`{t}`: VOPD"))?;
    let comp = |s: &str, y: bool| -> Result<(u32, u32, u32, u32), String> {
        let i = parse_inst(s)?;
        let op = vopd_op(&i.mn, y).ok_or_else(|| format!("`{t}`: `{}` is not a VOPD {} component", i.mn, if y { "Y" } else { "X" }))?;
        let d = vreg(op_at(&i, 0)?)?;
        let (s0, lit) = src9(op_at(&i, 1)?)?;
        if lit.is_some() || i.ops.iter().any(|o| o.1) {
            return Err(format!("`{t}`: a literal / negated operand in a VOPD component"));
        }
        let s1 = if i.mn == "v_dual_mov_b32" { 0 } else { vreg(op_at(&i, 2)?)? };
        Ok((op, d, s0, s1))
    };
    let (opx, dx, s0x, s1x) = comp(xs, false)?;
    let (opy, dy, s0y, s1y) = comp(ys, true)?;
    if (dx & 1) == (dy & 1) {
        return Err(format!("`{t}`: the VOPD destinations must differ in parity"));
    }
    let mut out = d32(0xC800_0000 | opx << 22 | opy << 17 | (s1x & 0xff) << 9 | s0x).to_vec();
    out.extend_from_slice(&d32(dx << 24 | (dy >> 1) << 17 | (s1y & 0xff) << 9 | s0y));
    Ok(out)
}

/// Encodes one instruction at byte offset `pc` (`label` resolves branch targets to byte offsets).
pub fn encode_line(line: &str, pc: usize, label: &dyn Fn(&str) -> Option<usize>) -> Result<Vec<u8>, String> {
    let t = line.trim();
    if let Some(words) = t.strip_prefix(".long") {
        let mut v = Vec::new();
        for w in words.split("//").next().unwrap_or("").split(',') {
            let n = parse_num(w).ok_or_else(|| format!("`{t}`: word `{w}`"))?;
            v.extend_from_slice(&d32(n as u32));
        }
        return Ok(v);
    }
    // s_setreg_imm32_b32 hwreg(NAME, offset, size), imm (SOPK with a literal); only the registers the emitter writes
    if let Some(rest) = t.strip_prefix("s_setreg_imm32_b32") {
        let (h, imm) = rest.trim().rsplit_once(',').ok_or_else(|| format!("`{t}`"))?;
        let h = h.trim().strip_prefix("hwreg(").and_then(|x| x.strip_suffix(')')).ok_or_else(|| format!("`{t}`: hwreg"))?;
        let f: Vec<&str> = h.split(',').map(|x| x.trim()).collect();
        let id = match f.first() {
            Some(&"HW_REG_WAVE_MODE") => 1u32,
            Some(&"HW_REG_WAVE_SCHED_MODE") => 26u32,
            Some(n) if n.parse::<u32>().is_ok() => n.parse::<u32>().unwrap(),   // a numeric register id (`hwreg(1, 24, 1)`)
            x => return Err(format!("`{t}`: hardware register {x:?}")),
        };
        let off = f.get(1).and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
        let size = f.get(2).and_then(|x| x.parse::<u32>().ok()).unwrap_or(32);
        let simm = id | off << 6 | (size - 1) << 11;
        let (_, op) = lookup("s_setreg_imm32_b32").ok_or("s_setreg_imm32_b32 not in the tables")?;
        let mut v = d32(0xB000_0000 | op << 23 | simm).to_vec();
        v.extend_from_slice(&d32(parse_num(imm).ok_or_else(|| format!("`{t}`: value"))? as u32));
        return Ok(v);
    }
    // s_getreg_b32 sdst, hwreg(<id or MODE / SCHED_MODE name>, offset, size) (SOPK); other names take the generic path
    if let Some(rest) = t.strip_prefix("s_getreg_b32") {
        if let Some((d, h)) = rest.trim().split_once(',') {
            let h = h.trim();
            if let Some(inner) = h.strip_prefix("hwreg(").and_then(|x| x.strip_suffix(')')) {
                let f: Vec<&str> = inner.split(',').map(|x| x.trim()).collect();
                let named = |x: &str| match x {
                    "HW_REG_WAVE_MODE" => Some(1u32),
                    "HW_REG_WAVE_SCHED_MODE" => Some(26u32),
                    _ => x.parse::<u32>().ok(),
                };
                if let Some(id) = f.first().and_then(|x| named(x)) {
                    let off = f.get(1).and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
                    let size = f.get(2).and_then(|x| x.parse::<u32>().ok()).unwrap_or(32);
                    if id > 63 || off > 31 || size == 0 || size > 32 {
                        return Err(format!("`{t}`: hwreg fields"));
                    }
                    let sd = d.trim().strip_prefix('s').and_then(|x| x.parse::<u32>().ok()).ok_or_else(|| format!("`{t}`: destination"))?;
                    let simm = id | off << 6 | (size - 1) << 11;
                    let (_, op) = lookup("s_getreg_b32").ok_or("s_getreg_b32 not in the tables")?;
                    return Ok(d32(0xB000_0000 | op << 23 | sd << 16 | simm).to_vec());
                }
            }
        }
    }
    if t.split_whitespace().next().map_or(false, |m| m.ends_with("_dpp")) {
        return encode_dpp(t, pc, label);
    }
    if t.contains(" :: ") {
        return encode_vopd(t);
    }
    let i = parse_inst(t)?;
    let base = i.mn.strip_suffix("_e32").or_else(|| i.mn.strip_suffix("_e64")).unwrap_or(&i.mn);
    let mut e64 = i.mn.ends_with("_e64");
    let (fmt, op) = lookup(base).ok_or_else(|| format!("`{t}`: mnemonic not in the gfx1250 encoder tables"))?;
    // no explicit suffix: the e32 form when the operands allow it (VOP2 / VOPC: the second source a VGPR, no negation), else VOP3
    if !e64 && !i.mn.ends_with("_e32") && matches!(fmt, "VOP2" | "VOPC") {
        let srcs: Vec<&(Op, bool)> = i.ops.iter().filter(|o| o.0 != Op::Special(106)).collect();
        let k = if fmt == "VOP2" { 2 } else { 1 };
        e64 = srcs.iter().any(|o| o.1) || !matches!(srcs.get(k).map(|o| &o.0), Some(Op::V(..)));
    }
    let mut out = Vec::new();
    match fmt {
        "SOP1" => {
            // one operand: a source (s_setpc_b64 ..), except the destination-only forms (s_get_pc_i64: SDST, SSRC0 = 0; llvm-mc)
            let dst_only = matches!(base, "s_get_pc_i64" | "s_getpc_b64" | "s_get_shader_cycles_u64");
            let (d, s0, lit) = if i.ops.len() == 1 && dst_only {
                (sdst(op_at(&i, 0)?)?, 0, None)
            } else if i.ops.len() == 1 {
                let (s0, lit) = src9(op_at(&i, 0)?)?;
                (0, s0, lit)
            } else {
                let (s0, lit) = src9(op_at(&i, 1)?)?;
                (sdst(op_at(&i, 0)?)?, s0, lit)
            };
            out.extend_from_slice(&d32(0xBE80_0000 | d << 16 | op << 8 | (s0 & 0xff)));
            if let Some(l) = lit {
                out.extend_from_slice(&d32(l));
            }
        }
        "SOP2" => {
            let d = sdst(op_at(&i, 0)?)?;
            let (s0, l0) = src9(op_at(&i, 1)?)?;
            let (s1, l1) = src9(op_at(&i, 2)?)?;
            out.extend_from_slice(&d32(0x8000_0000 | op << 23 | d << 16 | (s1 & 0xff) << 8 | (s0 & 0xff)));
            if let Some(l) = l0.or(l1) {
                out.extend_from_slice(&d32(l));
            }
        }
        "SOPC" => {
            let (s0, l0) = src9(op_at(&i, 0)?)?;
            let (s1, l1) = src9(op_at(&i, 1)?)?;
            out.extend_from_slice(&d32(0xBF00_0000 | op << 16 | (s1 & 0xff) << 8 | (s0 & 0xff)));
            if let Some(l) = l0.or(l1) {
                out.extend_from_slice(&d32(l));
            }
        }
        "SOPP" => {
            let simm = match i.ops.first().map(|x| &x.0) {
                None => 0,
                Some(Op::Imm(v)) => {
                    // a split-counter wait beyond its counter's width can never block (the counter cannot exceed its maximum): rejected
                    if let Some(mx) = wait_counter_max(base) {
                        if *v < 0 || *v > mx as i64 {
                            return Err(format!("`{t}`: {v} exceeds the counter's maximum {mx} (a wait that never blocks)"));
                        }
                    }
                    (*v as u32) & 0xffff
                }
                Some(Op::Label(l)) => {
                    let tgt = label(l).ok_or_else(|| format!("`{t}`: unknown label {l}"))?;
                    let diff = tgt as i64 - (pc as i64 + 4);
                    if diff % 4 != 0 {
                        return Err(format!("`{t}`: misaligned branch target {l} (byte delta {diff})"));
                    }
                    let d = diff / 4;
                    let d16 = i16::try_from(d).map_err(|_| format!("`{t}`: branch displacement {d} dwords to {l} overflows i16"))?;
                    (d16 as u16) as u32
                }
                Some(x) => return Err(format!("`{t}`: {x:?}")),
            };
            out.extend_from_slice(&d32(0xBF80_0000 | op << 16 | simm));
        }
        // the prefetch form: SBASE pair, offset, SOFFSET (an SGPR or null), count (in the SDATA field) (llvm-mc:
        // `s_prefetch_inst s[36:37], 0x100, s38, 3` = f40480d2 4c000100)
        "SMEM" if base.starts_with("s_prefetch") => {
            let b = match op_at(&i, 0)? {
                Op::S(r, 2) => *r,
                x => return Err(format!("`{t}`: base {x:?}")),
            };
            let off = match op_at(&i, 1)? {
                Op::Imm(v) => *v,
                x => return Err(format!("`{t}`: offset {x:?}")),
            };
            let so = match op_at(&i, 2)? {
                Op::S(r, 1) => *r,
                Op::Special(124) => 0x7C,
                x => return Err(format!("`{t}`: soffset {x:?}")),
            };
            let cnt = match op_at(&i, 3)? {
                Op::Imm(v) => *v as u32 & 0x7f,
                x => return Err(format!("`{t}`: count {x:?}")),
            };
            out.extend_from_slice(&d32(0xF400_0000 | op << 13 | cnt << 6 | (b >> 1)));
            out.extend_from_slice(&d32(so << 25 | (off as u32 & 0x00ff_ffff)));
        }
        "SMEM" => {
            let d = sdst(op_at(&i, 0)?)?;
            let b = match op_at(&i, 1)? {
                Op::S(r, 2) | Op::S(r, 4) => *r,
                x => return Err(format!("`{t}`: base {x:?}")),
            };
            let off_mod = modv(&i, "offset").map(|v| parse_num(v).ok_or_else(|| format!("`{t}`: offset"))).transpose()?;
            let (so, off) = match op_at(&i, 2)? {
                Op::Imm(v) if off_mod.is_none() => (0x7Cu32, *v),
                Op::S(r, 1) => (*r, off_mod.unwrap_or(0)),
                Op::Special(124) => (0x7Cu32, off_mod.unwrap_or(0)),
                x => return Err(format!("`{t}`: offset/soffset {x:?}")),
            };
            out.extend_from_slice(&d32(0xF400_0000 | op << 13 | d << 6 | (b >> 1)));
            out.extend_from_slice(&d32(so << 25 | (off as u32 & 0x00ff_ffff)));
        }
        "VOP1" if !e64 => {
            if base == "v_nop" {
                out.extend_from_slice(&d32(0x7E00_0000));
            } else {
                let d = match op_at(&i, 0)? {
                    Op::V(r, _) => *r,
                    Op::S(r, _) => *r, // v_readfirstlane_b32 sD
                    x => return Err(format!("`{t}`: {x:?}")),
                };
                let (s0, lit) = src9(op_at(&i, 1)?)?;
                out.extend_from_slice(&d32(0x7E00_0000 | d << 17 | op << 9 | s0));
                if let Some(l) = lit {
                    out.extend_from_slice(&d32(l));
                }
            }
        }
        "VOP2" if !e64 => {
            // carry forms: vD, vcc_lo, src0, vsrc1, vcc_lo; cndmask: vD, src0, vsrc1, vcc_lo
            let srcs: Vec<&Op> = i.ops.iter().map(|x| &x.0).filter(|o| **o != Op::Special(106)).collect();
            let d = vreg(srcs.first().ok_or("vdst")?)?;
            let (s0, lit) = src9(srcs.get(1).ok_or("src0")?)?;
            let s1 = vreg(srcs.get(2).ok_or("vsrc1")?)?;
            if i.ops.iter().any(|x| x.1) {
                return Err(format!("`{t}`: a negated source needs the e64 form"));
            }
            out.extend_from_slice(&d32(op << 25 | d << 17 | s1 << 9 | s0));
            if let Some(l) = lit {
                out.extend_from_slice(&d32(l));
            }
        }
        "VOPC" if !e64 => {
            // vcc_lo, src0, vsrc1 (v_cmpx: no destination operand, it writes EXEC)
            let k0 = if base.starts_with("v_cmpx") { 0 } else { 1 };
            let (s0, lit) = src9(op_at(&i, k0)?)?;
            let s1 = vreg(op_at(&i, k0 + 1)?)?;
            out.extend_from_slice(&d32(0x7C00_0000 | op << 17 | s1 << 9 | s0));
            if let Some(l) = lit {
                out.extend_from_slice(&d32(l));
            }
        }
        "VOP1" | "VOP2" | "VOPC" | "VOP3" => {
            // the VOP3 forms: VOP1 at 384 + op, VOP2 at 256 + op, VOPC at op; VOP3b (carry out / in) keeps the SGPR destination in [14:8]
            let op3 = match fmt {
                "VOP1" => 384 + op,
                "VOP2" => 256 + op,
                _ => op,
            };
            let vop3b = matches!(base, "v_add_co_u32" | "v_sub_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32");
            let (dst, srcs): (u32, Vec<(Op, bool)>) = if fmt == "VOPC" {
                (sdst(op_at(&i, 0)?)?, i.ops[1..].to_vec())
            } else if vop3b {
                // vD, sdst, srcs...
                (vreg(op_at(&i, 0)?)?, i.ops[2..].to_vec())
            } else {
                (match op_at(&i, 0)? {
                    Op::V(r, _) => *r,
                    Op::S(r, _) => *r,
                    x => return Err(format!("`{t}`: {x:?}")),
                }, i.ops[1..].to_vec())
            };
            let sd = if vop3b { sdst(op_at(&i, 1)?)? } else { 0 };
            // (an unused source field holds the inline constant 0)
            let mut enc = [128u32; 3];
            let mut neg = 0u32;
            let mut lit = None;
            for (k, (o, n)) in srcs.iter().enumerate().take(3) {
                let (c, l) = src9(o)?;
                enc[k] = c;
                if l.is_some() {
                    if lit.is_some() && lit != l {
                        return Err(format!("`{t}`: two different literals"));
                    }
                    lit = l;
                }
                if *n {
                    neg |= 1 << k;
                }
            }
            let clamp = i.mods.iter().any(|(m, _)| m == "clamp") as u32;
            // op_sel:[s0, s1(, s2), dst]: the sources' bits at [11 + k], the destination's (the last element) at [14]
            let mut opsel = 0u32;
            if let Some(v) = modv(&i, "scale_sel") {
                let s = parse_num(v).ok_or_else(|| format!("`{t}`: scale_sel:{v}"))? as u32;
                opsel |= (s & 7) << 11;
            }
            if let Some(v) = modv(&i, "op_sel") {
                let f: Vec<u32> = v.trim_start_matches('[').trim_end_matches(']').split(',').map(|x| x.trim().parse::<u32>().unwrap_or(0)).collect();
                if base.starts_with("v_permlane") {
                    // the lane permutes: op_sel:[fetch_invalid, bound_ctrl] at [11], [12] (no destination element)
                    for (k, b) in f.iter().enumerate().take(2) {
                        opsel |= (b & 1) << (11 + k);
                    }
                } else if let Some((last, src)) = f.split_last() {
                    for (k, b) in src.iter().enumerate().take(3) {
                        opsel |= (b & 1) << (11 + k);
                    }
                    opsel |= (last & 1) << 14;
                }
            }
            out.extend_from_slice(&d32(0xD400_0000 | op3 << 16 | clamp << 15 | opsel | sd << 8 | dst));
            out.extend_from_slice(&d32(neg << 29 | enc[2] << 18 | enc[1] << 9 | enc[0]));
            if let Some(l) = lit {
                out.extend_from_slice(&d32(l));
            }
        }
        "VGLOBAL" => {
            // loads: vD, vaddr, saddr|off; stores: vaddr, vdata, saddr|off; prefetch: vaddr, saddr|off
            // the cache maintenance (no operands; scope only) and the atomics (with return: vdst, vaddr, vdata, saddr; without: vaddr,
            // vdata, saddr; th:TH_ATOMIC_RETURN = TH 1) - llvm-mc: `global_atomic_add_u32 v5, v[2:3], v4, off th:TH_ATOMIC_RETURN` =
            // ee0d407c 02100005 00000002, `global_wb scope:SCOPE_DEV` = ee0b007c 00080000 00000000
            const SC0: [&str; 4] = ["", "SCOPE_SE", "SCOPE_DEV", "SCOPE_SYS"];
            let scope0 = modv(&i, "scope").map(|v| SC0.iter().position(|x| *x == v).unwrap_or(0) as u32).unwrap_or(0);
            if base == "global_wb" || base == "global_inv" {
                out.extend_from_slice(&d32(0xEE00_0000 | op << 14 | 0x7C));
                out.extend_from_slice(&d32(scope0 << 18));
                out.extend_from_slice(&d32(0));
                return Ok(out);
            }
            if base.starts_with("global_atomic") {
                let ret = modv(&i, "th") == Some("TH_ATOMIC_RETURN");
                let (dst, addr, data, saddr) = if ret {
                    (vreg(op_at(&i, 0)?)?, op_at(&i, 1)?, vreg(op_at(&i, 2)?)?, op_at(&i, 3)?)
                } else {
                    (0, op_at(&i, 0)?, vreg(op_at(&i, 1)?)?, op_at(&i, 2)?)
                };
                let sa = match saddr {
                    Op::Special(124) => 0x7C,
                    Op::S(r, 2) => *r,
                    x => return Err(format!("`{t}`: saddr {x:?}")),
                };
                let off = modv(&i, "offset").map(|v| parse_num(v).ok_or(format!("`{t}`: offset"))).transpose()?.unwrap_or(0);
                out.extend_from_slice(&d32(0xEE00_0000 | op << 14 | sa));
                out.extend_from_slice(&d32(data << 23 | (ret as u32) << 20 | scope0 << 18 | dst));
                out.extend_from_slice(&d32(((off as u32) & 0x00ff_ffff) << 8 | vreg(addr)?));
                return Ok(out);
            }
            let store = base.starts_with("global_store");
            let (data, addr, saddr) = if base.starts_with("global_prefetch") {
                (0, op_at(&i, 0)?, op_at(&i, 1)?)
            } else if store {
                (vreg(op_at(&i, 1)?)?, op_at(&i, 0)?, op_at(&i, 2)?)
            } else {
                (vreg(op_at(&i, 0)?)?, op_at(&i, 1)?, op_at(&i, 2)?)
            };
            const SC: [&str; 4] = ["", "SCOPE_SE", "SCOPE_DEV", "SCOPE_SYS"];
            let scope = modv(&i, "scope").map(|v| SC.iter().position(|x| *x == v).unwrap_or(0) as u32).unwrap_or(0);
            let va = vreg(addr)?;
            let sa = match saddr {
                Op::Special(124) => 0x7C,
                Op::S(r, 2) => *r,
                x => return Err(format!("`{t}`: saddr {x:?}")),
            };
            let off = modv(&i, "offset").map(|v| parse_num(v).ok_or(format!("`{t}`: offset"))).transpose()?.unwrap_or(0);
            // the temporal hint (llvm-mc: `th:TH_LOAD_NT` / `th:TH_STORE_NT` = TH 1 at [20])
            let th = match modv(&i, "th") {
                None => 0,
                Some("TH_LOAD_NT") if !store => 1,
                Some("TH_STORE_NT") if store => 1,
                Some(x) => return Err(format!("`{t}`: th:{x}")),
            };
            out.extend_from_slice(&d32(0xEE00_0000 | op << 14 | sa));
            out.extend_from_slice(&d32(if store { data << 23 } else { data } | th << 20 | scope << 18));
            out.extend_from_slice(&d32(((off as u32) & 0x00ff_ffff) << 8 | va));
        }
        "VBUFFER" => {
            // vdata, vaddr|off, s[rsrc:+3], soffset|null [offen|idxen] [offset:N] [th:TH_ATOMIC_RETURN]; FORMAT = 1 (untyped)
            let data = vreg(op_at(&i, 0)?)?;
            let (va, has_va) = match op_at(&i, 1)? {
                Op::V(r, _) => (*r, true),
                Op::Special(124) => (0, false),
                x => return Err(format!("`{t}`: vaddr {x:?}")),
            };
            let rs = match op_at(&i, 2)? {
                Op::S(r, 4) => *r,
                x => return Err(format!("`{t}`: rsrc {x:?}")),
            };
            let so = match op_at(&i, 3)? {
                Op::S(r, 1) => *r,
                Op::Special(c) => *c,
                x => return Err(format!("`{t}`: soffset {x:?}")),
            };
            let offen = i.mods.iter().any(|(m, _)| m == "offen") as u32;
            let idxen = i.mods.iter().any(|(m, _)| m == "idxen") as u32;
            if has_va && offen + idxen == 0 {
                return Err(format!("`{t}`: a VGPR address needs offen / idxen"));
            }
            let store = base.starts_with("buffer_store");
            let th = match modv(&i, "th") {
                None => 0,
                Some("TH_ATOMIC_RETURN") => 1,
                Some("TH_LOAD_NT") if !store => 1,
                Some("TH_STORE_NT") if store => 1,
                Some(x) => return Err(format!("`{t}`: th:{x}")),
            };
            const SCB: [&str; 4] = ["", "SCOPE_SE", "SCOPE_DEV", "SCOPE_SYS"];
            let scope = modv(&i, "scope").map(|v| SCB.iter().position(|x| *x == v).map(|p| p as u32).ok_or(format!("`{t}`: scope:{v}"))).transpose()?.unwrap_or(0);
            let off = modv(&i, "offset").map(|v| parse_num(v).ok_or(format!("`{t}`: offset"))).transpose()?.unwrap_or(0);
            out.extend_from_slice(&d32(0xC400_0000 | op << 14 | so));
            out.extend_from_slice(&d32(idxen << 31 | offen << 30 | 1 << 23 | th << 20 | scope << 18 | rs << 9 | data));
            out.extend_from_slice(&d32(((off as u32) & 0x00ff_ffff) << 8 | va));
        }
        "VDS" => {
            // stores and the atomics without return: addr, data0; the atomics with return: vdst, addr, data0 (llvm-mc: `ds_add_f32 v1, v2` =
            // d8540000 00000201, `ds_add_rtn_f32 v3, v1, v2` = d9e40000 03000201)
            let atomic = base.starts_with("ds_add") || base.starts_with("ds_max") || base.starts_with("ds_min");
            // ds_permute / ds_bpermute: vdst, addr, data0 like an atomic with return (llvm-mc: `ds_bpermute_b32 v1, v2, v3` = dacc0000 01000302)
            let rtn = (atomic && base.contains("_rtn")) || base.starts_with("ds_permute") || base.starts_with("ds_bpermute");
            let store = base.starts_with("ds_store") || (atomic && !rtn);
            let (vdst, addr, data0) = if store {
                (0, vreg(op_at(&i, 0)?)?, vreg(op_at(&i, 1)?)?)
            } else if rtn {
                (vreg(op_at(&i, 0)?)?, vreg(op_at(&i, 1)?)?, vreg(op_at(&i, 2)?)?)
            } else {
                (vreg(op_at(&i, 0)?)?, vreg(op_at(&i, 1)?)?, 0)
            };
            let off = modv(&i, "offset").map(|v| parse_num(v).ok_or(format!("`{t}`: offset"))).transpose()?.unwrap_or(0) as u32;
            out.extend_from_slice(&d32(0xD800_0000 | op << 18 | (off & 0xffff)));
            out.extend_from_slice(&d32(vdst << 24 | data0 << 8 | addr));
        }
        "VIMAGE" => {
            // tensor ops: g0 (4 SGPRs), g1 (8)[, g2, g3]; DMASK = 1, DIM = 1, VADDR4 = NULL (the node assembler's spelling)
            let g = |k: usize| -> Result<u32, String> {
                match i.ops.get(k).map(|x| &x.0) {
                    None => Ok(0x7C),
                    Some(Op::S(r, _)) => Ok(*r),
                    Some(Op::Special(124)) => Ok(0x7C),
                    Some(x) => Err(format!("`{t}`: group {x:?}")),
                }
            };
            const TH: [&str; 8] = ["", "NT", "HT", "BYPASS", "NT_RT", "RT_NT", "NT_HT", "NT_HT"];
            const SC: [&str; 4] = ["", "SCOPE_SE", "SCOPE_DEV", "SCOPE_SYS"];
            let th = modv(&i, "th").map(|v| {
                let v = v.trim_start_matches("TH_LOAD_").trim_start_matches("TH_STORE_");
                TH.iter().position(|x| *x == v).unwrap_or(0) as u32
            });
            let scope = modv(&i, "scope").map(|v| SC.iter().position(|x| *x == v).unwrap_or(0) as u32);
            let nv = i.mods.iter().any(|(m, _)| m == "nv") as u32;
            out.extend_from_slice(&d32(0xD000_0000 | 1 << 22 | op << 14 | nv << 6 | 1));
            out.extend_from_slice(&d32(0x7C << 24 | th.unwrap_or(0) << 20 | scope.unwrap_or(0) << 18));
            out.extend_from_slice(&d32(g(0)? | g(1)? << 8 | g(2)? << 16 | g(3)? << 24));
        }
        "VOP3P" | "VOP3PX2" => {
            // standalone `v_wmma_ld_scale_paired_b32` (op 0x35) / `v_wmma_ld_scale16_paired_b64` (op 0x3a): no destination, two scale operands
            if base == "v_wmma_ld_scale_paired_b32" || base == "v_wmma_ld_scale16_paired_b64" {
                let (sa, l0) = src9(op_at(&i, 0)?)?;
                let (sb, l1) = src9(op_at(&i, 1)?)?;
                if l0.is_some() || l1.is_some() {
                    return Err(format!("`{t}`: a literal in a scale operand"));
                }
                let has = |k: &str| i.mods.iter().any(|(m, _)| m == k);
                let reuse = (has("matrix_a_reuse") as u32) << 13 | (has("matrix_b_reuse") as u32) << 14;
                let a_row1 = (modv(&i, "matrix_a_scale") == Some("MATRIX_SCALE_ROW1")) as u32;
                let b_row1 = (modv(&i, "matrix_b_scale") == Some("MATRIX_SCALE_ROW1")) as u32;
                let sfmt = |k: &str| -> Result<u32, String> {
                    match modv(&i, k) {
                        None | Some("MATRIX_SCALE_FMT_E8") => Ok(0),
                        Some("MATRIX_SCALE_FMT_E5M3") => Ok(1),
                        Some("MATRIX_SCALE_FMT_E4M3") => Ok(2),
                        Some(x) => Err(format!("`{t}`: {k}:{x}")),
                    }
                };
                let (af, bf) = (sfmt("matrix_a_scale_fmt")?, sfmt("matrix_b_scale_fmt")?);
                out.extend_from_slice(&d32(0xCC00_0000 | op << 16 | reuse | a_row1 << 11 | bf << 8));
                out.extend_from_slice(&d32(af << 29 | b_row1 << 27 | 128 << 18 | sb << 9 | sa));
                return Ok(out);
            }
            // WMMA: vD, A, B, C (C a VGPR tuple or the inline 0); op_sel_hi = 3 (the default). VOP3PX2 (the scaled forms) is first the scale
            // prefix (VOP3P op 0x35 or 0x3A for scale16), then the matrix instruction.
            let d = vreg(op_at(&i, 0)?)?;
            // FMA_MIX (v_fma_mix_f32 / v_fma_mixlo_f16 / v_fma_mixhi_f16): op_sel [11 + k], op_sel_hi src0 / src1 at d1 [27] / [28], src2
            // at d0 [14] (default 0: the f32 sources), source negation d1 [29 + k], clamp d0 [15]
            if i.mn.starts_with("v_fma_mix") {
                let bits = |k: &str| -> Vec<u32> {
                    modv(&i, k).map(|v| v.trim_start_matches('[').trim_end_matches(']').split(',').map(|x| x.trim().parse::<u32>().unwrap_or(0) & 1).collect()).unwrap_or_default()
                };
                let (os, oh) = (bits("op_sel"), bits("op_sel_hi"));
                let g = |v: &Vec<u32>, k: usize| v.get(k).copied().unwrap_or(0);
                let mut enc = [0u32; 3];
                let mut neg = 0u32;
                for k in 0..3 {
                    let (o, n) = i.ops.get(k + 1).ok_or_else(|| format!("`{t}`: operand {}", k + 1))?;
                    let (c, l) = src9(o)?;
                    if l.is_some() {
                        return Err(format!("`{t}`: a literal in FMA_MIX"));
                    }
                    enc[k] = c;
                    neg |= (*n as u32) << k;
                }
                let clamp = i.mods.iter().any(|(m, _)| m == "clamp") as u32;
                out.extend_from_slice(&d32(0xCC00_0000 | op << 16 | clamp << 15 | g(&oh, 2) << 14 | g(&os, 2) << 13 | g(&os, 1) << 12 | g(&os, 0) << 11 | d));
                out.extend_from_slice(&d32(neg << 29 | g(&oh, 1) << 28 | g(&oh, 0) << 27 | enc[2] << 18 | enc[1] << 9 | enc[0]));
                return Ok(out);
            }
            // the packed forms (v_pk_add / mul / fma_f32, v_pk_mul_bf16): op_sel_hi defaults to 1 for all three sources (d0 bit 14 + d1 [28:27]);
            // a missing src2 is the inline 0 (llvm-mc: `v_pk_add_f32 v[20:21], v[16:17], v[16:17]` = cc294014 1a022110)
            let packed = i.mn.starts_with("v_pk_");
            let mut enc = [0u32; 3];
            for k in 0..3 {
                if packed && k == 2 && op_at(&i, 3).is_err() {
                    enc[2] = 128;
                    continue;
                }
                let (c, l) = src9(op_at(&i, k + 1)?)?;
                if l.is_some() {
                    return Err(format!("`{t}`: a literal in a matrix operand"));
                }
                enc[k] = c;
            }
            if packed {
                let bits = |k: &str| -> Option<Vec<u32>> {
                    modv(&i, k).map(|v| v.trim_start_matches('[').trim_end_matches(']').split(',').map(|x| x.trim().parse::<u32>().unwrap_or(0) & 1).collect())
                };
                let (os, oh, nl, nh) = (bits("op_sel"), bits("op_sel_hi"), bits("neg_lo"), bits("neg_hi"));
                let g = |v: &Option<Vec<u32>>, k: usize, dflt: u32| v.as_ref().and_then(|x| x.get(k).copied()).unwrap_or(dflt);
                let clamp = i.mods.iter().any(|(m, _)| m == "clamp") as u32;
                let neg_lo = g(&nl, 0, 0) | g(&nl, 1, 0) << 1 | g(&nl, 2, 0) << 2;
                let neg_hi = g(&nh, 0, 0) | g(&nh, 1, 0) << 1 | g(&nh, 2, 0) << 2;
                out.extend_from_slice(&d32(0xCC00_0000 | op << 16 | clamp << 15 | g(&oh, 2, 1) << 14 | g(&os, 2, 0) << 13 | g(&os, 1, 0) << 12 | g(&os, 0, 0) << 11 | neg_hi << 8 | d));
                out.extend_from_slice(&d32(neg_lo << 29 | g(&oh, 1, 1) << 28 | g(&oh, 0, 1) << 27 | enc[2] << 18 | enc[1] << 9 | enc[0]));
                return Ok(out);
            }
            // operand reuse hints: d0 bit 13 (A), bit 14 (B) - of the scale prefix for the VOP3PX2 forms (llvm-mc)
            let has = |k: &str| i.mods.iter().any(|(m, _)| m == k);
            let reuse = (has("matrix_a_reuse") as u32) << 13 | (has("matrix_b_reuse") as u32) << 14;
            if fmt == "VOP3PX2" {
                let (sa, _) = src9(op_at(&i, 4)?)?;
                let (sb, _) = src9(op_at(&i, 5)?)?;
                let a_row1 = (modv(&i, "matrix_a_scale") == Some("MATRIX_SCALE_ROW1")) as u32;
                let b_row1 = (modv(&i, "matrix_b_scale") == Some("MATRIX_SCALE_ROW1")) as u32;
                let sfmt = |k: &str| -> Result<u32, String> {
                    match modv(&i, k) {
                        None | Some("MATRIX_SCALE_FMT_E8") => Ok(0),
                        Some("MATRIX_SCALE_FMT_E5M3") => Ok(1),
                        Some("MATRIX_SCALE_FMT_E4M3") => Ok(2),
                        Some(x) => Err(format!("`{t}`: {k}:{x}")),
                    }
                };
                let (af, bf) = (sfmt("matrix_a_scale_fmt")?, sfmt("matrix_b_scale_fmt")?);
                let sop = if base.starts_with("v_wmma_scale16_") { 0x3Au32 } else { 0x35u32 };
                out.extend_from_slice(&d32(0xCC00_0000 | sop << 16 | reuse | a_row1 << 11 | bf << 8));
                out.extend_from_slice(&d32(af << 29 | b_row1 << 27 | 128 << 18 | sb << 9 | sa));
            }
            // `v_wmma_scale_f32_16x16x128_f8f6f4` and `v_wmma_scale16_f32_16x16x128_f8f6f4`: no px2 bit and no op_sel_hi default (d3 [28:27] = 0);
            // the operand formats (0 FP8, 1 BF8, 4 FP4; the FP6 forms take other tuple widths and are not encoded) are 3 bits each: A at d2 [13:11],
            // B at d3 [28:27] and d2 [14]
            if base == "v_wmma_scale_f32_16x16x128_f8f6f4" || base == "v_wmma_scale16_f32_16x16x128_f8f6f4" {
                let fmt_of = |k: &str| -> Result<u32, String> {
                    match modv(&i, k) {
                        None | Some("MATRIX_FMT_FP8") => Ok(0),
                        Some("MATRIX_FMT_BF8") => Ok(1),
                        Some("MATRIX_FMT_FP4") => Ok(4),
                        Some(x) => Err(format!("`{t}`: {k}:{x}")),
                    }
                };
                let (fa, fb) = (fmt_of("matrix_a_fmt")?, fmt_of("matrix_b_fmt")?);
                out.extend_from_slice(&d32(0xCC00_0000 | op << 16 | (fb >> 2) << 14 | fa << 11 | d));
                out.extend_from_slice(&d32((fb & 3) << 27 | enc[2] << 18 | enc[1] << 9 | enc[0]));
                return Ok(out);
            }
            let px2 = (fmt == "VOP3PX2") as u32;
            let reuse_main = if fmt == "VOP3PX2" { 0 } else { reuse };
            out.extend_from_slice(&d32(0xCC00_0000 | op << 16 | px2 << 14 | reuse_main | d));
            out.extend_from_slice(&d32(3 << 27 | enc[2] << 18 | enc[1] << 9 | enc[0]));
        }
        f => return Err(format!("`{t}`: format {f} not encoded")),
    }
    Ok(out)
}

type Labels = std::collections::HashMap<String, usize>;

/// The byte offset of every label of a function's text and its total size (the first pass of `encode_text`).
fn layout(lines: &[&str], is_inst: &dyn Fn(&str) -> bool, align: &dyn Fn(&str) -> Option<usize>, pad: &dyn Fn(usize, usize) -> usize) -> Result<(Labels, usize), String> {
    let mut labels = Labels::new();
    let mut pc = 0usize;
    for l in lines {
        if l.ends_with(':') {
            labels.insert(l.trim_end_matches(':').to_string(), pc);
        } else if let Some(a) = align(l) {
            pc += pad(pc, a);
        } else if is_inst(l) {
            // The first pass sizes branches before the labels are known. A
            // dummy target at zero would overflow i16 late in a long function.
            pc += encode_line(l, pc, &|_| Some(pc))?.len();
        }
    }
    Ok((labels, pc))
}

/// The byte offset (from the function's first instruction) of every label in `asm` (instruction text up to `.size`), and the text's size.
pub fn label_offsets(asm: &str) -> Result<(Labels, usize), String> {
    let lines: Vec<&str> = asm.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with("//")).take_while(|l| !l.starts_with(".size")).collect();
    let is_inst = |l: &str| !(l.ends_with(':') || (l.starts_with('.') && !l.starts_with(".long")));
    let align = |l: &str| -> Option<usize> {
        let n: usize = l.strip_prefix(".p2align")?.trim().split(',').next()?.trim().parse().ok()?;
        (n <= 14).then_some(1usize << n)
    };
    let pad = |pc: usize, a: usize| (a - pc % a) % a;
    layout(&lines, &is_inst, &align, &pad)
}

/// The instruction bytes of a function's assembly text (`label:` lines, instructions, `.long`; other directives are skipped). Two passes:
/// sizes, then the branch offsets.
pub fn encode_text(asm: &str) -> Result<Vec<u8>, String> {
    let lines: Vec<&str> = asm.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with("//")).collect();
    let is_inst = |l: &str| !(l.ends_with(':') || (l.starts_with('.') && !l.starts_with(".long")));
    // `.p2align N`: the assembler pads the code with `s_nop 0` (0xbf800000) up to a 2^N-byte boundary of the section; N <= 14 (16 KiB)
    let align = |l: &str| -> Option<usize> {
        let n: usize = l.strip_prefix(".p2align")?.trim().split(',').next()?.trim().parse().ok()?;
        (n <= 14).then_some(1usize << n)
    };
    let pad = |pc: usize, a: usize| (a - pc % a) % a;
    let (labels, _) = layout(&lines, &is_inst, &align, &pad)?;
    let mut out = Vec::new();
    for l in &lines {
        if let Some(a) = align(l) {
            for _ in 0..pad(out.len(), a) / 4 {
                out.extend_from_slice(&0xbf80_0000u32.to_le_bytes());
            }
        } else if is_inst(l) {
            let pc = out.len();
            out.extend(encode_line(l, pc, &|n| labels.get(n).copied())?);
        }
    }
    Ok(out)
}

#[test]
fn late_short_branch_uses_real_displacement_only_in_second_pass() {
    let prefix = "s_nop 0\n".repeat(32768);
    let bytes = encode_text(&format!("{prefix}BB1:\ns_branch BB1\n")).unwrap();
    assert_eq!(bytes.len(), 4 * 32769);
    assert!(encode_text(&format!("BB0:\n{prefix}s_branch BB0\n")).unwrap_err().contains("overflows i16"));
}

/// The largest meaningful immediate of a gfx1250 split-counter wait: the counter's width (LLVM AMDGPUBaseInfo: loadcnt / storecnt / dscnt /
/// samplecnt / xcnt / asynccnt 6 bits, kmcnt 5, bvhcnt / expcnt 3). tensorcnt has no published width: held to the 6 bits of its sibling
/// asynccnt. None for other instructions.
pub fn wait_counter_max(mnemonic: &str) -> Option<u32> {
    Some(match mnemonic {
        "s_wait_loadcnt" | "s_wait_storecnt" | "s_wait_dscnt" | "s_wait_samplecnt" | "s_wait_xcnt" | "s_wait_asynccnt" | "s_wait_tensorcnt" => 63,
        "s_wait_kmcnt" => 31,
        "s_wait_bvhcnt" | "s_wait_expcnt" => 7,
        _ => return None,
    })
}
