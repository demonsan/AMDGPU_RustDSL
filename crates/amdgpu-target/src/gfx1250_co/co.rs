//! In-process ELF code-object writer for `gfx1250` (AMDHSA Code Object V6): turns `gfx1250` assembly text into an executable `.co` image
//! without spawning `clang` + `ld.lld`. Shares the single-kernel LLD section/segment layout with `gfx950_co::co`, parameterized for GFX12.5:
//! - ELF `e_flags`: `EF_AMDGPU_MACH_AMDGCN_GFX1250` (`0x049`) | `EF_AMDGPU_FEATURE_SRAMECC_ANY_V4` (`0x400`), plus optional `xnack`/`sramecc` feature bits.
//! - 64-byte GFX12.5 Kernel Descriptor: 16-VGPR granule (`RSRC1[5:0]`), `SGPR` field 0 (`RSRC1[9:6]`), `WG_RR_EN` (`RSRC1[21]`), `FP16_OVFL`
//!   (`RSRC1[26]`), `MEM_ORDERED` / `FWD_PROGRESS` (`RSRC1[31:30]`, default 1), 6-bit `USER_SGPR_COUNT` (`RSRC2[6:1]`), `ENABLE_WAVEFRONT_SIZE32`
//!   (`KD[56..58]` bit 10), `kernarg_preload` (`KD[58..60]`), and `RSRC3` (`INST_PREF_SIZE` `[11:4]`, `NAMED_BAR_CNT` `[16:14]`).
//! - `.p2align` (`s_nop 0` fill) and `.long` directives inside `.text`, plus custom `.amdc_*` MsgPack metadata keys.

use super::enc::encode_line;
use std::collections::HashMap;

pub const LINKER_COMMENT: &str = "Linker: AMD LLD 24.0.0 (amdc in-process gfx1250)";

enum Item {
    Label(String),
    Align(usize),
    Long(u32),
    Inst(String),
}

struct Parsed {
    name: String,
    entry_align: usize,
    items: Vec<Item>,
    amdhsa: HashMap<String, u64>,
    meta: Vec<String>,
}

fn parse_u32_any(s: &str) -> Result<u32, String> {
    let t = s.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(h, 16).map_err(|e| format!("{s}: {e}"))
    } else {
        t.parse::<i64>().map(|v| v as u32).map_err(|e| format!("{s}: {e}"))
    }
}

fn parse_asm(asm: &str) -> Result<Parsed, String> {
    let mut name = String::new();
    let mut entry_align = 256usize;
    let mut items = Vec::new();
    let mut amdhsa = HashMap::new();
    let mut meta = Vec::new();
    let (mut in_text, mut in_code, mut in_kd, mut in_meta) = (false, false, false, false);
    for raw in asm.lines() {
        let l = raw.split("//").next().unwrap_or("").trim();
        if in_meta {
            if l == ".end_amdgpu_metadata" {
                in_meta = false;
            } else if raw.trim() != "---" && raw.trim() != "..." {
                meta.push(raw.trim_end().to_string());
            }
            continue;
        }
        if l.is_empty() {
            continue;
        }
        if l == ".amdgpu_metadata" {
            in_meta = true;
            in_text = false;
            continue;
        }
        if l == ".text" || l.starts_with(".text ") {
            in_text = true;
            continue;
        }
        if l == ".rodata" || l.starts_with(".rodata ") || l.starts_with(".section") {
            in_text = false;
            in_code = false;
            continue;
        }
        if let Some(n) = l.strip_prefix(".globl ") {
            name = n.trim().to_string();
            continue;
        }
        if l.starts_with(".amdhsa_kernel") {
            in_kd = true;
            in_code = false;
            in_text = false;
            continue;
        }
        if l == ".end_amdhsa_kernel" {
            in_kd = false;
            continue;
        }
        if in_kd {
            if let Some(rest) = l.strip_prefix(".amdhsa_") {
                let mut it = rest.split_whitespace();
                let (k, v) = (it.next().unwrap_or(""), it.next().unwrap_or("0"));
                let parsed = if let Some(h) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
                    u64::from_str_radix(h, 16).map_err(|e| format!("{l}: {e}"))?
                } else {
                    v.parse::<u64>().map_err(|e| format!("{l}: {e}"))?
                };
                amdhsa.insert(k.to_string(), parsed);
            }
            continue;
        }
        if l.starts_with(".size") {
            in_code = false;
            in_text = false;
            continue;
        }
        if in_text && !in_code {
            if let Some(rest) = l.strip_prefix(".p2align") {
                let mut parts = rest.trim().split(',');
                let n: usize = parts
                    .next()
                    .and_then(|x| x.trim().parse().ok())
                    .filter(|&n| n <= 14)
                    .ok_or_else(|| format!("unsupported .p2align in .text: `{l}`"))?;
                if parts.any(|p| !p.trim().is_empty()) {
                    return Err(format!("unsupported .p2align fill/max operands in .text: `{l}`"));
                }
                entry_align = entry_align.max(1usize << n);
                continue;
            }
        }
        if in_code {
            if let Some(rest) = l.strip_prefix(".p2align") {
                let mut parts = rest.trim().split(',');
                let n: usize = parts
                    .next()
                    .and_then(|x| x.trim().parse().ok())
                    .filter(|&n| n <= 14)
                    .ok_or_else(|| format!("unsupported .p2align in .text: `{l}`"))?;
                if parts.any(|p| !p.trim().is_empty()) {
                    return Err(format!("unsupported .p2align fill/max operands in .text: `{l}`"));
                }
                items.push(Item::Align(1usize << n));
                continue;
            }
            if let Some(rest) = l.strip_prefix(".long") {
                for tok in rest.split(',') {
                    items.push(Item::Long(parse_u32_any(tok)?));
                }
                continue;
            }
        }
        if let Some(lab) = l.strip_suffix(':') {
            if !in_code && lab == name {
                in_code = true;
            } else if in_code {
                items.push(Item::Label(lab.to_string()));
            }
            continue;
        }
        if l.starts_with('.') {
            continue;
        }
        if in_code {
            items.push(Item::Inst(l.to_string()));
        }
    }
    if name.is_empty() {
        return Err("no .globl kernel symbol".into());
    }
    Ok(Parsed { name, entry_align, items, amdhsa, meta })
}

// ------------------------------------------------------------------------------------------------------------------------------ msgpack metadata

#[derive(Debug)]
enum Val {
    Map(Vec<(String, Val)>),
    List(Vec<Val>),
    UInt(u64),
    SInt(i64),
    Str(String),
}

fn indent_of(s: &str) -> usize {
    s.len() - s.trim_start().len()
}

fn scalar(s: &str) -> Val {
    let t = s.trim();
    if let Some(q) = t.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        return Val::Str(q.to_string());
    }
    if let Ok(n) = t.parse::<u64>() {
        return Val::UInt(n);
    }
    if let Ok(n) = t.parse::<i64>() {
        return Val::SInt(n);
    }
    Val::Str(t.to_string())
}

fn split_kv(s: &str) -> Option<(String, String)> {
    let (k, v) = s.split_once(':')?;
    Some((k.trim().to_string(), v.trim().to_string()))
}

fn parse_nested(lines: &[String], i: &mut usize, parent: usize) -> Val {
    if *i < lines.len() && (indent_of(&lines[*i]) > parent || (indent_of(&lines[*i]) == parent && lines[*i].trim_start().starts_with('-'))) {
        let ind = indent_of(&lines[*i]);
        parse_block(lines, i, ind)
    } else {
        Val::List(Vec::new())
    }
}

fn parse_block(lines: &[String], i: &mut usize, ind: usize) -> Val {
    let first = lines[*i].trim_start();
    if first.starts_with("- ") || first == "-" {
        let mut v = Vec::new();
        while *i < lines.len() && indent_of(&lines[*i]) == ind && lines[*i].trim_start().starts_with('-') {
            let rest = lines[*i].trim_start()[1..].trim_start().to_string();
            let item_ind = ind + 2;
            if rest.is_empty() {
                *i += 1;
                v.push(parse_block(lines, i, item_ind));
            } else if let Some((k, val)) = split_kv(&rest) {
                let mut entries = Vec::new();
                *i += 1;
                entries.push((k, if val.is_empty() { parse_nested(lines, i, item_ind) } else { scalar(&val) }));
                while *i < lines.len() && indent_of(&lines[*i]) == item_ind && !lines[*i].trim_start().starts_with('-') {
                    let (k, val) = split_kv(lines[*i].trim()).unwrap_or_default();
                    *i += 1;
                    entries.push((k, if val.is_empty() { parse_nested(lines, i, item_ind) } else { scalar(&val) }));
                }
                v.push(Val::Map(entries));
            } else {
                *i += 1;
                v.push(scalar(&rest));
            }
        }
        Val::List(v)
    } else {
        let mut entries = Vec::new();
        while *i < lines.len() && indent_of(&lines[*i]) == ind && !lines[*i].trim_start().starts_with('-') {
            let (k, val) = split_kv(lines[*i].trim()).unwrap_or_default();
            *i += 1;
            entries.push((k, if val.is_empty() { parse_nested(lines, i, ind) } else { scalar(&val) }));
        }
        Val::Map(entries)
    }
}

fn mp_uint(out: &mut Vec<u8>, n: u64) {
    match n {
        0..=127 => out.push(n as u8),
        128..=255 => out.extend([0xcc, n as u8]),
        256..=65535 => {
            out.push(0xcd);
            out.extend((n as u16).to_be_bytes());
        }
        65536..=0xffff_ffff => {
            out.push(0xce);
            out.extend((n as u32).to_be_bytes());
        }
        _ => {
            out.push(0xcf);
            out.extend(n.to_be_bytes());
        }
    }
}

fn mp_sint(out: &mut Vec<u8>, n: i64) {
    if n >= 0 {
        mp_uint(out, n as u64);
    } else if n >= -32 {
        out.push(n as i8 as u8);
    } else if n >= i8::MIN as i64 {
        out.extend([0xd0, n as i8 as u8]);
    } else if n >= i16::MIN as i64 {
        out.push(0xd1);
        out.extend((n as i16).to_be_bytes());
    } else if n >= i32::MIN as i64 {
        out.push(0xd2);
        out.extend((n as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend(n.to_be_bytes());
    }
}

fn mp_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    match b.len() {
        0..=31 => out.push(0xa0 | b.len() as u8),
        32..=255 => out.extend([0xd9, b.len() as u8]),
        256..=65535 => {
            out.push(0xda);
            out.extend((b.len() as u16).to_be_bytes());
        }
        _ => {
            out.push(0xdb);
            out.extend((b.len() as u32).to_be_bytes());
        }
    }
    out.extend(b);
}

fn mp_val(out: &mut Vec<u8>, v: &Val) {
    match v {
        Val::UInt(n) => mp_uint(out, *n),
        Val::SInt(n) => mp_sint(out, *n),
        Val::Str(s) => mp_str(out, s),
        Val::List(l) => {
            if l.len() < 16 {
                out.push(0x90 | l.len() as u8);
            } else if l.len() <= 65535 {
                out.push(0xdc);
                out.extend((l.len() as u16).to_be_bytes());
            } else {
                out.push(0xdd);
                out.extend((l.len() as u32).to_be_bytes());
            }
            for x in l {
                mp_val(out, x);
            }
        }
        Val::Map(m) => {
            let mut e: Vec<&(String, Val)> = m.iter().collect();
            e.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            if e.len() < 16 {
                out.push(0x80 | e.len() as u8);
            } else if e.len() <= 65535 {
                out.push(0xde);
                out.extend((e.len() as u16).to_be_bytes());
            } else {
                out.push(0xdf);
                out.extend((e.len() as u32).to_be_bytes());
            }
            for (k, x) in e {
                mp_str(out, k);
                mp_val(out, x);
            }
        }
    }
}

fn metadata_msgpack(meta: &[String]) -> (Vec<u8>, u32) {
    let lines: Vec<String> = meta.iter().filter(|l| !l.trim().is_empty()).cloned().collect();
    let mut e_flags: u32 = 0x049 | 0x400; // EF_AMDGPU_MACH_AMDGCN_GFX1250 | EF_AMDGPU_FEATURE_SRAMECC_ANY_V4
    for l in &lines {
        if let Some((_, rhs)) = l.split_once("amdhsa.target:") {
            let t = rhs.trim();
            if t.contains("gfx1250-strict") {
                e_flags = (e_flags & !0xff) | 0x0eb;
            }
            if t.contains("sramecc+") {
                e_flags = (e_flags & !0xc00) | 0xc00;
            } else if t.contains("sramecc-") {
                e_flags = (e_flags & !0xc00) | 0x800;
            }
            if t.contains("xnack+") {
                e_flags = (e_flags & !0x300) | 0x300;
            } else if t.contains("xnack-") {
                e_flags = (e_flags & !0x300) | 0x200;
            }
        }
    }
    let mut out = Vec::new();
    if !lines.is_empty() {
        let mut i = 0;
        let v = parse_block(&lines, &mut i, 0);
        mp_val(&mut out, &v);
    }
    (out, e_flags)
}

// ------------------------------------------------------------------------------------------------------------------------------ kernel descriptor

fn kernel_descriptor(h: &HashMap<String, u64>, kd_off: u64) -> [u8; 64] {
    let g = |k: &str, d: u64| h.get(k).copied().unwrap_or(d);
    let vgprs = g("next_free_vgpr", 1).max(1);
    let vgran = vgprs.div_ceil(16).saturating_sub(1) & 0x3f;
    let rsrc1 = vgran
        | (g("float_denorm_mode_32", 0) & 3) << 16
        | (g("float_denorm_mode_16_64", 3) & 3) << 18
        | (g("round_robin_scheduling", 0) & 1) << 21
        | (g("fp16_overflow", 0) & 1) << 26
        | (g("memory_ordered", 1) & 1) << 30
        | (g("forward_progress", 1) & 1) << 31;
    let rsrc2 = (g("enable_private_segment", 0) & 1)
        | (g("user_sgpr_count", 0) & 0x3f) << 1
        | (g("system_sgpr_workgroup_id_x", 0) & 1) << 7
        | (g("system_sgpr_workgroup_id_y", 0) & 1) << 8
        | (g("system_sgpr_workgroup_id_z", 0) & 1) << 9
        | (g("system_vgpr_workitem_id", 0) & 3) << 11;
    let nbar = g("named_barrier_count", 0).div_ceil(4).min(4);
    let rsrc3 = ((g("inst_pref_size", 0) & 0xff) << 4) | (nbar << 14);
    let props = (g("user_sgpr_private_segment_buffer", 0) & 1)
        | ((g("user_sgpr_dispatch_ptr", 0) & 1) << 1)
        | ((g("user_sgpr_queue_ptr", 0) & 1) << 2)
        | ((g("user_sgpr_kernarg_segment_ptr", 0) & 1) << 3)
        | ((g("user_sgpr_dispatch_id", 0) & 1) << 4)
        | ((g("user_sgpr_flat_scratch_init", 0) & 1) << 5)
        | ((g("user_sgpr_private_segment_size", 0) & 1) << 6)
        | ((g("wavefront_size32", 1) & 1) << 10);
    let preload_len = g("user_sgpr_kernarg_preload_length", 0) & 0x3f;
    let preload_off = (g("user_sgpr_kernarg_preload_offset", 0) / 4) & 0x3ff;
    let preload = (preload_len | (preload_off << 6)) as u16;

    let mut kd = [0u8; 64];
    kd[0..4].copy_from_slice(&(g("group_segment_fixed_size", 0) as u32).to_le_bytes());
    kd[4..8].copy_from_slice(&(g("private_segment_fixed_size", 0) as u32).to_le_bytes());
    kd[8..12].copy_from_slice(&(g("kernarg_size", 0) as u32).to_le_bytes());
    kd[16..24].copy_from_slice(&(-(kd_off as i64)).to_le_bytes());
    kd[44..48].copy_from_slice(&(rsrc3 as u32).to_le_bytes());
    kd[48..52].copy_from_slice(&(rsrc1 as u32).to_le_bytes());
    kd[52..56].copy_from_slice(&(rsrc2 as u32).to_le_bytes());
    kd[56..58].copy_from_slice(&(props as u16).to_le_bytes());
    kd[58..60].copy_from_slice(&preload.to_le_bytes());
    kd
}

// ------------------------------------------------------------------------------------------------------------------------------ ELF

fn align(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

fn sysv_hash(name: &str) -> u32 {
    let mut h: u32 = 0;
    for &c in name.as_bytes() {
        h = (h << 4).wrapping_add(c as u32);
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

fn gnu_hash(name: &str) -> u32 {
    let mut h: u32 = 5381;
    for &c in name.as_bytes() {
        h = h.wrapping_mul(33).wrapping_add(c as u32);
    }
    h
}

fn put32(v: &mut Vec<u8>, x: u32) {
    v.extend(x.to_le_bytes());
}
fn put64(v: &mut Vec<u8>, x: u64) {
    v.extend(x.to_le_bytes());
}
fn put16(v: &mut Vec<u8>, x: u16) {
    v.extend(x.to_le_bytes());
}

/// Assembles `gfx1250` assembly text for one kernel into an AMDHSA ELF code object.
pub fn assemble(asm: &str) -> Result<Vec<u8>, String> {
    let p = parse_asm(asm)?;
    let pad_len = |pc: usize, a: usize| (a - pc % a) % a;
    let mut labels: HashMap<String, usize> = HashMap::new();
    let mut pc = 0usize;
    for it in &p.items {
        match it {
            Item::Label(l) => {
                labels.insert(l.clone(), pc);
            }
            Item::Align(a) => pc += pad_len(pc, *a),
            Item::Long(_) => pc += 4,
            Item::Inst(text) => {
                let n = encode_line(text, pc, &|_| Some(pc)).map_err(|e| format!("{text}: {e}"))?.len();
                pc += n;
            }
        }
    }
    let mut code = Vec::with_capacity(pc);
    let mut label_order: Vec<(String, usize)> = Vec::new();
    for it in &p.items {
        match it {
            Item::Label(l) => label_order.push((l.clone(), code.len())),
            Item::Align(a) => {
                for _ in 0..pad_len(code.len(), *a) / 4 {
                    code.extend_from_slice(&0xbf80_0000u32.to_le_bytes());
                }
            }
            Item::Long(w) => code.extend_from_slice(&w.to_le_bytes()),
            Item::Inst(text) => {
                let b = encode_line(text, code.len(), &|l| labels.get(l).copied()).map_err(|e| format!("{text}: {e}"))?;
                code.extend(b);
            }
        }
    }
    {
        let mut first: Vec<String> = Vec::new();
        for it in &p.items {
            let nm = match it {
                Item::Label(l) => Some(l.as_str()),
                Item::Inst(t) if t.starts_with("s_branch") || t.starts_with("s_cbranch") || t.starts_with("s_barrier_signal") => {
                    t.split_whitespace().last().filter(|x| labels.contains_key(*x))
                }
                _ => None,
            };
            if let Some(n) = nm {
                if !first.iter().any(|x| x == n) {
                    first.push(n.to_string());
                }
            }
        }
        let at: HashMap<&str, usize> = first.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        label_order.sort_by_key(|(n, _)| at.get(n.as_str()).copied().unwrap_or(usize::MAX));
    }
    let code_len = code.len();
    let kd_off = align(code_len, 64);
    let mut text = code;
    while text.len() < kd_off {
        text.extend(0xbf80_0000u32.to_le_bytes());
    }
    text.extend(kernel_descriptor(&p.amdhsa, kd_off as u64));
    let kd_name = format!("{}.kd", p.name);

    let (md, e_flags) = metadata_msgpack(&p.meta);
    let mut note = Vec::new();
    put32(&mut note, 7);
    put32(&mut note, md.len() as u32);
    put32(&mut note, 32);
    note.extend(b"AMDGPU\0\0");
    note.extend(&md);
    note.resize(align(note.len(), 4), 0);

    let mut dynstr = vec![0u8];
    let n1 = dynstr.len();
    dynstr.extend(p.name.as_bytes());
    dynstr.push(0);
    let n2 = dynstr.len();
    dynstr.extend(kd_name.as_bytes());
    dynstr.push(0);

    let off_note = 0x200usize;
    let off_dynsym = align(off_note + note.len(), 8);
    let off_gnuhash = align(off_dynsym + 3 * 24, 8);
    let gnuhash_len = 16 + 8 + 4 + 8;
    let off_hash = align(off_gnuhash + gnuhash_len, 4);
    let hash_len = 8 + 3 * 4 + 3 * 4;
    let text_align = p.items.iter().fold(p.entry_align.max(256usize), |acc, it| match it {
        Item::Align(a) => acc.max(*a),
        _ => acc,
    });
    let text_seg_align = 0x1000usize.max(text_align);
    let off_dynstr = align(off_hash + hash_len, 1);
    let off_text = align(off_dynstr + dynstr.len(), text_align);
    let seg1_end = off_dynstr + dynstr.len();
    let va_text = align(seg1_end, text_seg_align) + off_text % text_seg_align;
    let off_dynamic = off_text + text.len();
    let va_dynamic = align(va_text + text.len(), 0x1000) + off_dynamic % 0x1000;
    let dynamic_len = 7 * 16;
    let relro_len = align(va_dynamic + dynamic_len, 0x1000) - (va_dynamic + dynamic_len);
    let off_comment = off_dynamic + dynamic_len;
    let comment: Vec<u8> = {
        let mut c = LINKER_COMMENT.as_bytes().to_vec();
        c.push(0);
        c
    };

    let mut strtab = vec![0u8];
    let mut name_at: HashMap<String, u32> = HashMap::new();
    for nm in label_order.iter().map(|l| l.0.as_str()).chain([p.name.as_str(), kd_name.as_str(), "_DYNAMIC"]) {
        if !name_at.contains_key(nm) {
            name_at.insert(nm.to_string(), strtab.len() as u32);
            strtab.extend(nm.as_bytes());
            strtab.push(0);
        }
    }
    let mut symtab = vec![0u8; 24];
    let add_sym = |name: &str, info: u8, other: u8, shndx: u16, value: u64, size: u64, symtab: &mut Vec<u8>| {
        let no = name_at[name];
        put32(symtab, no);
        symtab.push(info);
        symtab.push(other);
        put16(symtab, shndx);
        put64(symtab, value);
        put64(symtab, size);
    };
    for (l, o) in &label_order {
        add_sym(l, 0, 0, 6, va_text as u64 + *o as u64, 0, &mut symtab);
    }
    add_sym("_DYNAMIC", 0, 2, 7, va_dynamic as u64, 0, &mut symtab);
    let nlocal = 1 + label_order.len() + 1;
    add_sym(&p.name, 0x12, 3, 6, va_text as u64, code_len as u64, &mut symtab);
    add_sym(&kd_name, 0x11, 0, 6, (va_text + kd_off) as u64, 64, &mut symtab);

    let mut dynsym = vec![0u8; 24];
    for (nm, info, other, val, size) in [(n1 as u32, 0x12u8, 3u8, va_text as u64, code_len as u64), (n2 as u32, 0x11, 0, (va_text + kd_off) as u64, 64)] {
        put32(&mut dynsym, nm);
        dynsym.push(info);
        dynsym.push(other);
        put16(&mut dynsym, 6);
        put64(&mut dynsym, val);
        put64(&mut dynsym, size);
    }

    let hs = [gnu_hash(&p.name), gnu_hash(&kd_name)];
    let mut gh = Vec::new();
    put32(&mut gh, 1);
    put32(&mut gh, 1);
    put32(&mut gh, 1);
    put32(&mut gh, 26);
    let mut bloom: u64 = 0;
    for h in hs {
        bloom |= 1u64 << (h % 64);
        bloom |= 1u64 << ((h >> 26) % 64);
    }
    put64(&mut gh, bloom);
    put32(&mut gh, 1);
    put32(&mut gh, hs[0] & !1);
    put32(&mut gh, hs[1] | 1);

    let mut sh = Vec::new();
    put32(&mut sh, 3);
    put32(&mut sh, 3);
    let mut buckets = [0u32; 3];
    let mut chains = [0u32; 3];
    for (idx, nm) in [(1u32, &p.name), (2u32, &kd_name)] {
        let b = (sysv_hash(nm) % 3) as usize;
        chains[idx as usize] = buckets[b];
        buckets[b] = idx;
    }
    for b in buckets {
        put32(&mut sh, b);
    }
    for c in chains {
        put32(&mut sh, c);
    }

    let mut dynamic = Vec::new();
    for (t, v) in [(6u64, off_dynsym as u64), (11, 24), (5, off_dynstr as u64), (10, dynstr.len() as u64), (0x6fff_fef5, off_gnuhash as u64), (4, off_hash as u64), (0, 0)] {
        put64(&mut dynamic, t);
        put64(&mut dynamic, v);
    }

    let names = [".note", ".dynsym", ".gnu.hash", ".hash", ".dynstr", ".text", ".dynamic", ".relro_padding", ".comment", ".symtab", ".shstrtab", ".strtab"];
    let mut shstr = vec![0u8];
    let mut name_off = Vec::new();
    for n in names {
        name_off.push(shstr.len() as u32);
        shstr.extend(n.as_bytes());
        shstr.push(0);
    }
    let off_symtab = align(off_comment + comment.len(), 8);
    let off_shstr = off_symtab + symtab.len();
    let off_strtab = off_shstr + shstr.len();
    let off_sh = align(off_strtab + strtab.len(), 8);

    let mut f = vec![0u8; off_sh + 13 * 64];
    let w = |off: usize, b: &[u8], f: &mut Vec<u8>| f[off..off + b.len()].copy_from_slice(b);
    let mut h = Vec::new();
    h.extend([0x7f, b'E', b'L', b'F', 2, 1, 1, 0x40, 4, 0, 0, 0, 0, 0, 0, 0]);
    put16(&mut h, 3);
    put16(&mut h, 0xe0);
    put32(&mut h, 1);
    put64(&mut h, 0);
    put64(&mut h, 64);
    put64(&mut h, off_sh as u64);
    put32(&mut h, e_flags);
    put16(&mut h, 64);
    put16(&mut h, 56);
    put16(&mut h, 8);
    put16(&mut h, 64);
    put16(&mut h, 13);
    put16(&mut h, 11);
    w(0, &h, &mut f);
    let mut ph = Vec::new();
    let seg = |t: u32, fl: u32, off: u64, va: u64, fsz: u64, msz: u64, al: u64, ph: &mut Vec<u8>| {
        put32(ph, t);
        put32(ph, fl);
        put64(ph, off);
        put64(ph, va);
        put64(ph, va);
        put64(ph, fsz);
        put64(ph, msz);
        put64(ph, al);
    };
    let rw_msz = (dynamic_len + relro_len) as u64;
    seg(6, 4, 0x40, 0x40, 0x1c0, 0x1c0, 8, &mut ph);
    let seg1 = (off_dynstr + dynstr.len()) as u64;
    seg(1, 4, 0, 0, seg1, seg1, 0x1000, &mut ph);
    seg(1, 5, off_text as u64, va_text as u64, text.len() as u64, text.len() as u64, text_seg_align as u64, &mut ph);
    seg(1, 6, off_dynamic as u64, va_dynamic as u64, dynamic_len as u64, rw_msz, 0x1000, &mut ph);
    seg(2, 6, off_dynamic as u64, va_dynamic as u64, dynamic_len as u64, dynamic_len as u64, 8, &mut ph);
    seg(0x6474e552, 4, off_dynamic as u64, va_dynamic as u64, dynamic_len as u64, rw_msz, 1, &mut ph);
    seg(0x6474e551, 6, 0, 0, 0, 0, 0, &mut ph);
    seg(4, 4, off_note as u64, off_note as u64, note.len() as u64, note.len() as u64, 4, &mut ph);
    w(64, &ph, &mut f);
    w(off_note, &note, &mut f);
    w(off_dynsym, &dynsym, &mut f);
    w(off_gnuhash, &gh, &mut f);
    w(off_hash, &sh, &mut f);
    w(off_dynstr, &dynstr, &mut f);
    w(off_text, &text, &mut f);
    w(off_dynamic, &dynamic, &mut f);
    w(off_comment, &comment, &mut f);
    w(off_symtab, &symtab, &mut f);
    w(off_shstr, &shstr, &mut f);
    w(off_strtab, &strtab, &mut f);
    let mut sec = vec![0u8; 64];
    let sh_entry = |name: u32, ty: u32, flags: u64, addr: u64, off: u64, size: u64, link: u32, info: u32, al: u64, es: u64, sec: &mut Vec<u8>| {
        put32(sec, name);
        put32(sec, ty);
        put64(sec, flags);
        put64(sec, addr);
        put64(sec, off);
        put64(sec, size);
        put32(sec, link);
        put32(sec, info);
        put64(sec, al);
        put64(sec, es);
    };
    sh_entry(name_off[0], 7, 2, off_note as u64, off_note as u64, note.len() as u64, 0, 0, 4, 0, &mut sec);
    sh_entry(name_off[1], 11, 2, off_dynsym as u64, off_dynsym as u64, dynsym.len() as u64, 5, 1, 8, 24, &mut sec);
    sh_entry(name_off[2], 0x6fff_fff6, 2, off_gnuhash as u64, off_gnuhash as u64, gh.len() as u64, 2, 0, 8, 0, &mut sec);
    sh_entry(name_off[3], 5, 2, off_hash as u64, off_hash as u64, sh.len() as u64, 2, 0, 4, 4, &mut sec);
    sh_entry(name_off[4], 3, 2, off_dynstr as u64, off_dynstr as u64, dynstr.len() as u64, 0, 0, 1, 0, &mut sec);
    sh_entry(name_off[5], 1, 6, va_text as u64, off_text as u64, text.len() as u64, 0, 0, text_align as u64, 0, &mut sec);
    sh_entry(name_off[6], 6, 3, va_dynamic as u64, off_dynamic as u64, dynamic_len as u64, 5, 0, 8, 16, &mut sec);
    sh_entry(name_off[7], 8, 3, (va_dynamic + dynamic_len) as u64, (off_dynamic + dynamic_len) as u64, relro_len as u64, 0, 0, 1, 0, &mut sec);
    sh_entry(name_off[8], 1, 0x30, 0, off_comment as u64, comment.len() as u64, 0, 0, 1, 1, &mut sec);
    sh_entry(name_off[9], 2, 0, 0, off_symtab as u64, symtab.len() as u64, 12, nlocal as u32, 8, 24, &mut sec);
    sh_entry(name_off[10], 3, 0, 0, off_shstr as u64, shstr.len() as u64, 0, 0, 1, 0, &mut sec);
    sh_entry(name_off[11], 3, 0, 0, off_strtab as u64, strtab.len() as u64, 0, 0, 1, 0, &mut sec);
    w(off_sh, &sec, &mut f);
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_gfx1250_elf_kd_labels_p2align_and_signed_msgpack() {
        let asm = "\
.amdgcn_target \"amdgcn-amd-amdhsa--gfx1250\"
.text
.globl test_g1250_kern
.p2align 8
.type test_g1250_kern,@function
test_g1250_kern:
    s_cmp_eq_u32 s2, 0
    s_cbranch_scc1 .Ldone
.p2align 5
.Lloop:
    v_add_nc_u32 v0, v0, 1
    s_cbranch_scc0 .Lloop
.Ldone:
    s_endpgm
.Lfunc_end0:
    .size test_g1250_kern, .Lfunc_end0-test_g1250_kern

.rodata
.p2align 6
.amdhsa_kernel test_g1250_kern
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 32
    .amdhsa_user_sgpr_count 10
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 8
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 1
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 48
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_wavefront_size32 1
    .amdhsa_inst_pref_size 3
    .amdhsa_named_barrier_count 8
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 2
amdhsa.kernels:
  - .name: test_g1250_kern
    .symbol: test_g1250_kern.kd
    .kernarg_segment_size: 32
    .group_segment_fixed_size: 4096
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count: 48
    .vgpr_count: 64
    .max_flat_workgroup_size: 512
    .amdc_b_preshuffle: 1
    .amdc_out_type: -1
    .args:
      - .offset: 0
        .size: 8
        .value_kind: global_buffer
amdhsa.target: amdgcn-amd-amdhsa--gfx1250
...
.end_amdgpu_metadata
";
        let co = assemble(asm).expect("gfx1250_co::assemble");
        assert_eq!(&co[0..4], b"\x7fELF");
        assert_eq!(co[7], 0x40); // ELFOSABI_AMDGPU_HSA
        assert_eq!(co[8], 4);    // ELFABIVERSION_AMDGPU_HSA_V6
        let e_flags = u32::from_le_bytes(co[48..52].try_into().unwrap());
        assert_eq!(e_flags, 0x449); // EF_AMDGPU_MACH_AMDGCN_GFX1250 | EF_AMDGPU_FEATURE_SRAMECC_ANY_V4

        // Locate `.text` section header (index 6 in section table: null + 5 preceding sections)
        let shoff = u64::from_le_bytes(co[40..48].try_into().unwrap()) as usize;
        let text_sh = &co[shoff + 6 * 64 .. shoff + 7 * 64];
        let text_off = u64::from_le_bytes(text_sh[24..32].try_into().unwrap()) as usize;
        let text_sz = u64::from_le_bytes(text_sh[32..40].try_into().unwrap()) as usize;
        assert!(text_sz >= 128);

        // Last 64 bytes of `.text` are the 64B GFX12.5 Kernel Descriptor
        let kd = &co[text_off + text_sz - 64 .. text_off + text_sz];
        assert_eq!(u32::from_le_bytes(kd[0..4].try_into().unwrap()), 4096);
        assert_eq!(u32::from_le_bytes(kd[8..12].try_into().unwrap()), 32);
        // rsrc3: inst_pref_size=3 in [11:4], named_bar_cnt=ceil(8/4)=2 in [16:14]
        let rsrc3 = u32::from_le_bytes(kd[44..48].try_into().unwrap());
        assert_eq!((rsrc3 >> 4) & 0xff, 3);
        assert_eq!((rsrc3 >> 14) & 0x7, 2);
        // rsrc1: vgpr_blocks = ceil(64/16) - 1 = 3 in [5:0], sgpr_blocks = 0 in [9:6]
        let rsrc1 = u32::from_le_bytes(kd[48..52].try_into().unwrap());
        assert_eq!(rsrc1 & 0x3f, 3);
        assert_eq!((rsrc1 >> 6) & 0xf, 0);
        // rsrc2: user_sgpr_count=10 in [6:1]
        let rsrc2 = u32::from_le_bytes(kd[52..56].try_into().unwrap());
        assert_eq!((rsrc2 >> 1) & 0x3f, 10);
        // kernel_code_properties (kd[56..58]): user_sgpr_kernarg_segment_ptr (bit 3) | wavefront_size32 (bit 10)
        let props = u16::from_le_bytes(kd[56..58].try_into().unwrap());
        assert_ne!(props & (1 << 3), 0);
        assert_ne!(props & (1 << 10), 0, "ENABLE_WAVEFRONT_SIZE32 must be set");
        // kernarg_preload (kd[58..60]): length=8 dwords (bits 5:0), offset=0
        assert_eq!(u16::from_le_bytes(kd[58..60].try_into().unwrap()), 8);

        // Verify MsgPack `.amdc_out_type: -1` encoded as negative fixint `0xff` (not 9-byte u64)
        let note_sh = &co[shoff + 1 * 64 .. shoff + 2 * 64];
        let note_off = u64::from_le_bytes(note_sh[24..32].try_into().unwrap()) as usize;
        let note_sz = u64::from_le_bytes(note_sh[32..40].try_into().unwrap()) as usize;
        let note = &co[note_off .. note_off + note_sz];
        let key = b".amdc_out_type";
        let pos = note.windows(key.len()).position(|w| w == key).expect(".amdc_out_type present");
        assert_eq!(note[pos + key.len()], 0xff, "negative fixint -1 expected right after .amdc_out_type");
    }

    #[test]
    fn rejects_out_of_range_branch_and_invalid_p2align_and_encodes_str32() {
        // 1) MsgPack str32 (> 65535 bytes)
        let mut buf = Vec::new();
        let big = "x".repeat(65536);
        mp_str(&mut buf, &big);
        assert_eq!(buf[0], 0xdb);
        assert_eq!(u32::from_be_bytes(buf[1..5].try_into().unwrap()), 65536);
        assert_eq!(buf.len(), 5 + 65536);

        // 2) Out-of-range SOPP branch (> 32767 dwords) must return Err, not wrap to negative jump
        let mut huge = String::from(".text\n.globl k\nk:\n    s_branch .Lfar\n");
        for _ in 0..32768 {
            huge.push_str("    s_nop 0\n");
        }
        huge.push_str(".Lfar:\n    s_endpgm\n.size k, .-k\n.amdhsa_kernel k\n.end_amdhsa_kernel\n");
        let err = assemble(&huge).unwrap_err();
        assert!(err.contains("overflows i16"), "unexpected error: {err}");

        // 3) Invalid `.p2align` in `.text` (> 14) must return Err rather than silently skipping alignment
        let bad_align = ".text\n.globl k\nk:\n    .p2align 16\n    s_endpgm\n.size k, .-k\n.amdhsa_kernel k\n.end_amdhsa_kernel\n";
        assert!(assemble(bad_align).is_err());

        // 4) `.p2align 14` (16 KiB `.text` alignment) places `.text` at file offset 0x4000 and VA 0x4000 with sh_addralign=0x4000, p_align=0x4000
        let ok14 = ".text\n.globl k14\n.p2align 14\n.type k14,@function\nk14:\n    s_endpgm\n.size k14, .-k14\n.rodata\n.p2align 6\n.amdhsa_kernel k14\n.end_amdhsa_kernel\n";
        let co14 = assemble(ok14).expect("assemble .p2align 14");
        let shoff = u64::from_le_bytes(co14[40..48].try_into().unwrap()) as usize;
        let text_sh = &co14[shoff + 6 * 64 .. shoff + 7 * 64];
        assert_eq!(u64::from_le_bytes(text_sh[16..24].try_into().unwrap()), 0x4000);
        assert_eq!(u64::from_le_bytes(text_sh[24..32].try_into().unwrap()), 0x4000);
        assert_eq!(u64::from_le_bytes(text_sh[48..56].try_into().unwrap()), 0x4000);
        let text_ph = &co14[64 + 2 * 56 .. 64 + 3 * 56];
        assert_eq!(u64::from_le_bytes(text_ph[8..16].try_into().unwrap()), 0x4000);
        assert_eq!(u64::from_le_bytes(text_ph[16..24].try_into().unwrap()), 0x4000);
        assert_eq!(u64::from_le_bytes(text_ph[48..56].try_into().unwrap()), 0x4000);
    }
}
