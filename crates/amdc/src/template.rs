//! Verified multi-parameter shape & binary `.co` templates (`docs/compile-time.md` section 10):
//! - Supports both `gfx950` and `gfx1250` targets, and 1..K varying scalar parameters (`params: Vec<String>`, affine holes `b + sum_j a_j * p_j`).
//! - Every point in the declared domain is compiled with the full pipeline (`CompileOptions { verify: true }`), checked with `gpu_verify::verify_ir`,
//!   and assembled in-process to `.co` bytes (`gfx950_co::assemble` / `gfx1250_co::assemble`).
//! - Points are grouped into verified affine classes; within each constant-length `.co` subgroup, direct byte-level immediate patch slots
//!   (`BinPatch`: 1/2/4/8-byte little-endian affine slots on `base_co`) are synthesized and **exhaustively verified byte-for-byte** against the
//!   full compile's `.co` at every point in the subgroup.
//! - On a runtime hit (`lookup_fast`), `.co` instantiation is a single `Vec<u8>` clone + in-place immediate patch (~20–100 us, zero `dsl-build`,
//!   zero `verify_ir` re-walk, zero text re-parsing or re-assembly), while `.s` instantiation (when requested) uses pre-segmented line slices.

use crate::jit::{assemble_inproc, resources, Resources};
use std::collections::HashMap;
use std::fs;
use std::sync::{Arc, Mutex};

/// The integer literals of a line: (byte start, byte end, value, hex width when written in hex).
fn literals(line: &str) -> Vec<(usize, usize, i128, Option<usize>)> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let neg = c == b'-' && i + 1 < b.len() && b[i + 1].is_ascii_digit();
        if c.is_ascii_digit() || neg {
            let prev = if i == 0 { b' ' } else { b[i - 1] };
            let start = i;
            let mut j = if neg { i + 1 } else { i };
            let hex = j + 1 < b.len() && b[j] == b'0' && (b[j + 1] == b'x' || b[j + 1] == b'X');
            let (digits_start, mut val): (usize, i128);
            if hex {
                j += 2;
                digits_start = j;
                while j < b.len() && b[j].is_ascii_hexdigit() {
                    j += 1;
                }
                val = i128::from_str_radix(&line[digits_start..j], 16).unwrap_or(0);
            } else {
                digits_start = j;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                val = line[digits_start..j].parse::<i128>().unwrap_or(0);
            }
            if neg {
                val = -val;
            }
            let next = if j < b.len() { b[j] } else { b' ' };
            let ident_before = prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'[' || prev == b'.';
            let ident_after = next.is_ascii_alphanumeric() || next == b'_' || next == b':' || next == b']' || next == b'.';
            if !ident_before && !ident_after && j > digits_start {
                out.push((start, j, val, if hex { Some(j - digits_start) } else { None }));
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    out
}

fn mask(line: &str) -> String {
    let mut s = String::with_capacity(line.len());
    let mut at = 0;
    for (a, b, _, _) in literals(line) {
        s.push_str(&line[at..a]);
        s.push('#');
        at = b;
    }
    s.push_str(&line[at..]);
    s
}

/// Multilinear monomial features of `vals` (subsets of size 1, 2, 3): for `d = 1`, `[v0]`; for `(m, n, k)`, `[m, n, k, m*n, m*k, n*k, m*n*k]`,
/// capturing strides (`k`), tile grids (`m * n`), and MUBUF `num_records` / tensor byte extents (`m * k`, `n * k`, `m * n`) exactly!
fn features_len(d: usize) -> usize {
    let c2 = d.saturating_mul(d.saturating_sub(1)) / 2;
    let c3 = if d >= 3 { d * (d - 1) * (d - 2) / 6 } else { 0 };
    d + c2 + c3
}

fn features_checked(vals: &[i64]) -> Option<Vec<i128>> {
    let d = vals.len();
    let mut out = Vec::with_capacity(features_len(d));
    for i in 0..d {
        out.push(vals[i] as i128);
    }
    for i in 0..d {
        for j in i + 1..d {
            out.push((vals[i] as i128).checked_mul(vals[j] as i128)?);
        }
    }
    for i in 0..d {
        for j in i + 1..d {
            for k in j + 1..d {
                let p = (vals[i] as i128).checked_mul(vals[j] as i128)?.checked_mul(vals[k] as i128)?;
                out.push(p);
            }
        }
    }
    Some(out)
}

fn features(vals: &[i64]) -> Vec<i128> {
    features_checked(vals).unwrap_or_default()
}

#[derive(Clone, Debug)]
pub struct Hole {
    pub line: usize,
    pub ordinal: usize,
    /// Numerator coefficients per multilinear feature in `features(vals)`, divided by `den` (`>= 1`).
    pub coeffs: Vec<i128>,
    pub b: i128,
    pub den: i128,
}

impl Hole {
    #[inline]
    fn eval_checked(&self, vals: &[i64]) -> Option<i128> {
        let num = if vals.len() == 1 && self.coeffs.len() == 1 {
            self.b.checked_add(self.coeffs[0].checked_mul(vals[0] as i128)?)?
        } else {
            let fs = features_checked(vals)?;
            if self.coeffs.len() > fs.len() {
                return None;
            }
            let mut s = self.b;
            for (a, f) in self.coeffs.iter().zip(&fs) {
                s = s.checked_add(a.checked_mul(*f)?)?;
            }
            s
        };
        (self.den > 0 && num % self.den == 0).then(|| num / self.den)
    }
}

/// Pre-segmented line hole for zero-reparse `.s` instantiation: `prefix` before each hole, `(hole_idx, hex_width)`, and `tail` after the last hole.
#[derive(Clone, Debug)]
struct PrePiece {
    before: String,
    hole_idx: usize,
    hexw: Option<usize>,
}

#[derive(Clone, Debug)]
enum PreLine {
    Plain(String),
    Patched { pieces: Vec<PrePiece>, tail: String },
}

/// Direct binary `.co` immediate patch slot: `width` in `{1, 2, 4, 8}` bytes little-endian at `offset`.
#[derive(Clone, Debug)]
pub struct BinSlot {
    pub offset: u32,
    pub width: u8,
    pub coeffs: Vec<i128>,
    pub b: i128,
    pub den: i128,
}

impl BinSlot {
    #[inline]
    fn eval_checked(&self, vals: &[i64]) -> Option<i128> {
        let num = if vals.len() == 1 && self.coeffs.len() == 1 {
            self.b.checked_add(self.coeffs[0].checked_mul(vals[0] as i128)?)?
        } else {
            let fs = features_checked(vals)?;
            if self.coeffs.len() > fs.len() {
                return None;
            }
            let mut s = self.b;
            for (a, f) in self.coeffs.iter().zip(&fs) {
                s = s.checked_add(a.checked_mul(*f)?)?;
            }
            s
        };
        (self.den > 0 && num % self.den == 0).then(|| num / self.den)
    }
}

#[derive(Clone, Debug)]
pub struct BinPatch {
    pub base_co: Vec<u8>,
    pub slots: Vec<BinSlot>,
}

impl BinPatch {
    pub fn instantiate_checked(&self, vals: &[i64]) -> Option<Vec<u8>> {
        let mut out = self.base_co.clone();
        for sl in &self.slots {
            let off = sl.offset as usize;
            let w = sl.width as usize;
            let dst = out.get_mut(off..off.checked_add(w)?)?;
            let v = sl.eval_checked(vals)?;
            match sl.width {
                1 => {
                    if !(i8::MIN as i128..=u8::MAX as i128).contains(&v) {
                        return None;
                    }
                    dst[0] = (v as i64) as u8;
                }
                2 => {
                    if !(i16::MIN as i128..=u16::MAX as i128).contains(&v) {
                        return None;
                    }
                    dst.copy_from_slice(&((v as i64) as u16).to_le_bytes());
                }
                4 => {
                    if !(i32::MIN as i128..=u32::MAX as i128).contains(&v) {
                        return None;
                    }
                    dst.copy_from_slice(&((v as i64) as u32).to_le_bytes());
                }
                8 => {
                    if !(i64::MIN as i128..=u64::MAX as i128).contains(&v) {
                        return None;
                    }
                    dst.copy_from_slice(&(v as i64).to_le_bytes());
                }
                _ => return None,
            }
        }
        Some(out)
    }

    pub fn instantiate(&self, vals: &[i64]) -> Vec<u8> {
        self.instantiate_checked(vals).unwrap_or_default()
    }
}

/// One verified group: base assembly, affine holes, optional binary `.co` patcher, verified domain, embedded IR certificate ledger, and resources.
#[derive(Clone, Debug)]
pub struct Class {
    pub lines: Vec<String>,
    pre: Vec<PreLine>,
    pub holes: Vec<Hole>,
    /// 1D compressed ranges `(lo, hi, step)` when `params.len() == 1`.
    pub ranges: Vec<(i64, i64, i64)>,
    /// Sorted parameter tuples when `params.len() > 1`.
    pub points: Vec<Vec<i64>>,
    pub ledger: [usize; 5],
    pub res: Resources,
    pub bin: Option<BinPatch>,
}

#[derive(Clone, Debug)]
pub struct Template {
    pub kernel: String,
    pub target: String,
    pub params: Vec<String>,
    /// the other bindings, sorted
    pub fixed: Vec<(String, String)>,
    pub backend: String,
    pub classes: Vec<Class>,
}

#[derive(Debug)]
pub struct Hit {
    pub asm: Option<String>,
    pub co: Option<Vec<u8>>,
    pub res: Resources,
    pub ledger: [usize; 5],
    pub target: String,
}

fn build_pre(lines: &[String], holes: &[Hole]) -> Option<Vec<PreLine>> {
    let mut by_line: HashMap<usize, Vec<(usize, &Hole)>> = HashMap::new();
    for (hi, h) in holes.iter().enumerate() {
        if h.line >= lines.len() {
            return None;
        }
        by_line.entry(h.line).or_default().push((hi, h));
    }
    let mut out = Vec::with_capacity(lines.len());
    for (li, line) in lines.iter().enumerate() {
        match by_line.get(&li) {
            None => out.push(PreLine::Plain(line.clone())),
            Some(hs) => {
                let lits = literals(line);
                let mut pieces = Vec::with_capacity(hs.len());
                let mut cur = String::new();
                let mut at = 0usize;
                for (k, (a, b, _, hexw)) in lits.iter().enumerate() {
                    cur.push_str(&line[at..*a]);
                    if let Some(&(hi, _)) = hs.iter().find(|(_, h)| h.ordinal == k) {
                        pieces.push(PrePiece { before: std::mem::take(&mut cur), hole_idx: hi, hexw: *hexw });
                    } else {
                        cur.push_str(&line[*a..*b]);
                    }
                    at = *b;
                }
                if pieces.len() != hs.len() {
                    return None;
                }
                cur.push_str(&line[at..]);
                out.push(PreLine::Patched { pieces, tail: cur });
            }
        }
    }
    Some(out)
}

impl Class {
    pub fn contains(&self, v: i64) -> bool {
        self.ranges.iter().any(|&(lo, hi, st)| v >= lo && v <= hi && (v - lo) % st.max(1) == 0)
    }

    pub fn contains_nd(&self, vals: &[i64]) -> bool {
        if vals.len() == 1 && !self.ranges.is_empty() {
            self.contains(vals[0])
        } else {
            self.points.binary_search_by(|p| p.as_slice().cmp(vals)).is_ok()
        }
    }

    pub fn instantiate(&self, v: i64) -> String {
        self.instantiate_nd(&[v])
    }

    pub fn instantiate_checked(&self, vals: &[i64]) -> Option<String> {
        use std::fmt::Write;
        let cap: usize = self.lines.iter().map(|l| l.len() + 2).sum();
        let mut out = String::with_capacity(cap);
        for pl in &self.pre {
            match pl {
                PreLine::Plain(s) => {
                    out.push_str(s);
                    out.push('\n');
                }
                PreLine::Patched { pieces, tail } => {
                    for pc in pieces {
                        out.push_str(&pc.before);
                        let val = self.holes.get(pc.hole_idx)?.eval_checked(vals)?;
                        match pc.hexw {
                            Some(w) => {
                                let (sign, mag) = if val < 0 { ("-", val.unsigned_abs()) } else { ("", val as u128) };
                                let _ = write!(&mut out, "{sign}0x{mag:0w$x}", w = w);
                            }
                            None => {
                                let _ = write!(&mut out, "{val}");
                            }
                        }
                    }
                    out.push_str(tail);
                    out.push('\n');
                }
            }
        }
        Some(out)
    }

    pub fn instantiate_nd(&self, vals: &[i64]) -> String {
        self.instantiate_checked(vals).unwrap_or_default()
    }

    pub fn instantiate_co(&self, target: &str, vals: &[i64]) -> Result<Vec<u8>, String> {
        if let Some(bin) = &self.bin {
            bin.instantiate_checked(vals).ok_or_else(|| "binary template slot evaluation failed".to_string())
        } else {
            let asm = self.instantiate_checked(vals).ok_or_else(|| "asm template hole evaluation failed".to_string())?;
            assemble_inproc(target, &asm)
        }
    }
}

fn parse_val(s: &str) -> Option<i64> {
    let t = s.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => i64::from_str_radix(h, 16).ok(),
        None => t.parse::<i64>().ok(),
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

#[derive(Clone, Copy)]
struct Rat(i128, i128); // num, den > 0

impl Rat {
    fn from_i(x: i128) -> Self { Self(x, 1) }
    fn norm(n: i128, d: i128) -> Option<Self> {
        if d == 0 { return None; }
        let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
        let g = gcd(n, d);
        Some(Self(n / g, d / g))
    }
    fn sub(self, o: Self) -> Option<Self> {
        Self::norm(self.0.checked_mul(o.1)?.checked_sub(o.0.checked_mul(self.1)?)?, self.1.checked_mul(o.1)?)
    }
    fn mul(self, o: Self) -> Option<Self> {
        Self::norm(self.0.checked_mul(o.0)?, self.1.checked_mul(o.1)?)
    }
    fn div(self, o: Self) -> Option<Self> {
        if o.0 == 0 { return None; }
        Self::norm(self.0.checked_mul(o.1)?, self.1.checked_mul(o.0)?)
    }
}

/// Selects `i0 = rem[0]` and up to `fdim` affinely independent feature vectors `feats[idx] - feats[i0]`.
fn pick_basis(feats: &[Vec<i128>], rem: &[usize]) -> (usize, Vec<usize>) {
    let i0 = rem[0];
    let p0 = &feats[i0];
    let d = p0.len();
    let mut chosen: Vec<usize> = Vec::new();
    let mut rows: Vec<Vec<Rat>> = Vec::new();
    let mut pivs: Vec<usize> = Vec::new();
    for &idx in &rem[1..] {
        if chosen.len() == d {
            break;
        }
        let mut v: Vec<Rat> = (0..d).map(|c| Rat::from_i(feats[idx][c] - p0[c])).collect();
        let mut ok = true;
        for (r, &pc) in rows.iter().zip(&pivs) {
            let f = v[pc];
            if f.0 != 0 {
                for c in 0..d {
                    let Some(m) = f.mul(r[c]) else { ok = false; break };
                    let Some(s) = v[c].sub(m) else { ok = false; break };
                    v[c] = s;
                }
            }
            if !ok { break; }
        }
        if !ok { continue; }
        if let Some(pc) = (0..d).find(|&c| v[c].0 != 0) {
            let inv = v[pc];
            if let Some(normed) = (0..d).map(|c| v[c].div(inv)).collect::<Option<Vec<_>>>() {
                chosen.push(idx);
                rows.push(normed);
                pivs.push(pc);
            }
        }
    }
    (i0, chosen)
}

/// Solves `(f^{(k)} - f^{(0)}) . a = y_k - y_0` over Q, returning `(coeffs_num, b_num, common_den)` so `(b_num + coeffs_num . f) / common_den` is exact (handles sub-byte / tile-divided strides like `k / 32`).
fn solve_affine(p0: &[i128], p_basis: &[&[i128]], y0: i128, ys: &[i128]) -> Option<(Vec<i128>, i128, i128)> {
    let d = p0.len();
    let r = p_basis.len();
    if r == 0 {
        return None;
    }
    let mut mat: Vec<Vec<Rat>> = (0..r)
        .map(|k| {
            let mut row: Vec<Rat> = (0..d).map(|c| Rat::from_i(p_basis[k][c] - p0[c])).collect();
            row.push(Rat::from_i(ys[k] - y0));
            row
        })
        .collect();
    let mut piv_col = Vec::with_capacity(r);
    let mut row_i = 0usize;
    for c in 0..d {
        if row_i >= r { break; }
        let Some(sel) = (row_i..r).find(|&ri| mat[ri][c].0 != 0) else { continue };
        mat.swap(row_i, sel);
        let pv = mat[row_i][c];
        for j in c..=d {
            mat[row_i][j] = mat[row_i][j].div(pv)?;
        }
        for ri in 0..r {
            if ri != row_i && mat[ri][c].0 != 0 {
                let f = mat[ri][c];
                for j in c..=d {
                    let m = f.mul(mat[row_i][j])?;
                    mat[ri][j] = mat[ri][j].sub(m)?;
                }
            }
        }
        piv_col.push((row_i, c));
        row_i += 1;
    }
    for ri in row_i..r {
        if mat[ri][d].0 != 0 {
            return None;
        }
    }
    let mut rats = vec![Rat::from_i(0); d];
    for (ri, c) in piv_col {
        rats[c] = mat[ri][d];
    }
    let mut b_rat = Rat::from_i(y0);
    for (a, &x) in rats.iter().zip(p0) {
        let term = a.mul(Rat::from_i(x))?;
        b_rat = b_rat.sub(term)?;
    }
    let mut den: i128 = b_rat.1;
    for a in &rats {
        let g = gcd(den, a.1);
        den = den.checked_div(g)?.checked_mul(a.1)?;
    }
    let mut coeffs = Vec::with_capacity(d);
    for a in &rats {
        coeffs.push(a.0.checked_mul(den / a.1)?);
    }
    let b = b_rat.0.checked_mul(den / b_rat.1)?;
    Some((coeffs, b, den))
}

#[derive(Clone)]
pub struct Sample {
    pub vals: Vec<i64>,
    pub asm: String,
    pub co: Option<Vec<u8>>,
    pub ledger: [usize; 5],
}

fn read_le_signed(bytes: &[u8], off: usize, width: u8) -> i128 {
    match width {
        1 => (bytes[off] as i8) as i128,
        2 => i16::from_le_bytes([bytes[off], bytes[off + 1]]) as i128,
        4 => i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as i128,
        8 => i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as i128,
        _ => 0,
    }
}

fn read_le_unsigned(bytes: &[u8], off: usize, width: u8) -> i128 {
    match width {
        1 => bytes[off] as i128,
        2 => u16::from_le_bytes([bytes[off], bytes[off + 1]]) as i128,
        4 => u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as i128,
        8 => u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as i128,
        _ => 0,
    }
}

/// Attempts to synthesize a verified `BinPatch` for members `valid` (all having equal `co.len()`). Every member in `valid` is checked byte-for-byte!
fn synthesize_bin_patch(samples: &[Sample], feats: &[Vec<i128>], valid: &[usize]) -> Option<BinPatch> {
    let co0 = samples[*valid.first()?].co.as_ref()?;
    if valid.len() == 1 {
        return Some(BinPatch { base_co: co0.clone(), slots: Vec::new() });
    }
    let len = co0.len();
    if valid.iter().any(|&i| samples[i].co.as_ref().map_or(true, |c| c.len() != len)) {
        return None;
    }
    let mut diff = vec![false; len];
    for &i in &valid[1..] {
        let ci = samples[i].co.as_ref()?;
        for k in 0..len {
            if ci[k] != co0[k] {
                diff[k] = true;
            }
        }
    }
    let (i0, basis) = pick_basis(feats, valid);
    if basis.is_empty() {
        return None;
    }
    let p0 = feats[i0].as_slice();
    let pb: Vec<&[i128]> = basis.iter().map(|&bi| feats[bi].as_slice()).collect();
    let base_co = samples[i0].co.as_ref()?.clone();

    let mut slots = Vec::new();
    let mut w = 0usize;
    while w + 4 <= len {
        if !(diff[w] || diff[w + 1] || diff[w + 2] || diff[w + 3]) {
            w += 4;
            continue;
        }
        // Every AMDGPU instruction word and 32-bit literal is 4-byte aligned: try full 4-byte LE word first, else two 2-byte halves (signed `simm16` crossing 0) or 1-byte slots.
        let try_slot = |off: usize, width: u8| -> Option<BinSlot> {
            let solved = [true, false].into_iter().find_map(|signed| {
                let rd = |b: &[u8]| if signed { read_le_signed(b, off, width) } else { read_le_unsigned(b, off, width) };
                let y0 = rd(&base_co);
                let ys: Vec<i128> = basis.iter().map(|&bi| rd(samples[bi].co.as_ref().unwrap())).collect();
                solve_affine(p0, &pb, y0, &ys)
            })?;
            let sl = BinSlot { offset: off as u32, width, coeffs: solved.0, b: solved.1, den: solved.2 };
            // Verify this single slot on all members of `valid` right away so we fall back to sub-words if e.g. signed `simm16` wrapped into bit 16
            let ok = valid.iter().all(|&i| {
                let want = &samples[i].co.as_ref().unwrap()[off..off + width as usize];
                let Some(v) = sl.eval_checked(&samples[i].vals) else { return false };
                match width {
                    1 => want[0] == (v as i64) as u8,
                    2 => want == ((v as i64) as u16).to_le_bytes(),
                    4 => want == ((v as i64) as u32).to_le_bytes(),
                    _ => false,
                }
            });
            ok.then_some(sl)
        };
        if let Some(sl) = try_slot(w, 4) {
            slots.push(sl);
        } else {
            for h in [w, w + 2] {
                if diff[h] || diff[h + 1] {
                    if let Some(sl) = try_slot(h, 2) {
                        slots.push(sl);
                    } else {
                        for b_off in [h, h + 1] {
                            if diff[b_off] {
                                slots.push(try_slot(b_off, 1)?);
                            }
                        }
                    }
                }
            }
        }
        w += 4;
    }
    while w < len {
        if diff[w] {
            let solved = [true, false].into_iter().find_map(|signed| {
                let rd = |b: &[u8]| if signed { read_le_signed(b, w, 1) } else { read_le_unsigned(b, w, 1) };
                let y0 = rd(&base_co);
                let ys: Vec<i128> = basis.iter().map(|&bi| rd(samples[bi].co.as_ref().unwrap())).collect();
                solve_affine(p0, &pb, y0, &ys)
            })?;
            slots.push(BinSlot { offset: w as u32, width: 1, coeffs: solved.0, b: solved.1, den: solved.2 });
        }
        w += 1;
    }
    let patch = BinPatch { base_co, slots };
    // Exhaustive byte-for-byte verification on EVERY member of `valid`!
    for &i in valid {
        if patch.instantiate(&samples[i].vals) != *samples[i].co.as_ref().unwrap() {
            return None;
        }
    }
    Some(patch)
}

pub fn build_classes(texts: &[(i64, String)]) -> Vec<Class> {
    let samples: Vec<Sample> = texts
        .iter()
        .map(|(v, asm)| Sample { vals: vec![*v], co: assemble_inproc("auto", asm).ok(), asm: asm.clone(), ledger: [0; 5] })
        .collect();
    build_classes_samples(&samples, 1).0
}

pub fn build_classes_report(texts: &[(i64, String)]) -> (Vec<Class>, Vec<usize>, Vec<String>) {
    let samples: Vec<Sample> = texts
        .iter()
        .map(|(v, asm)| Sample { vals: vec![*v], co: assemble_inproc("auto", asm).ok(), asm: asm.clone(), ledger: [0; 5] })
        .collect();
    build_classes_samples(&samples, 1)
}

pub fn build_classes_samples(samples: &[Sample], d: usize) -> (Vec<Class>, Vec<usize>, Vec<String>) {
    // Group by (masked assembly skeleton, co byte length, IR certificate ledger) so binary `.co` patches stay constant-length within each regime!
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut index: HashMap<(Vec<String>, usize, [usize; 5]), usize> = HashMap::new();
    for (i, s) in samples.iter().enumerate() {
        let sk: Vec<String> = s.asm.lines().map(mask).collect();
        let co_len = s.co.as_ref().map_or(0, |c| c.len());
        let key = (sk, co_len, s.ledger);
        match index.get(&key) {
            Some(&g) => groups[g].1.push(i),
            None => {
                index.insert(key, groups.len());
                groups.push((co_len, vec![i]));
            }
        }
    }
    let mut sizes: Vec<usize> = groups.iter().map(|g| g.1.len()).collect();
    sizes.sort_by(|a, b| b.cmp(a));
    let feats: Vec<Vec<i128>> = samples.iter().map(|s| features(&s.vals)).collect();
    let mut classes = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    for (_, group) in groups {
        let mut remaining = group;
        while remaining.len() >= 2 {
            let (i0, basis) = pick_basis(&feats, &remaining);
            if basis.is_empty() {
                break;
            }
            let p0 = feats[i0].as_slice();
            let pb: Vec<&[i128]> = basis.iter().map(|&bi| feats[bi].as_slice()).collect();
            let l0: Vec<&str> = samples[i0].asm.lines().collect();
            let lb: Vec<Vec<&str>> = basis.iter().map(|&bi| samples[bi].asm.lines().collect()).collect();
            let mut holes = Vec::new();
            let mut lit_mismatch = false;
            for (li, &a_line) in l0.iter().enumerate() {
                let la = literals(a_line);
                if la.is_empty() {
                    continue;
                }
                let lbs: Vec<Vec<(usize, usize, i128, Option<usize>)>> = lb.iter().map(|lines| literals(lines[li])).collect();
                if lbs.iter().any(|v| v.len() != la.len()) {
                    lit_mismatch = true;
                    break;
                }
                for (k, x) in la.iter().enumerate() {
                    let ys: Vec<i128> = lbs.iter().map(|v| v[k].2).collect();
                    let all_eq = ys.iter().all(|&y| y == x.2);
                    if !all_eq {
                        if let Some((coeffs, b, den)) = solve_affine(p0, &pb, x.2, &ys) {
                            holes.push(Hole { line: li, ordinal: k, coeffs, b, den });
                        }
                    }
                }
            }
            if lit_mismatch {
                break;
            }
            let lines_vec: Vec<String> = l0.iter().map(|s| s.to_string()).collect();
            let Some(pre) = build_pre(&lines_vec, &holes) else { break };
            let res = resources(&samples[i0].asm);
            let mut class = Class {
                lines: lines_vec,
                pre,
                holes,
                ranges: Vec::new(),
                points: Vec::new(),
                ledger: samples[i0].ledger,
                res,
                bin: None,
            };
            let mut valid_idx: Vec<usize> = Vec::new();
            let mut rest: Vec<usize> = Vec::new();
            for &i in &remaining {
                let got = class.instantiate_nd(&samples[i].vals);
                if got == samples[i].asm {
                    valid_idx.push(i);
                } else {
                    if notes.len() < 3 {
                        let (x, y) = got
                            .lines()
                            .zip(samples[i].asm.lines())
                            .enumerate()
                            .find(|(_, (x, y))| x != y)
                            .map(|(k, (x, y))| (format!("line {k}: {x}"), y.to_string()))
                            .unwrap_or_default();
                        notes.push(format!("point {:?} is outside this regime: template {x} | compile {y}", samples[i].vals));
                    }
                    rest.push(i);
                }
            }
            if valid_idx.len() < 2 {
                // Peel `remaining[0]` as an exact verified singleton so remaining points can still form an affine class
                let s0 = remaining.remove(0);
                let l_vec: Vec<String> = samples[s0].asm.lines().map(|s| s.to_string()).collect();
                let pre0 = build_pre(&l_vec, &[]).unwrap_or_default();
                let res0 = resources(&samples[s0].asm);
                let bin0 = synthesize_bin_patch(samples, &feats, &[s0]);
                let (ranges, points) = if d == 1 { (vec![(samples[s0].vals[0], samples[s0].vals[0], 1)], Vec::new()) } else { (Vec::new(), vec![samples[s0].vals.clone()]) };
                classes.push(Class { lines: l_vec, pre: pre0, holes: Vec::new(), ranges, points, ledger: samples[s0].ledger, res: res0, bin: bin0 });
                continue;
            }
            class.bin = synthesize_bin_patch(samples, &feats, &valid_idx);
            if d == 1 {
                let mut vs: Vec<i64> = valid_idx.iter().map(|&i| samples[i].vals[0]).collect();
                vs.sort_unstable();
                class.ranges = compress(&vs);
            } else {
                let mut ps: Vec<Vec<i64>> = valid_idx.iter().map(|&i| samples[i].vals.clone()).collect();
                ps.sort();
                class.points = ps;
            }
            classes.push(class);
            remaining = rest;
        }
        for s0 in remaining {
            let l_vec: Vec<String> = samples[s0].asm.lines().map(|s| s.to_string()).collect();
            let pre0 = build_pre(&l_vec, &[]).unwrap_or_default();
            let res0 = resources(&samples[s0].asm);
            let bin0 = synthesize_bin_patch(samples, &feats, &[s0]);
            let (ranges, points) = if d == 1 { (vec![(samples[s0].vals[0], samples[s0].vals[0], 1)], Vec::new()) } else { (Vec::new(), vec![samples[s0].vals.clone()]) };
            classes.push(Class { lines: l_vec, pre: pre0, holes: Vec::new(), ranges, points, ledger: samples[s0].ledger, res: res0, bin: bin0 });
        }
    }
    (classes, sizes, notes)
}

fn compress(v: &[i64]) -> Vec<(i64, i64, i64)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        if i + 1 >= v.len() {
            out.push((v[i], v[i], 1));
            break;
        }
        let step = v[i + 1] - v[i];
        let mut j = i + 1;
        while j + 1 < v.len() && v[j + 1] - v[j] == step {
            j += 1;
        }
        out.push((v[i], v[j], step));
        i = j + 1;
    }
    out
}

// ------------------------------------------------------------------------------------------------------------------------------ storage

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0xf) as usize]);
    }
    String::from_utf8(out).unwrap()
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let b = s.trim().as_bytes();
    if b.len() % 2 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for chunk in b.chunks_exact(2) {
        out.push((val(chunk[0])? << 4) | val(chunk[1])?);
    }
    Some(out)
}

pub fn key_multi(target: &str, kernel: &str, fixed: &[(String, String)], params: &[String], backend: &str) -> String {
    let mut f = fixed.to_vec();
    f.sort();
    crate::md5::hex(
        format!(
            "{target}|{kernel}|{}|{}|{backend}",
            f.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join(","),
            params.join(",")
        )
        .as_bytes(),
    )
}

pub fn key(kernel: &str, fixed: &[(String, String)], param: &str, backend: &str) -> String {
    key_multi("gfx950", kernel, fixed, &[param.to_string()], backend)
}

pub fn write(dir: &str, t: &Template) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let mut body = String::new();
    body.push_str(&format!(
        "kernel {}\ntarget {}\nparams {}\nbackend {}\nfixed {}\nclasses {}\n",
        t.kernel,
        t.target,
        t.params.join(","),
        t.backend,
        t.fixed.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join(","),
        t.classes.len()
    ));
    for c in &t.classes {
        body.push_str("class\n");
        body.push_str(&format!("ledger {} {} {} {} {}\n", c.ledger[0], c.ledger[1], c.ledger[2], c.ledger[3], c.ledger[4]));
        body.push_str(&format!("res {} {} {} {} {}\n", c.res.lds_bytes, c.res.vgpr, c.res.agpr, c.res.sgpr, c.res.scratch_bytes));
        body.push_str(&format!("ranges {}\n", c.ranges.iter().map(|(a, b, st)| format!("{a}:{b}:{st}")).collect::<Vec<_>>().join(" ")));
        body.push_str(&format!(
            "points {}\n",
            c.points.iter().map(|p| p.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(" ")
        ));
        body.push_str(&format!("holes {}\n", c.holes.len()));
        for h in &c.holes {
            let cs = h.coeffs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
            body.push_str(&format!("hole {} {} {} {} {}\n", h.line, h.ordinal, cs, h.b, h.den));
        }
        match &c.bin {
            Some(bin) => {
                body.push_str(&format!("bin {}\n{}\n", bin.slots.len(), hex_encode(&bin.base_co)));
                for sl in &bin.slots {
                    let cs = sl.coeffs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                    body.push_str(&format!("bslot {} {} {} {} {}\n", sl.offset, sl.width, cs, sl.b, sl.den));
                }
            }
            None => body.push_str("bin none\n"),
        }
        body.push_str(&format!("lines {}\n", c.lines.len()));
        for l in &c.lines {
            body.push_str(l);
            body.push('\n');
        }
    }
    let digest = crate::sha256::hex(body.as_bytes());
    let s = format!("amdc-template 2\nsha256 {digest}\n{body}");
    let path = format!("{dir}/{}.tpl", key_multi(&t.target, &t.kernel, &t.fixed, &t.params, &t.backend));
    let tmp = format!("{path}.{}.tmp", std::process::id());
    fs::write(&tmp, s)?;
    let r = fs::rename(tmp, &path);
    // Invalidate cached directory index so newly written templates in the same process are visible immediately
    dir_cache().lock().unwrap().remove(dir);
    file_cache().lock().unwrap().remove(&path);
    r
}

fn parse(raw_text: &str) -> Option<Template> {
    let clean;
    let text = if raw_text.contains("\r\n") {
        clean = raw_text.replace("\r\n", "\n");
        clean.as_str()
    } else {
        raw_text
    };
    let rest = text.strip_prefix("amdc-template 2\n")?;
    let (sha_line, body) = rest.split_once('\n')?;
    let want_sha = sha_line.strip_prefix("sha256 ")?.trim();
    if want_sha.len() != 64 || crate::sha256::hex(body.as_bytes()) != want_sha {
        return None;
    }
    let mut it = body.lines();
    let kv = |l: Option<&str>, k: &str| l.and_then(|x| x.strip_prefix(k)).map(|x| x.trim().to_string());
    let kernel = kv(it.next(), "kernel ")?;
    let target = kv(it.next(), "target ")?;
    let params: Vec<String> = kv(it.next(), "params ")?.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().to_string()).collect();
    if params.is_empty() || params.len() > 8 {
        return None;
    }
    let n_feats = features_len(params.len());
    let backend = kv(it.next(), "backend ")?;
    let fixed_s = it.next()?.strip_prefix("fixed")?.trim().to_string();
    let fixed: Vec<(String, String)> = fixed_s.split(',').filter(|x| !x.is_empty()).filter_map(|x| x.split_once('=').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
    let n: usize = kv(it.next(), "classes ")?.parse().ok()?;
    let mut classes = Vec::new();
    for _ in 0..n {
        if it.next()? != "class" {
            return None;
        }
        let lg: Vec<usize> = kv(it.next(), "ledger ")?.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if lg.len() != 5 {
            return None;
        }
        let ledger = [lg[0], lg[1], lg[2], lg[3], lg[4]];
        let rv: Vec<u64> = kv(it.next(), "res ")?.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if rv.len() != 5 {
            return None;
        }
        let res = Resources { lds_bytes: rv[0], vgpr: rv[1], agpr: rv[2], sgpr: rv[3], scratch_bytes: rv[4] };
        let ranges: Vec<(i64, i64, i64)> = it
            .next()?
            .strip_prefix("ranges")?
            .split_whitespace()
            .filter_map(|r| {
                let p: Vec<&str> = r.split(':').collect();
                Some((p.first()?.parse().ok()?, p.get(1)?.parse().ok()?, p.get(2)?.parse().ok()?))
            })
            .collect();
        let points: Vec<Vec<i64>> = it
            .next()?
            .strip_prefix("points")?
            .split_whitespace()
            .filter_map(|pt| pt.split(',').map(|x| x.parse::<i64>().ok()).collect::<Option<Vec<_>>>().filter(|v| v.len() == params.len()))
            .collect();
        let nh: usize = kv(it.next(), "holes ")?.parse().ok()?;
        let mut holes = Vec::new();
        for _ in 0..nh {
            let p: Vec<&str> = it.next()?.strip_prefix("hole ")?.split_whitespace().collect();
            let coeffs: Vec<i128> = p.get(2)?.split(',').map(|x| x.parse::<i128>().ok()).collect::<Option<Vec<_>>>()?;
            let den: i128 = p.get(4).and_then(|x| x.parse().ok()).unwrap_or(1);
            if den <= 0 || !(coeffs.len() == 1 || coeffs.len() == n_feats) {
                return None;
            }
            holes.push(Hole { line: p.first()?.parse().ok()?, ordinal: p.get(1)?.parse().ok()?, coeffs, b: p.get(3)?.parse().ok()?, den });
        }
        let bin_hdr = kv(it.next(), "bin ")?;
        let bin = if bin_hdr == "none" {
            None
        } else {
            let nsl: usize = bin_hdr.parse().ok()?;
            let base_co = hex_decode(it.next()?)?;
            if base_co.len() < 64 || &base_co[0..4] != b"\x7fELF" {
                return None;
            }
            let mut slots = Vec::with_capacity(nsl);
            for _ in 0..nsl {
                let p: Vec<&str> = it.next()?.strip_prefix("bslot ")?.split_whitespace().collect();
                let offset: u32 = p.first()?.parse().ok()?;
                let width: u8 = p.get(1)?.parse().ok()?;
                let coeffs: Vec<i128> = p.get(2)?.split(',').map(|x| x.parse::<i128>().ok()).collect::<Option<Vec<_>>>()?;
                let b: i128 = p.get(3)?.parse().ok()?;
                let den: i128 = p.get(4).and_then(|x| x.parse().ok()).unwrap_or(1);
                let end = (offset as usize).checked_add(width as usize)?;
                if !matches!(width, 1 | 2 | 4 | 8) || end > base_co.len() || den <= 0 || !(coeffs.len() == 1 || coeffs.len() == n_feats) {
                    return None;
                }
                slots.push(BinSlot { offset, width, coeffs, b, den });
            }
            Some(BinPatch { base_co, slots })
        };
        let nl: usize = kv(it.next(), "lines ")?.parse().ok()?;
        let mut lines = Vec::with_capacity(nl);
        for _ in 0..nl {
            lines.push(it.next()?.to_string());
        }
        let pre = build_pre(&lines, &holes)?;
        classes.push(Class { lines, pre, holes, ranges, points, ledger, res, bin });
    }
    Some(Template { kernel, target, params, fixed, backend, classes })
}

fn file_cache() -> &'static Mutex<HashMap<String, Option<Arc<Template>>>> {
    static C: std::sync::OnceLock<Mutex<HashMap<String, Option<Arc<Template>>>>> = std::sync::OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

type DirIndex = HashMap<(String, String, String), Vec<Arc<Template>>>;

fn dir_cache() -> &'static Mutex<HashMap<String, Arc<DirIndex>>> {
    static D: std::sync::OnceLock<Mutex<HashMap<String, Arc<DirIndex>>>> = std::sync::OnceLock::new();
    D.get_or_init(|| Mutex::new(HashMap::new()))
}

fn load_file(path: &str) -> Option<Arc<Template>> {
    if let Some(t) = file_cache().lock().unwrap().get(path) {
        return t.clone();
    }
    let t = fs::read_to_string(path).ok().and_then(|s| parse(&s)).map(Arc::new);
    file_cache().lock().unwrap().insert(path.to_string(), t.clone());
    t
}

fn load_dir_index(dir: &str) -> Arc<DirIndex> {
    if let Some(idx) = dir_cache().lock().unwrap().get(dir) {
        return idx.clone();
    }
    let mut map: DirIndex = HashMap::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("tpl") {
                if let Some(t) = load_file(&p.to_string_lossy()) {
                    map.entry((t.kernel.clone(), t.target.clone(), t.backend.clone())).or_default().push(t);
                }
            }
        }
    }
    let arc = Arc::new(map);
    dir_cache().lock().unwrap().insert(dir.to_string(), arc.clone());
    arc
}

/// Fast multi-parameter lookup returning `.co` (via direct binary immediate patching!) and/or `.s`, plus cached `Resources` and `Ledger5`.
pub fn lookup_fast(dir: &str, target: &str, kernel: &str, spec: &[(String, String)], backend: &str, want_asm: bool, want_co: bool) -> Option<Hit> {
    let idx = load_dir_index(dir);
    let cands = idx.get(&(kernel.to_string(), target.to_string(), backend.to_string()))?;
    for t in cands {
        if spec.len() != t.params.len() + t.fixed.len() {
            continue;
        }
        let mut vals = Vec::with_capacity(t.params.len());
        let mut ok = true;
        for p in &t.params {
            match spec.iter().find(|(k, _)| k == p).and_then(|(_, v)| parse_val(v)) {
                Some(v) => vals.push(v),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let mut fixed: Vec<(String, String)> = spec.iter().filter(|(n, _)| !t.params.iter().any(|p| p == n)).cloned().collect();
        fixed.sort();
        if fixed != t.fixed {
            continue;
        }
        if let Some(c) = t.classes.iter().find(|c| c.contains_nd(&vals)) {
            let co = if want_co { Some(c.instantiate_co(&t.target, &vals).ok()?) } else { None };
            let asm = if want_asm { Some(c.instantiate_checked(&vals)?) } else { None };
            return Some(Hit { asm, co, res: c.res, ledger: c.ledger, target: t.target.clone() });
        }
    }
    None
}

/// The verified assembly of `kernel` at `spec` (`name=value` bindings) from the templates of `dir` (`gfx950` default).
pub fn lookup(dir: &str, kernel: &str, spec: &[(String, String)], backend: &str) -> Option<String> {
    let tgt = crate::jit::infer_target(None, kernel);
    lookup_fast(dir, tgt, kernel, spec, backend, true, false).and_then(|h| h.asm)
}

/// Builds a multi-parameter template for `(target, kernel, fixed, params)` over `points` on `jobs` threads.
pub fn build_multi(
    target: &str,
    kernel: &str,
    fixed: &[(String, String)],
    params: &[&str],
    points: &[Vec<i64>],
    jobs: usize,
) -> (Template, usize, usize, Vec<usize>, Vec<String>) {
    use amdgpu_codegen::gpu_verify::verify_ir;
    use amdgpu_codegen::{compile_target_with_options, CompileOptions};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tgt = crate::jit::infer_target(Some(target), kernel);
    let next = AtomicUsize::new(0);
    let samples: Mutex<Vec<Sample>> = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..jobs.max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(pt) = points.get(i) else { break };
                let mut spec = fixed.to_vec();
                for (p, &v) in params.iter().zip(pt) {
                    spec.push(((*p).to_string(), v.to_string()));
                }
                let Ok((f, _)) = crate::jitc::load(kernel, &spec, None) else { continue };
                let ir = verify_ir(&f);
                if !ir.errors().is_empty() {
                    continue;
                }
                let l = ir.ledger();
                let ledger = [l.assume_trusted, l.tile_trust, l.region_trust, l.asm_opaque, l.timing_trust];
                if let Ok(c) = compile_target_with_options(&f, tgt, "own", &CompileOptions { verify: true }) {
                    let co = assemble_inproc(tgt, &c.asm).ok();
                    samples.lock().unwrap().push(Sample { vals: pt.clone(), asm: c.asm, co, ledger });
                }
            });
        }
    });
    let mut samples = samples.into_inner().unwrap();
    samples.sort_by(|a, b| a.vals.cmp(&b.vals));
    let mut fx = fixed.to_vec();
    fx.sort();
    let compiled = samples.len();
    let (classes, sizes, notes) = build_classes_samples(&samples, params.len());
    (
        Template {
            kernel: kernel.to_string(),
            target: tgt.to_string(),
            params: params.iter().map(|s| (*s).to_string()).collect(),
            fixed: fx,
            backend: "own".into(),
            classes,
        },
        points.len(),
        compiled,
        sizes,
        notes,
    )
}

/// Builds the 1-parameter template of (`kernel`, `fixed` bindings, `param` over `lo..=hi` step `step`).
pub fn build(kernel: &str, fixed: &[(String, String)], param: &str, lo: i64, hi: i64, step: i64, jobs: usize) -> (Template, usize, usize, Vec<usize>, Vec<String>) {
    let tgt = crate::jit::infer_target(None, kernel);
    let st = step.max(1) as i128;
    let mut points = Vec::new();
    if hi >= lo {
        let count = ((hi as i128 - lo as i128) / st + 1).min(65536) as usize;
        points.reserve(count);
        for i in 0..count {
            points.push(vec![(lo as i128 + (i as i128) * st) as i64]);
        }
    }
    build_multi(tgt, kernel, fixed, &[param], &points, jobs)
}

fn parse_domain(params_n: usize, dom_s: &str) -> Option<Vec<Vec<i64>>> {
    if dom_s.contains(';') {
        // Explicit point list: `4096,4096,4096;8192,8192,8192;...`
        let mut pts = Vec::new();
        for item in dom_s.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let pt: Vec<i64> = item.split(',').map(|x| x.trim().parse::<i64>().ok()).collect::<Option<Vec<_>>>()?;
            if pt.len() != params_n {
                return None;
            }
            pts.push(pt);
            if pts.len() > 4096 {
                return None;
            }
        }
        return (!pts.is_empty()).then_some(pts);
    }
    // Comma-separated `lo:hi:step` per parameter (Cartesian product, capped at 4096 points BEFORE allocating)
    let specs: Vec<(i64, i64, i64)> = dom_s
        .split(',')
        .map(|part| {
            let v: Vec<i64> = part.split(':').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 3 && v[2] > 0 && v[1] >= v[0]).then(|| (v[0], v[1], v[2]))
        })
        .collect::<Option<Vec<_>>>()?;
    if specs.len() != params_n {
        return None;
    }
    let mut grid: Vec<Vec<i64>> = vec![Vec::new()];
    for (lo, hi, st) in specs {
        let span = (hi as i128 - lo as i128) / (st as i128) + 1;
        if span <= 0 || span > 4096 || (grid.len() as i128) * span > 4096 {
            return None;
        }
        let len = span as usize;
        let mut axis = Vec::with_capacity(len);
        for i in 0..len {
            axis.push((lo as i128 + (i as i128) * (st as i128)) as i64);
        }
        let mut next = Vec::with_capacity(grid.len() * len);
        for prefix in &grid {
            for &v in &axis {
                let mut p = prefix.clone();
                p.push(v);
                next.push(p);
            }
        }
        grid = next;
    }
    Some(grid)
}

/// `amdc template-build FILE --template-dir DIR [--jobs N]`: lines `kernel[@target]<TAB>name=v,..<TAB>p1[,p2..]<TAB>domain`.
pub fn build_file(file: &str, dir: &str, jobs: usize) -> Vec<String> {
    let text = fs::read_to_string(file).unwrap_or_default();
    let mut report = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 4 {
            report.push(format!("bad line: {l}"));
            continue;
        }
        let (kname, tgt_opt) = match f[0].trim().split_once('@') {
            Some((k, t)) => (k.trim(), Some(t.trim())),
            None => (f[0].trim(), None),
        };
        let tgt = crate::jit::infer_target(tgt_opt, kname);
        let fixed = if f[1].trim().is_empty() { Ok(Vec::new()) } else { amdgpu_dsl::specialize::parse_bindings(f[1]) };
        let params: Vec<&str> = f[2].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
        let points = parse_domain(params.len(), f[3].trim());
        let (Ok(fixed), false, Some(points)) = (fixed, params.is_empty(), points) else {
            report.push(format!("bad line: {l}"));
            continue;
        };
        let (t, n, ok, sizes, notes) = build_multi(tgt, kname, &fixed, &params, &points, jobs);
        let valid: usize = t
            .classes
            .iter()
            .map(|c| {
                if !c.ranges.is_empty() {
                    c.ranges.iter().map(|&(lo, hi, st)| ((hi - lo) / st.max(1) + 1) as usize).sum::<usize>()
                } else {
                    c.points.len()
                }
            })
            .sum();
        if !t.classes.is_empty() {
            let _ = write(dir, &t);
        }
        report.push(format!(
            "{} ({}) [{}]: {n} points, {ok} compiled, {} class(es), {valid} verified ({:.0} %); skeleton groups: {:?}",
            kname,
            tgt,
            params.join(","),
            t.classes.len(),
            100.0 * valid as f64 / n.max(1) as f64,
            &sizes[..sizes.len().min(8)]
        ));
        for n in notes {
            report.push(format!("    note: {n}"));
        }
    }
    report
}
