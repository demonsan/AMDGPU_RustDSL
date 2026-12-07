#!/usr/bin/env python3
"""CPU lane-level numerical model of the gfx1250 "fast" MLA kernels (docs/g1250-mla-v4.md section 9): independent-head decode (`mla_decode_g1250_qh<H>_ih[_p2]`,
`mla_decode_sparse_g1250_qh<H>_ih`) and the wide-tile prefill (`mla_prefill_g1250_{a8w8,bf16}_{bm128,m32x8}`). No GPU, no torch: numpy only.

What it models, lane by lane (32 lanes per wave, one numpy row per lane), with the address formulas of `crates/amdgpu-stage/src/attention/mla_v4/fast.rs`:
  * the LDS image the producers build: dense = one TDM tile per wave and page (the wave's rows of the 512-byte nope plane at pitch 528, of the 64-byte rope plane at pitch 64);
    sparse = the per-lane `global_load_async_to_lds_b128` destinations `slot + 16 tid + 16 w + 528 waves i` (nope) / `slot + 16 tid + 512 waves j` (rope); the 16-byte pad is NaN, so a
    read that lands in a pad poisons the result;
  * the matrix core: `D = A x B + C` with the VGPR layouts of the gfx1250 WMMA (C / D: VGPR i of lane l = row i + 8 (l / 16), column l % 16); the K order inside a WMMA is NOT assumed:
    A and B share ONE random bijection (lane half, position) -> k per call, so the model passes only when the kernel's A / B fragment pairing is consistent (every run draws a new one);
  * `ds_load_tr8_b64` with the mapping measured by `probe_g1250_tr8` (fetch lane f: byte b -> lane b + 8 ((f >> 2) & 1) + 16 (f >> 4), byte (f & 3) + 4 ((f >> 3) & 1));
  * the softmax exchange: ONE `v_permlane_xor_b32 .., 16, 32` (lane l reads lane l ^ 16) for the page maximum; the row sum is a per-lane partial combined once by one more xor-16;
  * O^T = V^T P^T: the accumulator has the head in lane % 16 and the value dims 16 d + 8 (lane / 16) + i in VGPR i, so alpha is a per-lane scalar.
Every case is checked against exact fp32 attention over the same (fp8-exact) operands: with P kept in fp32 (`exact_p`) the model must reproduce it to fp32 rounding (< 1e-5 relative:
the lane-level dataflow is exact); with P rounded to fp8 E4M3 (the kernels' numerics) the error stays inside the documented band (a few percent of the row maximum).

    python tools/mi450/g1250_model_mla_fast.py            # all cases
    python tools/mi450/g1250_model_mla_fast.py --quick    # fewer cases
"""
import argparse
import math
import sys

import numpy as np

ROW_LDS, PAGE_TOKENS, NOPE, ROPE, D = 528, 64, 512, 64, 576
NOPE_LDS = PAGE_TOKENS * ROW_LDS
PAGE_LDS = NOPE_LDS + PAGE_TOKENS * ROPE
PAGE_BYTES = PAGE_TOKENS * D
LOG2E = math.log2(math.e)
LANE = np.arange(32)
M_, G_ = LANE % 16, LANE // 16
RNG = np.random.default_rng(1234)


# ------------------------------------------------------------------ number formats
def fp8_e4m3(x):
    """Round to the nearest E4M3FN value (ties to even), saturating at 448."""
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.minimum(np.abs(x), 448.0)
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    e = np.maximum(e, -6.0)
    step = 2.0 ** (e - 3)
    q = np.round(a / step) * step  # numpy rounds half to even
    return s * np.minimum(q, 448.0)


def rand_fp8(*shape, scale=1.0):
    return fp8_e4m3(RNG.standard_normal(shape) * scale)


def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32)
    r = ((b >> 16) & 1) + 0x7FFF
    return ((b + r) & 0xFFFF0000).astype(np.uint32).view(np.float32).astype(np.float64)


# ------------------------------------------------------------------ the matrix core
def wmma(A, B, C, kappa):
    """A, B: [32][L] elements per lane (L = K / 2); kappa: [2][L] -> k (shared by A and B); C: [32][8] or None. Returns the C layout [32][8]."""
    K = 2 * A.shape[1]
    am = np.zeros((16, K))
    bm = np.zeros((K, 16))
    for l in range(32):
        am[l % 16, kappa[l // 16]] = A[l]
        bm[kappa[l // 16], l % 16] = B[l]
    d = am @ bm
    out = np.zeros((32, 8))
    for l in range(32):
        out[l] = d[8 * (l // 16):8 * (l // 16) + 8, l % 16]
    return out if C is None else out + C


def rand_kappa(K):
    perm = RNG.permutation(K)
    return perm.reshape(2, K // 2)


def tr8(lds, addrs):
    """ds_load_tr8_b64: fetch lane f reads 8 bytes at addrs[f]; result [32][8] (the measured mapping)."""
    res = np.zeros((32, 8))
    for f in range(32):
        e = lds[addrs[f]:addrs[f] + 8]
        dest = (8 * ((f >> 2) & 1) + np.arange(8)) + 16 * (f >> 4)
        k = (f & 3) + 4 * ((f >> 3) & 1)
        res[dest, k] = e
    return res


def xor16(v):
    return v[LANE ^ 16]


# ------------------------------------------------------------------ decode
class Case:
    pass


def make_dense(B, qh, ctx, last_tokens=None):
    c = Case()
    npages = (ctx + 63) // 64
    c.B, c.qh, c.ctx, c.npages = B, qh, ctx, npages
    c.P = B * npages + 3
    c.q = rand_fp8(B, qh, D, scale=4.0)
    c.kvpool = rand_fp8(c.P, PAGE_TOKENS, D, scale=4.0)
    # a shuffled page table
    perm = RNG.permutation(c.P)
    c.ptab = [perm[b * npages:(b + 1) * npages].copy() for b in range(B)]
    c.last = ctx - 64 * (npages - 1)
    c.qs, c.ks = 0.5, 0.25
    c.scale = 1.0 / math.sqrt(D)
    return c


def dense_ref(c, b):
    toks = np.concatenate([c.kvpool[p] for p in c.ptab[b]])[:c.ctx]
    s = (c.q[b] @ toks.T) * c.qs * c.ks * c.scale
    mx = s.max(1, keepdims=True)
    p = np.exp(s - mx)
    l = p.sum(1, keepdims=True)
    o = (p / l) @ toks[:, :NOPE] * c.ks
    return o, (mx[:, 0] + np.log(l[:, 0]))


def lds_dense_tile(c, b, tile, pages, nw, page_lo, page_last, slot):
    """The slot image after the TDM tiles of the tile: wave w copies its 64 / nw rows of the nope plane (pitch 528) and of the rope plane (pitch 64) of every page."""
    img = np.full(pages * PAGE_LDS, np.nan)
    rows_w = PAGE_TOKENS // nw
    for pg in range(pages):
        tp = tile * pages + page_lo + pg
        tc = min(tp, page_last)
        pool = c.kvpool[c.ptab[b][tc]]
        for w in range(nw):
            for r in range(rows_w):
                row = w * rows_w + r
                img[pg * PAGE_LDS + row * ROW_LDS: pg * PAGE_LDS + row * ROW_LDS + NOPE] = pool[row, :NOPE]
                img[pg * PAGE_LDS + NOPE_LDS + row * 64: pg * PAGE_LDS + NOPE_LDS + row * 64 + 64] = pool[row, NOPE:]
    return img


def lds_sparse_tile(pool, tab, pos0, pages, nw, last_start, rows, swa=None):
    """The slot image after the async gathers (one page): the kernel's destination formulas, literally, for every (wave, lane)."""
    assert pages == 1
    img = np.full(PAGE_LDS, np.nan)
    pc = min(pos0, last_start)
    cap = 4096 + 256
    for w in range(nw):
        for lane in range(32):
            tid = 32 * w + lane
            for i in range(PAGE_TOKENS // nw):
                ent = tab[int(np.clip(pc + w + nw * i, 0, cap - 64))] if pc + w + nw * i < len(tab) else -1
                row = int(np.clip(ent, 0, rows - 1))
                dst = tid * 16 + w * 16 + nw * i * ROW_LDS
                img[dst:dst + 16] = pool[row, 16 * lane:16 * lane + 16]
            for j in range(8 // nw):
                tl = pc + 8 * (w + nw * j) + (lane >> 2)
                ent = tab[tl] if tl < len(tab) else -1
                row = int(np.clip(ent, 0, rows - 1))
                dst = NOPE_LDS + tid * 16 + nw * j * 512
                # the row the destination belongs to must be the token the entry was read for
                assert (dst - NOPE_LDS) // 64 == 8 * (w + nw * j) + (lane >> 2)
                img[dst:dst + 16] = pool[row, 512 + 16 * (lane & 3):512 + 16 * (lane & 3) + 16]
    return img


def decode_wave(w, slots_imgs, q_heads, ntiles, ctxs, pages, cscale, valid=None, exact_p=False):
    """One head wave over every tile. slots_imgs: per tile LDS image. Returns (m, l_lanes, O tiles [32][lane][8])."""
    kb = M_ * ROW_LDS + G_ * 16
    rb = M_ * 64 + G_ * 16 + NOPE_LDS
    vrow = (LANE >> 3) * 4 + (LANE & 3)
    vb = vrow * ROW_LDS + ((LANE >> 2) & 1) * 8
    head = 16 * w + M_
    q = q_heads  # [qh][576]
    # the Q fragments: 4 x [32][64] (dims 128 f + 32 c + 16 g + e), rope [32][32]
    q_nope = []
    for f in range(4):
        fr = np.zeros((32, 64))
        for l in range(32):
            for c in range(4):
                d0 = 128 * f + 32 * c + 16 * G_[l]
                fr[l, 16 * c:16 * c + 16] = q[head[l], d0:d0 + 16]
        q_nope.append(fr)
    q_rope = np.zeros((32, 32))
    for l in range(32):
        for c in range(2):
            d0 = 512 + 32 * c + 16 * G_[l]
            q_rope[l, 16 * c:16 * c + 16] = q[head[l], d0:d0 + 16]
    m = np.full(32, -1e30)
    lsum = np.zeros(32)
    O = [np.zeros((32, 8)) for _ in range(32)]
    kap128, kap64, kap_pv = rand_kappa(128), rand_kappa(64), (rand_kappa(64) if pages == 1 else rand_kappa(128))
    nb = 4 * pages
    for t in range(ntiles):
        img = slots_imgs[t]
        masked = (t == ntiles - 1)
        S = []
        for jb in range(nb):
            pg, nt = jb // 4, jb % 4
            acc = None
            for f in range(4):
                a = np.zeros((32, 64))
                for l in range(32):
                    for c in range(4):
                        a0 = kb[l] + pg * PAGE_LDS + nt * 16 * ROW_LDS + f * 128 + c * 32
                        a[l, 16 * c:16 * c + 16] = img[a0:a0 + 16]
                acc = wmma(a, q_nope[f], acc, kap128)
            a = np.zeros((32, 32))
            for l in range(32):
                for c in range(2):
                    a0 = rb[l] + pg * PAGE_LDS + nt * 16 * 64 + c * 32
                    a[l, 16 * c:16 * c + 16] = img[a0:a0 + 16]
            acc = wmma(a, q_rope, acc, kap64)
            S.append(acc)
        x = []
        for jb in range(nb):
            for r in range(8):
                v = S[jb][:, r] * cscale
                tok = t * 64 * pages + 16 * jb + 8 * G_ + r
                if valid is not None:
                    e = valid[t][jb][:, r]
                    ok = e >= 0
                    if masked:
                        ok = ok & (tok < ctxs)
                    v = np.where(ok, v, -1e30)
                elif masked:
                    v = np.where(tok < ctxs, v, -1e30)
                x.append(v)
        x = np.array(x)  # [8 nb][32]
        mx = x.max(0)
        mt = np.maximum(mx, xor16(mx))
        m_new = np.maximum(m, mt)
        alpha = np.exp2(m - m_new)
        p = np.exp2(x - m_new)
        if valid is not None:
            ok_all = np.array([[(valid[t][jb][:, r] >= 0) & ((not masked) | (16 * jb + t * 64 * pages + 8 * G_ + r < ctxs)) for r in range(8)] for jb in range(nb)]).reshape(8 * nb, 32)
            p = np.where(ok_all, p, 0.0)
        lsum = lsum * alpha + p.sum(0)
        pq = p if exact_p else fp8_e4m3(p)
        pfrag = np.zeros((32, 8 * nb))
        for k in range(8 * nb):
            pfrag[:, k] = pq[k]  # position k = probability k (= 8 jb + r)
        for dt in range(32):
            O[dt] = O[dt] * alpha[:, None]
        for dt in range(32):
            a = np.zeros((32, 8 * nb))
            for pg in range(pages):
                for nt in range(4):
                    addrs = vb + pg * PAGE_LDS + nt * 16 * ROW_LDS + dt * 16
                    res = tr8(img, addrs)
                    a[:, 8 * (4 * pg + nt):8 * (4 * pg + nt) + 8] = res
            O[dt] = wmma(a, pfrag, O[dt], kap_pv)
        m = m_new
    return m, lsum, O


def finish_decode(m, lsum, O, ks):
    ltot = lsum + xor16(lsum)
    inv = ks / np.maximum(ltot, 1e-30)
    out = np.zeros((16, 512))
    for dt in range(32):
        for l in range(32):
            h, g = l % 16, l // 16
            out[h, 16 * dt + 8 * g:16 * dt + 8 * g + 8] = O[dt][l] * inv[l]
    lse = (m + np.log2(np.maximum(ltot, 1e-30))) * math.log(2.0)
    return out, lse[:16]


def run_dense(qh, B, ctx, pages, split_pps=None, exact_p=False):
    nw = qh // 16
    c = make_dense(B, qh, ctx)
    cscale = c.qs * c.ks * c.scale * LOG2E
    worst = 0.0
    worst_l = 0.0
    for b in range(B):
        o_ref, lse_ref = dense_ref(c, b)
        parts = [(0, c.npages)] if split_pps is None else [(s * split_pps, min((s + 1) * split_pps, c.npages)) for s in range((c.npages + split_pps - 1) // split_pps)]
        po, pl = [], []
        for lo, hi in parts:
            npl = max(hi - lo, 1)
            page_last = lo + npl - 1
            ctx_part = max(min(c.ctx, hi * 64) - lo * 64, 0)
            ntiles = (npl + pages - 1) // pages
            imgs = [lds_dense_tile(c, b, t, pages, nw, lo, page_last, t % 4) for t in range(ntiles)]
            out = np.zeros((qh, 512))
            lse = np.zeros(qh)
            for w in range(nw):
                m, ls, O = decode_wave(w, imgs, c.q[b], ntiles, ctx_part, pages, cscale, exact_p=exact_p)
                o, l = finish_decode(m, ls, O, c.ks)
                out[16 * w:16 * w + 16] = o
                lse[16 * w:16 * w + 16] = l
            po.append(out)
            pl.append(lse)
        # the split combine of mla_reduce (base-2 weights)
        if len(parts) == 1:
            o_m, l_m = po[0], pl[0]
        else:
            L = np.array(pl) * LOG2E
            mm = L.max(0)
            wgt = np.exp2(L - mm)
            o_m = sum(wgt[s][:, None] * po[s] for s in range(len(parts))) / wgt.sum(0)[:, None]
            l_m = (mm + np.log2(wgt.sum(0))) * math.log(2.0)
        worst = max(worst, np.abs(o_m - o_ref).max() / np.abs(o_ref).max())
        worst_l = max(worst_l, np.abs(l_m - lse_ref).max())
    return worst, worst_l


def run_sparse(qh, B, ktop, swa_len, exact_p=False, two_src=False):
    nw = qh // 16
    ntok = 3 * ktop
    pool = rand_fp8(ntok, D, scale=4.0)
    swa_pool = rand_fp8(ntok, D, scale=4.0) if two_src else None
    q = rand_fp8(B, qh, D, scale=4.0)
    qs, ks, scale = 0.5, 0.25, 1.0 / math.sqrt(D)
    cscale = qs * ks * scale * LOG2E
    ctx = ktop + (swa_len if two_src else 0)
    npages = (ctx + 63) // 64
    worst = worst_l = 0.0
    for b in range(B):
        idx = RNG.integers(0, ntok, size=ktop)
        idx[RNG.random(ktop) < 0.15] = -1  # absent entries
        tab = list(idx)
        if two_src:
            tab += [b * 0 + j for j in range(swa_len)]
        tab += [-1] * (4096 + 256 - len(tab))
        rows_of = lambda e, pos: (pool[max(e, 0)] if (pos < ktop or not two_src) else swa_pool[max(e, 0)])
        # reference: valid tokens only
        sel = [(pos, e) for pos, e in enumerate(tab[:ctx]) if e >= 0]
        kt = np.array([rows_of(e, pos) for pos, e in sel])
        s = (q[b] @ kt.T) * qs * ks * scale
        mx = s.max(1, keepdims=True)
        p = np.exp(s - mx)
        l = p.sum(1, keepdims=True)
        o_ref = (p / l) @ kt[:, :NOPE] * ks
        lse_ref = mx[:, 0] + np.log(l[:, 0])
        last_start = (npages - 1) * 64
        imgs = []
        valids = []
        for t in range(npages):
            pos0 = t * 64
            # the page's source pool: wave-uniform select of the page start (2-source)
            if two_src and pos0 >= ktop:
                img = lds_sparse_tile(swa_pool, tab, pos0, 1, nw, last_start, ntok)
            else:
                img = lds_sparse_tile(pool, tab, pos0, 1, nw, last_start, ntok)
            imgs.append(img)
            vt = []
            for jb in range(4):
                ent = np.zeros((32, 8), dtype=np.int64)
                for l_ in range(32):
                    for r in range(8):
                        pos = pos0 + 16 * jb + 8 * G_[l_] + r
                        ent[l_, r] = tab[pos] if pos < len(tab) else -1
                vt.append(ent)
            valids.append(vt)
        out = np.zeros((qh, 512))
        lse = np.zeros(qh)
        for w in range(nw):
            m, ls, O = decode_wave(w, imgs, q[b], npages, ctx, 1, cscale, valid=valids, exact_p=exact_p)
            o, lv = finish_decode(m, ls, O, ks)
            out[16 * w:16 * w + 16] = o
            lse[16 * w:16 * w + 16] = lv
        worst = max(worst, np.abs(out - o_ref).max() / np.abs(o_ref).max())
        worst_l = max(worst_l, np.abs(lse - lse_ref).max())
    return worst, worst_l


# ------------------------------------------------------------------ prefill
def run_prefill(fp8, qt, S, causal, sparse_topk=0, exact_p=False):
    """One CTA of the fast prefill (head 0 of batch 0): 8 waves x qt tiles of 16 queries; K 192 / V 128 per key; the padded TDM layout of the K / V tiles."""
    BM = 128 * qt
    assert S % 64 == 0 and S >= BM
    hd, vd = 192, 128
    esz = 1 if fp8 else 2
    krow_lds = (3 * 80) if fp8 else (3 * 144)
    vrow_lds = vd * esz + 16
    Q = rand_fp8(S, hd, scale=3.0) if fp8 else bf16(RNG.standard_normal((S, hd)))
    K = rand_fp8(S, hd, scale=3.0) if fp8 else bf16(RNG.standard_normal((S, hd)))
    V = rand_fp8(S, vd) if fp8 else bf16(RNG.standard_normal((S, vd)))
    qs = ks_ = vs = 1.0
    if fp8:
        qs, ks_, vs = 0.5, 0.25, 0.125
    scale = 1.0 / math.sqrt(hd)
    cscale = scale * LOG2E * (qs * ks_ if fp8 else 1.0)
    q0 = (S // BM - 1) * BM  # the last query block (the most keys for causal)
    nkb = S // 64
    if sparse_topk:
        keyblocks = list(RNG.choice(nkb, size=sparse_topk, replace=False))
        keyblocks[RNG.integers(sparse_topk)] = -1  # an absent block
    else:
        nkv = ((q0 // 64) + BM // 64) if causal else nkb
        keyblocks = list(range(nkv))
    # reference over the visited keys
    sel_keys = [kb * 64 + r for kb in keyblocks if kb >= 0 for r in range(64)]
    O_ref = np.zeros((BM, vd))
    L_ref = np.zeros(BM)
    for i in range(BM):
        qi = q0 + i
        keys = [k for k in sel_keys if (not causal) or k <= qi]
        s = (Q[qi] @ K[keys].T) * qs * ks_ * scale if keys else np.zeros(0)
        mx = s.max()
        p = np.exp(s - mx)
        O_ref[i] = (p / p.sum()) @ V[keys] * vs
        L_ref[i] = mx + math.log(p.sum())
    # the kernel
    nw = 8
    kap_qk = rand_kappa(64 if fp8 else 32)
    kap_pv = rand_kappa(64 if fp8 else 32)
    out = np.zeros((BM, vd))
    lse = np.zeros(BM)
    nch = 3 if fp8 else 6
    kofs = M_ * krow_lds + G_ * 32
    vl_fp8 = (((LANE >> 4) << 3) + (LANE & 3) + (((LANE >> 3) & 1) << 2)) * vrow_lds + (((LANE >> 2) & 1) << 3)
    # LDS images of K and V per visited block (the TDM rows with the pad: K: 16 bytes per 64 / 128 bytes, V: 16 bytes per row)
    def kv_images(kb):
        kimg = np.full(64 * krow_lds // esz, np.nan)
        vimg = np.full(64 * vrow_lds // esz, np.nan)
        for r in range(64):
            row = K[kb * 64 + r]
            base = r * krow_lds // esz
            seg = 64 // esz if fp8 else 64  # elements between pads: 64 B (fp8) / 128 B (bf16) = 64 elements
            seg = 64 if fp8 else 64
            for gseg in range(hd // seg):
                kimg[base + gseg * (seg + 16 // esz): base + gseg * (seg + 16 // esz) + seg] = row[gseg * seg:(gseg + 1) * seg]
            vimg[r * vrow_lds // esz: r * vrow_lds // esz + vd] = V[kb * 64 + r]
        return kimg, vimg
    imgs = {kb: kv_images(kb) for kb in keyblocks if kb >= 0}
    for w in range(nw):
        tiles = []
        for i in range(qt):
            qw = q0 + (w * qt + i) * 16
            qf = []
            W = 32 if fp8 else 16
            for c in range(nch):
                fr = np.zeros((32, W))
                for l in range(32):
                    d0 = (64 if fp8 else 32) * c + (32 if fp8 else 16) * G_[l]
                    fr[l] = Q[qw + M_[l], d0:d0 + W]
                qf.append(fr)
            tiles.append(dict(qw=qw, q=qf, m=np.full(32, -1e30), l=np.zeros(32), O=[np.zeros((32, 8)) for _ in range(8)]))
        for kbk in keyblocks:
            kb_ok = kbk >= 0
            kb = max(kbk, 0)
            kimg, vimg = imgs[kb] if kb_ok else imgs[next(k for k in keyblocks if k >= 0)]
            # K fragments per 16-key block j, chunk ci
            S_ = [[None] * 4 for _ in tiles]
            for j in range(4):
                fas = []
                for ci in range(nch):
                    ci_off = 80 * ci if fp8 else (ci // 2) * 144 + (ci % 2) * 64
                    fa = np.zeros((32, 32 if fp8 else 16))
                    for l in range(32):
                        lo = (kofs[l] + 16 * j * krow_lds + ci_off) // esz
                        n = 16 if fp8 else 8
                        fa[l] = np.concatenate([kimg[lo:lo + n], kimg[lo + n:lo + 2 * n]])
                    fas.append(fa)
                for ti, tl in enumerate(tiles):
                    acc = None
                    for ci in range(nch):
                        acc = wmma(fas[ci], tl["q"][ci], acc, kap_qk)
                    S_[ti][j] = acc
            alphas = []
            pas = []
            for ti, tl in enumerate(tiles):
                x = []
                for j in range(4):
                    for r in range(8):
                        v = S_[ti][j][:, r] * cscale
                        key = kb * 64 + 8 * G_ + 16 * j + r
                        ok = np.ones(32, bool) if kb_ok else np.zeros(32, bool)
                        if causal:
                            ok = ok & (key <= tl["qw"] + M_)
                        x.append(np.where(ok, v, -1e30))
                x = np.array(x)
                mt = np.maximum(x.max(0), xor16(x.max(0)))
                m_new = np.maximum(tl["m"], mt)
                alpha = np.exp2(tl["m"] - m_new)
                p = np.exp2(x - m_new)
                if sparse_topk or causal:
                    p = np.where(x > -1e29, p, 0.0)
                tl["l"] = tl["l"] * alpha + p.sum(0)
                tl["m"] = m_new
                pq = p if exact_p else (fp8_e4m3(p) if fp8 else bf16(p))
                pas.append(pq)
                alphas.append(alpha)
            # PV: O^T += V^T P^T
            for ti, tl in enumerate(tiles):
                tl["O"] = [o * alphas[ti][:, None] for o in tl["O"]]
            for nt in range(8):
                if fp8:
                    a = np.zeros((32, 32))
                    for jj in range(4):
                        addrs = vl_fp8 + 16 * jj * vrow_lds + 16 * nt
                        a[:, 8 * jj:8 * jj + 8] = tr8(vimg, addrs)
                    for ti, tl in enumerate(tiles):
                        pf = np.zeros((32, 32))
                        for k in range(32):
                            pf[:, k] = pas[ti][k]
                        tl["O"][nt] = wmma(a, pf, tl["O"][nt], kap_pv)
                else:
                    # tr16: the natural B fragment (lane (n, g): keys 8 g + j of the 16-key half, dim n); the fetch addresses are checked below
                    for e in range(2):
                        a = np.zeros((32, 16))
                        for h in range(2):
                            kk = 16 * (2 * e + h)
                            for l in range(32):
                                for jx in range(8):
                                    a[l, 8 * h + jx] = vimg[(kk + 8 * G_[l] + jx) * vrow_lds // esz + 16 * nt + M_[l]]
                        for ti, tl in enumerate(tiles):
                            pf = np.zeros((32, 16))
                            for dw in range(8):
                                blk = 2 * e + dw // 4
                                r0 = 2 * (dw % 4)
                                pf[:, 2 * dw] = pas[ti][8 * blk + r0]
                                pf[:, 2 * dw + 1] = pas[ti][8 * blk + r0 + 1]
                            tl["O"][nt] = wmma(a, pf, tl["O"][nt], kap_pv)
        for i, tl in enumerate(tiles):
            ltot = tl["l"] + xor16(tl["l"])
            inv = vs / np.maximum(ltot, 1e-30)
            for nt in range(8):
                for l in range(32):
                    qrow = (w * qt + i) * 16 + M_[l]
                    out[qrow, 16 * nt + 8 * G_[l]:16 * nt + 8 * G_[l] + 8] = tl["O"][nt][l] * inv[l]
            lse_t = (tl["m"] + np.log2(np.maximum(ltot, 1e-30))) * math.log(2.0)
            for l in range(32):
                lse[(w * qt + i) * 16 + M_[l]] = lse_t[l]
    return np.abs(out - O_ref).max() / np.abs(O_ref).max(), np.abs(lse - L_ref).max()


def tr16_fetch_cover():
    """The fetch addresses of the bf16 tr16 reads (fetch lane F: key 8 (F >> 4) + (F & 7) of the 16-key half, dims 8 ((F >> 3) & 1)): every (key, dim) of the 16 x 16 tile exactly once."""
    seen = set()
    for F in range(32):
        key = 8 * (F >> 4) + (F & 7)
        d0 = 8 * ((F >> 3) & 1)
        for d in range(8):
            seen.add((key, d0 + d))
    return len(seen) == 256


# ------------------------------------------------------------------ MLA v4.1 (`crates/amdgpu-stage/src/attention/mla_v4/v41.rs`)
FP4_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def quant_e8m0_rows(x):
    """[R, 512] -> (codes_fp8 [R, 512] f64, e8m0_bytes [R, 16] uint8, deq [R, 512] f64)."""
    R = x.shape[0]
    if R == 0:
        return np.zeros((0, 512)), np.zeros((0, 16), np.uint8), np.zeros((0, 512))
    blk = x.reshape(R, 16, 32)
    amax = np.abs(blk).max(-1, keepdims=True)
    eu = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-30) / 448.0)), 0.0)
    eb = np.clip(eu + 127.0, 0, 255).astype(np.uint8)
    s = np.exp2(eb.astype(np.float64) - 127.0)
    q = fp8_e4m3(blk / s)
    return q.reshape(R, 512), eb.reshape(R, 16), (q * s).reshape(R, 512)


def quant_nvfp4_rows(x):
    """[R, 512] -> (codes_u4 [R, 512] uint8 in 0..15, scale_e4m3 [R, 32] f64, deq [R, 512] f64)."""
    R = x.shape[0]
    if R == 0:
        return np.zeros((0, 512), np.uint8), np.zeros((0, 32)), np.zeros((0, 512))
    blk = x.reshape(R, 32, 16)
    sc = fp8_e4m3(np.clip(np.abs(blk).max(-1) / 6.0, 2.0 ** -9, 448.0))
    v = (blk / sc[:, :, None]).reshape(R, 512)
    sgn = (v < 0).astype(np.uint8) << 3
    idx = np.argmin(np.abs(np.abs(v)[:, :, None] - FP4_MAG[None, None, :]), axis=-1).astype(np.uint8) | sgn
    vals = np.where((idx & 8) != 0, -FP4_MAG[idx & 7], FP4_MAG[idx & 7])
    deq = (vals.reshape(R, 32, 16) * sc[:, :, None]).reshape(R, 512)
    return idx, sc, deq


def tr16(vimg, addrs):
    """Exact hardware `ds_load_tr16_b128` (`probe_g1250_tr16`, measured on MI450):
    when lane `F` reads 16 bytes (`8` bf16 elements) from `addrs[F]`, hardware treats those 32x8 elements as `tile_orig[F & 15, 8 * (F >> 4) + k]`
    and delivers `tile_orig[8 * ((l >> 3) & 1) + j, (l & 7) + 8 * (l >> 4)]` to element `j` (0..7) of lane `l`."""
    tile_orig = np.zeros((16, 16))
    for F in range(32):
        r_orig = F & 15
        c_orig = 8 * (F >> 4)
        base = addrs[F] // 2
        tile_orig[r_orig, c_orig:c_orig + 8] = vimg[base:base + 8]
    out = np.zeros((32, 8))
    for l in range(32):
        col = (l & 7) + 8 * (l >> 4)
        r0 = 8 * ((l >> 3) & 1)
        out[l] = tile_orig[r0:r0 + 8, col]
    return out


def wmma_scale_16x16x128(A_elems, B_elems, C, sa_bytes_lane, sb_bytes_lane, a_row1, b_row1, a_e4m3, scale16):
    """Exact lane-level model of `v_wmma_scale_f32_16x16x128_f8f6f4` (`scale16=False`, block 32, 4 scale bytes/lane) and
    `v_wmma_scale16_f32_16x16x128_f8f6f4` (`scale16=True`, block 16, 8 scale bytes/lane).
    `A_elems`, `B_elems`: [32, 64] decoded element values in canonical K positions:
      * FP8 layout (`ScaleF8F8`): lane `l = 16 h + m` holds K indices `[16*h + 32*c + 0..15 for c in 0..4]`.
      * FP4 layout (`ScaleF4F8` A): lane `l = 16 h + m` holds K indices `[32*h + 0..31, 64 + 32*h + 0..31]`.
    """
    nblk = 8 if scale16 else 4
    bsz = 128 // nblk
    am = np.zeros((16, 128))
    bm = np.zeros((128, 16))
    sa_src = sa_bytes_lane[16:32] if a_row1 else sa_bytes_lane[0:16]  # [16, nblk]
    sb_src = sb_bytes_lane[16:32] if b_row1 else sb_bytes_lane[0:16]  # [16, nblk]
    sa_val = sa_src if a_e4m3 else np.exp2(sa_src.astype(np.float64) - 127.0)
    sb_val = np.exp2(sb_src.astype(np.float64) - 127.0)
    for l in range(32):
        m, h = l & 15, l >> 4
        if scale16:
            # A is FP4 layout: 32*h + 0..31, then 64 + 32*h + 0..31
            am[m, 32 * h:32 * h + 32] = A_elems[l, 0:32]
            am[m, 64 + 32 * h:64 + 32 * h + 32] = A_elems[l, 32:64]
        else:
            for c in range(4):
                am[m, 32 * c + 16 * h:32 * c + 16 * h + 16] = A_elems[l, 16 * c:16 * c + 16]
        for c in range(4):
            bm[32 * c + 16 * h:32 * c + 16 * h + 16, m] = B_elems[l, 16 * c:16 * c + 16]
    for kb in range(nblk):
        am[:, kb * bsz:(kb + 1) * bsz] *= sa_val[:, kb:kb + 1]
        bm[kb * bsz:(kb + 1) * bsz, :] *= sb_val[:, kb:kb + 1].T
    d = am @ bm
    out = np.zeros((32, 8))
    for l in range(32):
        out[l] = d[8 * (l >> 4):8 * (l >> 4) + 8, l & 15]
    return out if C is None else out + C


def run_v41(N, Pc, Ps, topk, window, a8w4=True, splits=1, exact_p=False, sink_neg_inf=False):
    """Exact lane-by-lane simulation of `v41.rs` (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]`) with NaN-poisoned unreferenced rows & NaN-filled TDM pads."""
    scale = 1.0 / math.sqrt(512.0)
    scale_b2 = scale * LOG2E
    q_code, q_e8, q_deq = quant_e8m0_rows(RNG.standard_normal((N * 64, 512)) * 0.5)
    q_code, q_e8, q_deq = q_code.reshape(N, 64, 512), q_e8.reshape(N, 64, 16), q_deq.reshape(N, 64, 512)

    if a8w4:
        ukv_u4, ukv_sc, ukv_deq = quant_nvfp4_rows(RNG.standard_normal((Pc, 512)) * 0.5)
    else:
        ukv_f8, ukv_e8, ukv_deq = quant_e8m0_rows(RNG.standard_normal((Pc, 512)) * 0.5)
    kv_f8, kv_e8, kv_deq = quant_e8m0_rows(RNG.standard_normal((Ps, 512)) * 0.5)

    if Pc > 0 and topk > 0:
        tk = min(topk, Pc)
        ind_p = np.arange(N + 1, dtype=np.int32) * tk
        idx_p = RNG.integers(0, Pc, size=N * tk, dtype=np.int32)
    else:
        ind_p = np.zeros(N + 1, dtype=np.int32)
        idx_p = np.zeros(0, dtype=np.int32)

    if Ps > 0 and window > 0:
        lens = [min(i + 1, window) for i in range(N)] if Ps == N else [min(window, Ps)] * N
        ind_e = np.array([0] + list(np.cumsum(lens)), dtype=np.int32)
        idx_e = np.concatenate([np.arange(i - ln + 1, i + 1, dtype=np.int32) if Ps == N else RNG.integers(0, Ps, size=ln, dtype=np.int32) for i, ln in enumerate(lens)])
    else:
        ind_e = np.zeros(N + 1, dtype=np.int32)
        idx_e = np.zeros(0, dtype=np.int32)

    # Poison every unreferenced row with NaN (matching `_poison_unreferenced` in `test_mla_sparse_prefill.py`)
    if Pc > 0:
        ref_p = np.zeros(Pc, dtype=bool)
        if idx_p.size > 0:
            ref_p[idx_p] = True
        if a8w4:
            ukv_sc = ukv_sc.copy()
            ukv_sc[~ref_p] = np.nan
        else:
            ukv_f8 = ukv_f8.copy()
            ukv_f8[~ref_p] = np.nan
    if Ps > 0:
        ref_e = np.zeros(Ps, dtype=bool)
        if idx_e.size > 0:
            ref_e[idx_e] = True
        kv_f8 = kv_f8.copy()
        kv_f8[~ref_e] = np.nan

    sink = np.full(64, -np.inf) if sink_neg_inf else RNG.standard_normal(64) * 0.25

    # Reference output & LSE
    O_ref = np.zeros((N, 64, 512))
    L_ref = np.full((N, 64), -np.inf)
    for ni in range(N):
        parts = []
        if ind_p[ni + 1] > ind_p[ni]:
            parts.append(ukv_deq[idx_p[ind_p[ni]:ind_p[ni + 1]]])
        if ind_e[ni + 1] > ind_e[ni]:
            parts.append(kv_deq[idx_e[ind_e[ni]:ind_e[ni + 1]]])
        if not parts:
            L_ref[ni] = sink
            continue
        kvr = np.concatenate(parts, axis=0)
        sc_m = (q_deq[ni] @ kvr.T) * scale
        mx = np.maximum(sc_m.max(-1, keepdims=True), sink[:, None])
        mx_s = np.where(np.isinf(mx), 0.0, mx)
        es = np.exp(sc_m - mx_s)
        esink = np.where(np.isinf(sink), 0.0, np.exp(sink - mx_s[:, 0]))
        den = es.sum(-1, keepdims=True) + esink[:, None]
        O_ref[ni] = np.where(den > 0, es / den, 0.0) @ kvr
        L_ref[ni] = np.where(den[:, 0] > 0, mx_s[:, 0] + np.log(den[:, 0]), -np.inf)

    # Simulate exact `v41.rs` kernel across `grid = (splits, N, 1)`
    O_got = np.full((N, 64, 512), np.nan)
    L_got = np.full((N, 64), np.nan)
    V_ROW = 1040  # bytes (520 bf16 elements per row: 512 + 8 pad)
    H_ = LANE >> 4

    def sim_stream(fp4_mode, csa_len, csr_start, csr_end, slice_off, indices, state):
        m_w, l_w, O_w, q_frags, qs_f8_w, qs_f4_w = state
        ntiles = max((csa_len + 63) >> 6, 1)
        pitch_el = 544 if fp4_mode else 528  # in nibbles (272*2=544) for fp4, bytes (528) for fp8
        kap_pv = np.arange(32).reshape(2, 16)  # canonical Bf16_16x16x32 K order: 16*(v/4) + 8*h + j
        for t in range(ntiles):
            key0 = t * 64
            masked = (t == ntiles - 1)
            # 1) Stage: 4 waves gather 16 rows each into `kv_ring` (with NaN in TDM pad) and `sc_ring` (`tid * 16`)
            kv_lds = np.full(64 * pitch_el, np.nan)
            sc_lds = np.full(128 * 16, np.nan)  # 2048 bytes (f64 values for E4M3, uint8 values stored as f64 for E8M0)
            for w in range(4):
                r_lane = (LANE >> 1) if fp4_mode else M_
                pos_rel = np.minimum(key0 + w * 16 + r_lane, max(csa_len - 1, 0))
                idx_pos = np.clip(csr_start + slice_off + pos_rel, 0, csr_end - 1)
                idx_v = indices[idx_pos]
                for l in range(32):
                    tid = 32 * w + l
                    if fp4_mode:
                        sub = (l & 1) * 16
                        sc_lds[tid * 16:tid * 16 + 16] = ukv_sc[idx_v[l], sub:sub + 16]
                    else:
                        src_sc = ukv_e8 if (indices is idx_p) else kv_e8
                        sc_lds[tid * 16:tid * 16 + 16] = src_sc[idx_v[l], 0:16]
                s_idx = [idx_v[2 * r if fp4_mode else r] for r in range(16)]
                for half in range(2):
                    for rr in range(8):
                        row_dst = w * 16 + half * 8 + rr
                        ridx = s_idx[half * 8 + rr]
                        if fp4_mode:
                            u4 = ukv_u4[ridx]
                            vals = np.where((u4 & 8) != 0, -FP4_MAG[u4 & 7], FP4_MAG[u4 & 7])
                            kv_lds[row_dst * pitch_el:row_dst * pitch_el + 512] = vals
                        else:
                            src_d = ukv_f8 if (indices is idx_p) else kv_f8
                            kv_lds[row_dst * pitch_el:row_dst * pitch_el + 512] = src_d[ridx]

            # 2) QK + Softmax + cooperative V_BF16 dequant per wave, then barrier
            v_lds = np.full(64 * (V_ROW // 2), np.nan)
            p_exch = np.zeros((4, 2, 32, 16))
            a_exch = np.zeros(64)
            for w in range(4):
                s_blocks = []
                k_frags_all = []
                for jb in range(4):
                    acc = None
                    kf = []
                    if fp4_mode:
                        # sa_addr = (jb*16 + m)*32 + h*16 -> 16 E4M3 scales per lane (sf0 = 0..7, sf1 = 8..15)
                        sa16 = np.array([sc_lds[(jb * 16 + M_[l]) * 32 + H_[l] * 16:(jb * 16 + M_[l]) * 32 + H_[l] * 16 + 16] for l in range(32)])
                        s_pair = [sa16[:, 0:8], sa16[:, 8:16]]
                        for f in range(4):
                            a_el = np.zeros((32, 64))
                            for l in range(32):
                                base = (jb * 16 + M_[l]) * pitch_el + H_[l] * 32 + f * 128
                                a_el[l, 0:32] = kv_lds[base:base + 32]
                                a_el[l, 32:64] = kv_lds[base + 64:base + 96]
                            kf.append(a_el)
                            acc = wmma_scale_16x16x128(a_el, q_frags[w][f], acc, s_pair[f & 1], qs_f4_w[w][f], a_row1=(f >= 2), b_row1=False, a_e4m3=True, scale16=True)
                    else:
                        sa8 = np.array([sc_lds[(jb * 32 + M_[l]) * 16 + H_[l] * 8:(jb * 32 + M_[l]) * 16 + H_[l] * 8 + 8] for l in range(32)])
                        s_dw = [sa8[:, 0:4], sa8[:, 4:8]]
                        for f in range(4):
                            a_el = np.zeros((32, 64))
                            for l in range(32):
                                for c in range(4):
                                    base = (jb * 16 + M_[l]) * pitch_el + H_[l] * 16 + f * 128 + c * 32
                                    a_el[l, 16 * c:16 * c + 16] = kv_lds[base:base + 16]
                            kf.append(a_el)
                            acc = wmma_scale_16x16x128(a_el, q_frags[w][f], acc, s_dw[f & 1], qs_f8_w[w][f], a_row1=(f >= 2), b_row1=False, a_e4m3=False, scale16=False)
                    s_blocks.append(acc)
                    k_frags_all.append(kf)

                # In-register V dequantization of `jb == w` into `v_lds`
                my_kf = k_frags_all[w]
                for l in range(32):
                    m, h = M_[l], H_[l]
                    vw_el = (w * 16 + m) * (V_ROW // 2)
                    if fp4_mode:
                        my_sc = sc_lds[(w * 16 + m) * 32:(w * 16 + m) * 32 + 32]
                        sc_bf = my_sc if exact_p else bf16(my_sc)
                        for f in range(4):
                            f_sc = sc_bf[8 * f:8 * f + 8]
                            for half in range(2):
                                s_even = f_sc[4 * half + 2 * h + 0]
                                s_odd = f_sc[4 * half + 2 * h + 1]
                                for c in range(4):
                                    raw8 = my_kf[f][l, 32 * half + 8 * c:32 * half + 8 * c + 8]
                                    if not exact_p:
                                        raw8 = bf16(raw8)
                                    mul8 = raw8 * (s_even if c < 2 else s_odd)
                                    if not exact_p:
                                        mul8 = bf16(mul8)
                                    off_el = f * 128 + half * 64 + h * 32 + c * 8
                                    v_lds[vw_el + off_el:vw_el + off_el + 8] = mul8
                    else:
                        my_sc = sc_lds[(w * 32 + m) * 16:(w * 32 + m) * 16 + 16]
                        for f in range(4):
                            for c in range(4):
                                # scale_sel = ((c & 1) << 2) | (c & 2) -> byte bit0 = (sel>>2)&1 = c&1, bit1 = (sel>>1)&1 = (c>>1)&1 -> byte `c`!
                                sel = ((c & 1) << 2) | (c & 2)
                                byte_idx = ((sel >> 2) & 1) | (((sel >> 1) & 1) << 1)
                                s_val = np.exp2(my_sc[4 * f + byte_idx] - 127.0)
                                for sub in range(2):
                                    raw8 = my_kf[f][l, c * 16 + sub * 8:c * 16 + sub * 8 + 8] * s_val
                                    if not exact_p:
                                        raw8 = bf16(raw8)
                                    off_el = f * 128 + c * 32 + h * 16 + sub * 8
                                    v_lds[vw_el + off_el:vw_el + off_el + 8] = raw8

                # Online lazy softmax
                x = np.zeros((32, 32))
                ok_m = np.ones((32, 32), dtype=bool)
                for jb in range(4):
                    for r in range(8):
                        v = s_blocks[jb][:, r] * scale_b2
                        if masked:
                            tok = key0 + 16 * jb + 8 * H_ + r
                            ok = tok < csa_len
                            ok_m[8 * jb + r] = ok
                            v = np.where(ok, v, -np.inf)
                        x[8 * jb + r] = v
                mx = x.max(0)
                m_tile = np.maximum(mx, xor16(mx))
                m_cand = np.maximum(m_w[w], m_tile)
                first_t = m_w[w] == -np.inf
                if not exact_p:
                    upd = first_t | (m_cand > m_w[w] + 8.0)
                    m_new = np.where(upd, m_cand, m_w[w])
                else:
                    m_new = m_cand
                alpha = np.where(first_t, 0.0, np.exp2(m_w[w] - m_new))
                m_sub = np.where(m_new > -np.inf, m_new, 0.0)
                p = np.exp2(x - m_sub)
                if masked:
                    p = np.where(ok_m, p, 0.0)
                l_w[w] = l_w[w] * alpha + p.sum(0)
                m_w[w] = m_new
                pq = p if exact_p else bf16(p)
                for e in range(2):
                    # keys 0..15 of half `e`: lane `l = 16 h + m` holds `[p[16*e + 0..7], p[16*e + 8..15]]`
                    pf = np.zeros((32, 16))
                    for k in range(16):
                        pf[:, k] = pq[16 * e + k]
                    p_exch[w, e] = pf
                a_exch[w * 16:w * 16 + 16] = alpha[:16]

            # 3) Partitioned-D PV after barrier: wave `w` updates its 8 16-dim tiles across all 4 head-groups
            v_read_off = ((LANE >> 4) * 8 + (LANE & 7)) * V_ROW + ((LANE >> 3) & 1) * 16
            for w in range(4):
                for hg in range(4):
                    al_lane = a_exch[hg * 16 + M_]
                    if np.any(al_lane < 1.0):
                        for nt in range(8):
                            O_w[w][hg * 8 + nt] *= al_lane[:, None]
                for e in range(2):
                    fvs = []
                    for nt in range(8):
                        a0 = v_read_off + w * 256 + (2 * e) * 16 * V_ROW + 32 * nt
                        a1 = v_read_off + w * 256 + (2 * e + 1) * 16 * V_ROW + 32 * nt
                        fvs.append(np.concatenate([tr16(v_lds, a0), tr16(v_lds, a1)], axis=1))
                    for hg in range(4):
                        # `Bf16_16x16x32` K order: half 0 (VGPR 0..3) = keys 8*h + 0..7 (`p[0..7]`), half 1 (VGPR 4..7) = keys 16 + 8*h + 0..7 (`p[8..15]`)
                        # In `fvs[nt]`: `tr16(a0)` put keys `8*h + 0..7` in cols `0..7` (`VGPR 0..3`), `tr16(a1)` put keys `16 + 8*h + 0..7` in cols `8..15` (`VGPR 4..7`)!
                        for nt in range(8):
                            O_w[w][hg * 8 + nt] = wmma(fvs[nt], p_exch[hg, e], O_w[w][hg * 8 + nt], kap_pv)

    for ni in range(N):
        ps, pe = int(ind_p[ni]), int(ind_p[ni + 1])
        es, ee = int(ind_e[ni]), int(ind_e[ni + 1])
        nnz_p, nnz_e = max(pe - ps, 0), max(ee - es, 0)

        # Build Q fragments & scales per wave (independent of split)
        q_frags, qs_f8_w, qs_f4_w = [], [], []
        for w in range(4):
            head = w * 16 + M_
            qf_w, q8_w, q4_w = [], [], []
            for f in range(4):
                fr = np.zeros((32, 64))
                for l in range(32):
                    for c in range(4):
                        d0 = 128 * f + 32 * c + 16 * H_[l]
                        fr[l, 16 * c:16 * c + 16] = q_code[ni, head[l], d0:d0 + 16]
                qf_w.append(fr)
                s4 = q_e8[ni, head, 4 * f:4 * f + 4]  # [32, 4]
                q8_w.append(s4)
                # `PermB32` `0x0101_0000` + `0x0303_0202` duplicates each E8M0 byte -> [32, 8]
                q4_w.append(np.repeat(s4, 2, axis=1))
            q_frags.append(qf_w)
            qs_f8_w.append(q8_w)
            qs_f4_w.append(q4_w)

        partial_r = np.zeros((splits, 64, 512))
        partial_lse = np.full((splits, 64), -np.inf)
        ntiles_p, ntiles_e = (nnz_p + 63) >> 6, (nnz_e + 63) >> 6
        p_tps = int(math.trunc(((ntiles_p + splits - 1) + 0.03125) * (1.0 / splits)))
        e_tps = int(math.trunc(((ntiles_e + splits - 1) + 0.03125) * (1.0 / splits)))

        for s_idx in range(splits):
            if splits > 1:
                p_lo = min(s_idx * p_tps * 64, nnz_p)
                p_hi = min((s_idx + 1) * p_tps * 64, nnz_p)
                csa_len = max(p_hi - p_lo, 0)
                rev_s = splits - 1 - s_idx
                e_lo = min(rev_s * e_tps * 64, nnz_e)
                e_hi = min((rev_s + 1) * e_tps * 64, nnz_e)
                swa_len = max(e_hi - e_lo, 0)
            else:
                p_lo, csa_len, e_lo, swa_len = 0, nnz_p, 0, nnz_e

            m_w = [np.full(32, -np.inf) for _ in range(4)]
            l_w = [np.zeros(32) for _ in range(4)]
            O_w = [[np.zeros((32, 8)) for _ in range(32)] for _ in range(4)]
            st = (m_w, l_w, O_w, q_frags, qs_f8_w, qs_f4_w)
            if csa_len > 0:
                sim_stream(a8w4, csa_len, ps, pe, p_lo, idx_p, st)
            if swa_len > 0:
                sim_stream(False, swa_len, es, ee, e_lo, idx_e, st)

            # Finalize + sink (on split 0)
            inv_all = np.zeros(64)
            lse_split = np.full(64, -np.inf)
            for w in range(4):
                l_sum = l_w[w] + xor16(l_w[w])
                sink_eff = sink[w * 16 + M_] if s_idx == 0 else np.full(32, -np.inf)
                sink_b2 = sink_eff * LOG2E
                m_comb = np.maximum(m_w[w], sink_b2)
                tok_ok = m_w[w] > -np.inf
                sink_ok = sink_eff > -np.inf
                alpha_tok = np.where(tok_ok, np.exp2(m_w[w] - np.where(tok_ok, m_comb, 0.0)), 0.0)
                w_sink = np.where(sink_ok, np.exp2(sink_b2 - np.where(sink_ok, m_comb, 0.0)), 0.0)
                l_new = l_sum * alpha_tok + w_sink
                pos_l = l_new > 0.0
                l_safe = np.where(pos_l, l_new, 1.0)
                inv_d = np.where(pos_l, alpha_tok / l_safe, 0.0)
                lse_v = np.where(pos_l, (m_comb + np.log2(l_safe)) * math.log(2.0), -np.inf)
                inv_all[w * 16:w * 16 + 16] = inv_d[:16]
                lse_split[w * 16:w * 16 + 16] = lse_v[:16]

            out_s = np.zeros((64, 512))
            for w in range(4):
                for hg in range(4):
                    inv_lane = inv_all[hg * 16 + M_]
                    for nt in range(8):
                        scaled = O_w[w][hg * 8 + nt] * inv_lane[:, None]
                        for l in range(32):
                            hd = hg * 16 + M_[l]
                            col0 = w * 128 + nt * 16 + H_[l] * 8
                            out_s[hd, col0:col0 + 8] = scaled[l]
            if splits == 1:
                O_got[ni] = out_s if exact_p else bf16(out_s)
                L_got[ni] = lse_split
            else:
                partial_r[s_idx] = out_s
                partial_lse[s_idx] = lse_split

        if splits > 1:
            # S-way head-partitioned cluster=(S, 1, 1) reduction
            for s_cta in range(splits):
                for hd in range(s_cta, 64, splits):
                    m_acc, l_acc = -np.inf, 0.0
                    v_acc = np.zeros(512)
                    for sc in range(splits):
                        ls = partial_lse[sc, hd]
                        lb2 = ls * LOG2E
                        s_ok = ls > -np.inf
                        a_ok = m_acc > -np.inf
                        m_next = max(m_acc, lb2)
                        wa = math.exp2(m_acc - m_next) if a_ok else 0.0
                        ws = math.exp2(lb2 - m_next) if s_ok else 0.0
                        l_acc = l_acc * wa + ws
                        v_acc = v_acc * wa + partial_r[sc, hd] * ws
                        m_acc = m_next
                    inv_t = (1.0 / l_acc) if l_acc > 0.0 else 0.0
                    row_f = v_acc * inv_t
                    O_got[ni, hd] = row_f if exact_p else bf16(row_f)
                    L_got[ni, hd] = (m_acc + math.log2(l_acc)) * math.log(2.0) if l_acc > 0.0 else -np.inf

    assert not np.isnan(O_got).any(), "NaN in v41 O_got (pad or poisoned row leaked!)"
    denom_o = max(np.abs(O_ref).max(), 1.0)
    err_o = np.abs(O_got - O_ref).max() / denom_o
    fin = np.isfinite(L_ref) | np.isfinite(L_got)
    err_l = np.abs(np.where(fin, L_got - L_ref, 0.0)).max() if np.any(fin) else 0.0
    return err_o, err_l


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ok = True

    def check(name, err, lse, tol_o, tol_l):
        nonlocal ok
        good = err <= tol_o and lse <= tol_l
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name:<58} O err {err:9.2e} (<= {tol_o:g})  LSE err {lse:9.2e} (<= {tol_l:g})")

    assert tr16_fetch_cover(), "tr16 fetch addresses do not tile 16 x 16"
    print("PASS tr16 fetch addresses cover the 16 x 16 tile exactly once")
    EX = 1e-5  # fp32 rounding only (P kept in fp32): the dataflow is exact
    FP8 = 0.08  # P rounded to fp8 E4M3 (the kernels' numerics): the documented band
    dense_cases = [(16, 1, 130, 1), (32, 2, 200, 2), (64, 1, 256, 1), (128, 1, 300, 1), (16, 1, 1000, 2)]
    if a.quick:
        dense_cases = dense_cases[:3]
    for qh, B, ctx, pages in dense_cases:
        e, l = run_dense(qh, B, ctx, pages, exact_p=True)
        check(f"dense qh{qh} B{B} ctx{ctx} pages{pages} exact-P", e, l, EX, EX)
        e, l = run_dense(qh, B, ctx, pages)
        check(f"dense qh{qh} B{B} ctx{ctx} pages{pages} fp8-P", e, l, FP8, 5e-3)
    for qh, ctx, pps in [(16, 500, 2), (64, 700, 3)]:
        e, l = run_dense(qh, 1, ctx, 1, split_pps=pps, exact_p=True)
        check(f"dense kvsplit qh{qh} ctx{ctx} pps{pps} exact-P", e, l, EX, EX)
    for qh, ktop, swa, two in [(32, 256, 0, False), (64, 192, 0, False), (128, 128, 0, False), (32, 192, 70, True)]:
        e, l = run_sparse(qh, 1, ktop, swa, exact_p=True, two_src=two)
        check(f"sparse qh{qh} ktop{ktop} swa{swa} 2src={two} exact-P", e, l, EX, EX)
        if not a.quick:
            e, l = run_sparse(qh, 1, ktop, swa, two_src=two)
            check(f"sparse qh{qh} ktop{ktop} swa{swa} 2src={two} fp8-P", e, l, FP8, 5e-3)
    pf_cases = [(True, 1, 256, False, 0), (True, 2, 512, True, 0), (False, 1, 256, False, 0), (False, 2, 512, True, 0), (False, 1, 512, False, 4), (True, 2, 512, True, 4)]
    if a.quick:
        pf_cases = pf_cases[:2] + pf_cases[3:4]
    for fp8, qt, S, causal, topk in pf_cases:
        nm = f"prefill {'a8w8' if fp8 else 'bf16'} {'m32x8' if qt == 2 else 'bm128'} S{S}{' causal' if causal else ''}{' sparse' if topk else ''}"
        e, l = run_prefill(fp8, qt, S, causal, topk, exact_p=True)
        check(nm + " exact-P", e, l, EX, EX)
        e, l = run_prefill(fp8, qt, S, causal, topk)
        check(nm + (" fp8-P" if fp8 else " bf16-P"), e, l, FP8 if fp8 else 0.02, 5e-3)
    v41_cases = [
        ("v41 a8w4 S=1 partial+poison", 2, 256, 2, 100, 128, True, 1, False),
        ("v41 a8w4 S=4 cluster(4,1,1)", 2, 512, 2, 300, 70, True, 4, False),
        ("v41 a8w4 S=3 non-pow2 cluster", 2, 300, 2, 150, 64, True, 3, False),
        ("v41 a8w4 0-token sink-only", 2, 0, 0, 0, 0, True, 1, False),
        ("v41 a8w4 S=2 sink=-inf", 2, 256, 2, 90, 50, True, 2, True),
        ("v41 a8w8 S=2 cluster(2,1,1)", 2, 256, 2, 100, 64, False, 2, False),
    ]
    if a.quick:
        v41_cases = v41_cases[:4]
    for label, N, Pc, Ps, tk, win, f4, sp, sn in v41_cases:
        e, l = run_v41(N, Pc, Ps, tk, win, a8w4=f4, splits=sp, exact_p=True, sink_neg_inf=sn)
        check(label + " exact", e, l, EX, EX)
        e, l = run_v41(N, Pc, Ps, tk, win, a8w4=f4, splits=sp, exact_p=False, sink_neg_inf=sn)
        check(label + " bf16", e, l, 0.01, 5e-3)
    print("ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
