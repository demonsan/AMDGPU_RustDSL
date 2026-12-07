"""CPU model of the 1-wave-per-row grouped gate `moe_fused_gate_g1250_e256_g8_k8_1w[_sigmoid][_r8]` (docs/g1250-moe-mhc.md, section 8.6).

The model runs the LANE program of the kernel on 32 simulated lanes (numpy float32, no GPU, no torch): lane `l` holds the experts `8 l .. 8 l + 7` (one b128 of the logits and one of the bias); the quad
`g = l // 4` is the expert group `g` (32 experts); the exchanges are the same lane permutations as the DPP controls (`quad_perm [1,0,3,2]` = `l ^ 1`, `[2,3,0,1]` = `l ^ 2`, `row_xmask 4 / 8` = `l ^ 4 / l ^ 8`,
`v_permlane_xor_b32 16` = `l ^ 16`). It is compared with the reference of `g1250_fam_moe_mhc.py` (`gate_ref`: the lowest-scoring groups excluded lowest group index first on ties, the selection by a stable
descending sort = the lowest expert index on ties, weights `routed_scale * s / sum(s)`), on random, heavily tied and degenerate rows.

    python tools/mi450/g1250_model_gate.py        # exits 1 on any mismatch
"""
import sys
import numpy as np

E, G, TG, K, LANES, VPT = 256, 8, 4, 8, 32, 8
FLT_MAX = np.float32(3.4028235e38)
f32 = np.float32


def scores(x, bias, mode):
    """(s, bi) of one row: the routing score and the selection score `s + bias` (a NaN logit scores 0), as `gate_scores`"""
    x = x.astype(f32)
    if mode == 'sigmoid':
        s = (f32(1) / (f32(1) + np.exp(-x.astype(np.float64)).astype(f32))).astype(f32)
    else:
        xd = x.astype(np.float64)
        sp = np.where(xd > 20.0, xd, np.log1p(np.exp(np.minimum(xd, 20.0))))
        s = np.sqrt(np.maximum(sp, 0.0)).astype(f32)
    s = np.where(np.isnan(x), f32(0), s).astype(f32)
    return s, (s + bias.astype(f32)).astype(f32)


def ref_row(s, bi, routed_scale):
    """the reference: exclude the G - TG lowest groups (score = the sum of the two largest; lowest group index first on ties), then the K largest (stable: lowest expert index on ties)"""
    grp = bi.reshape(G, E // G)
    top2 = np.sort(grp, axis=1)[:, -2:].sum(axis=1, dtype=f32)
    order = np.argsort(top2, kind='stable')
    excl = np.zeros(G, bool)
    excl[order[:G - TG]] = True
    bm = np.where(np.repeat(excl, E // G), -FLT_MAX, bi).astype(f32)
    ids = np.argsort(-bm.astype(np.float64), kind='stable')[:K]
    sel = s[ids]
    w = (f32(routed_scale) * sel / np.maximum(sel.sum(dtype=f32), f32(1e-20))).astype(f32)
    return ids, w


def top2_merge(a, c):
    """the two largest of two (largest, second) pairs, elementwise over the lanes"""
    m0 = np.maximum(a[0], c[0])
    lo = np.minimum(a[0], c[0])
    hi = np.maximum(a[1], c[1])
    return m0, np.maximum(lo, hi)


def xor_lanes(v, m):
    return v[np.arange(LANES) ^ m]


def allreduce(v, op):
    """`group_allreduce_w(32, 32)`: every lane gets the reduction of all 32 lanes (max / min are exact in any order)"""
    return np.full(LANES, op(v), dtype=v.dtype)


def quad_allreduce(v, op):
    """`quad_allreduce_w32`: `row_xmask 4`, `row_xmask 8`, `permlane_xor 16` over lanes whose quad holds one value"""
    for m in (4, 8, 16):
        v = op(v, xor_lanes(v, m))
    return v


def gate_row_1w(s, bi, routed_scale):
    """the lane program of one wave: returns (ids [K], weights [K])"""
    lane = np.arange(LANES)
    bi_l = bi.reshape(LANES, VPT).astype(f32)             # [lane, i]: expert 8 lane + i
    s_l = s.reshape(LANES, VPT).astype(f32)
    # --- group mask: the lane's (largest, second) = 4 sorted pairs merged by a tournament
    pairs = [(np.maximum(bi_l[:, 2 * p], bi_l[:, 2 * p + 1]), np.minimum(bi_l[:, 2 * p], bi_l[:, 2 * p + 1])) for p in range(4)]
    while len(pairs) > 1:
        pairs = [top2_merge(pairs[i], pairs[i + 1]) for i in range(0, len(pairs), 2)]
    v0, v1 = pairs[0]
    for m in (1, 2):                                       # quad_perm [1,0,3,2], [2,3,0,1]
        v0, v1 = top2_merge((v0, v1), (xor_lanes(v0, m), xor_lanes(v1, m)))
    assert all(len(set(v0[4 * g:4 * g + 4])) == 1 and len(set(v1[4 * g:4 * g + 4])) == 1 for g in range(G)), "the quad holds one group score"
    gscore = (v0 + v1).astype(f32)
    grp = lane >> 2
    excl = np.zeros(LANES, np.int32)
    for _ in range(G - TG):
        cur = np.where(excl != 0, FLT_MAX, gscore).astype(f32)
        mn = quad_allreduce(cur, np.minimum)
        key = np.where(cur == mn, grp, np.int32(2**31 - 1)).astype(np.int32)
        chosen = quad_allreduce(key, np.minimum)
        excl = np.where(grp == chosen, 1, excl).astype(np.int32)
    # --- top-K: K rounds of (lane tournament, max all-reduce, min all-reduce of the index)
    bi_m = np.where((excl != 0)[:, None], -FLT_MAX, bi_l).astype(f32)
    ids, own, acc = [], [], []
    for r in range(K):
        val, idx = bi_m.copy(), np.tile(np.arange(VPT, dtype=np.int32), (LANES, 1))
        while val.shape[1] > 1:                            # pair tournament: the left wins ties (the lower index)
            l, rr = val[:, 0::2], val[:, 1::2]
            gt = rr > l
            idx = np.where(gt, idx[:, 1::2], idx[:, 0::2])
            val = np.where(gt, rr, l)
        m, j = val[:, 0], idx[:, 0]
        mx = allreduce(m, np.max)
        exi = (lane * 8 + j).astype(np.int32)
        key = np.where(m == mx, exi, np.int32(2**31 - 1)).astype(np.int32)
        sel = allreduce(key, np.min)
        assert len(set(sel)) == 1
        tgt = sel - lane * 8
        a = np.zeros(LANES, f32)
        for i in range(VPT):
            hit = tgt == i
            a = np.where(hit, s_l[:, i], a).astype(f32)
            bi_m[:, i] = np.where(hit, -FLT_MAX, bi_m[:, i])
        ids.append(int(sel[0]))
        own.append((tgt >= 0) & (tgt < 8))
        acc.append(a)
    # --- store: the sum of the owners' scores (one add all-reduce), the owner lane of entry r writes (id, weight)
    part = acc[0].copy()
    for a in acc[1:]:
        part = (part + a).astype(f32)
    total = part
    for m in (1, 2, 4, 8, 16):                             # the order of the DPP all-reduce (any lane's result: they agree up to rounding)
        total = (total + xor_lanes(total, m)).astype(f32)
    tot = np.maximum(total, f32(1e-20)).astype(f32)
    scale = (f32(1) / tot * f32(routed_scale)).astype(f32)
    out_id, out_w = np.full(K, -1), np.full(K, np.nan, f32)
    for r in range(K):
        assert own[r].sum() == 1, "exactly one owner lane per entry"
        l = int(np.argmax(own[r]))
        out_id[r], out_w[r] = ids[r], f32(acc[r][l] * scale[l])
    return np.array(out_id), out_w


def check(rows, bias, x, mode, rs=2.5, name=''):
    bad = 0
    for t in range(x.shape[0]):
        s, bi = scores(x[t], bias, mode)
        ri, rw = ref_row(s, bi, rs)
        mi, mw = gate_row_1w(s, bi, rs)
        if not np.array_equal(ri, mi) or not np.allclose(rw, mw, rtol=2e-5, atol=1e-7):
            bad += 1
            if bad <= 3:
                print(f'  MISMATCH {name} row {t}: ref {ri.tolist()} model {mi.tolist()}')
    print(f'{name}: {x.shape[0] - bad}/{x.shape[0]} rows match')
    return bad


def main():
    rng = np.random.default_rng(1250)
    n = 0
    for mode in ('sigmoid', 'sqrt'):
        x = (rng.standard_normal((200, E)) * 2.0).astype(f32)
        b = (rng.standard_normal(E) * 0.3).astype(f32)
        n += check(200, b, x, mode, name=f'{mode} random')
        # heavy ties: logits on a coarse grid, bias zero -> equal selection scores inside and across groups
        xq = (np.round(rng.standard_normal((200, E)) * 1.5) / 2.0).astype(f32)
        n += check(200, np.zeros(E, f32), xq, mode, name=f'{mode} tied')
        # group-score ties: every group gets the same multiset of values (a permutation inside the group)
        base = (rng.standard_normal(32) * 2.0).astype(f32)
        xg = np.stack([np.concatenate([rng.permutation(base) for _ in range(G)]) for _ in range(100)]).astype(f32)
        n += check(100, np.zeros(E, f32), xg, mode, name=f'{mode} equal groups')
        n += check(1, np.zeros(E, f32), np.zeros((1, E), f32), mode, name=f'{mode} all equal')
        xn = (rng.standard_normal((20, E)) * 2.0).astype(f32)
        xn[:, ::7] = np.nan
        n += check(20, b, xn, mode, name=f'{mode} NaN logits')
        # one dominant group / all the winners in one lane / winners spread over the groups
        xd = (rng.standard_normal((50, E)) - 3.0).astype(f32)
        xd[:, 96:128] += 6.0
        n += check(50, b, xd, mode, name=f'{mode} one dominant group')
    print('FAIL' if n else 'OK')
    return 1 if n else 0


if __name__ == '__main__':
    sys.exit(main())
