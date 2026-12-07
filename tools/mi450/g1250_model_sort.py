"""CPU model of the multi-CTA route sort `moe_sorting_g1250_e<E>_k<K>_m<BM>_mcta[<N>]` (docs/g1250-moe-mhc.md, section 8.6), no GPU, numpy only.

The model runs the THREAD program of the kernel (`crates/amdgpu-kernels/src/moe/mcta.rs`): `N` CTAs of 1024 threads, each with its LDS arrays; the pairs `[c chunk, (c + 1) chunk)` counted per CTA, the counts exchanged
through `ws[N, E]`, `total[e] = sum_p ws[p, e]`, `before[e] = sum_{p < c} ws[p, e]`, the padded inclusive scan, the cursors `expert_start[e] + before[e]`, the padding / tail / `sorted_expert_ids` slots split
over the `N 1024` global thread ids, CTA 0's `tile_start` / `num_valid_ids`, the scatter. It is compared with the reference of `g1250_fam_moe_mhc.py` (`torch_sort`: per-expert MULTISET of sorted ids, the weights, the
padding, `sorted_expert_ids`, `tile_start`, `num_valid_ids`) on random, skewed, empty-expert and out-of-range-id routings.

    python tools/mi450/g1250_model_sort.py        # exits 1 on any mismatch
"""
import sys
import numpy as np

T = 1024


def ref_sort(ids, w, E, bm):
    M, K = ids.shape
    maxp = M * K + E * bm - K
    flat = ids.reshape(-1).astype(np.int64)
    valid = (flat >= 0) & (flat < E)
    cnt = np.bincount(flat[valid], minlength=E)
    padded = ((cnt + bm - 1) // bm) * bm
    start = np.cumsum(padded) - padded
    total = int(padded.sum())
    sid = np.full(maxp, (K << 24) | M, dtype=np.int64)
    sw = np.zeros(maxp, np.float32)
    order = np.argsort(flat, kind='stable')
    order = order[valid[order]]
    first = np.cumsum(cnt) - cnt
    se = flat[order]
    pos = start[se] + np.arange(len(order)) - first[se]
    sid[pos] = ((order % K) << 24) | (order // K)
    sw[pos] = w.reshape(-1)[order]
    tiles = maxp // bm
    tcnt = padded // bm
    eid = np.full(tiles, E, dtype=np.int64)
    eid[:total // bm] = np.repeat(np.arange(E), tcnt)
    tstart = np.concatenate([np.cumsum(tcnt) - tcnt, [total // bm]])
    return dict(sid=sid, sw=sw, eid=eid, nv=np.array([total, M]), tstart=tstart, total=total, maxp=maxp, tiles=tiles)


def sort_mcta(ids, w, E, bm, N, rng=None):
    """the kernel's program; returns the output arrays. `rng`: the arrival order inside a CTA (the LDS atomics: any order)"""
    M, K = ids.shape
    n_el = M * K
    maxp = n_el + E * bm - K
    bsh = bm.bit_length() - 1
    flat = ids.reshape(-1).astype(np.int64)
    wf = w.reshape(-1)
    ntiles_max = maxp >> bsh
    chunk = (n_el + N - 1) >> (N.bit_length() - 1)
    sid_out = np.full(maxp + 8, -1, dtype=np.int64)       # -1 = never written
    sw_out = np.full(maxp + 8, np.nan, np.float32)
    eid_out = np.full(ntiles_max, -1, dtype=np.int64)
    tstart_out = np.full(E + 1, -1, dtype=np.int64)
    nv_out = np.full(2, -1, dtype=np.int64)
    written = np.zeros(maxp, np.int32)                    # every position must be written exactly once
    # 1. per-CTA counts (the dummy expert 1024 + lane collects the masked pairs)
    ws = np.zeros((N, E), np.int64)
    sl = []
    for c in range(N):
        i0 = c * chunk
        i1 = min(i0 + chunk, n_el)
        sl.append((i0, i1))
        for i in range(i0, i1):
            e = flat[i]
            if 0 <= e < E:
                ws[c, e] += 1
    # 2. the arrival barrier: every CTA sees all N counts
    state = []
    for c in range(N):
        tot = ws.sum(axis=0)                              # thread e reads ws[p, e] for p in 0..N
        before = ws[:c].sum(axis=0)
        padded = ((tot + bm - 1) >> bsh) << bsh
        incl = np.zeros(1024, np.int64)
        incl[:E] = np.cumsum(padded)
        incl[E:] = incl[E - 1]                            # a thread >= E gets the grand total
        total = int(incl[E - 1])
        cursor = np.zeros(1024 + 32, np.int64)
        cursor[:E] = (incl[:E] - padded) + before
        nt = np.zeros(1024, np.int64)
        nt[:E] = tot
        state.append((tot, incl, total, cursor, nt))
    # 3. CTA 0: tile_start / num_valid_ids
    tot, incl, total, cursor, nt = state[0]
    off0 = incl[:E] - (((tot + bm - 1) >> bsh) << bsh)
    tstart_out[:E] = off0 >> bsh
    tstart_out[E] = total >> bsh
    nv_out[:] = [total, M]
    # 4. padding / tail / expert ids over the global thread ids
    sent = (K << 24) + M
    stride = N * T
    pad_iters = (E * bm + stride - 1) // stride
    for c in range(N):
        tot, incl, total, cursor, nt = state[c]
        gid = c * T + np.arange(T)
        for it in range(pad_iters):
            q = it * stride + gid
            ex = q >> bsh
            slot = q & (bm - 1)
            exc = np.clip(ex, 0, 1023)
            ce, ie = nt[exc], incl[exc]
            pe = ((ce + bm - 1) >> bsh) << bsh
            oe = ie - pe
            cs = ce + slot
            pos = oe + cs
            ok = (ex < E) & (cs < pe)
            for p in pos[ok]:
                sid_out[p], sw_out[p] = sent, 0.0
                written[p] += 1
        span = maxp - total
        r = 0
        while r < span:
            p = total + r + gid
            ok = p < maxp
            for pp in p[ok]:
                sid_out[pp], sw_out[pp] = sent, 0.0
                written[pp] += 1
            r += stride
        r = 0
        while r < ntiles_max:
            j = r + gid
            x = j << bsh
            pos = np.zeros(T, np.int64)
            for step in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
                cand = pos + step
                v = incl[cand - 1]
                pos = np.where(v <= x, cand, pos)
            ex = np.minimum(pos, E)
            ok = j < ntiles_max
            eid_out[j[ok]] = ex[ok]
            r += stride
    # 5. scatter (atomic arrival order inside a CTA = any permutation)
    for c in range(N):
        tot, incl, total, cursor, nt = state[c]
        cur = cursor.copy()
        i0, i1 = sl[c]
        idx = np.arange(i0, i1)
        if rng is not None:
            idx = rng.permutation(idx)
        for i in idx:
            e = flat[i]
            if not (0 <= e < E):
                continue
            p = cur[e]
            cur[e] += 1
            sid_out[p] = ((i % K) << 24) | (i // K)
            sw_out[p] = wf[i]
            written[p] += 1
    return dict(sid=sid_out[:maxp], sw=sw_out[:maxp], eid=eid_out, nv=nv_out, tstart=tstart_out, total=total, maxp=maxp, written=written)


def compare(ids, w, E, bm, N, rng):
    r = ref_sort(ids, w, E, bm)
    o = sort_mcta(ids, w, E, bm, N, rng)
    M, K = ids.shape
    total = r['total']
    errs = []
    if not np.array_equal(o['nv'], r['nv']):
        errs.append('num_valid_ids')
    if not np.array_equal(o['tstart'], r['tstart']):
        errs.append('tile_start')
    if not np.array_equal(o['eid'], r['eid']):
        errs.append('sorted_expert_ids')
    if not (o['written'] == 1).all():
        errs.append(f"positions written {np.bincount(o['written'])} (0 = a hole, 2 = a double write)")
    ex = np.repeat(r['eid'][:total // bm], bm)
    kr = np.sort(ex * (1 << 40) + r['sid'][:total])
    ko = np.sort(ex * (1 << 40) + o['sid'][:total])
    if not np.array_equal(kr, ko):
        errs.append('per-expert multiset of sorted_token_ids')
    sid, sw = o['sid'][:total], o['sw'][:total]
    tok, slot = sid & 0xffffff, sid >> 24
    real = tok < M
    wexp = np.zeros(total, np.float32)
    wexp[real] = w[tok[real], np.minimum(slot[real], K - 1)]
    if not np.array_equal(sw, wexp):
        errs.append('sorted_weights')
    if not np.array_equal(o['sid'][total:], r['sid'][total:]) or not (o['sw'][total:] == 0).all():
        errs.append('tail sentinels')
    return errs


def routing(rng, M, E, K, kind):
    if kind == 'uniform':
        ids = np.stack([rng.permutation(E)[:K] for _ in range(M)])
    elif kind == 'skew':                                    # most pairs on a few experts
        ids = np.stack([rng.choice(min(E, max(5, K)), K, replace=False) if rng.random() < 0.7 else rng.permutation(E)[:K] for _ in range(M)])
    elif kind == 'one':                                     # every pair on expert 0..K-1
        ids = np.tile(np.arange(K), (M, 1))
    elif kind == 'oor':                                     # ids outside 0..E are ignored
        ids = np.stack([rng.permutation(E)[:K] for _ in range(M)])
        ids[rng.random(ids.shape) < 0.1] = -1
        ids[rng.random(ids.shape) < 0.05] = E + 3
    else:
        raise ValueError(kind)
    w = (rng.random((M, K)) + 0.1).astype(np.float32)
    return ids.astype(np.int32), w


def main():
    rng = np.random.default_rng(15)
    bad = 0
    cases = 0
    for E, K in ((256, 8), (384, 6), (512, 8), (8, 1), (128, 3)):
        for bm in (16, 32, 64, 128):
            for N in (2, 8, 32, 64):
                for M, kind in ((1, 'uniform'), (4, 'uniform'), (37, 'skew'), (128, 'uniform'), (300, 'oor'), (64, 'one')):
                    if E == 8 and K > E:
                        continue
                    ids, w = routing(rng, M, E, K, kind)
                    errs = compare(ids, w, E, bm, N, rng)
                    cases += 1
                    if errs:
                        bad += 1
                        if bad <= 8:
                            print(f'MISMATCH E={E} K={K} bm={bm} N={N} M={M} {kind}: {errs}')
    print(f'{cases - bad}/{cases} configurations match the one-CTA reference')
    print('FAIL' if bad else 'OK')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
