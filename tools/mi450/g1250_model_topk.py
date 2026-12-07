"""CPU model of the single-launch multi-CTA top-K `topk_per_row_g1250_{decode,prefill,plain}_f32_k<K>_mcta<G>` (docs/g1250-indexer.md, section 2.2.4), no GPU, numpy only.

It runs the CTA program of `amdgpu_stage::g1250_indexer::topk_mc_stage` for `G` CTAs of 256 threads per row, in a RANDOM interleaving of the CTAs' atomics (the LDS tickets inside a CTA, the global output / tie reservations
between CTAs, the last-arriver ticket): the per-CTA slice `[gx ceil(len / G), ..)`, the 11-bit local histogram added into the row's ping-pong `ws_hist[row][parity]` (parity = the arrival counter's generation & 1; the other parity
is zeroed, with its output / tie cursors, for the next launch), the 2048-bin scan (256 threads x 8 bins, wave32 prefix + wave totals), the per-CTA slot reservation from the local histogram, the selected columns written to
their slots or the tie list, the last arriver's two radix passes (11 + 10 bits) over the tie list. It checks, over several consecutive launches on the SAME workspace (including launches that skip a row), that:

* the K selected columns are distinct, inside the row, written exactly once, and their sorted values equal the K largest values (ties are free);
* a short row (`len <= K`) is the whole row in column order followed by -1;
* after a launch the parity NOT used holds an all-zero histogram and zero cursors (so the next launch finds a clean buffer), and the cursors of the used parity end at `above0 (+ tie0 when direct)` / `tie0`.

    python tools/mi450/g1250_model_topk.py        # exits 1 on any mismatch
"""
import sys
import numpy as np

T = 256
HI = 21


def key_of(x):
    bits = x.astype(np.float32).view(np.int32)
    flip = np.where(bits < 0, np.int32(-1), np.int32(-2**31)).astype(np.int32)
    return (bits ^ flip).view(np.uint32)


def scan_model(bins, target):
    """256 threads x 8 bins: (bin, count above the bin, count in it) of the `target`-th largest key; exactly one thread owns the target"""
    v = bins.reshape(T, 8).astype(np.int64)
    s = v.sum(axis=1)
    incl_w = np.concatenate([np.cumsum(s[w * 32:(w + 1) * 32]) for w in range(8)])      # the wave32 inclusive scan
    wt = np.array([s[w * 32:(w + 1) * 32].sum() for w in range(8)])
    pre = np.concatenate([np.full(32, wt[:w].sum()) for w in range(8)])
    grand = wt.sum()
    incl = incl_w + pre
    above_t = grand - incl
    suffix = above_t + s
    own = (suffix >= target) & (above_t < target)
    assert own.sum() == 1, f"one owner thread expected, got {own.sum()} (target {target}, total {grand})"
    t = int(np.argmax(own))
    cum = int(above_t[t])
    for j in range(7, -1, -1):
        c2 = cum + int(v[t, j])
        if c2 >= target:
            return 8 * t + j, cum, int(v[t, j])
        cum = c2
    raise AssertionError('owner found no bin')


class Row:
    """the per-row device state: the two ping-pong histograms, the control words, the tie list"""

    def __init__(self, stride):
        self.hist = np.zeros((2, 2048), np.int64)
        self.arrive = 0
        self.done = 0
        self.out = [0, 0]
        self.tie = [0, 0]
        self.tie_k = np.zeros(stride, np.uint32)
        self.tie_c = np.zeros(stride, np.int64)


def launch(x, lens, starts, K, G, rows, rng):
    """one launch over the R rows of `x` [R, stride] (`lens` / `starts`: python ints); returns the [R, K] output columns (absolute columns, -1 = unwritten)"""
    R, stride = x.shape
    lg = G.bit_length() - 1
    out = np.full((R, K), -7, np.int64)
    written = np.zeros((R, K), np.int32)
    info = []
    for r in range(R):
        L, s0 = int(lens[r]), int(starts[r])
        if L <= K:                                                   # CTA 0 of the row: the whole row, then -1
            out[r, :] = -1
            out[r, :L] = s0 + np.arange(L)
            written[r, :] = 1
            info.append(None)
            continue
        st = rows[r]
        row = x[r, s0:s0 + L]
        keys = key_of(row)
        cs = (L + G - 1) >> lg
        sl = [(g * cs, min(g * cs + cs, L)) for g in range(G)]
        gen = st.arrive >> lg                                          # every CTA reads the counter before it arrives: the same generation
        par = gen & 1
        # 1. local histograms -> ws_hist[par]; zero the other parity and its cursors (CTA 0)
        H0 = []
        for (c0, c1) in sl:
            h = np.bincount((keys[c0:c1] >> HI).astype(np.int64), minlength=2048) if c1 > c0 else np.zeros(2048, np.int64)
            H0.append(h)
            st.hist[par] += h
        covered = np.zeros(2048, bool)
        for gx in range(G):
            for s in range(max(8 // G, 1)):
                for tid in range(T):
                    w = (gx * 256 + tid) + s * G * 256
                    if w < 2048:
                        covered[w] = True
        assert covered.all(), "the other parity is zeroed in full"
        st.hist[1 - par][:] = 0
        st.out[1 - par] = 0
        st.tie[1 - par] = 0
        st.arrive += G                                                 # the G tickets of the arrival barrier
        # 2. scan
        bin0, above0, tie0 = scan_model(st.hist[par], K)
        rem = K - above0
        direct = tie0 == rem
        assert 0 < rem <= tie0 and above0 < K
        # 3. reservations (CTA order random) and the slot writes (ticket order inside a CTA random)
        order = rng.permutation(G)
        gt_tot = 0
        for gx in order:
            c0, c1 = sl[gx]
            h = H0[gx]
            gt_local = int(h[bin0 + 1:].sum())
            eq_local = int(h[bin0])
            n_out = gt_local + (eq_local if direct else 0)
            n_tie = 0 if direct else eq_local
            base_o = st.out[par]
            st.out[par] += n_out if n_out > 0 else 0
            base_t = st.tie[par]
            st.tie[par] += n_tie if n_tie > 0 else 0
            kk = keys[c0:c1]
            hi = (kk >> HI).astype(np.int64)
            sel_o = (hi > bin0) | ((hi == bin0) & direct)
            sel_t = (hi == bin0) & (not direct)
            io = rng.permutation(np.nonzero(sel_o)[0])
            assert len(io) == n_out
            for j, i in enumerate(io):
                slot = base_o + j
                out[r, slot] = s0 + c0 + i
                written[r, slot] += 1
            it = rng.permutation(np.nonzero(sel_t)[0])
            assert len(it) == n_tie
            for j, i in enumerate(it):
                st.tie_k[base_t + j] = kk[i]
                st.tie_c[base_t + j] = s0 + c0 + i
        # 4. the last arriver
        if not direct:
            for ticket in rng.permutation(G):                          # the done-counter tickets: the CTA with ticket & (G-1) == G-1 is last
                st.done += 1
            ncand = tie0
            kk = st.tie_k[:ncand].astype(np.int64)
            cc = st.tie_c[:ncand]
            h1 = np.bincount((kk >> 10) & 2047, minlength=2048)
            d1, bef1, _ = scan_model(h1, rem)
            rem1 = rem - bef1
            hi22 = (bin0 << 11) + d1
            m = (kk >> 10) == hi22
            h2 = np.bincount(kk[m] & 1023, minlength=2048)
            d2, bef2, _ = scan_model(h2, rem1)
            rem2 = rem1 - bef2
            thr = (hi22 << 10) + d2
            gtm = kk > thr
            eqm = kk == thr
            assert gtm.sum() == rem - rem2
            for j, i in enumerate(rng.permutation(np.nonzero(gtm)[0])):
                slot = above0 + j
                out[r, slot] = cc[i]
                written[r, slot] += 1
            for j, i in enumerate(rng.permutation(np.nonzero(eqm)[0])):
                if j < rem2:
                    slot = K - rem2 + j
                    out[r, slot] = cc[i]
                    written[r, slot] += 1
        # the invariants the next launch relies on
        assert not st.hist[1 - par].any() and st.out[1 - par] == 0 and st.tie[1 - par] == 0
        assert st.out[par] == above0 + (tie0 if direct else 0) and st.tie[par] == (0 if direct else tie0)
        info.append((bin0, above0, tie0, direct, par))
    return out, written, info


def check(x, out, written, lens, starts, K):
    R = x.shape[0]
    bad = []
    for r in range(R):
        L, s0 = int(lens[r]), int(starts[r])
        if L <= K:
            exp = np.concatenate([s0 + np.arange(L), np.full(K - L, -1)])
            if not np.array_equal(out[r], exp):
                bad.append((r, 'short row'))
            continue
        if not (written[r] == 1).all():
            bad.append((r, f'slots written {np.bincount(written[r])}'))
            continue
        rel = out[r] - s0
        if (rel < 0).any() or (rel >= L).any() or len(np.unique(rel)) != K:
            bad.append((r, 'columns not distinct / outside the row'))
            continue
        got = np.sort(x[r, s0:s0 + L][rel])[::-1]
        ref = np.sort(x[r, s0:s0 + L])[::-1][:K]
        if not np.array_equal(got, ref):
            bad.append((r, 'values differ from the K largest'))
    return bad


def data(rng, R, stride, dist):
    x = rng.standard_normal((R, stride)).astype(np.float32)
    if dist == 'clustered':
        x = (np.round(x * 8) / 8).astype(np.float32)
    elif dist == 'dense':
        x = (1.0 + rng.random((R, stride)) * 0.9).astype(np.float32)
    elif dist == 'dense_tied':
        x = (1.0 + np.floor(rng.random((R, stride)) * 16) / 16).astype(np.float32)
    elif dist == 'equal':
        x = np.full((R, stride), 1.5, np.float32)
    elif dist == 'neg':
        x = (-rng.random((R, stride)) * 3 - 0.001).astype(np.float32)
    elif dist == 'mixed':
        x[:, ::97] *= 1000
    elif dist == 'twolevel':                                          # two plateaus: the threshold bin is exactly one of them
        x = np.where(rng.random((R, stride)) < 0.3, 2.0, 1.0).astype(np.float32)
    return x


def main():
    rng = np.random.default_rng(12)
    bad = 0
    cases = 0
    configs = [  # (R, stride, K, G, ragged)
        (4, 3000, 512, 2, True), (3, 5000, 512, 4, True), (2, 16384, 512, 16, False), (2, 20000, 1024, 8, True), (2, 8192, 2048, 64, True),
        (2, 40000, 2048, 4, False), (3, 700, 512, 16, True), (2, 513, 512, 2, False), (2, 1024, 1024, 8, False), (1, 2048, 512, 16, False),
    ]
    for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'equal', 'neg', 'mixed', 'twolevel'):
        for (R, stride, K, G, ragged) in configs:
            x = data(rng, R, stride, dist)
            lens = [stride] * R
            starts = [0] * R
            if ragged:
                starts = [(r * 13) % 64 for r in range(R)]
                lens = [max(1, stride - (r * 29) % 200 - starts[r]) for r in range(R)]
            rows = [Row(stride) for _ in range(R)]
            # several launches on the SAME workspace: parity flips; the second launch skips row 0 (a short row), the third reuses it
            for launch_no in range(4):
                ln = list(lens)
                if launch_no == 1:
                    ln[0] = min(K, ln[0])
                out, written, _ = launch(x, ln, starts, K, G, rows, rng)
                errs = check(x, out, written, ln, starts, K)
                cases += 1
                if errs:
                    bad += 1
                    if bad <= 6:
                        print(f'MISMATCH dist={dist} R={R} stride={stride} K={K} G={G} launch={launch_no}: {errs[:2]}')
    print(f'{cases - bad}/{cases} launches match the reference top-K')
    print('FAIL' if bad else 'OK')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
