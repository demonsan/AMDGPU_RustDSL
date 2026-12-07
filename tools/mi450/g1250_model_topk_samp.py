"""CPU model of the sampled-pivot top-K kernels (docs/g1250-indexer.md 2.2.6 / 2.2.7), no GPU, numpy only:

* `topk_per_row_g1250_*_f32_k<K>_regs<E>x<T>` (`topk_samp_stage`): one CTA, the sample = every 8th column, the pivot bin of the `1.45 K / 8 + 8`-th largest sample, the survivors (top-11-bit bin >= pivot) in a list of at most 2048,
  the offset digit `min((key - (pivot << 21)) >> 15, 2047)`, the threshold bin (<= 128 keys, not the clamp bin 2047) -> the keys above it + the best `rem` of the bin by the composite `(key' & 0x1fffff) << 7 | (127 - ticket)`;
  any failed check -> the exact select of the whole row;
* `topk_per_row_g1250_*_f32_k<K>_msamp<G>` (`topk_msamp_stage`): `G` CTAs of 1024 threads x 32 columns, the sample = 64 chunks of 64 columns at `chunk len / 64`, the float target `1.45 K 4096 / len + 8`, per-CTA survivor
  regions of 1024 (an overflow or `n_c < K` or `len < 8192` -> the exact whole-row select by the last CTA).

Every case checks that the K chosen columns are distinct, inside the row, and that their sorted values equal the K largest values of the row, over gaussian / clustered / dense / dense-tied / equal / negative / mixed / trending /
block rows, ragged lengths and several K, and reports how often the fast path is taken.

    python tools/mi450/g1250_model_topk_samp.py        # exits 1 on any mismatch
"""
import sys
import numpy as np

CAP = 2048
TIE_CAP = 128


def key_of(x):
    bits = np.asarray(x, dtype=np.float32).view(np.int32)
    flip = np.where(bits < 0, np.int32(-1), np.int32(-2**31)).astype(np.int32)
    return (bits ^ flip).view(np.uint32)


def find_bin(hist, target):
    """(bin, keys above it, keys in it) of the `target`-th largest key of a 2048-bin histogram; (0, 0, 0) when the target exceeds the total (the RES words start zero)"""
    cum = 0
    for b in range(len(hist) - 1, -1, -1):
        if cum + hist[b] >= target:
            return b, cum, int(hist[b])
        cum += int(hist[b])
    return 0, 0, 0


def list_select(keys, cols, pb, K):
    """`list_select`: the survivors (keys, columns) -> the K selected columns, or None (the check failed: the caller falls back)"""
    base = np.uint32(pb) << np.uint32(21)
    kp = (keys - base).astype(np.uint32)
    dg = np.minimum(kp >> np.uint32(15), 2047).astype(np.int64)
    hist = np.bincount(dg, minlength=2048)
    bin0, bef0, tie0 = find_bin(hist, K)
    if not (tie0 <= TIE_CAP and bin0 < 2047):
        return None
    rem0 = K - bef0
    gt = dg > bin0
    eq = np.nonzero(dg == bin0)[0]
    comp = ((kp[eq] & np.uint32(0x1FFFFF)).astype(np.uint64) << np.uint64(7)) | (127 - np.arange(len(eq), dtype=np.uint64))
    order = np.argsort(-comp.astype(np.int64), kind='stable')
    sel_eq = eq[order[:rem0]]
    out = np.concatenate([cols[gt], cols[sel_eq]])
    assert len(out) == K, (len(out), K)
    return out


def exact(keys, K):
    """the exact whole-row select (any valid tie order)"""
    return np.argsort(-keys.astype(np.int64), kind='stable')[:K]


def samp_model(x, K, stride=8):
    n = len(x)
    keys = key_of(x)
    if n <= K:
        return np.arange(n), 'short'
    sk = keys[np.arange(0, n, stride)]
    hist = np.bincount((sk >> np.uint32(21)).astype(np.int64), minlength=2048)
    m = int(np.ceil(K * 1.45 / stride)) + 8
    pb, _, _ = find_bin(hist, m)
    surv = np.nonzero((keys >> np.uint32(21)) >= pb)[0]
    nc = len(surv)
    if K <= nc <= CAP:
        out = list_select(keys[surv], surv, pb, K)
        if out is not None:
            return out, 'fast'
    return exact(keys, K), 'fallback'


def msamp_model(x, K, G, E=32, T=1024):
    n = len(x)
    keys = key_of(x)
    if n <= K:
        return np.arange(n), 'short'
    if n >= 8192:
        chunks = [((c * n) >> 6) + np.arange(64) for c in range(64)]
        sk = keys[np.concatenate(chunks)]
        hist = np.bincount((sk >> np.uint32(21)).astype(np.int64), minlength=2048)
        m = int(np.float32(K * 1.45 * 4096.0) * (np.float32(1.0) / np.float32(n))) + 8
        pb, _, _ = find_bin(hist, m)
        slice_n = T * E
        cnts, surv = [], []
        for g in range(G):
            lo, hi = g * slice_n, min(n, (g + 1) * slice_n)
            idx = np.arange(lo, hi) if lo < n else np.arange(0)
            hit = idx[(keys[idx] >> np.uint32(21)) >= pb]
            cnts.append(len(hit))
            surv.append(hit[:1024])
        if all(c <= 1024 for c in cnts) and sum(cnts) >= K:
            s = np.concatenate(surv)
            out = list_select(keys[s], s, pb, K)
            if out is not None:
                return out, 'fast'
    return exact(keys, K), 'fallback'


def data(dist, n, rng):
    x = rng.standard_normal(n).astype(np.float32)
    if dist == 'clustered':
        x = np.round(x * 8) / 8
    elif dist == 'dense':
        x = 1.0 + rng.random(n).astype(np.float32) * 0.9
    elif dist == 'dense_tied':
        x = 1.0 + np.floor(rng.random(n) * 16).astype(np.float32) / 16
    elif dist == 'equal':
        x = np.full(n, 1.5, dtype=np.float32)
    elif dist == 'neg':
        x = -rng.random(n).astype(np.float32) * 3 - 0.001
    elif dist == 'mixed':
        x[::97] *= 1000
    elif dist == 'trend':   # the mean rises along the row: a sample of every 8th column still sees it; the 64 chunks too
        x = x + np.linspace(-3, 3, n, dtype=np.float32)
    elif dist == 'blocks':  # one block of the row holds all the large keys (a sample that can miss it)
        x = x * 0.1
        x[n // 3:n // 3 + 700] += 5
    elif dist == 'tail':    # the large keys are all in the last 400 columns
        x[-400:] += 6
    return x.astype(np.float32)


def check(x, K, out, name):
    n = len(x)
    if n <= K:
        assert np.array_equal(out, np.arange(n)), name
        return
    assert len(out) == K and len(np.unique(out)) == K and out.min() >= 0 and out.max() < n, (name, 'indices')
    got = np.sort(x[out])[::-1]
    ref = np.sort(x)[::-1][:K]
    assert np.array_equal(got, ref), (name, 'values differ')


def main():
    rng = np.random.default_rng(7)
    dists = ['gauss', 'clustered', 'dense', 'dense_tied', 'equal', 'neg', 'mixed', 'trend', 'blocks', 'tail']
    stats = {}
    cases = 0
    for dist in dists:
        for n in (700, 2048, 3000, 8192, 9000, 12000, 16384):
            for K in (256, 512, 1024):
                x = data(dist, n, rng)
                out, path = samp_model(x, K)
                check(x, K, out, f'samp {dist} n={n} K={K}')
                stats.setdefault(('samp', dist), {}).setdefault(path, 0)
                stats[('samp', dist)][path] += 1
                cases += 1
        for n in (8191, 8192, 20000, 65536, 100000, 131072, 131000):
            for K, G in ((512, 4), (1024, 4), (1024, 8), (2048, 4)):
                if n > G * 32768:
                    continue
                x = data(dist, n, rng)
                out, path = msamp_model(x, K, G)
                check(x, K, out, f'msamp {dist} n={n} K={K} G={G}')
                stats.setdefault(('msamp', dist), {}).setdefault(path, 0)
                stats[('msamp', dist)][path] += 1
                cases += 1
    for key, v in sorted(stats.items()):
        print(key, v)
    print(f'{cases} cases: every selection exact')


if __name__ == '__main__':
    main()
