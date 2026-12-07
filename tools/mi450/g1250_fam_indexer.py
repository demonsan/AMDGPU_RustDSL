"""#11 / #12 / #13 families of tools/mi450/g1250_run.py: paged MQA logits (FP8 / MXFP4), per-row top-K + argmax, rotate + MX quantization (DSA indexer).

Every case: a contract-checked watchdog launch first (polled-deadline launcher), then the full check/timing sequence; the output is compared with exact fp32 / integer references computed from the same quantized
operands (0 NaN, 0 out-of-tolerance elements, and for the logits / top-K the untouched-sentinel check of every element the kernel must not write).
"""
import math, os, sys
from g1250_bench import *

SENT = -12345.0
AITER_TESTS_DIR = os.environ.get('AITER_OP_TESTS', '')
MQA_PRE_CHUNK = int(os.environ.get('G1250_MQA_CHUNK') or 0)   # pages per CTA of the preshuffled `_s` kernel (0: dispatch::g1250_mqa_pre_split's rule)


def f32dev(v):
    return torch.tensor([v], dtype=torch.float32, device=DEV)


def smoke(k, ka, grid):
    k.run(ka, grid)
    torch.cuda.synchronize()


def rand_fp8(*shape, seed=0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=g, device=DEV) * scale).clamp(-400, 400).to(torch.float8_e4m3fn)


def rand_bytes(*shape, seed=0, lo=0, hi=256):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randint(lo, hi, shape, generator=g, device=DEV, dtype=torch.int32).to(torch.uint8)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #11 paged MQA logits
# ----------------------------------------------------------------------------------------------------------------------------------------------
def mqa_make(dt, T, H, ctx, maxp, P, seed=21):
    """operands + the exact dequantized f32 views (qf [T, H, 128], kf [P, 64, 128] with every scale folded in)"""
    g = torch.Generator(device=DEV).manual_seed(seed)
    d = {}
    if dt == 'fp8':
        d['q'] = rand_fp8(T, H, 128, seed=seed)
        d['k_cache'] = rand_fp8(P, 64, 128, seed=seed + 1)
        d['k_scale'] = (torch.rand(P, 64, generator=g, device=DEV) + 0.5)
        d['qf'] = d['q'].float()
        d['kf'] = d['k_cache'].float() * d['k_scale'].unsqueeze(-1)   # the kernel multiplies the dot product by k_scale[key]: the same value
    else:
        d['q'] = rand_bytes(T, H, 64, seed=seed)
        d['q_scale'] = rand_bytes(T, H, 4, seed=seed + 1, lo=122, hi=130)
        d['k_cache'] = rand_bytes(P, 64, 64, seed=seed + 2)
        d['k_scale'] = rand_bytes(P, 64, 4, seed=seed + 3, lo=122, hi=130)
        d['qf'] = (fp4_to_f32(d['q']).view(T, H, 4, 32) * e8m0_to_f32(d['q_scale']).unsqueeze(-1)).view(T, H, 128)
        d['kf'] = (fp4_to_f32(d['k_cache']).view(P, 64, 4, 32) * e8m0_to_f32(d['k_scale']).unsqueeze(-1)).view(P, 64, 128)
    d['head_w'] = torch.randn(T, H, generator=g, device=DEV)
    return d


def mqa_ref(d, pt, ctxs, T, H, scale, stride):
    out = torch.full((T, stride), SENT, device=DEV)
    for t in range(T):
        c = int(ctxs[t])
        if c <= 0:
            continue
        npg = -(-c // 64)
        kt = d['kf'][pt[t, :npg].long()].reshape(-1, 128)[:c]
        s = torch.matmul(d['qf'][t], kt.t())   # [H, c], the dot over the 128 dims (fp8 / fp4 products are exact in f32)
        if 'k_scale' in d and d['k_scale'].dtype == torch.float32:
            pass   # folded into kf
        s = torch.relu(s * scale)
        out[t, :c] = (d['head_w'][t].unsqueeze(-1) * s).sum(0)
    return out


def mqa_pack_preshuf(d, P):
    """the vendor's packed preshuffled page layout (`[P, 64 x 128 data bytes shuffled in 16-key groups + 64 f32 scales]`) of the operands `d`, as bytes `[P, 8448]`"""
    if AITER_TESTS_DIR and AITER_TESTS_DIR not in sys.path:
        sys.path.insert(0, AITER_TESTS_DIR)
    import test_flydsl_fp8_paged_mqa_logits as tv
    data = d['k_cache'].view(torch.uint8).reshape(P, 64 * 128)
    sc = d['k_scale'].contiguous().view(torch.uint8).reshape(P, 64 * 4)
    kvk = tv.preshuffle_kv_data(torch.cat([data, sc], 1).reshape(P, 64, 1, 132), 128)
    return kvk.reshape(P, 64 * 132).contiguous()


def mqa_case(case, dt, regime, T, H, ctx, dotime, chunk_pages=None, note0='', shared_pages=False):
    sfx = {'s': '_s', 'med': '', 'rowgrp': '_rowgrp', 'pre': '', 'pres': '_s'}[regime]
    pre = regime in ('pre', 'pres')
    name = f'paged_mqa_logits_g1250_{"fp8_preshuf" if pre else ("fp8" if dt == "fp8" else "mxfp4")}_h{H}_d128{sfx}'
    if not sel(name) or not have(name):
        return None
    k = Kern(name)
    maxp = -(-ctx // 64)
    stride = maxp * 64
    rows = -(-T // 16) * 16 if regime == 'rowgrp' else T
    P = maxp * (1 if shared_pages else T) + 3
    d = mqa_make(dt, rows, H, ctx, maxp, P)
    g = torch.Generator(device=DEV).manual_seed(5)
    # page tables: every row a random permutation of distinct pages; rowgrp: the 16 rows of a group share the first row's table
    pt = torch.stack([torch.randperm(P, generator=g, device=DEV)[:maxp] for _ in range(rows)]).int()
    if regime == 'rowgrp':
        pt = pt[::16].repeat_interleave(16, 0).contiguous()
    ctxs = torch.randint(max(1, ctx // 2), ctx + 1, (rows,), generator=g, device=DEV).int()
    ctxs[0] = ctx
    if T > 1:
        ctxs[1] = max(1, ctx - 37)   # a partial last page
    ctxs[rows - 1 if rows == T else T - 1] = max(1, ctx // 3 + 5)
    if rows > T:
        ctxs[T:] = 0
    scale = 1.0 / math.sqrt(128) * 0.5
    ref_ctx = ctxs.clone()
    nc = 1
    if regime in ('s', 'pres'):
        pre_rule = min(16, max(2, -(-(T * maxp) // 1024)))   # dispatch::g1250_mqa_pre_split
        chunk_pages = chunk_pages or ((MQA_PRE_CHUNK or pre_rule) if regime == 'pres' else 2)
        nc = -(-maxp // chunk_pages)
    kv0 = mqa_pack_preshuf(d, P) if pre else None

    def make_set(i):
        c = (lambda x: x if i == 0 else x.clone())
        if pre:
            kw = dict(q=c(d['q']), kv=c(kv0), head_w=c(d['head_w']))
        else:
            kw = {n: c(d[n]) for n in (('q', 'k_cache', 'k_scale', 'head_w') if dt == 'fp8' else ('q', 'q_scale', 'k_cache', 'k_scale', 'head_w'))}
        kw.update(page_table=c(pt), ctx_lens=c(ctxs), out=torch.full((rows, stride), SENT, device=DEV), t=T, max_pages=maxp, stride=stride, scale=scale, chunk_pages=chunk_pages or 1)
        return kw
    kw = make_set(0)
    grid = (-(-T // 16), 1, 1) if regime == 'rowgrp' else (T, nc, 1)
    smoke(k, k.karg(**kw), grid)
    kw['out'].fill_(SENT)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ref = mqa_ref(d, pt, ref_ctx, T, H, scale, stride)
    got = kw['out'][:T]
    inr = torch.arange(stride, device=DEV).unsqueeze(0) < ref_ctx[:T].unsqueeze(1).long()
    err = (got - ref).abs()
    rowmax = ref.masked_fill(~inr, 0).abs().amax(-1, keepdim=True)
    tol = 1e-3 * rowmax + 1e-4 * ref.abs()
    bad = ((err > tol) & inr).sum().item()
    nan = torch.isnan(got[inr]).sum().item()
    stray = ((got != SENT) & ~inr).sum().item()   # elements past the context must stay untouched
    ok = bad == 0 and nan == 0 and stray == 0
    note = f'nan={nan} out_of_tol={bad}/{inr.sum().item()} stray_writes={stray} max_err/rowmax={(err / rowmax.clamp_min(1e-30))[inr].max().item():.2e}'
    us = ref_t = None
    rname = 'FlyDSL / aiter'
    if dotime:
        nb = T * (ctx * (128 if dt == 'fp8' else 64) + ctx * 4) + T * ctx * 4
        sets = [kw] + [make_set(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s) for s in sets], grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        try:
            from g1250_base_idx import mqa_baseline
            bsets = sets
            if pre:   # the vendor baseline packs the cache itself from the unpacked operands
                bsets = [dict(q=s_['q'], k_cache=d['k_cache'], k_scale=d['k_scale'], head_w=s_['head_w'], page_table=s_['page_table'], ctx_lens=s_['ctx_lens'], out=s_['out']) for s_ in sets]
            base = mqa_baseline(dt, d, pt, ctxs, T, H, ctx, scale, stride, ref, inr, bsets)
        except Exception as e:
            print('    baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
            base = None
        if base:
            ref_t, rname = base[:2], base[2]
    record('11', case, name, f'T={T} H={H} ctx={ctx}' + (f' chunk_pages={chunk_pages} chunks={nc}' if regime in ('s', 'pres') else '') + note0, ok, us, rname, ref_t, note)
    return us


def fam_mqa(case, dotime):
    if want(case, 'T'):
        for dt in ('fp8', 'mxfp4'):
            for H in (16, 32, 64):
                mqa_case('T', dt, 'med', 3, H, 200, dotime)
                mqa_case('T', dt, 's', 2, H, 700, dotime)
                mqa_case('T', dt, 'rowgrp', 20, H, 300, dotime)
    if want(case, 'T'):
        for H in (16, 32, 64):
            mqa_case('T', 'fp8', 'pre', 3, H, 200, dotime)
            mqa_case('T', 'fp8', 'pres', 2, H, 700, dotime)
    if want(case, 'S'):
        mqa_case('S', 'fp8', 'pres', 1, 32, 1024, dotime)
        mqa_case('S', 'fp8', 'pre', 1, 32, 1024, dotime)
        for dt in ('fp8', 'mxfp4'):
            mqa_case('S', dt, 's', 1, 32, 1024, dotime)
            mqa_case('S', dt, 'med', 1, 32, 1024, dotime)
            mqa_case('S', dt, 'rowgrp', 1, 32, 1024, dotime)
    if want(case, 'M'):
        mqa_case('M', 'fp8', 'pres', 16, 32, 16384, dotime)
        mqa_case('M', 'fp8', 'pre', 16, 32, 16384, dotime)
        for dt in ('fp8', 'mxfp4'):
            mqa_case('M', dt, 'med', 16, 32, 16384, dotime)
            mqa_case('M', dt, 'rowgrp', 16, 32, 16384, dotime)
            mqa_case('M', dt, 's', 16, 32, 16384, dotime)
    if want(case, 'L'):
        mqa_case('L', 'fp8', 'pres', 64, 64, 65536, dotime)
        mqa_case('L', 'fp8', 'pre', 64, 64, 65536, dotime)
        for dt in ('fp8', 'mxfp4'):
            mqa_case('L', dt, 'rowgrp', 64, 64, 65536, dotime)
            mqa_case('L', dt, 'med', 64, 64, 65536, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #12 top-K per row + argmax
# ----------------------------------------------------------------------------------------------------------------------------------------------
def bucket16(x):
    """the top 16 bits of the order-preserving 32-bit key of f32 `x` (the `_fast` selector's key)"""
    u = x.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    o = torch.where(u >= 0x80000000, 0xFFFFFFFF - u, u | 0x80000000)
    return o >> 16


def check_topk(logits, idx, lens, starts, K, fast, label=''):
    """logits [R, stride] f32; idx [R, K] i32 (columns relative to the row start); lens/starts [R] (python ints). Exact membership up to ties: sorted values of the chosen columns == the K largest
    values (`fast`: the same on the 16-bit key bucket); a short row (L <= K) is the whole row in column order followed by -1. Returns (ok, note)."""
    R = logits.shape[0]
    bad_rows = 0
    short_bad = 0
    dup = 0
    oob = 0
    nrec = 0.0
    nrow = 0
    for r in range(R):
        L, s0 = int(lens[r]), int(starts[r])
        row = logits[r, s0:s0 + L]
        ir = idx[r].long()
        ir = torch.where(ir >= 0, ir - s0, ir)   # the indices are absolute columns: relative to the row start for the comparison
        if L <= K:
            exp = torch.cat([torch.arange(L, device=DEV), torch.full((K - L,), -1, device=DEV)])
            if not torch.equal(ir, exp):
                short_bad += 1
            continue
        if (ir < 0).any() or (ir >= L).any():
            oob += 1
            continue
        if torch.unique(ir).numel() != K:
            dup += 1
            continue
        got = row[ir]
        ref = torch.topk(row, K).values
        if fast:
            ok = torch.equal(torch.sort(bucket16(got)).values, torch.sort(bucket16(ref)).values)
        else:
            ok = torch.equal(torch.sort(got, descending=True).values, ref)
        if not ok:
            bad_rows += 1
        # recall against the exact fp32 top-K set (ties make this a lower bound for tied data)
        thr = ref[-1]
        nrec += (got >= thr).float().mean().item()
        nrow += 1
    ok = bad_rows == 0 and short_bad == 0 and dup == 0 and oob == 0
    return ok, f'rows={R} wrong_topk_rows={bad_rows} short_row_bad={short_bad} dup_rows={dup} oob_rows={oob} recall_vs_fp32={(nrec / max(nrow, 1)):.6f}'


def topk_data(R, stride, dist, seed=31):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(R, stride, generator=g, device=DEV)
    if dist == 'clustered':
        x = (x * 8).round() / 8   # exact ties everywhere, also at the threshold
    elif dist == 'bf16':
        x = x.to(torch.bfloat16).float()   # keys that agree in the top 16 bits are equal: `_fast` is exact on it
    elif dist == 'dense':
        x = 1.0 + torch.rand(R, stride, generator=g, device=DEV) * 0.9   # every key shares the top byte (0x3F, [0.5, 2)): more candidates than the LDS buffer holds -> the global-memory fallback
    elif dist == 'dense_tied':
        x = 1.0 + (torch.rand(R, stride, generator=g, device=DEV) * 16).floor() / 16
    elif dist == 'equal':
        x = torch.full((R, stride), 1.5, device=DEV)   # one tie bin holding the whole row: the multi-CTA select's tie list takes every column
    elif dist == 'neg':
        x = -torch.rand(R, stride, generator=g, device=DEV) * 3 - 0.001
    elif dist == 'mixed':   # a few huge values among gaussians
        x = torch.randn(R, stride, generator=g, device=DEV)
        x[:, ::97] *= 1000
    elif dist == 'distinct_bf16':
        # distinct bf16 values per row: a permutation of an arithmetic bf16 ladder
        base = (torch.arange(stride, device=DEV, dtype=torch.float32) - stride / 2) / 64.0
        base = base.to(torch.bfloat16).float()
        perm = torch.argsort(torch.rand(R, stride, generator=g, device=DEV), dim=1)
        x = base[perm]
    return x


MCTA_WS = {}


def mcta_ctas(R):
    """the CTAs per row of `dispatch::g1250_topk_mcta_plan`: the largest power of two with R G <= 256 WGPs, at most 64 (at least 2)"""
    return max(2, min(64, 1 << ((256 // R).bit_length() - 1)))


def topk_case(case, mode, R, ctx, K, dotime, fast=False, dist='gauss', next_n=1, ragged=True, note0='', reg='', mcta=0, msamp=0):
    """`mcta` = G: the opt-in single-launch multi-CTA select `..._mcta<G>` (G CTAs per row, grid (G, rows) / decode (G, B, next_n); `ws` / `ctr` allocated once per (shape, G) and shared by every launch: the arrival
    counters are never reset). NEVER launched with a (1, 1, 1) smoke grid: a lone CTA would take a ticket and time out in the bounded spin, leaving the counter generation misaligned for every later launch."""
    name = f'topk_per_row_g1250_{mode}_f32_k{K}' + ('_fast' if fast else '') + (f'_reg{reg}' if reg else '') + (f'_mcta{mcta}' if mcta else '') + (f'_msamp{msamp}' if msamp else '')
    gx = mcta or (int(str(msamp).split('e')[0]) if msamp else 0)   # (`msamp` = G or 'GeE': G CTAs per row, E keys per thread) CTAs per row of the multi-CTA forms (`_msamp<G>`: the sampled-pivot select, no co-residency requirement)
    if not sel(name) or not have(name):
        return
    k = Kern(name)
    stride = ctx
    B = R // next_n
    g = torch.Generator(device=DEV).manual_seed(9)
    x = topk_data(R, stride, dist)
    if mode == 'decode':
        sl = torch.full((R,), ctx, dtype=torch.int32, device=DEV)   # the contract declares one length per ROW (R >= B entries; the kernel reads the first B)
        if ragged and B > 1:
            sl[1::2] = torch.randint(max(next_n, K // 2), ctx + 1, ((B - 1) // 2 + (B - 1) % 2 * 0 + (B % 2 == 0) * 0 + len(range(1, B, 2)) * 0,), generator=g, device=DEV, dtype=torch.int32) if False else sl[1::2]
            for b in range(1, B, 2):
                sl[b] = max(next_n, ctx - 17 * b - 1)
        lens = [int(sl[b]) - next_n + j + 1 for b in range(B) for j in range(next_n)]
        starts = [0] * R
        kwb = dict(seq_lens=sl, next_n=next_n, rows=R)
        grid = (gx, B, next_n) if gx else (B, next_n, 1)
    elif mode == 'prefill':
        rs = torch.zeros(R, dtype=torch.int32, device=DEV)
        re = torch.full((R,), ctx, dtype=torch.int32, device=DEV)
        if ragged:
            for r in range(R):
                s0 = (r * 13) % 64
                rs[r] = s0
                re[r] = max(s0 + 1, ctx - (r * 29) % 200)
        lens = [int(re[r] - rs[r]) for r in range(R)]
        starts = [int(rs[r]) for r in range(R)]
        kwb = dict(row_starts=rs, row_ends=re, rows=R)
        grid = (gx, R, 1) if gx else (R, 1, 1)
    else:
        lens = [ctx] * R
        starts = [0] * R
        kwb = dict(len=ctx, rows=R)
        grid = (gx, R, 1) if gx else (R, 1, 1)
    nbytes = R * ctx * 4
    if gx:
        assert msamp or R * mcta <= 256, 'the CTAs of a launch must all be resident (rows x G <= 256 WGPs)'
        ws_key = ('msamp' if msamp else 'mcta', R, ctx, gx)
        if ws_key not in MCTA_WS:   # one ctr per (protocol, shape, G): `_mcta` advances modulo G while `_msamp`'s last CTA resets to 0, so they never share `ctr`
            row_ws_bytes = max(16384 + 8 * ctx, 256 + 8192 * gx)
            MCTA_WS[ws_key] = (torch.zeros(R * row_ws_bytes // 4, dtype=torch.int32, device=DEV), torch.zeros(R * 32, dtype=torch.int32, device=DEV))
        kwb['ws'], kwb['ctr'] = MCTA_WS[ws_key]

    def make_set(i):
        kw = dict(logits=x if i == 0 else x.clone(), indices=torch.full((R, K), -7, dtype=torch.int32, device=DEV), stride=stride, **{n: (v.clone() if (i and torch.is_tensor(v) and n not in ('ws', 'ctr')) else v) for n, v in kwb.items()})
        return kw
    kw = make_set(0)
    if not gx:
        smoke(k, k.karg(**kw), grid)
    kw['indices'].fill_(-7)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ok, note = check_topk(x, kw['indices'], lens, starts, K, fast)
    us = ref = None
    rname = 'aiter top_k_per_row / torch.topk'
    if dotime:
        sets = [kw] + [make_set(i) for i in range(1, nsets_for(nbytes))]
        us = k.time([k.karg(**s) for s in sets], grid)
        note += f' {nbytes / (us[1] * 1e3):.0f} GB/s cold'
        try:
            from g1250_base_idx import topk_baseline
            base = topk_baseline(mode, sets, R, ctx, K, next_n, lens, starts, lambda idx: check_topk(x, idx, lens, starts, K, False)[0])
        except Exception as e:
            print('    topk baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
            base = None
        if base:
            ref, rname = base[:2], base[2]
    record('12', case, name, f'R={R} ctx={ctx} k={K} {dist}' + (f' next_n={next_n}' if mode == 'decode' else '') + note0, ok, us, rname, ref, note)
    return us


def argmax_case(case, B, V, dotime, ties=False):
    name = f'argmax_bf16_g1250_v{V}'
    if not have(name):
        return
    k = Kern(name)
    g = torch.Generator(device=DEV).manual_seed(77)
    x = (torch.randn(B, V, generator=g, device=DEV) * 3).to(torch.bfloat16)
    if ties:   # the max repeated at several places: the lowest index must win
        for b in range(B):
            m = x[b].float().max().item() + 1.0
            for j in (V - 1, (V * 3) // 4 + b, V // 2 + 3 * b, 5 + b):
                x[b, j % V] = m
    x[0, 7] = float('nan') if B > 1 else x[0, 7]   # a NaN never wins
    xf = x.float().clone()
    xf[torch.isnan(xf)] = float('-inf')
    ref = xf.argmax(-1).int()   # torch's argmax returns the first (lowest) maximal index
    if B > 1 and torch.isinf(xf[B - 1]).all():
        pass
    def make(i):
        return dict(logits=x if i == 0 else x.clone(), out=torch.full((B,), -1, dtype=torch.int32, device=DEV), b=B)
    kw = make(0)
    grid = (B, 1, 1)
    smoke(k, k.karg(**kw), grid)
    kw['out'].fill_(-1)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    bad = (kw['out'] != ref).sum().item()
    ok = bad == 0
    note = f'mismatch={bad}/{B}'
    us = rf = None
    if dotime:
        nb = B * V * 2
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s) for s in sets], grid)
        fns = [(lambda s=s: torch.argmax(s['logits'], -1)) for s in sets]
        rf = (time_torch(fns, cold=False), time_torch(fns, cold=True))
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
    record('12', case, name, f'B={B} V={V}' + (' ties' if ties else ''), ok, us, 'torch.argmax', rf, note)


def fam_topk(case, dotime):
    if want(case, 'T'):
        for mode in ('decode', 'prefill', 'plain'):
            for K in (512, 1024, 2048):
                topk_case('T', mode, 6, 5000, K, dotime, next_n=2 if mode == 'decode' else 1, dist='gauss')
                topk_case('T', mode, 6, 5000, K, dotime, next_n=2 if mode == 'decode' else 1, dist='clustered')
                topk_case('T', mode, 4, 3000, K, dotime, fast=True, next_n=2 if mode == 'decode' else 1, dist='distinct_bf16')
                topk_case('T', mode, 4, 3000, K, dotime, fast=True, next_n=2 if mode == 'decode' else 1, dist='gauss')
        # the register-resident exact select (rows of at most 1024 E columns): every distribution (ties, a dense top byte, negatives, mixed magnitudes), ragged rows, K up to 2048
        for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'neg', 'mixed'):
            for mode, nn in (('plain', 1), ('prefill', 1), ('decode', 2)):
                topk_case('T', mode, 6, 3000, 512, dotime, dist=dist, next_n=nn, reg='4')
                topk_case('T', mode, 6, 7000, 1024, dotime, dist=dist, next_n=nn, reg='8')
                topk_case('T', mode, 4, 2048, 1024, dotime, dist=dist, next_n=nn, reg='2')
        # the 256-thread register form (the S default) and the sampled-pivot form (`s<E>x<T>`, the M default): every distribution (the equal / clustered / dense rows take the exact fallback), ragged rows, next_n = 2
        for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'equal', 'neg', 'mixed'):
            for mode, nn in (('plain', 1), ('prefill', 1), ('decode', 2)):
                topk_case('T', mode, 4, 2048, 512, dotime, dist=dist, next_n=nn, reg='8x256')
                if '--fast-topk' in sys.argv:   # the sampled-pivot select (`dispatch::g1250_topk_plan`: the default at M)
                    topk_case('T', mode, 6, 12000, 512, dotime, dist=dist, next_n=nn, reg='s32x512')
                    topk_case('T', mode, 3, 16384, 512, dotime, dist=dist, next_n=nn if nn == 1 else 1, reg='s32x512')
                    topk_case('T', mode, 3, 16384, 1024, dotime, dist=dist, next_n=nn if nn == 1 else 1, reg='s32x512')   # the other K of the default plan (K 512 .. 1024)
                    topk_case('T', mode, 3, 9000, 1024, dotime, dist=dist, next_n=nn if nn == 1 else 1, reg='s32x512')
        topk_case('T', 'decode', 4, 700, 1024, dotime, next_n=1, reg='1')   # rows with L <= K: whole row + -1
        topk_case('T', 'decode', 4, 700, 1024, dotime, next_n=1)   # rows with L <= K: whole row + -1
        topk_case('T', 'plain', 2, 1024, 1024, dotime)            # L == K
        topk_case('T', 'plain', 2, 1100, 1024, dotime)            # L = K + 76
        # the exact LDS candidate compaction (rows > 8192 columns): every distribution, K up to 2048, ragged prefill / next_n = 2 decode, and the dense forms that overflow the buffer (the global fallback)
        for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'neg', 'mixed'):
            topk_case('T', 'plain', 4, 20000, 512, dotime, dist=dist)
            topk_case('T', 'plain', 3, 131072, 1024, dotime, dist=dist)
            topk_case('T', 'prefill', 5, 40000, 2048, dotime, dist=dist)
            topk_case('T', 'decode', 6, 70000, 1024, dotime, dist=dist, next_n=2)
        argmax_case('T', 4, 129280, dotime, ties=True)
        argmax_case('T', 4, 129280, dotime)
        if '--fast-topk' in sys.argv:
            # the multi-CTA sampled-pivot select (`dispatch::g1250_topk_msamp_plan`): every mode and distribution (clustered / dense / equal rows take the exact whole-row fallback of the last CTA), ragged rows,
            # next_n = 2, rows of 8191 (the fallback of a short row), 9000 and 40000 columns, G 2 .. 8, K 512 / 1024 / 2048, short rows
            for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'equal', 'neg', 'mixed'):
                for mode, nn in (('plain', 1), ('prefill', 1), ('decode', 2)):
                    topk_case('T', mode, 6, 9000, 512, dotime, dist=dist, next_n=nn, msamp=2)
                    topk_case('T', mode, 4, 40000, 1024, dotime, dist=dist, next_n=nn, msamp=2)
                    topk_case('T', mode, 3, 100000, 1024, dotime, dist=dist, next_n=nn if nn == 1 else 1, msamp=4)
                    topk_case('T', mode, 3, 70000, 512, dotime, dist=dist, next_n=nn if nn == 1 else 1, msamp=3)   # the other K of the default plan (G = 3)
            topk_case('T', 'decode', 4, 700, 1024, dotime, next_n=1, msamp=4)      # rows with L <= K: whole row + -1
            topk_case('T', 'plain', 2, 8191, 1024, dotime, msamp=2)               # below the sampled path: the exact fallback
            topk_case('T', 'plain', 2, 1100, 1024, dotime, msamp=2)               # L = K + 76
        if '--mcta-topk' in sys.argv:
            # the single-launch multi-CTA select (opt-in, CPU-verified): every mode and distribution (ties up to a whole row in the threshold bin), ragged rows / next_n = 2, K 512 .. 2048, short rows, G 2 .. 16
            for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'equal', 'neg', 'mixed'):
                for mode, nn in (('plain', 1), ('prefill', 1), ('decode', 2)):
                    topk_case('T', mode, 6, 9000, 512, dotime, dist=dist, next_n=nn, mcta=4)
                    topk_case('T', mode, 4, 20000, 1024, dotime, dist=dist, next_n=nn, mcta=8)
                    topk_case('T', mode, 2, 40000, 2048, dotime, dist=dist, next_n=nn, mcta=16)
            topk_case('T', 'decode', 4, 700, 1024, dotime, next_n=1, mcta=4)      # rows with L <= K: whole row + -1
            topk_case('T', 'plain', 2, 1100, 1024, dotime, mcta=2)               # L = K + 76
            topk_case('T', 'plain', 2, 1024, 1024, dotime, mcta=2)               # L == K
    if want(case, 'S'):
        for mode in ('decode', 'prefill', 'plain'):
            topk_case('S', mode, 1, 2048, 512, dotime, reg='2')
            topk_case('S', mode, 1, 2048, 512, dotime, reg='8x256')
            topk_case('S', mode, 1, 2048, 512, dotime, reg='4x512')
            topk_case('S', mode, 1, 2048, 512, dotime, reg='16x128')   # (128 threads: 5.6 us, slower than the 256-thread default)
            topk_case('S', mode, 1, 2048, 512, dotime)
            topk_case('S', mode, 1, 2048, 512, dotime, fast=True, dist='distinct_bf16')
        topk_case('S', 'decode', 1, 2048, 512, dotime, fast=True)
        if '--mcta-topk' in sys.argv:
            for mode in ('decode', 'prefill', 'plain'):
                topk_case('S', mode, 1, 2048, 512, dotime, mcta=16, note0=' (S probe: the plan keeps the register-resident select)')
        argmax_case('S', 1, 129280, dotime)
    if want(case, 'M'):
        for mode in ('decode', 'prefill', 'plain'):
            topk_case('M', mode, 16, 16384, 512, dotime, reg='16')
            topk_case('M', mode, 16, 16384, 512, dotime, reg='32x512')
            if '--fast-topk' in sys.argv:   # the opt-in sampled-pivot select
                topk_case('M', mode, 16, 16384, 512, dotime, reg='s' + (sys.argv[sys.argv.index('--sreg') + 1] if '--sreg' in sys.argv else '32x512'))   # `--sreg 16x1024`: another sampled-pivot shape
                topk_case('M', mode, 16, 16384, 512, dotime, reg='s32x512', dist='clustered')   # the tie fast path: hundreds of exactly equal keys at the threshold
            topk_case('M', mode, 16, 16384, 512, dotime)
            if '--mcta-topk' in sys.argv:
                topk_case('M', mode, 16, 16384, 512, dotime, mcta=mcta_ctas(16))
        if '--msamp-m' in sys.argv:   # the multi-CTA sampled-pivot select at M: `--msamp-m 1e32,2e16,4e8` = `_msamp<G>e<E>` (G CTAs per row, E keys per thread of 512)
            for spec in sys.argv[sys.argv.index('--msamp-m') + 1].split(','):
                for dist in (('gauss', 'clustered', 'dense', 'dense_tied', 'equal') if '--dists' in sys.argv else ('gauss', 'clustered')):
                    for mode in (('decode', 'prefill', 'plain') if '--modes' in sys.argv else ('plain',)):
                        topk_case('M', mode, 16, 16384, 512, dotime, dist=dist, msamp=spec)
        if '--dists' in sys.argv:   # the timing of the exact and the sampled-pivot select on every distribution (the tie-heavy rows take the sampled form's fallback)
            for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'equal'):
                topk_case('M', 'plain', 16, 16384, 512, dotime, reg='16', dist=dist)
                topk_case('M', 'plain', 16, 16384, 512, dotime, reg='s32x512', dist=dist)
        argmax_case('M', 16, 129280, dotime)
    if want(case, 'L'):
        for mode in ('decode', 'prefill', 'plain'):
            topk_case('L', mode, 64, 131072, 1024, dotime)
            if '--mcta-topk' in sys.argv:
                topk_case('L', mode, 64, 131072, 1024, dotime, mcta=mcta_ctas(64))
        topk_case('L', 'decode', 64, 131072, 1024, dotime, dist='clustered')
        if '--fast-topk' in sys.argv:   # the multi-CTA sampled-pivot select: G = 4 -> 256 CTAs of 1024 threads
            for mode in ('decode', 'prefill', 'plain'):
                topk_case('L', mode, 64, 131072, 1024, dotime, msamp=4)
            topk_case('L', 'decode', 64, 131072, 1024, dotime, dist='clustered', msamp=4)
        if '--msamp-l' in sys.argv:   # `--msamp-l 4,8e32`: other `_msamp<G>e<E>` forms at L
            for spec in sys.argv[sys.argv.index('--msamp-l') + 1].split(','):
                for dist in (('gauss', 'clustered', 'dense', 'dense_tied', 'equal') if '--dists' in sys.argv else ('gauss', 'clustered')):
                    topk_case('L', 'plain', 64, 131072, 1024, dotime, dist=dist, msamp=spec)
        elif '--dists' in sys.argv:
            for dist in ('gauss', 'clustered', 'dense', 'dense_tied', 'equal'):
                topk_case('L', 'plain', 64, 131072, 1024, dotime, dist=dist)
                topk_case('L', 'plain', 64, 131072, 1024, dotime, dist=dist, msamp=4)
        argmax_case('L', 64, 129280, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #13 rotate + MX quantization
# ----------------------------------------------------------------------------------------------------------------------------------------------
def hadamard32():
    h = torch.ones(1, 1, device=DEV)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(32.0)


def rotate_ref(x, gamma, cos_sin, pos, rms, invrope, eps):
    """x bf16 [T, H, 128] -> f32 [T*H, 128]: [RMSNorm * gamma] -> [inverse NeoX RoPE of the last 64 dims] -> orthonormal 32-point Walsh-Hadamard of every 32-block"""
    T, H, D = x.shape
    y = x.float().reshape(T * H, D)
    if rms:
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()
    if invrope:
        cs = cos_sin[pos.long()].float()   # [T, 64]: cos in the first 32 columns, sin in the last 32
        c = cs[:, :32].repeat_interleave(H, 0)
        s = cs[:, 32:].repeat_interleave(H, 0)
        r = y[:, 64:]
        x1, x2 = r[:, :32], r[:, 32:]
        y = torch.cat([y[:, :64], x1 * c + x2 * s, x2 * c - x1 * s], 1)   # the opposite angle of the NeoX rotation
    y = torch.matmul(y.view(-1, 4, 32), hadamard32().t()).reshape(T * H, D)
    return y


def rotate_case(case, mx, T, H, regime, dotime, rms=False, invrope=False, P=4096):
    sfx = ('_rms' if rms else '') + ('_invrope' if invrope else '') + {'base': '', 's': '_s', 'nt': '_nt', 's2': '_s_r2', 's4': '_s_r4', 's8': '_s_r8'}[regime]
    name = f'rotate_quant_g1250_{mx}_h{H}_d128{sfx}'
    if not sel(name) or not have(name):
        return None
    k = Kern(name)
    eps = 1e-6
    g = torch.Generator(device=DEV).manual_seed(41)
    x = bf16(torch.randn(T, H, 128, generator=g, device=DEV) * 2)
    gamma = bf16(torch.rand(128, generator=g, device=DEV) + 0.5)
    cs_t = torch.randn(P, 32, generator=g, device=DEV)
    cos_sin = bf16(torch.cat([torch.cos(cs_t), torch.sin(cs_t)], 1))
    pos = torch.randint(0, P, (T,), generator=g, device=DEV).int()
    qn = 128 if mx == 'mxfp8' else 64

    def make(i):
        kw = dict(x=x if i == 0 else x.clone(), q=torch.full((T * H, qn), 0xAA, dtype=torch.uint8, device=DEV), scale=torch.full((T * H, 4), 0xAA, dtype=torch.uint8, device=DEV), t=T)
        if rms:
            kw.update(gamma=gamma, eps=eps)
        if invrope:
            kw.update(pos=pos, cos_sin=cos_sin, p=P)
        return kw
    kw = make(0)
    grid = k.grid(kw)
    smoke(k, k.karg(**kw), grid)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    y = rotate_ref(x, gamma, cos_sin, pos, rms, invrope, eps)
    ok, note = check_mx(y, kw['q'], kw['scale'], 'fp8' if mx == 'mxfp8' else 'fp4', name, extra_abs=2e-3 * y.abs().amax().item() * 0 + 1e-4)
    us = ref = None
    rname = 'aiter rotate / rope_rotate'
    if dotime:
        nb = T * H * 128 * 2 + T * H * (qn + 4)
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s) for s in sets], grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        try:
            from g1250_base_idx import rotate_baseline
            base = rotate_baseline(mx, T, H, rms, invrope, sets, P)
        except Exception as e:
            print('    rotate baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
            base = None
        if base:
            ref, rname = base[:2], base[2]
    record('13', case, name, f'T={T} H={H}', ok, us, rname, ref, note)
    return us


def fam_rotate(case, dotime):
    if want(case, 'T'):
        for mx in ('mxfp8', 'mxfp4'):
            for H in (32, 64):
                rotate_case('T', mx, 5, H, 'base', dotime)
                rotate_case('T', mx, 5, H, 'base', dotime, invrope=True)
                rotate_case('T', mx, 5, H, 'base', dotime, rms=True, invrope=True)
                rotate_case('T', mx, 5, H, 'base', dotime, rms=True)
                rotate_case('T', mx, 5, H, 's', dotime)
                rotate_case('T', mx, 5, H, 's', dotime, invrope=True)
                rotate_case('T', mx, 19, H, 'nt', dotime)
                rotate_case('T', mx, 19, H, 'nt', dotime, invrope=True)
    rr = [r for r in os.environ.get('G1250_ROT_R', 's2,s4,s8').split(',') if r]   # packed forms with R row slots per CTA
    if want(case, 'S'):
        for mx in ('mxfp8', 'mxfp4'):
            for inv in (False, True):
                rotate_case('S', mx, 2, 32, 's', dotime, invrope=inv)
                rotate_case('S', mx, 2, 32, 'base', dotime, invrope=inv)
                for r in rr:
                    rotate_case('S', mx, 2, 32, r, dotime, invrope=inv)
    if want(case, 'M'):
        for mx in ('mxfp8', 'mxfp4'):
            for inv in (False, True):
                rotate_case('M', mx, 128, 32, 'base', dotime, invrope=inv)
                rotate_case('M', mx, 128, 32, 'nt', dotime, invrope=inv)
                rotate_case('M', mx, 128, 32, 's', dotime, invrope=inv)
                for r in rr:
                    rotate_case('M', mx, 128, 32, r, dotime, invrope=inv)
    if want(case, 'L'):
        for mx in ('mxfp8', 'mxfp4'):
            for inv in (False, True):
                rotate_case('L', mx, 4096, 64, 'nt', dotime, invrope=inv)
                rotate_case('L', mx, 4096, 64, 'base', dotime, invrope=inv)
                rotate_case('L', mx, 4096, 64, 's', dotime, invrope=inv)
                for r in rr:
                    rotate_case('L', mx, 4096, 64, r, dotime, invrope=inv)
