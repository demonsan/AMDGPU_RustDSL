"""#6 .. #10 families of tools/mi450/g1250_run.py: absorbed dense / sparse MLA decode (+ `_kvsplit`, `mla_reduce`), MLA prefill, hierarchical compressed KV.

Reference = exact fp32 torch math on the same quantized operands (fp8 values are dequantized exactly; the kernels round P to fp8 / bf16 for the PV product, which the
tolerance of `cmp_attn` covers). Every case runs a contract-checked watchdog launch first (the polled-deadline launcher), then the full check/timing sequence.
"""
import math
from g1250_bench import *

QS_, KS_ = 1.5, 0.75   # per-tensor fp8 scales (non-powers of two: a dropped scale cannot hide)
FP8 = torch.float8_e4m3fn

# --fast-mla (tools/mi450/g1250_run.py): run the OPT-IN fast generation (docs/g1250-mla-v4.md section 9: independent 16-head waves, permlane softmax, K = 128 WMMAs, the wide-tile prefill) wherever a
# fast kernel exists (dense decode qh 16 .. 128, sparse qh 32 .. 128, prefill S % 128 == 0), else the shipped kernel. The flag FORCES the fast kernels at every shape; `dispatch.rs` (`g1250_mla_fast_decode_wins`,
# `g1250_mla_fast_prefill_wins`) chooses them by default only where the silicon sweep proved them faster.
FAST_MLA = False
HG128 = False   # --hg128 (with --fast-mla): dense qh128 as two 64-head CTAs
FAST_DECODE_QH = (16, 32, 64, 128)
FAST_SPARSE_QH = (32, 64, 128)


P2 = False   # --p2: the two-pages-per-window fast dense decode `_ih_p2` (qh <= 64)


def fast_decode_name(qh, split, sparse=False, two_src=False, allow_cluster=True, B=999, pps=0):
    """(kernel name, head groups of the grid, is_fast): the fast kernel when `--fast-mla` / `--tdm-sparse` and one exists, else the shipped one."""
    kind = 'mla_decode_sparse_g1250' if sparse else 'mla_decode_g1250'
    sp_n = int(split) if isinstance(split, int) and not isinstance(split, bool) else (2 if split else 0)
    use_c = (not sparse) and allow_cluster and 2 <= sp_n <= 8 and B * sp_n <= 8 and '--no-cluster-mla' not in sys.argv
    if sparse and '--tdm-sparse' in sys.argv and qh in FAST_DECODE_QH:
        base = f'{kind}_qh{qh}_ih_tdm' + ('_2src' if two_src else '')
        if use_c and have(base + '_c'):
            return base + '_c', 1, True
        return base + ('_kvsplit' if sp_n else ''), 1, True
    if FAST_MLA and HG128 and qh == 128 and not sparse:   # --hg128: two head-group CTAs of 64 heads (grid x = 2)
        dsuf = sys.argv[sys.argv.index('--dsuf') + 1] if '--dsuf' in sys.argv else ''
        return f'{kind}_qh128_ih_hg' + dsuf + ('_kvsplit' if sp_n else ''), 2, True
    if FAST_MLA and qh in (FAST_SPARSE_QH if sparse else FAST_DECODE_QH):
        dsuf = sys.argv[sys.argv.index('--dsuf') + 1] if '--dsuf' in sys.argv and not sparse else ''   # `--dsuf _r5_xb`: an experiment form of the dense fast decode (KV ring depth / sched_xdl_nostall)
        tdm = '_tdm' if sparse else ''
        if not sparse and qh == 128 and not HG128:
            p2_tag = '_p2' if P2 else ''
            for m32_base in (f'{kind}_qh128_m32x4_shuf' + p2_tag + dsuf, f'{kind}_qh128_m32x4' + dsuf):
                if sp_n and allow_cluster and '--fused-mla' in sys.argv and have(m32_base + '_kvsplitf'):
                    return m32_base + '_kvsplitf', 1, True
                cand = m32_base + ('_c' if use_c else ('_kvsplit' if sp_n else ''))
                if have(cand):
                    return cand, 1, True
                if have(m32_base + ('_kvsplit' if sp_n else '')):
                    return m32_base + ('_kvsplit' if sp_n else ''), 1, True
        auto_p2 = (not sparse) and qh == 64 and not two_src and sp_n > 1 and pps >= 16 and '--no-p2' not in sys.argv and have(f'{kind}_qh64_ih_p2' + dsuf + ('_c' if use_c else '_kvsplit'))
        use_p2 = (P2 and not sparse and qh <= 64) or auto_p2
        base = f'{kind}_qh{qh}_ih' + tdm + ('_p2' if use_p2 else '') + dsuf + ('_2src' if two_src else '')
        if sp_n and allow_cluster and not sparse and '--fused-mla' in sys.argv and have(base + '_kvsplitf'):
            return base + '_kvsplitf', 1, True
        if use_c and have(base + '_c'):
            return base + '_c', 1, True
        return base + ('_kvsplit' if sp_n else ''), 1, True
    return f'{kind}_qh{qh}' + ('_2src' if two_src else '') + ('_kvsplit' if sp_n else ''), -(-qh // 64), False


def fast_prefill_name(fp8, causal, sparse, S, B=1, H=1):
    """(kernel name, queries per CTA, is_fast): occupancy-aware choice over `_bm64` (64), `_bm128` (128), `_m32x8` (256) under `--fast-mla`."""
    t = 'a8w8' if fp8 else 'bf16'
    tail = ('_causal' if causal else '') + ('_sparse' if sparse else '')
    if FAST_MLA:
        if '--pf-tag' in sys.argv and not sparse:
            tag = sys.argv[sys.argv.index('--pf-tag') + 1]
            bm = 256 if tag in ('m32x8', 'm64x4') else (64 if tag == 'bm64' else 128)
            if S % bm == 0 and have(f'mla_prefill_g1250_{t}_{tag}{tail}'):
                return f'mla_prefill_g1250_{t}_{tag}{tail}', bm, True
        if '--pf-m64x4' in sys.argv and S % 256 == 0 and have(f'mla_prefill_g1250_{t}_m64x4{tail}'):
            return f'mla_prefill_g1250_{t}_m64x4{tail}', 256, True
        if '--pf-m32x4' in sys.argv and S % 128 == 0 and have(f'mla_prefill_g1250_{t}_m32x4{tail}'):
            return f'mla_prefill_g1250_{t}_m32x4{tail}', 128, True
        if '--pf-bm' in sys.argv:
            bm = int(sys.argv[sys.argv.index('--pf-bm') + 1])
            tag = 'bm64' if bm == 64 else ('bm128' if bm == 128 else 'm32x8')
            if S % bm == 0 and have(f'mla_prefill_g1250_{t}_{tag}{tail}'):
                return f'mla_prefill_g1250_{t}_{tag}{tail}', bm, True
        # When `(S // 128) * B * H < 256` (`e.g. T: B<=2, H=2; S: B=1, S=512, H=32 -> 128 < 256`), `bm64` (`4` waves, `1` wave/SIMD) saturates WGPs with 2x–4x less serial work per wave!
        if S % 64 == 0 and (S // 128) * B * H < 256 and have(f'mla_prefill_g1250_{t}_bm64{tail}'):
            return f'mla_prefill_g1250_{t}_bm64{tail}', 64, True
        # For `bf16` sparse, `a8w8` dense/causal at large grids, and under-occupied `bf16` grids (`(S // 256) * B * H < 256`, e.g. `B=1, S=2048, H=16` -> `1.12x`), `m32x4` (`4` waves = `1` wave/SIMD, `BM = 128`, `1,024` VGPRs) wins!
        if ((not fp8 and sparse) or (fp8 and not sparse) or ((S // 256) * B * H < 256)) and S % 128 == 0 and have(f'mla_prefill_g1250_{t}_m32x4{tail}'):
            return f'mla_prefill_g1250_{t}_m32x4{tail}', 128, True
        if S % 128 == 0:
            bm = 256 if S % 256 == 0 else 128
            return f'mla_prefill_g1250_{t}_' + ('m32x8' if bm == 256 else 'bm128') + tail, bm, True
    return f'mla_prefill_g1250_{t}_hd192_v128' + tail, 64, False


def rand_fp8(*shape, seed=0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=g, device=DEV) * scale).clamp(-400, 400).to(FP8)


def f32dev(v):
    return torch.tensor([v], dtype=torch.float32, device=DEV)


def cmp_attn(O, ref, lse, lse_ref, rtol=0.05, ltol=2e-3, label=''):
    """O / ref: [..., D] (any float dtype), lse / lse_ref: [...]. The PV product runs on a fp8 (or bf16) rounded P, so the tolerance is relative to the row's largest |ref|."""
    O, ref = O.float(), ref.float()
    nan = torch.isnan(O).sum().item() + torch.isnan(lse).sum().item()
    rowmax = ref.abs().amax(-1, keepdim=True)
    err = (O - ref).abs()
    tol = rtol * rowmax + 2e-3 * ref.abs()
    bad = ((err > tol) | torch.isnan(O)).sum().item()
    lf, lrf = lse.float(), lse_ref.float()
    both_ninf = (lf == float('-inf')) & (lrf == float('-inf'))
    lerr = torch.where(both_ninf, torch.zeros_like(lf), (lf - lrf).abs())
    lbad = ((~both_ninf & (lerr > ltol + 1e-4 * lrf.abs())) | torch.isnan(lf) | (torch.isinf(lf) != torch.isinf(lrf)) | (((lf > 0) != (lrf > 0)) & torch.isinf(lf))).sum().item()
    ok = nan == 0 and bad == 0 and lbad == 0
    return ok, f'nan={nan} O_out_of_tol={bad}/{O.numel()} max_err/rowmax={(err / rowmax.clamp_min(1e-30)).max().item():.4f} lse_bad={lbad}/{lse.numel()} lse_maxerr={lerr.max().item():.2e}'


def ref_attn(q, k, v, scale, mask=None):
    """q [H, Sq, Dk] f32, k [Hk, Sk, Dk], v [Hk, Sk, Dv] -> (O [H, Sq, Dv], lse [H, Sq]); mask [Sq, Sk] bool (True = keep)."""
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    if mask is not None:
        s = s.masked_fill(~mask, float('-inf'))
    lse = torch.logsumexp(s, -1)
    p = torch.where(torch.isinf(lse.unsqueeze(-1)), torch.zeros_like(s), torch.exp(s - lse.unsqueeze(-1)))
    return torch.matmul(p, v), lse


def smoke(k, ka, grid):
    """contract-valid watchdog launch of `k` before multi-step / timed sequences (a hang exits 124 inside the launcher)"""
    k.run(ka, grid)
    torch.cuda.synchronize()


def clone_set(kw):
    return {n: (v.clone() if torch.is_tensor(v) else v) for n, v in kw.items()}


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #6 dense absorbed decode (+ kvsplit + #10 reduce)
# ----------------------------------------------------------------------------------------------------------------------------------------------
BASE_CACHE = {}
PAGE = 64
DK, DV = 576, 512


def dense_make(B, qh, ctx, seed=1, last=None):
    npg = -(-ctx // PAGE)
    P = B * npg
    q = rand_fp8(B, qh, DK, seed=seed)
    tok = rand_fp8(P, PAGE, DK, seed=seed + 1)   # logical [page, token, 576]
    pool = torch.cat([tok[:, :, :DV].reshape(P, -1), tok[:, :, DV:].reshape(P, -1)], 1).contiguous()   # per page: the 64 x 512 nope plane, then the 64 x 64 rope plane
    g = torch.Generator(device=DEV).manual_seed(seed + 2)
    perm = torch.randperm(P, generator=g, device=DEV).int()   # logical page j of sequence b -> physical page ltd[b * npg + j]
    pool_phys = torch.empty_like(pool)
    pool_phys[perm.long()] = pool   # physical page perm[i] holds logical page i
    ltp = (torch.arange(B + 1, device=DEV) * npg).int()
    ltl = torch.full((B,), ctx - PAGE * (npg - 1), dtype=torch.int32, device=DEV)
    return dict(q=q, tok=tok, pool=pool_phys, ltd=perm, ltp=ltp, ltl=ltl, npg=npg, P=P)


def dense_ref(d, B, qh, ctx, scale, bsel=None):
    npg = d['npg']
    O = torch.empty(B, qh, DV, device=DEV)
    L = torch.empty(B, qh, device=DEV)
    for b in (range(B) if bsel is None else bsel):
        kt = d['tok'][b * npg:(b + 1) * npg].reshape(-1, DK)[:ctx].float()   # logical order: ltd maps logical i -> physical perm[i], pool_phys[perm[i]] = logical i
        qb = d['q'][b].float() * QS_
        o, l = ref_attn(qb.unsqueeze(0), (kt * KS_).unsqueeze(0), (kt[:, :DV] * KS_).unsqueeze(0), scale)
        O[b], L[b] = o[0], l[0]
    return O, L


def dense_kw(k, d, B, qh, split_out, splits, pps, scale, qs=None, ks=None):
    kv_pool = d['pool']
    if '_shuf' in k.name:
        if 'pool_shuf' not in d:
            from g1250_base_mla import pack_kv_shuffled
            sh = pack_kv_shuffled(d['tok'])
            ps = torch.empty_like(d['pool'])
            ps[d['ltd'].long()] = sh
            d['pool_shuf'] = ps
        kv_pool = d['pool_shuf']
    kw = dict(R=split_out[0], LSE=split_out[1], Q=d['q'], KV=kv_pool, LTP=d['ltp'], LTD=d['ltd'], LTL=d['ltl'], QS=f32dev(QS_), KS=f32dev(KS_), scale=scale, pps=pps, splits=splits)
    return kw


def dense_case(case, qh, B, ctx, dotime, split=0, reduce_variant=None, note0='', bsel=4):
    """split = 0: the single-CTA kernel; split = S: single-launch `_c` cluster=(S,1,1) when available, else `_kvsplit` + `reduce_variant`."""
    npg_est = -(-ctx // PAGE)
    pps_est = -(-npg_est // split) if split else npg_est
    name, hg, fast = fast_decode_name(qh, split, allow_cluster=(reduce_variant is None), B=B, pps=pps_est)
    if not sel(name):
        return None
    fused_c = name.endswith('_c')
    fused_f = name.endswith('_kvsplitf')
    fused_any = fused_c or fused_f
    note0 += (' [fast cluster]' if fused_c else (' [fast fused]' if fused_f else ' [fast]')) if fast else ''
    k = Kern(name)
    scale = 1.0 / math.sqrt(DK)
    d = dense_make(B, qh, ctx)
    npg = d['npg']
    pps = -(-npg // split) if split else npg
    nbytes = B * ctx * DK + B * qh * DK
    kr = None
    if split and not fused_any:
        rname = reduce_variant or (f'mla_reduce_g1250_d512_s{split}' if split in (2, 4, 8, 16, 32) else 'mla_reduce_g1250_d512')
        if '--rsuf' in sys.argv and not reduce_variant and split in (2, 4, 8, 16, 32):   # `--rsuf _nt`: an experiment form of the reduce behind the split decode
            rname += sys.argv[sys.argv.index('--rsuf') + 1]
        kr = Kern(rname)

    def outs():
        if split and not fused_any:
            return (torch.full((B, split, qh, DV), float('nan'), device=DEV), torch.full((B, split, qh), float('nan'), device=DEV))
        return (torch.full((B, qh, DV), float('nan'), dtype=torch.bfloat16, device=DEV), torch.full((B, qh), float('nan'), device=DEV))

    dds = [d]

    def make_set(i):
        base_d = {k2: v2 for k2, v2 in d.items() if k2 != 'pool_shuf'}
        dd = d if i == 0 else {**base_d, 'q': d['q'].clone(), 'pool': d['pool'].clone(), 'ltd': d['ltd'].clone(), 'ltp': d['ltp'].clone(), 'ltl': d['ltl'].clone()}
        if i:
            dds.append(dd)
        o = outs()
        kw = dense_kw(k, dd, B, qh, o, max(split, 1), pps, scale)
        if fused_any:
            kw['PO'] = torch.full((B, split, qh, DV), float('nan'), device=DEV)
            kw['PL'] = torch.full((B, split, qh), float('nan'), device=DEV)
            if fused_f:
                kw['CTR'] = torch.zeros((B * (k.block[0] // 32),), dtype=torch.int32, device=DEV)
                kw['batch'] = B
            return kw, None, o
        fin = None
        if split:
            fin = (torch.full((B, qh, DV), float('nan'), dtype=torch.bfloat16, device=DEV), torch.full((B, qh), float('nan'), device=DEV))
            kwr = dict(OP=o[0], LP=o[1], O=fin[0], L=fin[1], splits=split, heads=qh)
            return kw, kwr, fin
        return kw, None, o
    kw, kwr, fin = make_set(0)
    grid = (split, B, 1) if fused_c else (hg, B, max(split, 1))
    cl = (split, 1, 1) if fused_c else None
    if fused_c:
        if not WARM:
            k.run(k.karg(**kw), grid, cluster=cl, warm=0, samples=1, deadline_ms=2000)
    else:
        smoke(k, k.karg(**kw), grid)   # contract-checked watchdog launch before the multi-step / timed sequence
    k.run(k.karg(**kw), grid, cluster=cl)
    if split and not fused_any:
        kr.run(kr.karg(**kwr), (qh, B, 1))
    torch.cuda.synchronize()
    Rg, Lg = fin
    Rr, Lr = dense_ref(d, B, qh, ctx, scale)
    ok, note = cmp_attn(Rg, Rr, Lg, Lr)
    us = ref = None
    rname = 'aiter'
    if dotime:
        sets = [(kw, kwr, fin)] + [make_set(i) for i in range(1, nsets_for(nbytes))]
        kas = [k.karg(**s[0]) for s in sets]
        if split and not fused_any:
            kar = [kr.karg(**s[1]) for s in sets]
            us = time_seq_pair(k, kas, grid, kr, kar, (qh, B, 1))
        else:
            us = k.time(kas, grid, cluster=cl)
        note += f' {nbytes / (us[1] * 1e3):.0f} GB/s cold'
        key = (qh, B, ctx)
        if key not in BASE_CACHE:
            try:
                from g1250_base_mla import aiter_dense
                BASE_CACHE[key] = aiter_dense(dds, B, qh, ctx, scale, QS_, KS_, lambda r: True if cmp_attn(r[0], Rr, Lr, Lr)[0] else cmp_attn(r[0], Rr, Lr, Lr)[1])   # O only: the vendor's single-split LSE output is not the final natural-log LSE
            except Exception as e:
                print('    aiter baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
                BASE_CACHE[key] = None
        base = BASE_CACHE[key]
        if base:
            ref = (base[0], base[1])
            rname = base[2]
    record('6', case, name + (f' + {kr.name}' if split and not fused_any else ''), f'B={B} qh={qh} ctx={ctx}' + (f' splits={split} pps={pps}' if split else '') + note0, ok, us, rname, ref, note)
    return us


def time_seq_pair(k1, kas1, g1, k2, kas2, g2):
    return time_seq([(k1, kas1, g1), (k2, kas2, g2)])


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #10 standalone reduce
# ----------------------------------------------------------------------------------------------------------------------------------------------
def reduce_case(case, B, H, S, dotime, runtime=False):
    name = 'mla_reduce_g1250_d512' if runtime or S not in (2, 4, 8, 16, 32) else f'mla_reduce_g1250_d512_s{S}'
    if '--rsuf' in sys.argv and name != 'mla_reduce_g1250_d512':   # `--rsuf _a16_nt`: an experiment form of the compile-time-split reduce (look-ahead depth / non-temporal loads)
        name += sys.argv[sys.argv.index('--rsuf') + 1]
    k = Kern(name)
    g = torch.Generator(device=DEV).manual_seed(5)
    op = torch.randn(B, S, H, DV, generator=g, device=DEV)
    lp = torch.randn(B, S, H, generator=g, device=DEV) * 3
    lp[:, S - 1:, :] = float('-inf') if S > 1 else lp[:, S - 1:, :]   # the last split of every row is empty (LSE = -inf: weight 0)
    if S > 2:
        lp[0, 0, :H // 2] = float('-inf')   # an empty first split too
    def mk(i):
        o = torch.full((B, H, DV), float('nan'), dtype=torch.bfloat16, device=DEV)
        l = torch.full((B, H), float('nan'), device=DEV)
        return dict(OP=op if i == 0 else op.clone(), LP=lp if i == 0 else lp.clone(), O=o, L=l, splits=S, heads=H)
    kw = mk(0)
    grid = (H, B, 1)
    smoke(k, k.karg(**kw), grid)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    m = lp.amax(1, keepdim=True)
    w = torch.exp(lp - m)
    w = torch.where(torch.isfinite(lp), w, torch.zeros_like(w))
    den = w.sum(1)
    Rr = (w.unsqueeze(-1) * op).sum(1) / den.unsqueeze(-1)
    Lr = m.squeeze(1) + torch.log(den)
    ok, note = cmp_attn(kw['O'], Rr, kw['L'], Lr, rtol=0.01, ltol=1e-4)
    us = ref = None
    if dotime:
        nb = B * S * H * DV * 4
        sets = [kw] + [mk(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s) for s in sets], grid)
        ref = reduce_baseline(B, H, S, sets, Rr, Lr)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
    record('10', case, name, f'B={B} H={H} splits={S}', ok, us, ref[2] if ref else '', ref[:2] if ref else None, note)


def reduce_baseline(B, H, S, sets, Rr, Lr):
    """the vendor's native split reduce (`aiter.mla_reduce_v1`) over the same partials: (warm, cold) us, checked against the same reference as ours"""
    try:
        from g1250_base_mla import aiter_reduce
        r = aiter_reduce(sets, B, H, S, (Rr, Lr), lambda x: True if cmp_attn(x[0], Rr, x[1], Lr, rtol=0.01, ltol=1e-4)[0] else cmp_attn(x[0], Rr, x[1], Lr, rtol=0.01, ltol=1e-4)[1])
    except Exception as e:
        print('    aiter reduce baseline failed:', str(e).splitlines()[0][:160] if str(e) else type(e).__name__)
        return None
    return r


# ----------------------------------------------------------------------------------------------------------------------------------------------
# drivers
# ----------------------------------------------------------------------------------------------------------------------------------------------
def fam_mla_dense(case, dotime):
    if want(case, 'T'):   # tail / small checks: partial last page, every qh, split + runtime reduce
        for qh in (8, 16, 32, 64, 128):
            dense_case('T', qh, 3, 1000, dotime)
        dense_case('T', 16, 2, 1000, dotime, split=4)
        dense_case('T', 32, 2, 2000, dotime, split=5, reduce_variant='mla_reduce_g1250_d512')
        dense_case('T', 128, 2, 4096, dotime, split=4)
    if want(case, 'S'):
        dense_case('S', 16, 2, 256, dotime)
        dense_case('S', 8, 2, 256, dotime)
    if want(case, 'M'):
        dense_case('M', 32, 8, 16384, dotime)
        dense_case('M', 32, 8, 16384, dotime, split=16)
        dense_case('M', 32, 8, 16384, dotime, split=32)   # the dispatch pick of the fast qh32 kernel (8 x 32 = 256 CTAs, 8 pages per split)
    if want(case, 'L'):
        dense_case('L', 64, 64, 8192, dotime)
        dense_case('L', 64, 64, 8192, dotime, split=2)
        dense_case('L', 64, 64, 8192, dotime, split=4)   # 256 WGPs
        dense_case('L', 64, 64, 8192, dotime, split=8)   # 2-CTA/WGP dispatch pick (64 x 8 = 512 CTAs)
        dense_case('L', 128, 64, 8192, dotime)
        dense_case('L', 128, 64, 8192, dotime, split=2)
        dense_case('L', 128, 64, 8192, dotime, split=4)   # 1-CTA qh128_ih dispatch pick (64 x 4 = 256 WGPs, 1x KV HBM read)
        dense_case('L', 128, 64, 8192, dotime, split=8)   # 1-CTA qh128_ih 8-split


def fam_mla_dense_sweep(case, dotime):
    """split-count sweep of the S / M / L decode shapes (the data `dispatch::g1250_mla_decode_plan_ex` is calibrated on)"""
    shapes = (('S', 16, 2, 256), ('M', 32, 8, 16384), ('L', 64, 64, 8192), ('L', 128, 64, 8192))
    if '--shape' in sys.argv:   # `--shape qh,B,ctx`: one other decode shape under the case letter given by `--case`
        qh_, b_, c_ = (int(v) for v in sys.argv[sys.argv.index('--shape') + 1].split(','))
        shapes = ((case, qh_, b_, c_),)
    for c, qh, B, ctx in shapes:
        if want(case, c):
            npg = -(-ctx // 64)
            for sp in (0, 2, 4, 8, 16, 32, 64):
                if sp and (-(-npg // sp)) * (sp - 1) >= npg:
                    continue   # a split would be empty
                if sp or True:
                    dense_case('W' + c, qh, B, ctx, dotime, split=sp)


def fam_mla_sparse_sweep(case, dotime):
    for c, qh, B, ktop in (('S', 16, 1, 512), ('M', 32, 16, 512), ('L', 64, 64, 1024)):
        if want(case, c):
            npg = ktop // 64
            for sp in (0, 2, 3, 4, 5, 8, 16):
                if sp and (-(-npg // sp)) * (sp - 1) >= npg:
                    continue
                sparse_case('W' + c, qh, B, ktop, dotime, split=sp)


def fam_mla_reduce(case, dotime):
    if '--rshape' in sys.argv:   # `--rshape B,H,S`: one stand-alone reduce of another shape (the reduce share of a split decode launch)
        b_, h_, s_ = (int(v) for v in sys.argv[sys.argv.index('--rshape') + 1].split(','))
        reduce_case(case if case != 'all' else 'S', b_, h_, s_, dotime)
        return
    if want(case, 'S'):
        reduce_case('S', 1, 16, 8, dotime)
    if want(case, 'M'):
        reduce_case('M', 8, 32, 16, dotime)
    if want(case, 'L'):
        reduce_case('L', 32, 64, 32, dotime)
    if want(case, 'T'):
        reduce_case('T', 2, 16, 5, dotime, runtime=True)
        reduce_case('T', 2, 16, 2, dotime)
        reduce_case('T', 2, 16, 4, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #7 sparse absorbed decode (+ 2src + kvsplit)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def sparse_make(B, qh, ktop, swa_len, swa_cap, ntok, seed=3, pad=True):
    q = rand_fp8(B, qh, DK, seed=seed)
    pool = rand_fp8(ntok, DK, seed=seed + 1)
    swa = rand_fp8(max(ntok, B * swa_cap), DK, seed=seed + 2) if swa_len else pool
    g = torch.Generator(device=DEV).manual_seed(seed + 3)
    topk = torch.stack([torch.randperm(ntok, generator=g, device=DEV)[:ktop] for _ in range(B)]).int()
    if pad:   # -1 padding: the tail of every odd batch (a different length per batch), and in-run holes
        for b in range(B):
            if b % 2 == 1:
                n = 1 + (b * 37) % (ktop // 2)
                topk[b, ktop - n:] = -1
            topk[b, (b * 7) % ktop] = -1
        topk[:, 0] = torch.where(topk[:, 0] < 0, torch.zeros_like(topk[:, 0]), topk[:, 0])
    return dict(q=q, pool=pool, swa=swa, topk=topk, ktop=ktop, swa_len=swa_len, swa_cap=swa_cap, ntok=ntok)


def sparse_ref(d, B, qh, scale):
    O = torch.empty(B, qh, DV, device=DEV)
    L = torch.empty(B, qh, device=DEV)
    for b in range(B):
        idx = d['topk'][b].long()
        valid = idx >= 0
        kt = d['pool'][idx.clamp(min=0)].float()[valid]
        if d['swa_len']:
            kt = torch.cat([kt, d['swa'][b * d['swa_cap']:b * d['swa_cap'] + d['swa_len']].float()])
        qb = d['q'][b].float() * QS_
        o, l = ref_attn(qb.unsqueeze(0), (kt * KS_).unsqueeze(0), (kt[:, :DV] * KS_).unsqueeze(0), scale)
        O[b], L[b] = o[0], l[0]
    return O, L


def sparse_case(case, qh, B, ktop, dotime, two_src=False, split=0, swa_len=128, swa_cap=128, ntok=None, note0='', pad=True, ref_name='aiter mla_v4'):
    name, hg, fast = fast_decode_name(qh, split, sparse=True, two_src=two_src, B=B)
    if not sel(name):
        return None
    fused_c = name.endswith('_c')
    note0 += (' [fast cluster]' if fused_c else ' [fast]') if fast else ''
    k = Kern(name)
    scale = 1.0 / math.sqrt(DK)
    ntok = ntok or 65536
    swa_len = swa_len if two_src else 0
    d = sparse_make(B, qh, ktop, swa_len, swa_cap, ntok, pad=pad)
    ctx = ktop + swa_len
    npg = -(-ctx // PAGE)
    pps = -(-npg // split) if split else npg
    nbytes = B * ctx * DK + B * qh * DK
    kr = Kern(f'mla_reduce_g1250_d512_s{split}' + (sys.argv[sys.argv.index('--rsuf') + 1] if '--rsuf' in sys.argv else '') if split in (2, 4, 8, 16, 32) else 'mla_reduce_g1250_d512') if (split and not fused_c) else None
    dds = [d]

    def make_set(i):
        dd = d if i == 0 else {**d, **{n: d[n].clone() for n in ('q', 'pool', 'swa', 'topk')}}
        if i and not d['swa_len']:
            dd['swa'] = dd['pool']
        if i:
            dds.append(dd)
        if split and not fused_c:
            o = (torch.full((B, split, qh, DV), float('nan'), device=DEV), torch.full((B, split, qh), float('nan'), device=DEV))
        else:
            o = (torch.full((B, qh, DV), float('nan'), dtype=torch.bfloat16, device=DEV), torch.full((B, qh), float('nan'), device=DEV))
        kw = dict(R=o[0], LSE=o[1], Q=dd['q'], KV=dd['pool'], TOPK=dd['topk'], KVSWA=dd['swa'], QS=f32dev(QS_), KS=f32dev(KS_), scale=scale, pps=pps, splits=max(split, 1), ktop=ktop, swa_len=swa_len,
                  swa_cap=swa_cap, ntok=ntok)
        if fused_c:
            kw['PO'] = torch.full((B, split, qh, DV), float('nan'), device=DEV)
            kw['PL'] = torch.full((B, split, qh), float('nan'), device=DEV)
            return kw, None, o
        if split:
            fin = (torch.full((B, qh, DV), float('nan'), dtype=torch.bfloat16, device=DEV), torch.full((B, qh), float('nan'), device=DEV))
            return kw, dict(OP=o[0], LP=o[1], O=fin[0], L=fin[1], splits=split, heads=qh), fin
        return kw, None, o
    kw, kwr, fin = make_set(0)
    grid = (split, B, 1) if fused_c else (hg, B, max(split, 1))
    cl = (split, 1, 1) if fused_c else None
    if fused_c:
        if not WARM:
            k.run(k.karg(**kw), grid, cluster=cl, warm=0, samples=1, deadline_ms=2000)
    else:
        smoke(k, k.karg(**kw), grid)
    k.run(k.karg(**kw), grid, cluster=cl)
    if split and not fused_c:
        kr.run(kr.karg(**kwr), (qh, B, 1))
    torch.cuda.synchronize()
    Rr, Lr = sparse_ref(d, B, qh, scale)
    ok, note = cmp_attn(fin[0], Rr, fin[1], Lr)
    us = ref = None
    if dotime:
        sets = [(kw, kwr, fin)] + [make_set(i) for i in range(1, nsets_for(nbytes))]
        kas = [k.karg(**s[0]) for s in sets]
        us = time_seq_pair(k, kas, grid, kr, [kr.karg(**s[1]) for s in sets], (qh, B, 1)) if (split and not fused_c) else k.time(kas, grid, cluster=cl)
        note += f' {nbytes / (us[1] * 1e3):.0f} GB/s cold'
        key = ('sp', qh, B, ktop, two_src)
        if key not in BASE_CACHE:
            try:
                from g1250_base_mla import aiter_sparse
                BASE_CACHE[key] = aiter_sparse(dds, B, qh, ktop, two_src, scale, QS_, KS_, lambda r: True if cmp_attn(r[0], Rr, Lr, Lr)[0] else cmp_attn(r[0], Rr, Lr, Lr)[1])
            except Exception as e:
                print('    aiter mla_v4 baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
                BASE_CACHE[key] = None
        if BASE_CACHE[key]:
            ref = BASE_CACHE[key][:2]
            ref_name = BASE_CACHE[key][2]
    record('7', case, name + (f' + {kr.name}' if split and not fused_c else ''), f'B={B} qh={qh} ktop={ktop}' + (f' swa={swa_len}' if two_src else '') + (f' splits={split}' if split else '') + note0, ok, us, ref_name, ref, note)
    return us


def fam_mla_sparse(case, dotime):
    if want(case, 'T'):
        for qh in (16, 32, 64):
            sparse_case('T', qh, 3, 512, dotime)
            sparse_case('T', qh, 3, 512, dotime, two_src=True, swa_len=100, swa_cap=128)
        sparse_case('T', 16, 3, 512, dotime, split=4)
        sparse_case('T', 32, 3, 640, dotime, two_src=True, split=3, swa_len=70, swa_cap=96)
        sparse_case('T', 64, 32, 1088, dotime, split=8)                                       # uneven kvsplit (17 pages / 8 splits -> splits 6..7 empty)
        sparse_case('T', 16, 32, 1152, dotime, split=8)                                       # baseline 2-page window uneven kvsplit (18 pages / 8 splits -> splits 6..7 empty)
        sparse_case('T', 32, 32, 1152, dotime, split=8)                                       # qh32 18-page uneven kvsplit (shipped 2-page baseline + _ih fast)
        sparse_case('T', 16, 2, 128, dotime, ntok=300)
    if want(case, 'S'):
        sparse_case('S', 16, 1, 512, dotime)
        sparse_case('S', 16, 1, 512, dotime, split=4)
        sparse_case('S', 16, 1, 512, dotime, two_src=True)
    if want(case, 'M'):
        sparse_case('M', 32, 16, 512, dotime)
        sparse_case('M', 32, 16, 512, dotime, split=2)
        sparse_case('M', 32, 16, 512, dotime, split=4)   # the dispatch pick
        sparse_case('M', 32, 16, 512, dotime, two_src=True)
    if want(case, 'L'):
        sparse_case('L', 64, 64, 1024, dotime)
        sparse_case('L', 64, 64, 1024, dotime, two_src=True)
        sparse_case('L', 64, 64, 1024, dotime, split=2)
        sparse_case('L', 64, 64, 1024, dotime, split=4)   # the dispatch pick (64 x 4 = 256 WGPs)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #8 prefill (hd192 / v128, a8w8 / bf16, causal, block-sparse)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def prefill_make(B, S, H, fp8, topk=0, causal=False, seed=7, bm=64):
    """`bm`: queries per CTA of the kernel under test: the block-sparse table has one row per `bm`-query block (the shipped kernels: 64; the fast prefill: 128 / 256)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    if fp8:
        q, k, v = (rand_fp8(B, S, H, dd, seed=seed + i) for i, dd in enumerate((192, 192, 128)))
    else:
        q, k, v = (randn_bf16(B, S, H, dd, seed=seed + i) for i, dd in enumerate((192, 192, 128)))
    d = dict(q=q, k=k, v=v)
    if topk:
        nb = S // 64
        nq = S // bm
        r = bm // 64
        bidx = torch.full((B, nq, topk), -1, dtype=torch.int32, device=DEV)
        for b in range(B):
            for qb in range(nq):
                pool = (qb + 1) * r if causal else nb
                n = min(topk, pool) if (qb + b) % 5 else max(1, min(topk, pool) - 3)   # some rows have absent (-1) entries
                sel = torch.randperm(pool, generator=g, device=DEV)[:n].int()
                if causal and not (sel == qb * r).any():
                    sel[0] = qb * r   # every query sees at least itself: the first key block of its CTA's query block holds a key <= every query of it
                bidx[b, qb, :n] = sel
        d['bidx'] = bidx
    return d


def prefill_ref(d, B, S, H, fp8, causal, scale, topk, hsel=None, bm=64):
    O = torch.empty(B, S, H, 128, device=DEV)
    L = torch.empty(B, H, S, device=DEV)
    qs, ks, vs = (QS_, KS_, 0.5) if fp8 else (1.0, 1.0, 1.0)
    pos = torch.arange(S, device=DEV)
    for b in range(B):
        mask = None
        if topk:
            nb = S // 64
            nq = S // bm
            bi = d['bidx'][b].long()
            allow = torch.zeros(nq, nb, dtype=torch.bool, device=DEV)
            rows = torch.arange(nq, device=DEV).unsqueeze(1).expand_as(bi)
            allow[rows[bi >= 0], bi[bi >= 0]] = True
            mask = allow.repeat_interleave(bm, 0).repeat_interleave(64, 1)
        if causal:
            cm = pos.unsqueeze(1) >= pos.unsqueeze(0)
            mask = cm if mask is None else (mask & cm)
        for h in range(H):
            q = d['q'][b, :, h].float() * qs
            kk = d['k'][b, :, h].float() * ks
            vv = d['v'][b, :, h].float() * vs
            o, l = ref_attn(q, kk, vv, scale, mask)
            O[b, :, h], L[b, h] = o, l
    return O, L


def prefill_case(case, B, S, H, dotime, fp8, causal=False, topk=0, note0='', mask_last_qblk=False):
    name, bm, fast = fast_prefill_name(fp8, causal, bool(topk), S, B=B, H=H)
    if not sel(name):
        return None
    note0 += f' [fast bm={bm}]' if fast else ''
    k = Kern(name)
    scale = 1.0 / math.sqrt(192)
    d = prefill_make(B, S, H, fp8, topk, causal, bm=bm)
    if mask_last_qblk and topk:
        d['bidx'][0, -1, :] = -1
        note0 += ' [all-masked-qblk]'
    nbytes = B * S * H * (192 * 2 + 128 + 128 * 2) * (1 if fp8 else 2)

    def make_set(i):
        dd = d if i == 0 else {n: v.clone() for n, v in d.items()}
        kw = dict(Q=dd['q'], K=dd['k'], V=dd['v'], O=torch.full((B, S, H, 128), float('nan'), dtype=torch.bfloat16, device=DEV), LSE=torch.full((B, H, S), float('nan'), device=DEV), s=S, h=H, scale=scale)
        if topk:
            kw.update(BIDX=dd['bidx'], topk=topk)
        if fp8:
            kw.update(QS=f32dev(QS_), KS=f32dev(KS_), VS=f32dev(0.5))
        return kw
    kw = make_set(0)
    grid = (S // bm, H, B)
    smoke(k, k.karg(**kw), grid)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    Rr, Lr = prefill_ref(d, B, S, H, fp8, causal, scale, topk, bm=bm)
    ok, note = cmp_attn(kw['O'], Rr, kw['LSE'].transpose(1, 2), Lr.transpose(1, 2), rtol=0.07 if fp8 else 0.02)
    us = ref = None
    rname = 'best of aiter / torch'
    if dotime:
        sets = [kw] + [make_set(i) for i in range(1, nsets_for(nbytes))]
        us = k.time([k.karg(**s) for s in sets], grid)
        flops = 2.0 * B * H * S * S * (192 + 128) * (0.5 if causal else 1) * (min(1.0, topk * 64 / S) if topk else 1)
        note += f' {flops / (us[1] * 1e6):.0f} TFLOP/s cold'
        try:
            from g1250_base_mla import prefill_baseline
            base = prefill_baseline(sets, B, S, H, fp8, causal, topk, scale, lambda o: True if cmp_attn(o, Rr, Lr.transpose(1, 2), Lr.transpose(1, 2), rtol=0.08)[0] else cmp_attn(o, Rr, Lr.transpose(1, 2), Lr.transpose(1, 2), rtol=0.08)[1])
        except Exception as e:
            print('    prefill baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
            base = None
        if base:
            ref, rname = base[:2], base[2]
    record('8', case, name, f'B={B} S={S} H={H}' + (f' topk_blocks={topk}' if topk else '') + note0, ok, us, rname, ref, note)
    return us


def fam_mla_prefill(case, dotime):
    if want(case, 'T'):
        for fp8 in (True, False):
            prefill_case('T', 1, 256, 2, dotime, fp8)
            prefill_case('T', 2, 256, 2, dotime, fp8, causal=True)
            prefill_case('T', 1, 512, 2, dotime, fp8, topk=3)
            prefill_case('T', 1, 512, 2, dotime, fp8, topk=3, mask_last_qblk=True)
            prefill_case('T', 2, 512, 2, dotime, fp8, causal=True, topk=3)
    if want(case, 'S'):
        for fp8 in (True, False):
            prefill_case('S', 1, 512, 32, dotime, fp8)
            prefill_case('S', 1, 512, 32, dotime, fp8, causal=True)
    if want(case, 'M'):
        for fp8 in (True, False):
            prefill_case('M', 2, 2048, 64, dotime, fp8)
            prefill_case('M', 2, 2048, 64, dotime, fp8, causal=True)
    if want(case, 'L'):
        for fp8 in (True, False):
            prefill_case('L', 1, 8192, 64, dotime, fp8, causal=True)
            prefill_case('L', 1, 8192, 64, dotime, fp8, topk=16)
            prefill_case('L', 1, 8192, 64, dotime, fp8, causal=True, topk=16)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #9 hierarchical compressed KV
# ----------------------------------------------------------------------------------------------------------------------------------------------
def compress_case(case, R, T, dotime, fp8):
    """T = output rows (compressed tokens)"""
    name = f'fused_compress_kv_g1250_r{R}_d512_{"fp8" if fp8 else "bf16"}'
    k = Kern(name)
    eps = 1e-6
    nb = T * R * 512 * 2 + T * 512 * (1 + 1 / 32 if fp8 else 2)

    def make(i):
        x = randn_bf16(R * T, 512, seed=11 + i)
        gamma = bf16(torch.rand(512, device=DEV) + 0.5)
        if fp8:
            return dict(x=x, gamma=gamma, q=torch.full((T, 512), 0xAA, dtype=torch.uint8, device=DEV), scale=torch.full((T, 16), 0xAA, dtype=torch.uint8, device=DEV), m=T, eps=eps)
        return dict(x=x, gamma=gamma, out=torch.full((T, 512), float('nan'), dtype=torch.bfloat16, device=DEV), m=T, eps=eps)
    kw = make(0)
    grid = k.grid(kw)
    smoke(k, k.karg(**kw), grid)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    mean = bf16(kw['x'].float().view(T, R, 512).mean(1))
    mf = mean.float()
    y = mf * torch.rsqrt(mf.pow(2).mean(-1, keepdim=True) + eps) * kw['gamma'].float()
    if fp8:
        ok, note = check_mx(y, kw['q'], kw['scale'], 'fp8', name)
    else:
        err = (kw['out'].float() - y).abs()
        bad = ((err > 0.01 * y.abs() + 1e-3) | torch.isnan(kw['out'])).sum().item()
        ok, note = bad == 0, f'out_of_tol={bad}/{y.numel()} maxerr={err.max().item():.2e}'
    us = ref = None
    rname = 'aiter / torch composite'
    if dotime:
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s) for s in sets], grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        try:
            from g1250_base_mla import compress_baseline
            base = compress_baseline(sets, R, T, fp8, eps)
        except Exception as e:
            print('    compress baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
            base = None
        if base:
            ref, rname = base[:2], base[2]
    record('9', case, name, f'R={R} T={T}', ok, us, rname, ref, note)


def fam_mla_compress(case, dotime):
    for c, T in (('S', 128), ('M', 2048), ('L', 16384)):
        if want(case, c):
            for R in (2, 4):
                for fp8 in (False, True):
                    compress_case(c, R, T, dotime, fp8)
    if want(case, 'T'):
        compress_case('T', 4, 13, dotime, True)   # M not a multiple of the 8 rows per CTA
        compress_case('T', 2, 13, dotime, False)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# MLA v4.1 sparse prefill/decode (`mla_v41_g1250_qh64_{a8w4,a8w8}[_c]` vs `aiter.ops.mla_sparse_prefill.mla_sparse_prefill_v41`)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def _v41_quant_e8m0(x):
    """x: [R, 512] f32 -> (q_fp8 [R, 512], e8m0 [R, 16] uint8, deq [R, 512] f32), matching `test_mla_sparse_prefill._quantize_e8m0_blocks`."""
    R = x.shape[0]
    if R == 0:
        return torch.empty((0, 512), dtype=FP8, device=DEV), torch.empty((0, 16), dtype=torch.uint8, device=DEV), torch.empty((0, 512), dtype=torch.float32, device=DEV)
    blk = x.reshape(R, 16, 32)
    amax = blk.abs().amax(-1, keepdim=True)
    eu = torch.where(amax > 0, torch.ceil(torch.log2(amax.clamp_min(1e-30) / 448.0)), torch.zeros_like(amax))
    eb = (eu + 127.0).clamp(0, 255).to(torch.uint8)
    s = torch.exp2(eb.float() - 127.0)
    q = (blk / s).clamp(-448.0, 448.0).to(FP8)
    return q.reshape(R, 512).contiguous(), eb.reshape(R, 16).contiguous(), (q.float() * s).reshape(R, 512)


def _v41_quant_nvfp4(x):
    """x: [R, 512] f32 -> (ukv_f4 [R, 256] uint8, ukv_scale [R, 32] float8_e4m3fn, deq [R, 512] f32), matching `test_mla_sparse_prefill._quantize_nvfp4_rows`."""
    R = x.shape[0]
    if R == 0:
        return torch.empty((0, 256), dtype=torch.uint8, device=DEV), torch.empty((0, 32), dtype=FP8, device=DEV), torch.empty((0, 512), dtype=torch.float32, device=DEV)
    blk = x.reshape(R, 32, 16)
    sc = (blk.abs().amax(-1) / 6.0).clamp(2.0 ** -9, 448.0).to(FP8).contiguous()
    s = sc.float().unsqueeze(-1)
    v = (blk / s).reshape(R, 512)
    # nearest E2M1 code (0, 0.5, 1, 1.5, 2, 3, 4, 6) with sign bit 3; low nibble = even col, high nibble = odd col
    lut = FP4_LUT[:8].to(DEV)
    sgn = (v < 0).to(torch.uint8) << 3
    idx = (v.abs().unsqueeze(-1) - lut).abs().argmin(-1).to(torch.uint8) | sgn
    packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).contiguous()
    deq = (fp4_to_f32(packed).reshape(R, 32, 16) * s).reshape(R, 512)
    return packed, sc, deq


def _v41_auto_splits(N, prefix_nnz, wgps=256):
    if N == 0 or wgps == 0 or N >= wgps:
        return 1
    base_tiles = -(-int(prefix_nnz / N) // 64) if prefix_nnz > 0 else 0
    tot_tiles = base_tiles + 2
    if tot_tiles <= 2:
        return 1
    # Exact 1-wave sweet spot (`N * S <= 256` WGs, `partial_r <= 33 MiB` L2-resident):
    # N=1 -> S=4, N=16 -> S=4 (512) / S=8 (1024), N=64 -> S=4, N=96 -> S=2!
    max_s = min(8, wgps // N)
    if N == 1:
        max_s = min(max_s, 4)
    best_s, best_cost = 1, tot_tiles * 64.0
    for s in (2, 4, 8):
        if s > max_s:
            continue
        ts = math.ceil(tot_tiles / s)
        if ts < 2:
            continue
        cost = ts * 64.0 + 135.0 + 0.35 * N * s
        if cost < best_cost:
            best_cost, best_s = cost, s
    return best_s


def v41_make(N, Pc, Ps, topk, window, a8w4=True, seed=0, poison=True, sink_neg_inf=False, exact_max3=False):
    g = torch.Generator(device=DEV).manual_seed(1000 + 37 * seed)
    if exact_max3:
        qf_raw = torch.zeros((N * 64, 512), device=DEV)
        qf_raw[:, 0] = 1.0          # exact FP8 E4M3 + E8M0 = 1.0; columns >= 1 are 0 so V payloads outside dim 0 do not alter QK
        ukv_raw = torch.zeros((Pc, 512), device=DEV)
        if Pc > 2:
            # NVFP4 max = 3.0 -> E4M3 scale = 3.0 / 6.0 = 0.5 (exact), code = 6 -> dequantized = 3.0 (exact raw dot = 3.0 on both rows).
            # Distinct non-query value payloads on block [16..32) vs [32..48) ensure dropping either tile 0 or peeled tile 1 fails `out == ref`.
            ukv_raw[0, 0] = 3.0
            ukv_raw[0, 16] = 3.0
            ukv_raw[2, 0] = 3.0
            ukv_raw[2, 32] = 3.0
    else:
        qf_raw = torch.randn((N * 64, 512), generator=g, device=DEV) * 0.5
        ukv_raw = torch.randn((Pc, 512), generator=g, device=DEV) * 0.5
    q, q_scale, q_deq = _v41_quant_e8m0(qf_raw)
    q, q_scale, q_deq = q.view(N, 64, 512), q_scale.view(N, 64, 16), q_deq.view(N, 64, 512)

    if a8w4:
        ukv, ukv_scale, ukv_deq = _v41_quant_nvfp4(ukv_raw)
    else:
        ukv, ukv_scale, ukv_deq = _v41_quant_e8m0(ukv_raw)

    kv_raw = torch.randn((Ps, 512), generator=g, device=DEV) * 0.5
    kv, kv_scale, kv_deq = _v41_quant_e8m0(kv_raw)

    # CSR prefix (random topk indices per token) & extend (causal window `min(i + 1, window)` when Ps == N else random)
    if Pc > 0 and topk > 0:
        tk = min(topk, Pc)
        ind_p = (torch.arange(N + 1, dtype=torch.int32, device=DEV) * tk)
        if exact_max3:
            idx_p = torch.ones((N * tk,), dtype=torch.int32, device=DEV)
            idx_p[0::128] = 0       # full tile 0: row 0 (raw dot = 3.0, V[16] = 3.0, V[32] = 0.0)
            if tk > 64:
                idx_p[64::128] = 2  # peeled tile 1: row 2 (raw dot = 3.0, V[16] = 0.0, V[32] = 3.0)
        else:
            idx_p = torch.randint(0, Pc, (N * tk,), generator=g, dtype=torch.int32, device=DEV)
    else:
        ind_p = torch.zeros(N + 1, dtype=torch.int32, device=DEV)
        idx_p = torch.empty(0, dtype=torch.int32, device=DEV)

    if Ps > 0 and window > 0:
        if Ps == N:
            lens = [min(i + 1, window) for i in range(N)]
            ind_e = torch.tensor([0] + list(__import__('itertools').accumulate(lens)), dtype=torch.int32, device=DEV)
            rows_e = [torch.arange(i - ln + 1, i + 1, dtype=torch.int32, device=DEV) for i, ln in enumerate(lens)]
            idx_e = torch.cat(rows_e) if rows_e else torch.empty(0, dtype=torch.int32, device=DEV)
        else:
            we = min(window, Ps)
            ind_e = torch.arange(N + 1, dtype=torch.int32, device=DEV) * we
            idx_e = torch.randint(0, Ps, (N * we,), generator=g, dtype=torch.int32, device=DEV)
    else:
        ind_e = torch.zeros(N + 1, dtype=torch.int32, device=DEV)
        idx_e = torch.empty(0, dtype=torch.int32, device=DEV)

    if poison:
        if Pc > 0:
            ref_p = torch.zeros(Pc, dtype=torch.bool, device=DEV)
            if idx_p.numel() > 0:
                ref_p[idx_p.long()] = True
            ukv.view(torch.uint8)[~ref_p] = 0xFF
            ukv_scale.view(torch.uint8)[~ref_p] = 0xFF
        if Ps > 0:
            ref_e = torch.zeros(Ps, dtype=torch.bool, device=DEV)
            if idx_e.numel() > 0:
                ref_e[idx_e.long()] = True
            kv.view(torch.uint8)[~ref_e] = 0xFF
            kv_scale[~ref_e] = 0xFF

    sink = torch.full((64,), float('-inf'), dtype=torch.float32, device=DEV) if sink_neg_inf else (torch.randn((64,), generator=g, device=DEV) * 0.25)
    return dict(
        q=q, q_scale=q_scale, unified_kv=ukv, unified_kv_scale=ukv_scale,
        kv=kv, kv_scale=kv_scale, attn_sink=sink,
        kv_indptr_prefix=ind_p, kv_indices_prefix=idx_p,
        kv_indptr_extend=ind_e, kv_indices_extend=idx_e,
        q_deq=q_deq, ukv_deq=ukv_deq, kv_deq=kv_deq,
    )


def v41_ref(d, scale):
    N = d['q'].shape[0]
    out = torch.empty((N, 64, 512), dtype=torch.float32, device=DEV)
    ip, ie = d['kv_indptr_prefix'].cpu().tolist(), d['kv_indptr_extend'].cpu().tolist()
    sink = d['attn_sink']
    for i in range(N):
        parts = []
        if ip[i + 1] > ip[i]:
            parts.append(d['ukv_deq'][d['kv_indices_prefix'][ip[i]:ip[i + 1]].long()])
        if ie[i + 1] > ie[i]:
            parts.append(d['kv_deq'][d['kv_indices_extend'][ie[i]:ie[i + 1]].long()])
        if not parts:
            out[i].zero_()
            continue
        kv_rows = torch.cat(parts, dim=0)
        scores = (d['q_deq'][i] @ kv_rows.T) * scale
        mx = torch.maximum(scores.amax(-1, keepdim=True), sink.unsqueeze(-1))
        mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
        es = torch.exp(scores - mx)
        esink = torch.where(torch.isinf(sink), torch.zeros_like(sink), torch.exp(sink - mx.squeeze(-1)))
        denom = es.sum(-1, keepdim=True) + esink.unsqueeze(-1)
        w = torch.where(denom > 0, es / denom, torch.zeros_like(es))
        out[i] = w @ kv_rows
    return out


def v41_case(case, N, Pc, Ps, topk, window, dotime, a8w4=True, splits=None, suffix='', sink_neg_inf=False, scale_override=None):
    scale = (1.0 / math.sqrt(512.0)) if scale_override is None else scale_override
    exact_max3 = scale_override is not None
    d0 = v41_make(N, Pc, Ps, topk, window, a8w4=a8w4, seed=0, sink_neg_inf=sink_neg_inf or exact_max3, exact_max3=exact_max3)
    if exact_max3:
        assert (d0['q_deq'][0, 0] @ d0['ukv_deq'][0]).item() == 3.0 and (d0['q_deq'][0, 0] @ d0['ukv_deq'][2]).item() == 3.0, 'exact_max3 fixture must decode to exact 3.0'
    nnz_p = int(d0['kv_indices_prefix'].numel())
    nnz_e = int(d0['kv_indices_extend'].numel())
    S = int(sys.argv[sys.argv.index('--v41-splits') + 1]) if splits is None and '--v41-splits' in sys.argv else (_v41_auto_splits(N, nnz_p) if splits is None else splits)
    ref_splits = splits   # `None` on auto-dispatched S/M/L cases so `aiter` chooses its own optimal `num_kv_splits`
    prec = 'a8w4' if a8w4 else 'a8w8'
    base_v41 = f'mla_v41_g1250_qh64_{prec}{suffix}'
    # Use `_kvsplit + mla_reduce_*_cached` for `N > 4` (`64 * N` WGs reduce in ~1.8 us with zero SE-cluster serialization, and `_r3` fits 512 WGs = 2 WGs/WGP!),
    # and single-kernel `_c` for `N <= 4` (`<= 4` SEs, zero 2nd launch); `--v41-fused` opts into `_kvsplitf`.
    use_fused = S > 1 and '--v41-fused' in sys.argv and have(base_v41 + '_kvsplitf')
    can_cluster = not use_fused and 2 <= S <= 16 and '--v41-cluster' in sys.argv and have(base_v41 + '_c')
    use_kvs = S > 1 and not use_fused and not can_cluster and '--no-v41-kvsplit' not in sys.argv and have(base_v41 + '_kvsplit')
    kname = base_v41 + ('_kvsplitf' if use_fused else ('_kvsplit' if use_kvs else ('_c' if S > 1 else '')))
    if not sel(kname):
        return
    k = Kern(kname)
    kr = None
    if use_kvs:
        rname_k = f'mla_reduce_g1250_d512_s{S}_cached' if S in (2, 4, 8, 16, 32) and have(f'mla_reduce_g1250_d512_s{S}_cached') else (f'mla_reduce_g1250_d512_s{S}' if S in (2, 4, 8, 32) else 'mla_reduce_g1250_d512')
        kr = Kern(rname_k)
    cluster = (S, 1, 1) if (S > 1 and not use_kvs and not use_fused) else (0, 0, 0)
    grid = (S, N, 1)

    def make_kw(i):
        di = d0 if i == 0 else v41_make(N, Pc, Ps, topk, window, a8w4=a8w4, seed=i, sink_neg_inf=sink_neg_inf or exact_max3, exact_max3=exact_max3)
        pr_h = 64 if (use_kvs or use_fused) else 65
        pr = torch.empty((N, S, pr_h, 512), dtype=torch.float32, device=DEV) if S > 1 else 0
        pl = torch.empty((N, S, 64), dtype=torch.float32, device=DEV) if S > 1 else 0
        ctr = torch.zeros((N,), dtype=torch.int32, device=DEV) if use_fused else None
        out = torch.full((N, 64, 512), float('nan'), dtype=torch.bfloat16, device=DEV)
        lse_dummy = torch.empty((N, 64), dtype=torch.float32, device=DEV) if use_kvs else None
        kw = dict(
            q=di['q'], q_scale=di['q_scale'], unified_kv=di['unified_kv'], unified_kv_scale=di['unified_kv_scale'],
            kv=di['kv'], kv_scale=di['kv_scale'], attn_sink=di['attn_sink'],
            out=0 if use_kvs else out,
            kv_indptr_prefix=di['kv_indptr_prefix'], kv_indices_prefix=di['kv_indices_prefix'],
            kv_indptr_extend=di['kv_indptr_extend'], kv_indices_extend=di['kv_indices_extend'],
            softmax_scale=scale, passes=S, partial_r=pr, partial_lse=pl,
        )
        if use_fused:
            kw['ctr'] = ctr
            kw['n_tok'] = N
        kwr = dict(OP=pr, LP=pl, O=out, L=lse_dummy, splits=S, heads=64) if use_kvs else None
        return kw, kwr, out

    kw0, kwr0, out0 = make_kw(0)
    ka0 = k.karg(**kw0)
    if not WARM:
        if use_kvs or use_fused:
            smoke(k, ka0, grid)
        else:
            k.run(ka0, (S, 1, 1), cluster=cluster, warm=0, samples=1, deadline_ms=2000)
    k.run(ka0, grid, cluster=cluster)
    if use_kvs:
        kr.run(kr.karg(**kwr0), (64, N, 1))
    torch.cuda.synchronize()
    ref = v41_ref(d0, scale)
    out_f = out0.float()
    nan = torch.isnan(out_f).sum().item()
    err = (out_f - ref).abs()
    tol = 1e-2 + 1e-2 * ref.abs()
    bad = ((err > tol) | torch.isnan(out_f)).sum().item()
    ok = nan == 0 and bad == 0
    note = f'S={S} nan={nan} out_of_tol={bad}/{ref.numel()} maxerr={err.max().item():.4f}'

    us = rtime = None
    rname = 'aiter mla_sparse_prefill_v41'
    nbytes = (N * 64 + nnz_e) * (512 + 16) + nnz_p * ((256 + 32) if a8w4 else (512 + 16)) + N * 64 * 512 * 2
    if dotime:
        sets = [(kw0, kwr0, out0)] + [make_kw(i) for i in range(1, nsets_for(max(nbytes, 1)))]
        kas = [k.karg(**s[0]) for s in sets]
        if use_kvs:
            kar = [kr.karg(**s[1]) for s in sets]
            us = time_seq_pair(k, kas, grid, kr, kar, (64, N, 1))
        else:
            us = k.time(kas, grid, cluster=cluster)
        flops = 4.0 * 64 * (nnz_p + nnz_e) * 512
        if flops > 0:
            note += f' {flops / (us[1] * 1e6):.0f} TFLOP/s {nbytes / (us[1] * 1e3):.0f} GB/s'
        if scale_override is None:
            try:
                import g1250_base_mla
                chk = lambda o: True if (((o.float() - ref).abs() <= tol).all().item() and not torch.isnan(o).any().item()) else 'out of tol'
                base = g1250_base_mla.aiter_v41([dict(s[0], out=s[2].clone()) for s in sets], a8w4, scale, ref_splits, chk)
                if base:
                    rtime, rname = base[:2], base[2]
            except Exception as e:
                print('    mla_v41 baseline failed:', str(e).splitlines()[0][:140] if str(e) else type(e).__name__)
    record('v41', case, kname, f'N={N} Pc={Pc} topk={topk} swa={window} S={S}', ok, us, rname, rtime, note)
    return us, rtime


def fam_mla_v41(case, dotime, suffix=''):
    if not suffix and '--v41-suf' in sys.argv:
        suffix = sys.argv[sys.argv.index('--v41-suf') + 1]
    elif not suffix and '--no-v41-fast' not in sys.argv and have('mla_v41_g1250_qh64_a8w4_fast'):
        suffix = '_fast'
    if want(case, 'T'):
        v41_case('T', 3, 256, 3, 100, 128, dotime, a8w4=True, splits=1, suffix=suffix)          # partial CSA & SWA tiles + poisoned rows
        v41_case('T', 4, 512, 4, 200, 64, dotime, a8w4=True, splits=3, suffix=suffix)           # non-power-of-2 cluster=(3,1,1)
        v41_case('T', 2, 0, 0, 0, 0, dotime, a8w4=True, splits=1, suffix=suffix)                # 0-token sink-only -> exact 0
        v41_case('T', 2, 256, 2, 64, 64, dotime, a8w4=True, splits=2, suffix=suffix, sink_neg_inf=True)
        v41_case('T', 3, 256, 3, 100, 64, dotime, a8w4=False, splits=2, suffix=suffix)          # a8w8 + cluster=(2,1,1)
        v41_case('T', 2, 256, 0, 192, 0, dotime, a8w4=True, splits=1, suffix=suffix)            # exact 3-tile staggered steady+drain path
        v41_case('T', 1, 256, 0, 100, 0, dotime, a8w4=True, splits=1, suffix=suffix, scale_override=(2.0**31 + 768.0) / math.log2(math.e))
    if want(case, 'S'):
        v41_case('S', 1, 65536, 1, 512, 128, dotime, a8w4=True, suffix=suffix)
        v41_case('S', 16, 65536, 16, 512, 128, dotime, a8w4=True, suffix=suffix)
    if want(case, 'M'):
        v41_case('M', 16, 65536, 16, 1024, 128, dotime, a8w4=True, suffix=suffix)              # S=8 cluster=(8,1,1)
        v41_case('M', 64, 65536, 64, 512, 128, dotime, a8w4=True, suffix=suffix)
    if want(case, 'L'):
        v41_case('L', 96, 65536, 96, 512, 128, dotime, a8w4=True, suffix=suffix)               # canonical N=96, topk=512, SWA=128
        v41_case('L', 64, 65536, 64, 1024, 128, dotime, a8w4=True, suffix=suffix)              # S=4 cluster=(4,1,1)
        v41_case('L', 96, 65536, 96, 1024, 128, dotime, a8w4=True, suffix=suffix)              # S=1 large
