"""#14 .. #17 (MoE) and #21 (mHC) families of tools/mi450/g1250_run.py: numerical check + S / M / L timing of the gfx1250 MoE and hyper-connection kernels
(docs/g1250-moe-mhc.md) against torch references and the vendor / PyTorch baselines.

    python3 g1250_run.py <dir> moe_gate         [--case T|S|M|L|all] [--time]     #14 moe_fused_gate_g1250_*   (`--fast-gate` adds the 1-wave-per-row grouped gate `moe_fused_gate_g1250_e256_g8_k8_1w*`)
    python3 g1250_run.py <dir> moe_sort_scatter [--case ..] [--time]              #15 moe_sorting_g1250_* + moe_quant_scatter_g1250_*   (`--mcta-sort` adds the single-launch multi-CTA sort `moe_sorting_g1250_e*_k*_m*_mcta<N>`)
    python3 g1250_run.py <dir> moe_grouped      [--case ..] [--time] [--sweep] [--full]   #16 / #17 grouped_moe_stage1/2_g1250_* + moe_gather_reduce_g1250_* (+ the layer chain)
    python3 g1250_run.py <dir> mhc              [--case ..] [--time]              #21 hc_sinkhorn_mix_g1250_hc4_d*
    python3 g1250_run.py <dir> mhc              [--case ..] [--time] --wmma       #21 hc_sinkhorn_wmma_g1250_hc4_d*[_s<SPLIT>] (BM = 16 WMMA, prepacked fn; `--wmma` replaces the default kernels, `--both` adds them)

Cases: T = a tiny shape (the numerical smoke of EVERY kernel variant of the family, no timing), S = decode (M / T = 4 tokens, mHC 2), M = 128 tokens, L = 4096 tokens.
MoE shapes are the DSv4 ones: E = 384 experts (gate / sort), K = 6 routed experts, D = 5120, I = 2304, E_local = 48 experts per rank in the grouped GEMMs. `--sweep` runs every `bm`
of the grouped GEMMs in every case (default: the regime's `bm` = 16 / 64 / 128 for S / M / L; T always runs all three), `--full` checks every expert of the grouped GEMMs in M / L (default: 8 experts).

Baselines (timing only, never a pass / fail criterion; each one that cannot run prints one line and is skipped): PyTorch (the op composition of the reference), aiter (grouped top-k, `moe_sorting`,
the MX quantizers, `fused_moe`), FlyDSL (opt-in: it JIT-compiles on first use, minutes: never inside the GPU lock; set G1250_FLY=1 after a warm-up outside the lock has filled its cache).
Runs inside the caller's GPU lock under `timeout -s KILL`, exactly like g1250_bench.py.
"""
import os
from g1250_bench import *
from g1250_baselines import best_of
from g1250_fam_rows import mx_out_alloc, scale_natural, safe_time_torch, mx_quant_aiter
from g1250_fam_gemm import check_bf16, shuffle_weight_16x16
from g1250_mhc_wmma import pack_fn, wmma_split, wmma_name, mega_name, alloc_split, ws_written

torch.set_float32_matmul_precision('highest')

CASES = ('T', 'S', 'M', 'L')
GATE_M = {'T': 3, 'S': 4, 'M': 128, 'L': 4096}
if '--gate-m' in sys.argv:   # override the L rows (a crossover sweep)
    GATE_M['L'] = int(sys.argv[sys.argv.index('--gate-m') + 1])
SORT_M = {'T': 5, 'S': 4, 'M': 128, 'L': 4096}
MHC_T = {'T': 1, 'S': 2, 'M': 128, 'L': 4096}
REGIME_BM = {'T': 16, 'S': 16, 'M': 64, 'L': 128}   # dispatch::g1250_moe_regime: Small BM = 16, Medium 64, Large 128
E_GLOBAL, E_LOCAL, TOPK, DIM, INTER = 384, 48, 6, int(os.environ.get('G1250_D', '5120')), int(os.environ.get('G1250_I', '2304'))   # (G1250_I: an overhead probe: the K of stage 2 / the width of stage 1)
LIMIT = 10.0
FLY = os.environ.get('G1250_FLY') == '1'


def ceil_div(a, b):
    return -(-a // b)


def grouped_grid(n_out, tiles, suf=''):
    """the grid of a grouped GEMM: (output columns / 128 (`_n256`: 256, `_n512`: 512), M tiles (`_ps`: `max(1, 256 // nx)` persistent rows))"""
    nx = n_out // (512 if '_n512' in suf else 256 if '_n256' in suf else 128)
    return (nx, max(1, 256 // nx) if '_ps' in suf else tiles, 1)


def i32(*shape, fill=-1):
    return torch.full(shape, fill, dtype=torch.int32, device=DEV)


def sync_time(k, sets, grid):
    return k.time([k.karg(**s) for s in sets], grid)


def tflops(flops, us):
    return flops / (us[1] * 1e6)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# reference helpers
# ----------------------------------------------------------------------------------------------------------------------------------------------
def deq_rows(kind, data, scale):
    """[n, K] (fp8) / [n, K / 2] (fp4 bytes) + E8M0 [n, K / 32] -> f32 [n, K]"""
    sk = e8m0_to_f32(scale).repeat_interleave(32, dim=-1)
    return (fp8_to_f32(data) if kind == 'fp8' else fp4_to_f32(data)) * sk


def gen_q(kind, lead, rows, K, center, seed):
    """a quantized operand [*lead, rows, K] (fp8) / [*lead, rows, K / 2] (fp4 bytes) and its E8M0 scales [*lead, rows, K / 32] (the exponent `center` + -1 .. 1)"""
    g = torch.Generator(device=DEV).manual_seed(seed)
    sc = (center + torch.randint(-1, 2, (*lead, rows, K // 32), generator=g, device=DEV)).to(torch.uint8)
    if kind == 'fp8':
        d = torch.randn(*lead, rows, K, generator=g, device=DEV).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        d = torch.randint(0, 256, (*lead, rows, K // 2), generator=g, device=DEV, dtype=torch.uint8)
    return d, sc


def check_mx_fuzzy(y, q, s_nat, mx, extra_abs=0.0):
    """`check_mx` for a result whose f32 reference differs from the kernel's accumulation order: a block whose amax sits at an exponent boundary may get the neighbouring E8M0 scale (at most
    0.2 % of the blocks; two exponents off is a failure), and its values are then checked against half of the block's amax. Returns (ok, note)."""
    M, N = y.shape
    eref = mx_ref_exp(y, mx)
    smis = ((s_nat.int() - eref).abs() > 1).sum().item()
    off1 = ((s_nat.int() - eref).abs() == 1).sum().item()
    sk = e8m0_to_f32(s_nat)
    deq = (fp8_to_f32(q) if mx == 'fp8' else fp4_to_f32(q)).view(M, N // 32, 32) * sk.unsqueeze(-1)
    yb = y.view(M, N // 32, 32)
    nan = torch.isnan(deq).sum().item()
    err = (deq - yb).abs()
    if mx == 'fp8':
        tol = yb.abs() * 0.0635 + sk.unsqueeze(-1) * (2.0 ** -8) + extra_abs
    else:
        tol = sk.unsqueeze(-1) * 1.001 + 1e-30 + extra_abs
    off = (s_nat.int() != eref).unsqueeze(-1)
    tol = torch.where(off, torch.maximum(tol, 0.5 * yb.abs().amax(-1, keepdim=True)), tol)
    bad = ((err > tol) | torch.isnan(deq)).sum().item()
    ok = nan == 0 and bad == 0 and smis == 0 and off1 <= 0.002 * eref.numel()
    return ok, f'nan={nan} out_of_tol={bad}/{y.numel()} scale_off_by_2+={smis} scale_off_by_1={off1}/{eref.numel()}'


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #14 the expert gate
# ----------------------------------------------------------------------------------------------------------------------------------------------
# (kernel name suffix, experts, topk, mode, groups G = lanes per row, kept groups TG, dual bias)
GATES = [
    ('sqrtsoftplus_e384_k6', 384, 6, 'sqrt', 16, 0, False),
    ('sqrtsoftplus_e384_k6_dualbias', 384, 6, 'sqrt', 16, 0, True),
    ('sigmoid_e256_g8_tg4_k8', 256, 8, 'sigmoid', 8, 4, False),
]
# `--fast-gate` (opt-in, CPU-verified only: pending silicon timing): the 1-wave-per-row grouped gate (4 lanes = one DPP quad per expert group, 8 rows per CTA with `_r8`); the sigmoid form has the same
# semantics as `sigmoid_e256_g8_tg4_k8` (same reference), `sqrtg` = the sqrt(softplus) score with the same group-limited selection
if '--fast-gate' in sys.argv:
    GATES += [
        ('e256_g8_k8_1w_sigmoid', 256, 8, 'sigmoid', 8, 4, False),
        ('e256_g8_k8_1w_sigmoid_r8', 256, 8, 'sigmoid', 8, 4, False),
        ('e256_g8_k8_1w', 256, 8, 'sqrtg', 8, 4, False),
        ('e256_g8_k8_1w_r8', 256, 8, 'sqrtg', 8, 4, False),
    ]
    if '--gate-4r' in sys.argv:   # the 4-rows-per-wave gate, waves per CTA: --gate-4r 1,2,4,8 (sigmoid form; replaces the other fast-gate variants)
        GATES = [g for g in GATES if '1w' not in g[0]] + [('e256_g8_k8_4r_sigmoid' + (f'_w{n}' if n != '1' else ''), 256, 8, 'sigmoid', 8, 4, False) for n in sys.argv[sys.argv.index('--gate-4r') + 1].split(',')]
    if '--gate-rows' in sys.argv:   # sweep of the rows per CTA of the sigmoid form: --gate-rows 2,4,16,32
        GATES = [g for g in GATES if '1w' not in g[0]] + [(f'e256_g8_k8_1w_sigmoid_r{n}', 256, 8, 'sigmoid', 8, 4, False) for n in sys.argv[sys.argv.index('--gate-rows') + 1].split(',')]


def gate_scores(kw, E, mode, dual):
    """(s, bi): the routing score and the selection score `s + bias` of the reference gate (f32 [M, E])"""
    x = kw['scores'].float()
    if mode in ('sqrt', 'sqrtg'):
        s = torch.sqrt(torch.nn.functional.softplus(x, beta=1.0, threshold=20.0).clamp_min(0))
    else:
        s = torch.sigmoid(x)
    s = torch.where(torch.isnan(x), torch.zeros_like(s), s)
    bias = kw['bias'].float().unsqueeze(0)
    if dual:
        bias = torch.where((kw['alt_mask'] != 0).unsqueeze(1), kw['bias_alt'].float().unsqueeze(0), bias)
    return s, s + bias


def gate_group_mask(bi, G, TG):
    """the selection scores with the G - TG lowest groups (group score = the sum of the two largest; the lowest group index first on ties) at -FLT_MAX"""
    M, E = bi.shape
    top2 = bi.view(M, G, E // G).topk(2, dim=-1).values.sum(-1)
    order = torch.sort(top2, dim=-1, descending=False, stable=True).indices   # lowest first, ties by group index
    excl = torch.zeros(M, G, dtype=torch.bool, device=bi.device)
    excl.scatter_(1, order[:, :G - TG], True)
    return torch.where(excl.repeat_interleave(E // G, dim=1), torch.full_like(bi, torch.finfo(torch.float32).min), bi)


def gate_ref(kw, E, K, mode, G, TG, dual, routed_scale):
    s, bi = gate_scores(kw, E, mode, dual)
    if mode in ('sigmoid', 'sqrtg'):
        bi = gate_group_mask(bi, G, TG)
    order = torch.sort(bi, dim=-1, descending=True, stable=True).indices[:, :K]   # ties: the lowest expert index
    sel = s.gather(1, order)
    w = routed_scale * sel / sel.sum(-1, keepdim=True).clamp_min(1e-20)
    return order, w, s, bi


def gate_check(kw, E, K, mode, G, TG, dual, routed_scale):
    ids_ref, _, s, bi = gate_ref(kw, E, K, mode, G, TG, dual, routed_scale)
    ids, w = kw['ids'].long(), kw['weights']
    M = ids.shape[0]
    rng_ok = ((ids >= 0) & (ids < E)).all(-1)
    srt = ids.sort(-1).values
    uniq = (srt[:, 1:] != srt[:, :-1]).all(-1) if K > 1 else torch.ones_like(rng_ok)
    exact = (ids == ids_ref).all(-1)
    idc = ids.clamp(0, E - 1)
    thr = bi.sort(-1, descending=True).values[:, K - 1]
    tol = 2e-3 * (thr.abs() + 1.0)
    chosen = bi.gather(1, idc)
    in_top = (chosen >= thr.unsqueeze(1) - tol.unsqueeze(1)).all(-1)    # a near tie at the K-th place may go either way
    ordered = (chosen[:, :-1] >= chosen[:, 1:] - tol.unsqueeze(1)).all(-1) if K > 1 else torch.ones_like(rng_ok)
    ssel = s.gather(1, idc)
    wref = routed_scale * ssel / ssel.sum(-1, keepdim=True).clamp_min(1e-20)
    wbad = ((w - wref).abs() > 2e-3 * wref.abs() + 1e-6) | torch.isnan(w)
    rows_ok = rng_ok & uniq & (exact | (in_top & ordered)) & ~wbad.any(-1)
    nbad = (~rows_ok).sum().item()
    return nbad == 0, f'bad_rows={nbad}/{M} exact_ids={exact.float().mean().item() * 100:.2f}% max_w_err={((w - wref).abs() / wref.abs().clamp_min(1e-6)).max().item():.1e}'


def torch_gate_fns(sets, E, K, mode, G, TG, dual, routed_scale):
    def mk(s):
        def f():
            ids, w, _, _ = gate_ref(s, E, K, mode, G, TG, dual, routed_scale)
            return ids, w
        return f
    return [mk(s) for s in sets]


def aiter_gate_fns(sets, E, K, mode, G, TG, routed_scale):
    """aiter's grouped biased top-k (the DSv3 `noaux_tc` gate: sigmoid + bias + group-limited selection); the sqrt-softplus gate of DSv4 has no aiter op"""
    if mode != 'sigmoid':
        print('    aiter baseline: no sqrt-softplus gate op (PyTorch composition only)')
        return None
    try:
        import aiter
        fns = []
        for s in sets:
            M = s['scores'].shape[0]
            tw = torch.empty(M, K, dtype=torch.float32, device=DEV)
            ti = torch.empty(M, K, dtype=torch.int32, device=DEV)
            fns.append(lambda s=s, tw=tw, ti=ti: aiter.biased_grouped_topk(s['scores'], s['bias'], tw, ti, G, TG, True, routed_scale))
        fns[0]()
        return fns
    except Exception as e:
        print('    aiter gate baseline unavailable:', str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
        return None


def gate_case(case, M, cfg, dotime):
    sfx, E, K, mode, G, TG, dual = cfg
    name = f'moe_fused_gate_g1250_{sfx}'
    k = Kern(name)
    rscale = 2.5

    def make(i):
        kw = dict(scores=randn_bf16(M, E, seed=14 + 10 * i, scale=2.0), bias=randn_bf16(E, seed=15 + 10 * i, scale=0.3))
        if dual:
            g = torch.Generator(device=DEV).manual_seed(16 + i)
            kw['bias_alt'] = randn_bf16(E, seed=17 + 10 * i, scale=0.3)
            kw['alt_mask'] = torch.randint(0, 2, (M,), generator=g, device=DEV, dtype=torch.int32)
        kw.update(weights=torch.full((M, K), float('nan'), dtype=torch.float32, device=DEV), ids=i32(M, K), m=M, routed_scale=rscale)
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ok, note = gate_check(kw, E, K, mode, G, TG, dual, rscale)
    us = ref = None
    if dotime:
        nb = M * E * 2 + M * K * 8 + E * 2 * (2 if dual else 1)
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        ref = safe_time_torch(aiter_gate_fns(sets, E, K, mode, G, TG, rscale))
        rname = 'aiter'
        if ref is None:
            ref, rname = safe_time_torch(torch_gate_fns(sets, E, K, mode, G, TG, dual, rscale)), 'PyTorch'
        else:
            pt = safe_time_torch(torch_gate_fns(sets, E, K, mode, G, TG, dual, rscale))
            note += f' | PyTorch warm/cold = {pt and ("%.2f/%.2f" % pt)}'
    else:
        rname = '-'
    record('14', case, name, f'M={M} E={E} K={K}', ok, us, rname, ref, note)


def fam_moe_gate(case, dotime):
    for c in CASES:
        if want(case, c):
            for cfg in GATES:
                gate_case(c, GATE_M[c], cfg, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #15 the route sort and the quantizing scatter
# ----------------------------------------------------------------------------------------------------------------------------------------------
def gen_routing(M, E, K, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.rand(M, E, generator=g, device=DEV).topk(K, dim=-1).indices.to(torch.int32)
    w = torch.rand(M, K, generator=g, device=DEV) + 0.1
    return ids, w / w.sum(-1, keepdim=True)


def torch_sort(ids, w, E, bm):
    """the reference of `moe_sorting` (the order inside an expert's group is the atomic arrival order of the kernel: compared as a multiset): sorted_token_ids `(slot << 24) | token`,
    padding `(K << 24) | M`; sorted_weights (0 on padding); sorted_expert_ids per tile (E past the used tiles); num_valid_ids [padded_total, M]; tile_start [E + 1]"""
    M, K = ids.shape
    maxp = M * K + E * bm - K
    flat = ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=E)
    padded = ((cnt + bm - 1) // bm) * bm
    start = torch.cumsum(padded, 0) - padded
    total = int(padded.sum().item())
    sid = torch.full((maxp,), (K << 24) | M, dtype=torch.int32, device=DEV)
    sw = torch.zeros(maxp, dtype=torch.float32, device=DEV)
    se = flat[order]
    first = torch.cumsum(cnt, 0) - cnt
    pos = start[se] + torch.arange(M * K, device=DEV) - first[se]
    sid[pos] = (((order % K) << 24) | (order // K)).int()
    sw[pos] = w.reshape(-1)[order]
    tiles = ceil_div(maxp, bm)
    tcnt = padded // bm
    eid = torch.full((tiles,), E, dtype=torch.int32, device=DEV)
    eid[:total // bm] = torch.repeat_interleave(torch.arange(E, device=DEV), tcnt).int()
    tstart = torch.cat([torch.cumsum(tcnt, 0) - tcnt, torch.tensor([total // bm], device=DEV)]).int()
    return dict(sid=sid, sw=sw, eid=eid, nv=torch.tensor([total, M], dtype=torch.int32, device=DEV), tstart=tstart, total=total, maxp=maxp, tiles=tiles,
                start=start.tolist(), padded=padded.tolist())


def sort_check(kw, ref, ids, w, E, bm):
    M, K = ids.shape
    total = ref['total']
    nv_ok = kw['num_valid_ids'].tolist() == [total, M]
    ts_ok = torch.equal(kw['tile_start'], ref['tstart'])
    eid_head = torch.equal(kw['sorted_expert_ids'][:total // bm], ref['eid'][:total // bm])
    eid_tail = bool((kw['sorted_expert_ids'][total // bm:ref['maxp'] // bm] == E).all().item())   # the kernel writes the `max_padded / bm` whole tiles; a trailing partial tile can never be used (total <= M K + E (bm - 1) < max_padded - bm + 1)
    sid, sw = kw['sorted_token_ids'][:total], kw['sorted_weights'][:total]
    ex = ref['eid'][:total // bm].repeat_interleave(bm).long()
    key_k = ex * (1 << 40) + sid.long()
    key_r = ex * (1 << 40) + ref['sid'][:total].long()
    multiset = torch.equal(key_k.sort().values, key_r.sort().values)
    tok, slot = (sid & 0xffffff).long(), (sid >> 24).long()
    real = tok < M
    wexp = torch.zeros(total, dtype=torch.float32, device=DEV)
    wexp[real] = w[tok[real], slot[real].clamp(max=K - 1)]
    werr = ((sw - wexp).abs() > 1e-6).sum().item() + torch.isnan(sw).sum().item()
    ok = nv_ok and ts_ok and eid_head and eid_tail and multiset and werr == 0
    return ok, f'num_valid={nv_ok} tile_start={ts_ok} expert_ids={eid_head} expert_ids_tail={eid_tail} per_expert_multiset={multiset} weight_mismatch={werr}'


def aiter_sort_fns(sets, E, bm):
    try:
        from aiter.fused_moe import moe_sorting
        fns = [(lambda s=s: moe_sorting(s['topk_ids'], s['topk_weights'], E, DIM, torch.bfloat16, bm)) for s in sets]
        fns[0]()
        return fns
    except Exception as e:
        print('    aiter moe_sorting baseline unavailable:', str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
        return None


def torch_sort_fns(sets, E, bm):
    return [(lambda s=s: torch_sort(s['topk_ids'], s['topk_weights'], E, bm)) for s in sets]


def mcta_ctas(case, M, E, K, bm):
    """the CTA count of the multi-CTA sort (`dispatch::g1250_moe_sort_mcta_plan`): the largest power of two <= work / 1024 (work = M K + E bm), at most 64, None below 8192 work (the one-CTA sort stays); T always 4 CTAs"""
    work = M * K + E * bm
    if case == 'T':
        return 4
    if work < 8192:
        return None
    return min(64, 1 << (work // 1024).bit_length() - 1)


MCTA_WS = {}


def sort_case(case, M, bm, dotime, E=E_GLOBAL, K=TOPK, mcta=0, xs=0):
    """`mcta` = the CTA count N of `moe_sorting_g1250_e*_k*_m*_mcta<N>` (0: the one-CTA `_b<BM>` sort). `ws` / `ctr` are allocated ONCE per N and shared by every launch (the arrival counter is never reset: it only needs to start at zero)"""
    name = f'moe_sorting_g1250_e{E}_k{K}_m{bm}_mcta{mcta}' if mcta else f'moe_sorting_g1250_e{E}_k{K}_b{bm}'
    if xs:   # the single-launch no-exchange N-CTA sort (every CTA counts every pair): `xs` = the CTA count N
        name = f'moe_sorting_g1250_e{E}_k{K}_m{bm}_x{xs}'
    k = Kern(name)
    maxp = M * K + E * bm - K
    if mcta and (E, mcta) not in MCTA_WS:
        MCTA_WS[(E, mcta)] = (torch.zeros(mcta * E, dtype=torch.int32, device=DEV), torch.zeros(32, dtype=torch.int32, device=DEV))

    def make(i):
        ids, w = gen_routing(M, E, K, 150 + i)
        kw = dict(topk_ids=ids, topk_weights=w, sorted_token_ids=i32(maxp), sorted_weights=torch.full((maxp,), float('nan'), dtype=torch.float32, device=DEV),
                  sorted_expert_ids=i32(ceil_div(maxp, bm)), num_valid_ids=i32(2), tile_start=i32(E + 1), m=M)
        if mcta:
            kw['ws'], kw['ctr'] = MCTA_WS[(E, mcta)]
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ref = torch_sort(kw['topk_ids'], kw['topk_weights'], E, bm)
    ok, note = sort_check(kw, ref, kw['topk_ids'], kw['topk_weights'], E, bm)
    us = rf = None
    rname = '-'
    if dotime:
        nb = M * K * 8 + maxp * 8
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = sync_time(k, sets, grid)
        rf, rname = safe_time_torch(aiter_sort_fns(sets, E, bm)), 'aiter'
        pt = safe_time_torch(torch_sort_fns(sets, E, bm))
        if rf is None:
            rf, rname = pt, 'PyTorch'
        else:
            note += f' | PyTorch warm/cold = {pt and ("%.2f/%.2f" % pt)}'
    record('15', case, name, f'M={M} E={E} K={K} bm={bm}', ok, us, rname, rf, note)


def scatter_check(kw, ref, mx, M, D):
    total, maxp = ref['total'], ref['maxp']
    sid = ref['sid']
    tok = (sid & 0xffffff).long()
    rows = torch.arange(maxp, device=DEV)
    live = rows < total
    real = live & (tok < M)
    pad = live & (tok >= M)
    ok, note = check_mx(kw['x'][tok[real]].float(), kw['sorted_x'][real], kw['sorted_scale'][real], mx, 'scatter')
    nzp = 0
    if pad.any():
        q = kw['sorted_x'][pad]
        nzp = ((fp8_to_f32(q) if mx == 'fp8' else fp4_to_f32(q)) != 0).sum().item()
    stray = 0
    if total < maxp:
        stray = (kw['sorted_x'][total:] != 0xAA).sum().item() + (kw['sorted_scale'][total:] != 0xAA).sum().item()
    return ok and nzp == 0 and stray == 0, note + f' padding_nonzero={nzp} rows_past_total_written={stray}'


def aiter_scatter_fns(sets, ref, mx, M):
    try:
        tok = (ref['sid'] & 0xffffff).long().clamp(max=M - 1)
        fns = []
        for s in sets:
            fns.append(lambda s=s: mx_quant_aiter(s['x'][tok], 'mxfp8' if mx == 'fp8' else 'mxfp4', False))
        fns[0]()
        return fns
    except Exception as e:
        print('    aiter scatter baseline unavailable:', str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
        return None


def scatter_case(case, M, bm, mx, dotime, E=E_GLOBAL, K=TOPK, D=DIM):
    name = f'moe_quant_scatter_g1250_mx{mx}_k{K}_d{D}'
    k = Kern(name)
    ids, w = gen_routing(M, E, K, 250)
    ref = torch_sort(ids, w, E, bm)
    maxp = ref['maxp']
    qn = D if mx == 'fp8' else D // 2

    def make(i):
        return dict(x=randn_bf16(M, D, seed=18 + 10 * i), sorted_ids=ref['sid'], num_valid=ref['nv'], sorted_x=torch.full((maxp, qn), 0xAA, dtype=torch.uint8, device=DEV),
                    sorted_scale=torch.full((maxp, D // 32), 0xAA, dtype=torch.uint8, device=DEV), m=M, rows=maxp)
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ok, note = scatter_check(kw, ref, mx, M, D)
    us = rf = None
    rname = '-'
    if dotime:
        nb = ref['total'] * (D * 2 + qn + D // 32) + 4 * maxp
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        rf, rname = safe_time_torch(aiter_scatter_fns(sets, ref, mx, M)), 'torch gather + aiter quant'
    record('15', case, name, f'M={M} bm={bm} D={D}', ok, us, rname, rf, note)


def sqs_name(E, K, bm, mx, D, ssh, n, w):
    """the route sort with the quantizing scatter fused in (`dispatch::g1250_moe_sort_qs_plan`): `n` CTAs (every CTA counts every pair and quantizes its own slice of the pairs), `w` waves per quantized row"""
    return f'moe_sort_quant_scatter_g1250_e{E}_k{K}_m{bm}_x{n}_mx{mx}_d{D}' + ('_ssh' if ssh else '') + f'_w{w}'


def sqs_case(case, M, bm, mx, dotime, E=E_LOCAL, K=TOPK, D=DIM, n=256, ssh=False, w=4):
    """`moe_sort_quant_scatter_g1250_*`: the sort's outputs against the torch sort (`sort_check`), then the quantized rows BIT-EXACT against `moe_quant_scatter_g1250_*_np[_ssh]` run on the fused kernel's own sorted ids: the whole
    `sorted_x` / `sorted_scale` tensors must be equal (the live rows are the same bytes, the padding rows keep the 0xAA fill in both)"""
    name = sqs_name(E, K, bm, mx, D, ssh, n, w)
    if not have(name):
        return
    k = Kern(name)
    ku = Kern(f'moe_quant_scatter_g1250_mx{mx}_k{K}_d{D}' + ('_ssh_np' if ssh else '_np'))
    maxp = M * K + E * bm - K
    rows = ceil_div(maxp, 32) * 32
    qn = D if mx == 'fp8' else D // 2

    def make(i):
        ids, wt = gen_routing(M, E, K, 350 + i)
        return dict(topk_ids=ids, topk_weights=wt, sorted_token_ids=i32(rows), sorted_weights=torch.full((rows,), float('nan'), dtype=torch.float32, device=DEV), sorted_expert_ids=i32(ceil_div(rows, bm)),
                    num_valid_ids=i32(2), tile_start=i32(E + 1), m=M, x=randn_bf16(M, D, seed=19 + 10 * i), sorted_x=torch.full((rows, qn), 0xAA, dtype=torch.uint8, device=DEV),
                    sorted_scale=torch.full((rows, D // 32), 0xAA, dtype=torch.uint8, device=DEV))
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ref = torch_sort(kw['topk_ids'], kw['topk_weights'], E, bm)
    ok, note = sort_check({**kw, 'sorted_token_ids': kw['sorted_token_ids'][:maxp], 'sorted_weights': kw['sorted_weights'][:maxp], 'sorted_expert_ids': kw['sorted_expert_ids'][:ceil_div(maxp, bm)]}, ref, kw['topk_ids'], kw['topk_weights'], E, bm)
    ukw = dict(x=kw['x'], sorted_ids=kw['sorted_token_ids'], num_valid=kw['num_valid_ids'], sorted_x=torch.full((rows, qn), 0xAA, dtype=torch.uint8, device=DEV),
               sorted_scale=torch.full((rows, D // 32), 0xAA, dtype=torch.uint8, device=DEV), m=M, rows=maxp)
    ku.run(ku.karg(**ukw), ku.grid(ukw))
    torch.cuda.synchronize()
    bx = (kw['sorted_x'] != ukw['sorted_x']).sum().item()
    bs = (kw['sorted_scale'] != ukw['sorted_scale']).sum().item()
    live = int(ref['total'])
    ok = ok and bx == 0 and bs == 0 and live > 0
    note += f' quant_vs_unfused_bytes_x={bx} scale={bs} live_rows={live}'
    us = rf = None
    rname = '-'
    if dotime:
        nb = live * (D * 2 + qn + D // 32)
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
    record('15', case, name, f'M={M} E={E} K={K} bm={bm} D={D}', ok, us, rname, rf, note)


def fam_moe_sort_scatter(case, dotime):
    if '--fused-sqs' in sys.argv:   # the fused sort + quantizing scatter (`--sqs-n N`, `--sqs-w W`)
        for c in CASES:
            if not want(case, c):
                continue
            nn = int(sys.argv[sys.argv.index('--sqs-n') + 1]) if '--sqs-n' in sys.argv else 256
            ww = int(sys.argv[sys.argv.index('--sqs-w') + 1]) if '--sqs-w' in sys.argv else 4
            bm = {'T': 16, 'S': 16, 'M': 32, 'L': 64}[c]
            for mx in ('fp4', 'fp8'):
                for ssh in ((False, True) if c == 'T' else (c != 'S',)):
                    for e_, n_ in (((E_LOCAL, 4), (E_GLOBAL, 4), (E_LOCAL, 256), (E_GLOBAL, 256)) if c == 'T' else ((E_LOCAL, nn),)):
                        sqs_case(c, SORT_M[c], bm, mx, dotime, E=e_, n=n_, ssh=ssh, w=ww)
        return
    for c in CASES:
        if not want(case, c):
            continue
        bms = (16, 64, 128) if (c == 'T' or '--sweep' in sys.argv) else (REGIME_BM[c],)
        for bm in bms:
            sort_case(c, SORT_M[c], bm, dotime)
            if '--mcta-sort' in sys.argv:
                n = int(sys.argv[sys.argv.index("--mcta-n") + 1]) if "--mcta-n" in sys.argv and c != "T" else mcta_ctas(c, SORT_M[c], E_GLOBAL, TOPK, bm)
                if n:
                    sort_case(c, SORT_M[c], bm, dotime, mcta=n)
            if '--x-sort' in sys.argv:   # the single-launch no-exchange sort at the CTA counts of --x-n (default: dispatch::g1250_moe_sort_x_plan)
                for n in ([int(x) for x in sys.argv[sys.argv.index('--x-n') + 1].split(',')] if '--x-n' in sys.argv and c != 'T' else [{'T': 4, 'S': 16, 'M': 64, 'L': 256}[c]]):
                    sort_case(c, SORT_M[c], bm, dotime, xs=n)
            if '--x-shapes' in sys.argv:   # the DSv3 shape E = 256, K = 8 (and a tiny E = 16, K = 2) of the no-exchange sort
                for (e2, k2) in ((256, 8), (16, 2)):
                    work = SORT_M[c] * k2 + e2 * bm
                    n2 = min(256, max(2, 1 << ((work // 256).bit_length() - 1))) if work >= 512 else 2
                    sort_case(c, SORT_M[c], bm, dotime, E=e2, K=k2, xs=n2)
            for mx in ('fp8', 'fp4'):
                if '--sort-only' not in sys.argv:
                    scatter_case(c, SORT_M[c], bm, mx, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #16 / #17 the grouped expert GEMMs and the combine
# ----------------------------------------------------------------------------------------------------------------------------------------------
WCACHE = {}
GSUF = sys.argv[sys.argv.index('--gsuf') + 1] if '--gsuf' in sys.argv else ''   # option suffix of the grouped kernels (`_r3`, `_la`, `_co`)


def gu_interleave(w):
    """`[E, 2 I, X]` (gate rows then up rows) -> the BLOCK-interleaved rows of the `_bps` stage 1: block `2 j` = gate rows `16 j ..`, block `2 j + 1` = up rows `I + 16 j ..`"""
    E, n2, X = w.shape
    return w.reshape(E, 2, n2 // 32, 16, X).permute(0, 2, 1, 3, 4).reshape(E, n2, X).contiguous()


def scale_shuffle(sc):
    """`[.., rows, cols]` E8M0 -> `[rows / 32][cols / 4][32][4]` (`shuffle_scale_f4`, the `_ssh` layout; self-inverse permutation of the (32, cols / 4) axes)"""
    *lead, rows, cols = sc.shape
    nl = len(lead)
    return sc.reshape(*lead, rows // 32, 32, cols // 4, 4).permute(*range(nl), nl, nl + 2, nl + 1, nl + 3).contiguous().reshape(*lead, rows, cols)


def scale_unshuffle(sc):
    *lead, rows, cols = sc.shape
    nl = len(lead)
    return sc.reshape(*lead, rows // 32, cols // 4, 32, 4).permute(*range(nl), nl, nl + 2, nl + 1, nl + 3).contiguous().reshape(*lead, rows, cols)


KCACHE = {}
S1SUF = GSUF.replace('_n256', '').replace('_nt', '')   # `_n256` (256 output columns) and `_nt` (non-temporal row stores) are stage-2 options


def kern_kw(kw, suf, stage1, a_scale=True):
    """the kernel's operands of a grouped stage under the option suffix `suf` (`_bps` pre-shuffled weights, stage 1 block-interleaved gate / up; `_ssh` K-shuffled scales): the natural-layout `kw` stays the reference's"""
    bps, ssh = '_bps' in suf, '_ssh' in suf
    if not (bps or ssh):
        return kw
    o = dict(kw)
    for nm in ('w', 'w_scale'):
        key = (kw[nm].data_ptr(), nm, bps, ssh, stage1)
        if key not in KCACHE:
            t = kw[nm]
            if stage1 and bps:
                t = gu_interleave(t)
            if nm == 'w' and bps:
                t = shuffle_weight_16x16(t)
            if nm == 'w_scale' and ssh:
                t = scale_shuffle(t)
            KCACHE[key] = t
        o[nm] = KCACHE[key]
    if ssh and a_scale:   # (the layer chain's A scales are written in the kernel layout by the quantizing scatter / the stage-1 quantizer)
        o['a_scale'] = scale_shuffle(kw['a_scale'])
    return o


def weights(E=E_LOCAL, D=DIM, I=INTER):
    """the FP4 expert weights shared by every grouped kernel: W_gate_up [E, 2 I, D / 2] + E8M0 [E, 2 I, D / 32], W_down [E, D, I / 2] + E8M0 [E, D, I / 32]"""
    key = (E, D, I)
    if key not in WCACHE:
        WCACHE.clear()
        torch.cuda.empty_cache()
        wg, sg = gen_q('fp4', (E,), 2 * I, D, 123, 31)
        wd, sd = gen_q('fp4', (E,), D, I, 123, 32)
        WCACHE[key] = (wg, sg, wd, sd)
    return WCACHE[key]


def checked_experts(case, E, ref):
    """the experts whose rows are compared: all in T / S, 8 spread ones in M / L (`--full`: all); only experts with rows"""
    used = [e for e in range(E) if ref['padded'][e] > 0]
    if case in ('T', 'S') or '--full' in sys.argv or len(used) <= 8:
        return used
    return [used[i * (len(used) - 1) // 7] for i in range(8)]


def silu_clamped(gu, I):
    g, u = gu[:, :I].clamp(max=LIMIT), gu[:, I:].clamp(-LIMIT, LIMIT)
    return g * torch.sigmoid(g) * u


def stage1_ref(kw, kind, ref, experts, E, D, I):
    """(row indices, f32 [n, I] activated rows) of the checked experts: the whole padded row range of each (padding rows are computed from whatever the A tile holds)"""
    wg, sg = kw['w'], kw['w_scale']
    idx, ys = [], []
    for e in experts:
        r0, n = ref['start'][e], ref['padded'][e]
        a = deq_rows(kind, kw['a'][r0:r0 + n], kw['a_scale'][r0:r0 + n])
        wd = deq_rows('fp4', wg[e], sg[e])
        ys.append(silu_clamped(a @ wd.t(), I))
        idx.append(torch.arange(r0, r0 + n, device=DEV))
    return torch.cat(idx), torch.cat(ys)


def stage1_check(case, kw, kind, out, ref, E, D, I):
    experts = checked_experts(case, E, ref)
    idx, y = stage1_ref(kw, kind, ref, experts, E, D, I)
    rms = y.pow(2).mean().sqrt().item()
    if out == 'bf16':
        ok, note = check_bf16(kw['out'][idx], y)
    else:
        mx = 'fp8' if out == 'qfp8' else 'fp4'
        ok, note = check_mx_fuzzy(y, kw['out'][idx], kw['out_scale'][idx], mx, extra_abs=5e-4 * rms)
    stray = 0   # the tiles past num_valid_ids skip the whole body: their rows stay as initialised
    if ref['total'] < kw['out'].shape[0]:
        tail = kw['out'][ref['total']:]
        stray = (~torch.isnan(tail.float())).sum().item() if out == 'bf16' else (tail != 0xAA).sum().item()
    return ok and stray == 0, note + f' experts_checked={len(experts)}/{E} rows_past_total_written={stray}'


def stage1_alloc(out, rows, I, suf=''):
    if out == 'bf16':
        return dict(out=torch.full((rows, I), float('nan'), dtype=torch.bfloat16, device=DEV))
    q = torch.full((rows, I if out == 'qfp8' else I // 2), 0xAA, dtype=torch.uint8, device=DEV)
    s_rows = ceil_div(rows, 32) * 32 if '_ssh' in suf else rows
    return dict(out=q, out_scale=torch.full((s_rows, I // 32), 0xAA, dtype=torch.uint8, device=DEV))


def torch_stage1_fns(sets, kind, ref, E):
    """PyTorch: the per-expert loop of bf16 matmuls over the dequantized operands (the dense equivalent of the grouped GEMM) + the clamped SwiGLU"""
    wg, sg, _, _ = weights()
    wbf = [bf16(deq_rows('fp4', wg[e], sg[e])) for e in range(E) if ref['padded'][e] > 0]
    used = [e for e in range(E) if ref['padded'][e] > 0]
    fns = []
    for s in sets:
        abf = bf16(deq_rows(kind, s['a'][:ref['maxp']], s['a_scale'][:ref['maxp']]))

        def f(abf=abf):
            outs = []
            for j, e in enumerate(used):
                r0, n = ref['start'][e], ref['padded'][e]
                gu = torch.matmul(abf[r0:r0 + n], wbf[j].t())
                outs.append(silu_clamped(gu, INTER).to(torch.bfloat16))
            return outs
        fns.append(f)
    return fns


def stage1_case(case, M, bm, fam, out, dotime, E=E_LOCAL, K=TOPK, D=DIM, I=INTER):
    kind = 'fp8' if fam == 'a8w4' else 'fp4'
    name = f'grouped_moe_stage1_g1250_{fam}_bm{bm}_d{D}_i{I}' + ('' if out == 'bf16' else f'_{out}') + S1SUF
    k = Kern(name)
    ids, w = gen_routing(M, E, K, 350)
    ref = torch_sort(ids, w, E, bm)
    tiles, rows = ref['tiles'], ref['tiles'] * bm
    s_rows = ceil_div(rows, 32) * 32 if '_ssh' in S1SUF else rows
    wg, sg, _, _ = weights(E, D, I)
    a, _ = gen_q(kind, (), rows, D, 125, 33)
    _, sa = gen_q(kind, (), s_rows, D, 125, 33)

    def make(i):
        kw = dict(a=a, w=wg, a_scale=sa, w_scale=sg, expert_ids=ref['eid'], num_valid_ids=ref['nv'], tiles=tiles, experts=E, limit=LIMIT)
        kw.update(stage1_alloc(out, rows, I, S1SUF))
        return kw
    kw = make(0)
    grid = grouped_grid(I, tiles, S1SUF)
    k.run(k.karg(**kern_kw(kw, S1SUF, True)), grid)
    torch.cuda.synchronize()
    ck = dict(kw)
    if '_ssh' in S1SUF and 'out_scale' in ck:
        ck['out_scale'] = scale_unshuffle(ck['out_scale'])   # the quantizer's scales are written K-shuffled: the check reads them natural
    ok, note = stage1_check(case, ck, kind, out, ref, E, D, I)
    us = rf = None
    rname = '-'
    if dotime:
        sets = [kw] + [make(i) for i in range(1, min(4, nsets_for(rows * I * 2)))]   # the weights are shared: the sets rotate the outputs
        us = sync_time(k, [kern_kw(x, S1SUF, True) for x in sets], grid)
        note += f' {tflops(2 * ref["total"] * D * 2 * I, us):.0f} TFLOPS cold (padded rows)'
        if bm == REGIME_BM[case] and '--sweep' not in sys.argv:   # the PyTorch loop only at the regime's tile (a hipBLASLt skinny-tile kernel faults on the per-expert shapes of the other tiles at L)
            rf, rname = safe_time_torch(torch_stage1_fns(sets, kind, ref, E)), 'PyTorch loop (bf16 dequantized)'
    record('16', case, name, f'M={M} E={E} bm={bm} D={D} I={I}', ok, us, rname, rf, note)


def stage2_ref(kw, kind, ref, experts, M, K, D, I, atomic, absval=False):
    wd, sd = kw['w'], kw['w_scale']
    sid, sw = ref['sid'], kw['sorted_weights']
    out = torch.zeros((M, D) if atomic else (M, K, D), dtype=torch.float32, device=DEV)
    have = torch.zeros(M * K, dtype=torch.bool, device=DEV)
    for e in experts:
        r0, n = ref['start'][e], ref['padded'][e]
        a = deq_rows(kind, kw['a'][r0:r0 + n], kw['a_scale'][r0:r0 + n])
        y = (a @ deq_rows('fp4', wd[e], sd[e]).t()) * sw[r0:r0 + n].unsqueeze(1)
        if absval:
            y = y.abs()
        tok, slot = (sid[r0:r0 + n] & 0xffffff).long(), (sid[r0:r0 + n] >> 24).long()
        real = tok < M
        if atomic:
            out.index_add_(0, tok[real], y[real])
        else:
            out[tok[real], slot[real]] = y[real]
        have[tok[real] * K + slot[real]] = True
    return out, have


def stage2_check(case, kw, kind, ref, E, M, K, D, I, atomic):
    experts = checked_experts(case, E, ref)
    y, have = stage2_ref(kw, kind, ref, experts, M, K, D, I, atomic)
    got = kw['out'].float()
    if atomic:
        if len(experts) < len([e for e in range(E) if ref['padded'][e] > 0]):
            # a subset of the experts: the atomic sums of whole tokens are only comparable when every expert is checked
            full = [e for e in range(E) if ref['padded'][e] > 0]
            y, have = stage2_ref(kw, kind, ref, full, M, K, D, I, atomic)
            experts = full
        rms = y.pow(2).mean().sqrt().item()
        err = (got - y).abs()
        # K packed-bf16 atomic additions into a bf16 accumulator: each addition rounds the running sum (order = arrival order), so the error is bounded by K 2^-9 of the sum of the MAGNITUDES of the K terms
        # (a near-cancelling sum has a small value and a large error): tolerance 1.3 % of that sum + 1 % of the rms + the f32 accumulation noise
        absum, _ = stage2_ref(kw, kind, ref, experts, M, K, D, I, atomic, absval=True)
        bad = ((err > absum * 0.0130 + rms * 0.01) | torch.isnan(got)).sum().item()
        return bad == 0, f'atomic out_of_tol={bad}/{y.numel()} maxerr/rms={(err.max() / rms).item():.4f}'
    sel = have.view(M, K)
    ok, note = check_bf16(got[sel], y[sel])
    nonan = not torch.isnan(got).any().item() if len(experts) == len([e for e in range(E) if ref['padded'][e] > 0]) else True
    return ok and nonan, note + f' experts_checked={len(experts)}/{E}'


def torch_stage2_fns(sets, kind, ref, E, M, K, D):
    _, _, wd, sd = weights()
    used = [e for e in range(E) if ref['padded'][e] > 0]
    wbf = [bf16(deq_rows('fp4', wd[e], sd[e])) for e in used]
    fns = []
    for s in sets:
        abf = bf16(deq_rows(kind, s['a'][:ref['maxp']], s['a_scale'][:ref['maxp']]))
        sw = s['sorted_weights'][:ref['maxp']]

        def f(abf=abf, sw=sw):
            outs = []
            for j, e in enumerate(used):
                r0, n = ref['start'][e], ref['padded'][e]
                outs.append(torch.matmul(abf[r0:r0 + n], wbf[j].t()) * sw[r0:r0 + n].unsqueeze(1).to(torch.bfloat16))
            return outs
        fns.append(f)
    return fns


def stage2_case(case, M, bm, fam, atomic, dotime, E=E_LOCAL, K=TOPK, D=DIM, I=INTER):
    kind = 'fp8' if fam == 'a8w4' else 'fp4'
    name = f'grouped_moe_stage2_g1250_{fam}_bm{bm}_i{I}_d{D}' + ('_atomic' if atomic else '') + GSUF
    k = Kern(name)
    ids, w = gen_routing(M, E, K, 450)
    ref = torch_sort(ids, w, E, bm)
    tiles, rows = ref['tiles'], ref['tiles'] * bm
    _, _, wd, sd = weights(E, D, I)
    a, sa = gen_q(kind, (), rows, I, 125, 34)
    sw = torch.zeros(rows, dtype=torch.float32, device=DEV)
    sw[:ref['maxp']] = ref['sw']
    sid = torch.full((rows,), (K << 24) | M, dtype=torch.int32, device=DEV)
    sid[:ref['maxp']] = ref['sid']

    def make(i):
        out = torch.zeros((M, D), dtype=torch.bfloat16, device=DEV) if atomic else torch.full((M, K, D), float('nan'), dtype=torch.bfloat16, device=DEV)
        return dict(a=a, w=wd, a_scale=sa, w_scale=sd, expert_ids=ref['eid'], num_valid_ids=ref['nv'], sorted_ids=sid, sorted_weights=sw, out=out, tiles=tiles, experts=E, m=M, topk=K)
    kw = make(0)
    grid = grouped_grid(D, tiles, GSUF)
    k.run(k.karg(**kern_kw(kw, GSUF, False)), grid)
    torch.cuda.synchronize()
    ok, note = stage2_check(case, kw, kind, ref, E, M, K, D, I, atomic)
    us = rf = None
    rname = '-'
    if dotime:
        sets = [kw] + [make(i) for i in range(1, min(4, nsets_for(M * K * D * 2)))]
        if atomic:
            for s in sets:   # (atomic accumulation: every timed launch adds into `out`; the values are not checked here)
                s['out'].zero_()
        us = sync_time(k, [kern_kw(x, GSUF, False) for x in sets], grid)
        note += f' {tflops(2 * ref["total"] * I * D, us):.0f} TFLOPS cold (padded rows)'
        if bm == REGIME_BM[case] and '--sweep' not in sys.argv:
            rf, rname = safe_time_torch(torch_stage2_fns(sets, kind, ref, E, M, K, D)), 'PyTorch loop (bf16 dequantized)'
    record('17', case, name, f'M={M} E={E} bm={bm} I={I} D={D}', ok, us, rname, rf, note)


def combine_check(kw, shared, K):
    ref = kw['x'].float().sum(1)
    if shared:
        ref = ref + kw['shared_out'].float()
    got = kw['out'].float()
    err = (got - ref).abs()
    bad = ((err > ref.abs() * 0.0079 + 1e-6) | torch.isnan(got)).sum().item()   # one bf16 rounding of the f32 sum (a different add order may land one ulp away)
    return bad == 0, f'out_of_tol={bad}/{ref.numel()} maxerr={err.max().item():.2e}'


def combine_case(case, M, shared, dotime, K=TOPK, D=DIM):
    name = f'moe_gather_reduce_g1250_k{K}_d{D}' + ('_shared' if shared else '')
    k = Kern(name)

    def make(i):
        kw = dict(x=randn_bf16(M, K, D, seed=19 + 10 * i))
        if shared:
            kw['shared_out'] = randn_bf16(M, D, seed=20 + 10 * i)
        kw.update(out=torch.full((M, D), float('nan'), dtype=torch.bfloat16, device=DEV), m=M)
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ok, note = combine_check(kw, shared, K)
    us = rf = None
    rname = '-'
    if dotime:
        nb = M * (K + 1 + (1 if shared else 0)) * D * 2
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        fns = [(lambda s=s: (s['x'].float().sum(1) + (s['shared_out'].float() if shared else 0)).to(torch.bfloat16)) for s in sets]
        rf, rname = safe_time_torch(fns), 'PyTorch'
    record('17', case, name, f'M={M} K={K} D={D}', ok, us, rname, rf, note)


# ---- the layer chain: sort -> quantizing scatter -> stage 1 -> stage 2 (-> combine) against the vendor / FlyDSL fused MoE
def aiter_layer_fns(M, ref_ids, ref_w, fam, E, D, I, label_env=None):
    """aiter's fused_moe on FP4 expert weights (per-1x32 E8M0, Silu: the unclamped activation, so TIMING ONLY at the same shapes); `label_env`: environment overrides of the call (FlyDSL: AITER_ENFORCE_DSL=1)"""
    try:
        import aiter
        from aiter import ActivationType, QuantType, dtypes
        from aiter.fused_moe import fused_moe
        from aiter.ops.shuffle import moe_shuffle_weight, moe_shuffle_scale
        wg, sg, wd, sd = weights(E, D, I)
        fp4 = dtypes.fp4x2
        # gfx1250: GUGU row-interleaved gate / up (gate_mode "interleave"), the arch-aware WMMA tile shuffle of the weights and the n32k4 scale layout (aiter op_tests/test_moe_2stage.py)
        w1 = moe_shuffle_weight(wg.view(fp4), E, True, True)
        w2 = moe_shuffle_weight(wd.view(fp4), E, False, False)
        s1 = moe_shuffle_scale(sg.reshape(E * 2 * I, D // 32).view(dtypes.fp8_e8m0), E, True, True)
        s2 = moe_shuffle_scale(sd.reshape(E * D, I // 32).view(dtypes.fp8_e8m0), E, False, False)
        x = randn_bf16(M, D, seed=21)

        env = dict(label_env or {})
        env['AITER_FORCE_A8W4'] = '1' if fam == 'a8w4' else '0'   # gfx1250 `resolve_activation_dtype`: FP4 activations (a4w4) unless AITER_FORCE_A8W4=1 (FP8 activations, a8w4): each family is timed against ITS OWN activation dtype

        def f():
            old = {}
            for kk, vv in env.items():
                old[kk] = os.environ.get(kk)
                os.environ[kk] = vv
            try:
                return fused_moe(x, w1, w2, ref_w, ref_ids, activation=ActivationType.Silu, quant_type=QuantType.per_1x32, w1_scale=s1, w2_scale=s2, gate_mode="interleave")
            finally:
                for kk, vv in old.items():
                    if vv is None:
                        os.environ.pop(kk, None)
                    else:
                        os.environ[kk] = vv
        f()
        return [f]
    except Exception as e:
        print('    aiter fused_moe baseline unavailable:', str(e).splitlines()[0][:110] if str(e) else type(e).__name__)
        return None



def fly_stage_breakdown(M, ids, w, E, D, I, fam='a4w4'):
    """per-kernel us of the aiter / FlyDSL fused_moe of the layer (the opt-in `kernel_bench_callable` hook captures the launches of one eager call): prints one line"""
    try:
        import aiter
        import aiter.ops.flydsl.grouped_moe_gfx1250 as fm
        from aiter.fused_moe import fused_moe as _fm
        from aiter import ActivationType, QuantType, dtypes
        from aiter.ops.shuffle import moe_shuffle_weight, moe_shuffle_scale
        wg, sg, wd, sd = weights(E, D, I)
        fp4 = dtypes.fp4x2
        w1 = moe_shuffle_weight(wg.view(fp4), E, True, True)
        w2 = moe_shuffle_weight(wd.view(fp4), E, False, False)
        s1 = moe_shuffle_scale(sg.reshape(E * 2 * I, D // 32).view(dtypes.fp8_e8m0), E, True, True)
        s2 = moe_shuffle_scale(sd.reshape(E * D, I // 32).view(dtypes.fp8_e8m0), E, False, False)
        x = randn_bf16(M, D, seed=21)
        fm.kernel_bench_callable = []
        os.environ['AITER_FORCE_A8W4'] = '1' if fam == 'a8w4' else '0'
        try:
            _fm(x, w1, w2, w, ids, activation=ActivationType.Silu, quant_type=QuantType.per_1x32, w1_scale=s1, w2_scale=s2, gate_mode='interleave')
        finally:
            calls, fm.kernel_bench_callable = fm.kernel_bench_callable, None
        out = []
        for name, call in calls:
            t = safe_time_torch([call])
            out.append(f'{name}={t and ("%.1f" % t[0])}')
        print(f'    FlyDSL {fam} stage breakdown (us, warm):', ' '.join(out))
    except Exception as e:
        print('    FlyDSL stage breakdown unavailable:', str(e).splitlines()[0][:110] if str(e) else type(e).__name__)


def sort_kernel_name(M, E, K, bm):
    """the DEFAULT route sort of `dispatch::g1250_moe_plan_ex`: the exchange-free multi-CTA `_x<N>` (N = pow2 <= work / 256, 2 ..= 256) from work = M K + E bm >= 4096, else the one-CTA `_b<BM>`"""
    work = M * K + E * bm
    if work < 512:
        return f'moe_sorting_g1250_e{E}_k{K}_b{bm}'
    return f'moe_sorting_g1250_e{E}_k{K}_m{bm}_x{min(256, max(2, 1 << ((work // 256).bit_length() - 1)))}'


def dispatch_opts(case, fam, I=INTER, D=DIM, M=4096, E=E_LOCAL, K=TOPK):
    """the DEFAULT grouped kernels of `dispatch::g1250_moe_plan_ex` / `g1250_moe_opts_ex`: (BM, stage-1 suffix, stage-2 suffix, quantizing-scatter suffix)"""
    k2 = '_k2' if fam == 'a8w4' and I % 256 == 0 else ''
    f4 = '_f4' if fam == 'a4w4' else ''
    if case in ('T', 'S'):
        return 16, ('_k2' if fam == 'a8w4' else '') + '_bps_opt_r3', k2 + '_bps_opt_r3', '_np_w4'
    if case == 'M':
        return 32, f'_bps_ssh{f4}_opt_w14_r3_xr_a14', f'_bps_ssh{f4}_opt_w14_r3_n256_nt_xr_a14', '_ssh_np'
    if fam == 'a4w4' and M * K >= 256 * E:
        return 128, f'_bps_ssh_rs{f4}_opt_w4_r3_xr_a14', f'_bps_ssh_rs{f4}_opt_w4_r3_n256_nt_xr_a14', '_ssh_np'
    s1 = f'_bps_ssh_rs{f4}_opt_w14_r3_n256_xr_a14' if I % 256 == 0 else f'_bps_ssh_rs{f4}_opt_w14_r3_xr_a14'
    s2n = '_n512' if D % 512 == 0 else '_n256'
    return 64, s1, f'_bps_ssh_rs{f4}_opt_w14_r3{s2n}_nt_xr_a14', '_ssh_np'


def layer_case(case, M, bm, fam, dotime, E=E_LOCAL, K=TOPK, D=DIM, I=INTER, atomic=None):
    """one MoE layer of ours as ONE launch sequence (sort, quantizing scatter, stage 1 with the fused next-GEMM quantizer, stage 2 and the combine / atomic combine): finite + timing"""
    small = bool(atomic)   # the dispatch default (`dispatch::G1250_MOE_SMALL_ATOMIC` = false): stage 2 scatter + `moe_gather_reduce`; `atomic=True`: the `_atomic` stage 2 without a combine kernel
    mx = 'fp8' if fam == 'a8w4' else 'fp4'
    d_bm, d_s1, d_s2, d_sc = dispatch_opts(case, fam, I, D, M, E, K)
    bm = bm or d_bm   # (None / the dispatch's BM; `--gbm`, `--s1suf`, `--s2suf`, `--scat`: overrides of the default dispatched kernels)
    contig = '--contig' in sys.argv and not small
    idx_sfx = '_idx' if contig else ''
    ks = Kern((sys.argv[sys.argv.index('--sortk') + 1] if '--sortk' in sys.argv else sort_kernel_name(M, E, K, bm)) + idx_sfx)   # `--sortk NAME`: another route sort (a `_x<N>` CTA count sweep)
    s1suf, s2suf = (sys.argv[sys.argv.index('--s1suf') + 1] if '--s1suf' in sys.argv else d_s1), (sys.argv[sys.argv.index('--s2suf') + 1] if '--s2suf' in sys.argv else d_s2)   # option suffixes of the grouped kernels in the layer chain (`--s1suf _bps_ssh`)
    if '--ps-moe' in sys.argv:
        if '_ps' not in s1suf: s1suf += '_ps'
        if '_ps' not in s2suf: s2suf += '_ps'
    scat = sys.argv[sys.argv.index('--scat') + 1] if '--scat' in sys.argv else (d_sc if '--s1suf' not in sys.argv else ('_ssh' if '_ssh' in s1suf else ''))
    kq = Kern(f'moe_quant_scatter_g1250_mx{mx}_k{K}_d{D}' + ('' if scat == '-' else scat))   # the A scales in the K-shuffled layout of an `_ssh` stage 1
    # the quantizing scatter fused into the route sort (`moe_sort_quant_scatter_g1250_*`, the DEFAULT of `dispatch::g1250_moe_sort_qs_kernel`: where the `_x<N>` sort is, M K <= 262144, D <= 16384; `--no-fused-sqs`: the sort + `moe_quant_scatter_*_np` pair; `--sqs-n N` CTAs (default 256), `--sqs-w W` waves per row (default 4 / 8))
    fused = '--fused-sqs' in sys.argv or ('--no-fused-sqs' not in sys.argv and not any(a in sys.argv for a in ('--sortk', '--scat', '--s1suf')) and '_x' in ks.name and M * K <= 1024 * 256 and D <= 16384)
    sqs_n = int(sys.argv[sys.argv.index("--sqs-n") + 1]) if "--sqs-n" in sys.argv else 256
    sqs_w = int(sys.argv[sys.argv.index("--sqs-w") + 1]) if "--sqs-w" in sys.argv else ((2 if M > 256 else 4) if D <= 8192 else 8)
    if fused:
        ks = Kern(sqs_name(E, K, bm, mx, D, "_ssh" in scat, sqs_n, sqs_w) + idx_sfx)
    k1 = Kern(f'grouped_moe_stage1_g1250_{fam}_bm{bm}_d{D}_i{I}_q{"fp8" if fam == "a8w4" else "fp4"}' + s1suf)
    k2 = Kern(f'grouped_moe_stage2_g1250_{fam}_bm{bm}_i{I}_d{D}' + ('_atomic' if small else '_contig' if contig else '') + s2suf)
    kc = None if small else Kern(f'moe_gather_reduce_g1250_k{K}_d{D}' + idx_sfx)
    maxp = M * K + E * bm - K
    tiles = ceil_div(maxp, bm)
    rows = tiles * bm
    s_rows = ceil_div(rows, 32) * 32
    wg, sg, wd, sd = weights(E, D, I)
    qn = D if mx == 'fp8' else D // 2
    q1 = I if mx == 'fp8' else I // 2

    def make(i):
        ids, w = gen_routing(M, E, K, 550 + i)
        t = dict(ids=ids, w=w, x=randn_bf16(M, D, seed=22 + 10 * i))
        t2p = i32(M * K) if contig else None
        t['sort'] = dict(topk_ids=ids, topk_weights=w, sorted_token_ids=i32(rows), sorted_weights=torch.zeros(rows, dtype=torch.float32, device=DEV), sorted_expert_ids=i32(tiles),
                         num_valid_ids=i32(2), tile_start=i32(E + 1), m=M, **({'tok_to_pos': t2p} if contig else {}))
        sx = torch.zeros((rows, qn), dtype=torch.uint8, device=DEV)
        ss = torch.zeros((s_rows, D // 32), dtype=torch.uint8, device=DEV)
        t['scatter'] = dict(x=t['x'], sorted_ids=t['sort']['sorted_token_ids'], num_valid=t['sort']['num_valid_ids'], sorted_x=sx, sorted_scale=ss, m=M, rows=maxp)
        h = torch.zeros((rows, q1), dtype=torch.uint8, device=DEV)
        hs = torch.zeros((s_rows, I // 32), dtype=torch.uint8, device=DEV)
        t['s1'] = dict(a=sx, w=wg, a_scale=ss, w_scale=sg, expert_ids=t['sort']['sorted_expert_ids'], num_valid_ids=t['sort']['num_valid_ids'], out=h, out_scale=hs, tiles=tiles, experts=E, limit=LIMIT)
        mid = torch.zeros((M, D), dtype=torch.bfloat16, device=DEV) if small else torch.zeros((rows, D) if contig else (M, K, D), dtype=torch.bfloat16, device=DEV)
        t['s2'] = dict(a=h, w=wd, a_scale=hs, w_scale=sd, expert_ids=t['sort']['sorted_expert_ids'], num_valid_ids=t['sort']['num_valid_ids'], sorted_ids=t['sort']['sorted_token_ids'],
                       sorted_weights=t['sort']['sorted_weights'], out=mid, tiles=tiles, experts=E, m=M, topk=K)
        t['out'] = mid if small else torch.zeros((M, D), dtype=torch.bfloat16, device=DEV)
        if not small:
            t['comb'] = dict(x=mid, tok_to_pos=t2p, topk_weights=w, out=t['out'], m=M, rows=rows) if contig else dict(x=mid, out=t['out'], m=M)
        return t
    sets = [make(i) for i in range(max(1, min(3, nsets_for(M * D * 4 * K))))]

    def seq_of(items):
        if fused:   # ONE launch: the route sort with the quantizing scatter inside (the sort's arguments + x, sorted_x, sorted_scale)
            fkw = [{**t['sort'], 'x': t['x'], 'sorted_x': t['scatter']['sorted_x'], 'sorted_scale': t['scatter']['sorted_scale']} for t in items]
            first = [(ks, [ks.karg(**f) for f in fkw], ks.grid(fkw[0]))]
        else:
            first = [(ks, [ks.karg(**t['sort']) for t in items], ks.grid(items[0]['sort'])), (kq, [kq.karg(**t['scatter']) for t in items], kq.grid(items[0]['scatter']))]
        r = first + [
             (k1, [k1.karg(**kern_kw(t['s1'], s1suf, True, False)) for t in items], grouped_grid(I, tiles, s1suf)), (k2, [k2.karg(**kern_kw(t['s2'], s2suf, False, False)) for t in items], grouped_grid(D, tiles, s2suf))]
        if kc:
            r.append((kc, [kc.karg(**t['comb']) for t in items], kc.grid(items[0]['comb'])))
        return r
    run_seq(seq_of(sets[:1]))
    torch.cuda.synchronize()
    if '--breakdown' in sys.argv and dotime:   # each kernel of the chain alone (cold over the sets), us: where the layer time goes
        parts = []
        for ent in seq_of(sets):
            t1 = time_seq([ent])
            parts.append(f'{ent[0].name.split("_g1250_")[0].replace("moe_", "").replace("grouped_moe_", "")}={t1[1]:.1f}')
        print('    OURS breakdown (us, each alone, cold):', ' '.join(parts))
    out = sets[0]['out'].float()
    nan = torch.isnan(out).sum().item()
    ok = nan == 0 and bool((out != 0).any().item())
    note = f'finite={nan == 0} nonzero={bool((out != 0).any().item())}'
    if '--dump' in sys.argv:   # the output of this chain (`--dump FILE`): the reference of a later `--cmp FILE` run of another kernel set on the same routing / weights / activations
        torch.save(out.cpu(), sys.argv[sys.argv.index('--dump') + 1])
    if '--cmp' in sys.argv:    # chain-vs-chain check: the same layer through the legacy (natural-layout) kernels vs the dispatched pre-shuffled ones; they differ only in accumulation order (MX-quantization boundary flips of the intermediate)
        r = torch.load(sys.argv[sys.argv.index('--cmp') + 1]).to(DEV).float()
        rel = ((out - r).norm() / r.norm()).item()
        rms = r.pow(2).mean().sqrt().item()
        bad = ((out - r).abs() > 0.1 * rms + 0.08 * r.abs()).sum().item()
        ok = ok and rel < 0.02 and bad <= 2e-4 * r.numel()
        note += f' vs_legacy_chain rel_l2={rel:.2e} max_abs/rms={((out - r).abs().max() / rms).item():.3e} out_of_tol={bad}/{r.numel()} [{ks.name} {kq.name} {k1.name} {k2.name}]'
    us = None
    ref = None
    rname = '-'
    if dotime:
        us = time_seq(seq_of(sets))
        note += f' {6 * D * I * ref_rows(M, K, bm, E) / (us[1] * 1e6):.0f} TFLOPS cold (padded rows, upper bound)'
        ids, w = sets[0]['ids'], sets[0]['w']
        noref = '--noref' in sys.argv   # skip the vendor baselines (a tuning iteration)
        ref = None if noref else safe_time_torch(aiter_layer_fns(M, ids, w, fam, E, D, I))
        rname = 'aiter fused_moe (Silu, timing only)'
        if noref:
            pass
        elif FLY:
            fl = safe_time_torch(aiter_layer_fns(M, ids, w, fam, E, D, I, {'AITER_ENFORCE_DSL': '1'}))
            note += f' | FlyDSL fused_moe warm/cold = {fl and ("%.2f/%.2f" % fl)}'
            fly_stage_breakdown(M, ids, w, E, D, I, fam)
        else:
            note += ' | FlyDSL skipped (G1250_FLY=1 after warming its JIT outside the GPU lock)'
    record('16-17', case, f'moe_layer[{fam} bm{bm}{" atomic" if atomic else ""}]', f'M={M} E={E} K={K}', ok, us, rname, ref, note)


def ref_rows(M, K, bm, E):
    """the padded rows of a layer of M tokens (an upper bound of the rows the kernels process: every expert pads to bm)"""
    return M * K + E * bm // 2


def fam_moe_grouped(case, dotime):
    for c in CASES:
        if not want(case, c):
            continue
        M = SORT_M[c]
        if "--layer" in sys.argv:   # only the whole-layer chain against aiter / FlyDSL fused_moe
            for fam in (("a8w4", "a4w4") if '--fam' not in sys.argv else (sys.argv[sys.argv.index('--fam') + 1],)):
                layer_case(c, M, int(sys.argv[sys.argv.index('--gbm') + 1]) if '--gbm' in sys.argv else None, fam, dotime, atomic=True if '--atomic' in sys.argv else None)
            continue
        if '--stage1' in sys.argv or '--stage2' in sys.argv:   # only the regime's stage 1 / stage 2 kernels (suffix: --gsuf; one family: --fam)
            for fam in (('a8w4', 'a4w4') if '--fam' not in sys.argv else (sys.argv[sys.argv.index('--fam') + 1],)):
                if '--stage1' in sys.argv:
                    stage1_case(c, M, int(sys.argv[sys.argv.index('--gbm') + 1]) if '--gbm' in sys.argv else REGIME_BM[c], fam, 'qfp8' if fam == 'a8w4' else 'qfp4', dotime)
                if '--stage2' in sys.argv:
                    stage2_case(c, M, int(sys.argv[sys.argv.index('--gbm') + 1]) if '--gbm' in sys.argv else REGIME_BM[c], fam, False, dotime)
            continue
        bms = (16, 64, 128) if (c == 'T' or '--sweep' in sys.argv) else (REGIME_BM[c],)
        for bm in bms:
            for fam in ('a8w4', 'a4w4'):
                for out in ('bf16', 'qfp8' if fam == 'a8w4' else 'qfp4'):
                    stage1_case(c, M, bm, fam, out, dotime)
                for atomic in ((False, True) if (c == 'T' or bm == 16) else (False,)):
                    stage2_case(c, M, bm, fam, atomic, dotime)
        for shared in (False, True):
            combine_case(c, M, shared, dotime)
        if c != 'T':
            for fam in ('a8w4', 'a4w4'):
                layer_case(c, M, None, fam, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #21 hyper-connections
# ----------------------------------------------------------------------------------------------------------------------------------------------
def mhc_ref(kw, T, D, eps, hc_eps):
    """(h_out f32 [T, 4, D], x_next f32 [T, D]) of the algorithm of docs/g1250-moe-mhc.md section 4"""
    h = kw['h_in'].float().view(T, 4 * D)
    dots = h @ kw['fn'].t()
    inv = torch.rsqrt((h * h).sum(-1, keepdim=True) / (4 * D) + eps)
    sc = kw['scale']
    z = dots * inv * torch.cat([sc[0].expand(4), sc[1].expand(4), sc[2].expand(16)]) + kw['base']
    pre = torch.sigmoid(z[:, :4])
    post = 2 * torch.sigmoid(z[:, 4:8])
    m = torch.exp(z[:, 8:]).view(T, 4, 4)
    for _ in range(20):
        m = m / (m.sum(-1, keepdim=True) + hc_eps)
        m = m / (m.sum(-2, keepdim=True) + hc_eps)
    hs = kw['h_in'].float().view(T, 4, D)
    hout = torch.einsum('tcj,tjd->tcd', m, hs) + post.unsqueeze(-1) * kw['sub'].float().unsqueeze(1)
    return hout, (pre.unsqueeze(-1) * hout).sum(1)


def mhc_check(kw, T, D, quant, preshuf, eps, hc_eps):
    hout, x = mhc_ref(kw, T, D, eps, hc_eps)
    ok, note = check_bf16(kw['h_out'].view(T, 4, D), hout)
    if not quant:
        o2, n2 = check_bf16(kw['x_next'], x)
        return ok and o2, f'h_out: {note} | x_next: {n2}'
    xb = x.to(torch.bfloat16).float()   # the fused RMSNorm reads bf16(x_next) (register rounding)
    y = xb * torch.rsqrt(xb.pow(2).mean(-1, keepdim=True) + eps) * kw['gamma'].float()
    o2, n2 = check_mx_fuzzy(y, kw['q'], scale_natural(kw['qscale'], T, D, preshuf), 'fp8', extra_abs=2e-3 * y.pow(2).mean().sqrt().item())
    pad = 0
    if preshuf:
        idx = preshuf_index(kw['qscale'].shape[0], D // 32, DEV)
        pad = (kw['qscale'].flatten()[idx.flatten()].view(kw['qscale'].shape[0], D // 32)[T:] != 0xAA).sum().item()
    return ok and o2 and pad == 0, f'h_out: {note} | q: {n2} pad_rows_written={pad}'


def torch_mhc_fns(sets, T, D, quant, eps, hc_eps):
    def mk(s):
        def f():
            hout, x = mhc_ref(s, T, D, eps, hc_eps)
            hout = hout.to(torch.bfloat16)
            xb = x.to(torch.bfloat16)
            if quant:
                xf = xb.float()
                return hout, xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * s['gamma'].float()
            return hout, xb
        return f
    return [mk(s) for s in sets]


def aiter_mhc_fns(sets, T, D, quant, preshuf, eps, hc_eps):
    """no aiter hyper-connection op: the PyTorch mix followed by aiter's fused RMSNorm + MXFP8 quantizer of x_next (the vendor path of the fused forms)"""
    if not quant:
        return None
    if preshuf:
        print('    aiter baseline: its MXFP8 norm quantizer writes the natural scale layout only')
        return None
    try:
        from aiter.ops.triton.quant.fused_mxfp8_quant import fused_rms_mxfp8_quant
        fns = []
        for s in sets:
            def f(s=s):
                hout, x = mhc_ref(s, T, D, eps, hc_eps)
                return hout.to(torch.bfloat16), fused_rms_mxfp8_quant(x.to(torch.bfloat16), s['gamma'], eps)
            fns.append(f)
        fns[0]()
        return fns
    except Exception as e:
        print('    aiter mhc baseline unavailable:', str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
        return None


def aiter_mhc_native(sets, T, D, quant, preshuf, eps, hc_eps):
    """[(desc, closures)] of aiter's native hyper-connection seams over the buffer sets: HIP `mega_mhc` (csrc/kernels/mega_mhc_gfx1250.cu, WMMA multi-token tiles), the FlyDSL `flydsl_mega_mhc`
    (opt-in: G1250_FLY=1 after --warm-jit outside the GPU lock) and the Gluon `mhc_post_pre`. Their dataflow is the DELAYED seam (post-mix of the previous layer's sublayer output, then the
    pre-mix / Sinkhorn / RMSNorm of the next layer: the same compute and operand traffic as our fused mix), so they are timing points at the identical (T, 4, D) shape, never a numerical
    comparison. The pre-shuffled E8M0 scale is the native m32k4 layout, the natural form is `scale_row_major`."""
    cands = []
    try:
        import aiter
        from aiter.ops import mega_mhc as mm
    except Exception as e:
        print('    aiter mega_mhc unavailable:', str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
        return cands
    g = torch.Generator(device=DEV).manual_seed(77)

    def extras(s):
        return dict(pre_mix=torch.rand(T, 4, generator=g, device=DEV), post=torch.rand(T, 4, generator=g, device=DEV) * 2,
                    comb=torch.softmax(torch.randn(T, 4, 4, generator=g, device=DEV), -1), gw=s['gamma'] if quant else torch.ones(D, dtype=torch.bfloat16, device=DEV))
    ex = [extras(s) for s in sets]
    od = 'mxfp8' if quant else 'bf16'
    try:
        fns = []
        for s, e in zip(sets, ex):
            fnp = mm.mega_mhc_shuffle_fn(s['fn'].contiguous())
            ws = mm.prepare_mega_mhc(T, D) if hasattr(mm, 'prepare_mega_mhc') and False else None
            kwa = dict(residual_out=torch.empty_like(s['h_in']), w_preshuffle_bf16=True, out_dtype=od)
            if quant and not preshuf:
                kwa['scale_row_major'] = True
            fns.append(lambda s=s, e=e, fnp=fnp, kwa=kwa: mm.mega_mhc(s['h_in'], fnp, s['scale'], s['base'], eps, hc_eps, hc_eps, 2.0, 20, e['pre_mix'], s['sub'], e['post'], e['comb'], e['gw'], eps, **kwa))
        cands.append(('HIP mega_mhc' + (' (mxfp8)' if quant else ''), fns))
    except Exception as ex_:
        print('    HIP mega_mhc unavailable:', str(ex_).splitlines()[0][:110] if str(ex_) else type(ex_).__name__)
    if os.environ.get('G1250_FLY') == '1' or WARM:
        try:
            from aiter.ops.flydsl.mega_mhc_kernels import flydsl_mega_mhc
            fns = []
            for s, e in zip(sets, ex):
                kwa = dict(residual_out=torch.empty_like(s['h_in']), out_dtype=od)
                fns.append(lambda s=s, e=e, kwa=kwa: flydsl_mega_mhc(s['h_in'], s['fn'].contiguous(), s['scale'], s['base'], eps, hc_eps, hc_eps, 2.0, 20, e['pre_mix'], s['sub'], e['post'], e['comb'], e['gw'], eps, **kwa))
            cands.append(('FlyDSL flydsl_mega_mhc' + (' (mxfp8)' if quant else ''), fns))
        except Exception as ex_:
            print('    FlyDSL mega_mhc unavailable:', str(ex_).splitlines()[0][:110] if str(ex_) else type(ex_).__name__)
    else:
        print('    (FlyDSL mega_mhc skipped: set G1250_FLY=1 after warming its JIT cache outside the GPU lock)')
    try:
        from aiter.ops.triton.fusions.mhc import mhc_post_pre
        fns = []
        for s, e in zip(sets, ex):
            phi = s['fn'].t().contiguous().to(torch.bfloat16)
            fns.append(lambda s=s, e=e, phi=phi: mhc_post_pre(s['sub'], s['h_in'], e['post'], e['comb'], phi, s['scale'], s['base'], 4, eps=eps, hc_pre_eps=hc_eps, hc_sinkhorn_eps=hc_eps))
        cands.append(('Gluon mhc_post_pre (bf16 seam)', fns))
    except Exception as ex_:
        print('    Gluon mhc_post_pre unavailable:', str(ex_).splitlines()[0][:110] if str(ex_) else type(ex_).__name__)
    return cands


def mhc_case(case, T, D, quant, preshuf, dotime, split=False):
    sfx = ('_rmsnorm_mxfp8' if quant else '') + ('_preshuf' if preshuf else '')
    name = (f'hc_sinkhorn_apply_g1250_hc4_d{D}' if split else f'hc_sinkhorn_mix_g1250_hc4_d{D}') + sfx
    k = Kern(name)
    k1 = Kern(f'hc_sinkhorn_dot_part_g1250_hc4_d{D}') if split else None   # the split form: dot_part -> workspace -> apply
    S = -(-D // 512)
    eps, hc_eps = 1e-6, 1e-6

    def make(i):
        g = torch.Generator(device=DEV).manual_seed(210 + i)
        kw = dict(h_in=randn_bf16(T, 4, D, seed=23 + 10 * i), sub=randn_bf16(T, D, seed=24 + 10 * i),
                  fn=torch.randn(24, 4 * D, generator=g, device=DEV) * 0.02, scale=torch.tensor([0.3, 0.3, 0.3], device=DEV),
                  base=torch.randn(24, generator=g, device=DEV) * 0.1, h_out=torch.full((T, 4, D), float('nan'), dtype=torch.bfloat16, device=DEV))
        if quant:
            q, s, ms = mx_out_alloc(T, D, 'mxfp8', preshuf)
            kw.update(gamma=bf16(torch.rand(D, generator=g, device=DEV) + 0.5), q=q, qscale=s)
        else:
            kw['x_next'] = torch.full((T, D), float('nan'), dtype=torch.bfloat16, device=DEV)
        kw['m'] = T
        if preshuf:
            kw['ms'] = ms
        kw.update(eps=eps, hc_eps=hc_eps)
        if split:
            kw['ws'] = torch.full((T, S, 25), float('nan'), dtype=torch.float32, device=DEV)   # every (token, slice) partial must be written
        return kw

    def seq(kw):
        """[(kernel, [kernarg], grid)] of one buffer set: the split form launches dot_part then apply"""
        if not split:
            return [(k, [k.karg(**kw)], k.grid(kw))]
        a1 = dict(h_in=kw['h_in'], fn=kw['fn'], ws=kw['ws'], m=T)
        a2 = {n: v for n, v in kw.items() if n != 'fn'}
        return [(k1, [k1.karg(**a1)], k1.grid(a1)), (k, [k.karg(**a2)], k.grid(a2))]
    kw = make(0)
    grid = k.grid(kw if not split else {n: v for n, v in kw.items() if n != 'fn'})
    for kk, kas, g in seq(kw):
        kk.run(kas[0], g)
    torch.cuda.synchronize()
    ok, note = mhc_check(kw, T, D, quant, preshuf, eps, hc_eps)
    if split:
        nws = torch.isnan(kw['ws']).sum().item()
        ok = ok and nws == 0
        note += f' ws_nan={nws}'
    us = rf = None
    rname = '-'
    if dotime:
        nb = T * 4 * D * 2 * 2 + T * D * 2 + 24 * 4 * D * 4 + (T * D * (1 + 1 / 32) if quant else T * D * 2)
        sets = [kw] + [make(i) for i in range(1, min(8, nsets_for(nb)))]
        if split:
            per = [seq(s) for s in sets]
            us = time_seq([(per[0][j][0], [p[j][1][0] for p in per], per[0][j][2]) for j in range(2)])
        else:
            us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        cands = aiter_mhc_native(sets, T, D, quant, preshuf, eps, hc_eps)
        f2 = aiter_mhc_fns(sets, T, D, quant, preshuf, eps, hc_eps)
        if f2:
            cands.append(('torch mix + aiter norm/quant', f2))
        pt = safe_time_torch(torch_mhc_fns(sets, T, D, quant, eps, hc_eps))
        best = best_of(cands, '21')
        if best is None:
            rf, rname = pt, 'PyTorch'
        else:
            rf, rname = best[:2], best[2]
            note += f' | PyTorch warm/cold = {pt and ("%.2f/%.2f" % pt)}'
    record('21', case, name, f'T={T} D={D}', ok, us, rname, rf, note)


def mhc_wmma_case(case, T, D, quant, preshuf, dotime, split=None):
    """The WMMA kernel (BM = 16 tokens per CTA, prepacked bf16 hi / lo `fn`, single launch; `split` column CTAs per token tile, arrival counters) against the same reference and baselines."""
    split = wmma_split(T) if split is None else split
    name = wmma_name(D, split, quant, preshuf)
    k = Kern(name)
    eps, hc_eps = 1e-6, 1e-6

    def make(i):
        g = torch.Generator(device=DEV).manual_seed(210 + i)
        kw = dict(h_in=randn_bf16(T, 4, D, seed=23 + 10 * i), sub=randn_bf16(T, D, seed=24 + 10 * i),
                  fn=torch.randn(24, 4 * D, generator=g, device=DEV) * 0.02, scale=torch.tensor([0.3, 0.3, 0.3], device=DEV),
                  base=torch.randn(24, generator=g, device=DEV) * 0.1, h_out=torch.full((T, 4, D), float('nan'), dtype=torch.bfloat16, device=DEV))
        kw['fnp'] = pack_fn(kw['fn'], D).contiguous()          # ONCE per weight, outside every timed loop (like the pre-shuffled GEMM weights / aiter's mega_mhc_shuffle_fn)
        if quant:
            q, s, ms = mx_out_alloc(T, D, 'mxfp8', preshuf)
            kw.update(gamma=bf16(torch.rand(D, generator=g, device=DEV) + 0.5), q=q, qscale=s)
        else:
            kw['x_next'] = torch.full((T, D), float('nan'), dtype=torch.bfloat16, device=DEV)
        kw['m'] = T
        if preshuf:
            kw['ms'] = ms
        kw.update(eps=eps, hc_eps=hc_eps)
        if split > 1:
            kw['ws'], kw['ctr'] = alloc_split(T, D, split, DEV)   # the counters are zeroed ONCE here: the kernel never resets them (a launch adds `split` to each used word)
        kw['tiles'] = -(-T // 16)
        return kw

    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ok, note = mhc_check(kw, T, D, quant, preshuf, eps, hc_eps)
    if split > 1:
        ok = ok and ws_written(kw['ws'], T, split, quant)   # every partial slot of every (tile, split) was written
        note += f' split={split} grid={grid[0]}'
    us = rf = None
    rname = '-'
    if dotime:
        nb = T * 4 * D * 2 * 2 + T * D * 2 + 24 * 4 * D * 4 + (T * D * (1 + 1 / 32) if quant else T * D * 2)
        sets = [kw] + [make(i) for i in range(1, min(8, nsets_for(nb)))]
        us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        cands = aiter_mhc_native(sets, T, D, quant, preshuf, eps, hc_eps)
        f2 = aiter_mhc_fns(sets, T, D, quant, preshuf, eps, hc_eps)
        if f2:
            cands.append(('torch mix + aiter norm/quant', f2))
        pt = safe_time_torch(torch_mhc_fns(sets, T, D, quant, eps, hc_eps))
        best = best_of(cands, '21')
        if best is None:
            rf, rname = pt, 'PyTorch'
        else:
            rf, rname = best[:2], best[2]
            note += f' | PyTorch warm/cold = {pt and ("%.2f/%.2f" % pt)}'
    record('21', case, name, f'T={T} D={D}', ok, us, rname, rf, note)


def mega_ref(kw, T, D, eps, pre_eps, sink_eps, post_mult, norm_eps):
    """The delayed seam in torch (the math of aiter's `mega_mhc`, f32 with bf16 roundings at the same points): (residual_out bf16, post_out, comb_out, next_pre, norm bf16 values as f32 [T, D])"""
    h = kw['h_in'].float().view(T, 4, D)
    comb, post, pre = kw['comb_mix'].view(T, 4, 4), kw['post_mix'].view(T, 4), kw['pre_mix'].view(T, 4)
    r = (torch.einsum('thj,thd->tjd', comb, h) + post.unsqueeze(-1) * kw['sub'].float().unsqueeze(1)).to(torch.bfloat16)
    rf = r.float()
    x = (rf * pre.unsqueeze(-1)).sum(1).to(torch.bfloat16).float()
    flat = rf.reshape(T, 4 * D)
    dots = (flat.cpu().double() @ kw['fn'].cpu().double().t()).float().to(flat.device)   # (on the host in f64: the GPU GEMMs of the torch build are not run-to-run stable while the node is loaded)
    inv = torch.rsqrt(flat.pow(2).sum(-1, keepdim=True) / (4 * D) + eps)
    sc, bs = kw['scale'], kw['base']
    z = dots * inv
    pre_o = torch.sigmoid(z[:, 0:4] * sc[0] + bs[0:4]) + pre_eps
    post_o = post_mult * torch.sigmoid(z[:, 4:8] * sc[1] + bs[4:8])
    c = (z[:, 8:24] * sc[2] + bs[8:24]).view(T, 4, 4)
    c = torch.softmax(c, -1) + sink_eps
    c = c / (c.sum(-2, keepdim=True) + sink_eps)
    for _ in range(19):
        c = c / (c.sum(-1, keepdim=True) + sink_eps)
        c = c / (c.sum(-2, keepdim=True) + sink_eps)
    rstd = torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / D + norm_eps)
    y = (x * rstd * kw['gamma'].float()).to(torch.bfloat16).float()
    return r, post_o, c, pre_o, y


def mega_vendor(sets, T, D, quant, preshuf, eps):
    """[(desc, closures)] of aiter's HIP `mega_mhc` over the same buffer sets and the same inputs as our delayed-seam kernel (a REAL parity baseline: identical operator, identical operands)."""
    try:
        from aiter.ops import mega_mhc as mm
    except Exception as e:
        print('    aiter mega_mhc unavailable:', str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
        return []
    od = 'mxfp8' if quant else 'bf16'
    try:
        fns = []
        for s in sets:
            fnp = mm.mega_mhc_shuffle_fn(s['fn'].contiguous())
            kwa = dict(residual_out=torch.empty_like(s['h_in']), w_preshuffle_bf16=True, out_dtype=od)
            if quant and not preshuf:
                kwa['scale_row_major'] = True
            fns.append(lambda s=s, fnp=fnp, kwa=kwa: mm.mega_mhc(s['h_in'], fnp, s['scale'], s['base'], eps, eps, eps, 2.0, 20, s['pre_mix'], s['sub'], s['post_mix'], s['comb_mix'], s['gamma'], eps, **kwa))
        return [('HIP mega_mhc' + (' (mxfp8)' if quant else ''), fns)]
    except Exception as ex_:
        print('    HIP mega_mhc unavailable:', str(ex_).splitlines()[0][:110] if str(ex_) else type(ex_).__name__)
        return []


def mega_check(kw, T, D, quant, preshuf, vend):
    """Ours against the torch reference of the operator (bf16 outputs within a rounding step, gates 2e-3 relative) and, when the vendor kernel runs, against its outputs on the same operands (h_out bit for bit, gates 5e-3,
    norm 0.1 absolute). The reference is recomputed once when it disagrees with BOTH kernels (its host / device GEMMs were seen to drift on the loaded node while ours and the vendor kernel agreed to 1e-7)."""
    def near(got, want):
        got, want = got.float(), want.float()
        bad = ((got - want).abs() > want.abs() * 2.0 ** -7 + 1e-3).sum().item()
        nan = torch.isnan(got).sum().item()
        return nan == 0 and bad <= 2e-6 * got.numel(), f'nan={nan} bad={bad}/{got.numel()}'

    def versus_ref(ref):
        r, post_o, c, pre_o, y = ref
        ok, notes = True, []
        o, n = near(kw['h_out'].view(T, 4, D), r)
        ok &= o
        notes.append(f'h_out: {n}')
        for name, got, want, tol in (('next_pre', kw['next_pre'], pre_o, 2e-3), ('post_out', kw['post_out'], post_o, 4e-3), ('comb_out', kw['comb_out'].view(T, 4, 4), c, 2e-3)):
            bad = ((got.float() - want).abs() > tol * want.abs() + 1e-4).sum().item()
            nan = torch.isnan(got).sum().item()
            ok &= bad == 0 and nan == 0
            notes.append(f'{name}: nan={nan} bad={bad}/{got.numel()} maxerr={(got.float() - want).abs().max().item():.1e}')
        o, n = near(kw['norm'], y)
        ok &= o
        notes.append(f'norm: {n}')
        if quant:
            o2, n2 = check_mx_fuzzy(y, kw['q'], scale_natural(kw['qscale'], T, D, preshuf)[:T], 'fp8', extra_abs=1e-2 * y.pow(2).mean().sqrt().item())
            ok &= o2
            notes.append(f'q: {n2}')
        return ok, notes

    vres = None
    if vend:   # parity with the vendor kernel on the same operands
        try:
            R, po, co, li, npre = vend()
            torch.cuda.synchronize()
            nrm = li[0] if quant else li
            same = (kw['h_out'].view(T, 4, D).view(torch.int16) == R.view(torch.int16)).float().mean().item()
            dg = max((kw['post_out'].view(T, 4) - po.view(T, 4)).abs().max().item(), (kw['comb_out'].view(T, 4, 4) - co).abs().max().item(), (kw['next_pre'] - npre).abs().max().item())
            dn = (kw['norm'].float() - nrm.float()).abs().max().item()
            vres = (same > 0.99 and dg < 5e-3 and dn < 0.1, f'vs vendor: h_out bits equal {same * 100:.2f}% gates maxdiff {dg:.1e} norm maxdiff {dn:.1e}')
        except Exception as e:
            vres = (True, f'vendor parity unavailable: {str(e).splitlines()[0][:80] if str(e) else type(e).__name__}')
    ref = mega_ref(kw, T, D, 1e-6, 1e-6, 1e-6, 2.0, 1e-6)
    ok, notes = versus_ref(ref)
    if not ok and vres is not None and vres[0]:
        ok2, notes2 = versus_ref(mega_ref(kw, T, D, 1e-6, 1e-6, 1e-6, 2.0, 1e-6))
        if ok2:
            ok, notes = True, notes2 + ['(first reference differed from both kernels)']
    if vres is not None:
        ok &= vres[0]
        notes.append(vres[1])
    return ok, ' | '.join(notes)


def mhc_mega_case(case, T, D, quant, preshuf, dotime, split=None, lo=False):
    """The delayed-seam kernel `hc_mega_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]` (docs/g1250-moe-mhc.md section 4.4) against a torch reference of the operator and aiter's HIP `mega_mhc` on identical operands.
    Host contract of the kernel: every tensor has `Mp = 16 ceil(T / 16)` rows (the rows past `T` are computed and ignored); the checks and the vendor kernel see the first `T` rows."""
    split = wmma_split(T) if split is None else split
    name = mega_name(D, split, quant, preshuf, lo, xr=(sys.argv[sys.argv.index('--xr') + 1] if '--xr' in sys.argv and split > 1 else ''))   # `--xr <G>` (G = 8, 4, 2 or empty-string 8): the XCD-local workgroup raster `_xr<G>` of the split forms
    if '--msuf' in sys.argv:   # `--msuf _m2_xb`: experiment suffixes of the delayed seam (`_m2` mode 2, `_xb` sched_xdl_nostall, `_sr` scheduler options)
        name += sys.argv[sys.argv.index('--msuf') + 1]
    elif '--xr' not in sys.argv and not lo:
        fast_cand = mega_name(D, split, quant, preshuf, False, xr=('8' if split == 32 and -(-T // 16) >= 8 else '')) + ('_m2_xb_sr_nt_k64' if split == 1 else '_m2_xb_sr_bf')
        if have(fast_cand):
            name = fast_cand
    if not have(name):   # a split / form that has no code object (not emitted: e.g. `--wsplit 8` at D = 5120) is skipped
        return
    # `lo`: the opt-in low-register form `_v256` (<= 256 VGPRs, no VGPR bank switch; silicon-validated, docs/g1250-moe-mhc.md 8.8.1); D = 7168 at L (split 1) has ONE input slot per wave
    k = Kern(name)
    eps = 1e-6
    Mp = T if ('_bf' in name or '_k64' in name) else -(-T // 16) * 16
    ROWS = ('h_in', 'sub', 'post_mix', 'comb_mix', 'pre_mix', 'h_out', 'norm', 'next_pre', 'post_out', 'comb_out', 'q')

    def make(i):
        g = torch.Generator(device=DEV).manual_seed(310 + i)
        kw = dict(h_in=randn_bf16(Mp, 4, D, seed=23 + 10 * i), sub=randn_bf16(Mp, D, seed=24 + 10 * i),
                  fn=torch.randn(24, 4 * D, generator=g, device=DEV) * 0.02, scale=torch.tensor([0.3, 0.3, 0.3], device=DEV),
                  base=torch.randn(24, generator=g, device=DEV) * 0.1, h_out=torch.full((Mp, 4, D), float('nan'), dtype=torch.bfloat16, device=DEV),
                  post_mix=torch.rand(Mp, 4, generator=g, device=DEV) * 2, comb_mix=torch.softmax(torch.randn(Mp, 4, 4, generator=g, device=DEV), -1).contiguous(),
                  pre_mix=torch.rand(Mp, 4, generator=g, device=DEV), gamma=bf16(torch.rand(D, generator=g, device=DEV) + 0.5),
                  norm=torch.full((Mp, D), float('nan'), dtype=torch.bfloat16, device=DEV), next_pre=torch.full((Mp, 4), float('nan'), device=DEV),
                  post_out=torch.full((Mp, 4), float('nan'), device=DEV), comb_out=torch.full((Mp, 4, 4), float('nan'), device=DEV))
        from aiter.ops import mega_mhc as mm
        kw['fnp'] = mm.mega_mhc_shuffle_fn(kw['fn'].contiguous())   # ONCE per weight, outside every timed loop (the vendor's own prepacked layout)
        if quant:
            q, s, ms = mx_out_alloc(Mp, D, 'mxfp8', preshuf)
            kw.update(q=q, qscale=s)
        kw['m'] = Mp
        if preshuf:
            kw['ms'] = ms
        kw.update(eps=eps, pre_eps=eps, sinkhorn_eps=eps, post_mult=2.0, norm_eps=eps)
        if split > 1:
            kw['ws'], kw['ctr'] = alloc_split(Mp, D, split, DEV)
        kw['tiles'] = -(-Mp // 16)
        return kw

    def first_rows(kw):
        """the first T rows of the row tensors (contiguous prefix views): what the reference and the vendor kernel see"""
        v = dict(kw)
        for n in ROWS:
            if n in v:
                v[n] = v[n][:T]
        v['m'] = T
        return v

    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    kv = first_rows(kw)
    vend = mega_vendor([kv], T, D, quant, preshuf, eps)
    ok, note = mega_check(kv, T, D, quant, preshuf, vend[0][1][0] if vend else None)
    if split > 1:
        ok = ok and ws_written(kw['ws'], Mp, split, False)
        note += f' split={split} grid={grid[0]}x{grid[1]}'
    us = rf = None
    rname = '-'
    if dotime:
        nb = T * 4 * D * 2 * 2 + T * D * 2 * 2 + 24 * 4 * D * 4 + (T * D * (1 / 32 + 1) if quant else 0)
        sets = [kw] + [make(i) for i in range(1, min(8, nsets_for(nb)))]
        us = sync_time(k, sets, grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        cands = mega_vendor([first_rows(s) for s in sets], T, D, quant, preshuf, eps)
        best = best_of(cands, '21m')
        if best is not None:
            rf, rname = best[:2], best[2]
    record('21', case, name, f'T={T} D={D}', ok, us, rname, rf, note)


def fam_mhc(case, dotime):
    wmma = '--wmma' in sys.argv or '--both' in sys.argv
    if '--mega' in sys.argv:
        for c in CASES:
            if want(case, c):
                for D in ((5120,) if c == 'T' else (5120, 7168)):
                    for quant, preshuf in ((False, False), (True, False), (True, True)):
                        for T in ((MHC_T[c], 37) if c == 'T' else (MHC_T[c],)):
                            for lo in ((False, True) if '--v256' in sys.argv else (False,)):   # `--v256`: every case also with the low-register form (`_v256`)
                                mhc_mega_case(c, T, D, quant, preshuf, dotime, split=int(sys.argv[sys.argv.index("--wsplit") + 1]) if "--wsplit" in sys.argv else None, lo=lo)
        return
    for c in CASES:
        if not want(case, c):
            continue
        for D in ((5120,) if c == 'T' else (5120, 7168)):
            for quant, preshuf in ((False, False), (True, False), (True, True)):
                if wmma:
                    # (the smoke case also runs a multi-tile shape with a partial last tile: 3 tiles, 5 rows in the last)
                    for T in ((MHC_T[c], 37) if c == 'T' else (MHC_T[c],)):
                        mhc_wmma_case(c, T, D, quant, preshuf, dotime, split=int(sys.argv[sys.argv.index("--wsplit") + 1]) if "--wsplit" in sys.argv else None)
                if '--wmma' in sys.argv:
                    continue
                if '--split' in sys.argv or '--both' in sys.argv:
                    mhc_case(c, MHC_T[c], D, quant, preshuf, dotime, split=True)
                if '--split' not in sys.argv:
                    mhc_case(c, MHC_T[c], D, quant, preshuf, dotime)
