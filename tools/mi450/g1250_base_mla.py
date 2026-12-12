"""Vendor baselines (aiter ASM / FlyDSL / torch) for tools/mi450/g1250_fam_mla.py and g1250_fam_indexer.py.

Every candidate is timed with the harness' warm / cold protocol (CUDA-graph replay of back-to-back calls rotating through the buffer sets); the candidate with the lowest cold time that
also passes the numerical check against the same reference as ours is reported. A candidate that raises (unsupported shape / missing library) is printed once and skipped.
"""
from g1250_bench import *


def pick(cands, label, check=None):
    """cands: [(desc, [closures over the buffer sets], getter)]; getter() -> the output of the first closure's last call as a tuple the `check` accepts.
    Returns (warm_us, cold_us, desc) of the fastest valid candidate, or None."""
    best = None
    import time as _t
    for desc, fns, get in cands:
        _t0 = _t.time()
        try:
            fns[0](); torch.cuda.synchronize()
            if check is not None and not WARM:
                msg = check(get())
                if msg is not True:
                    print(f'    [{label}] {desc}: numerics differ from the reference ({msg}); skipped')
                    continue
            cold = time_torch(fns, cold=True)
            warm = time_torch(fns, cold=False)
        except Exception as e:
            print(f'    [{label}] {desc}: {str(e).splitlines()[0][:130] if str(e) else type(e).__name__}')
            continue
        print(f'    [{label}] {desc}: warm {warm:.2f} cold {cold:.2f} us ({_t.time() - _t0:.0f} s to build + time)', flush=True)
        if best is None or cold < best[1]:
            best = (warm, cold, desc)
    return best


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #6 aiter ASM mla_decode_fwd
# ----------------------------------------------------------------------------------------------------------------------------------------------
def pack_kv_shuffled(tok):
    """[P, 64, 576] fp8 -> the shuffled page64 layout of aiter's QH128 / QH64-shuffled kernels (test_mla_decode_pagesize64.py::_pack_kv_shuffled_pages)"""
    pages = tok.shape[0]
    parts = []
    for part, dim in ((tok[..., :512], 512), (tok[..., 512:], 64)):
        parts.append(part.reshape(pages, 4, 16, dim // 16, 16).permute(0, 1, 3, 2, 4).contiguous().reshape(pages, -1))
    return torch.cat(parts, 1).contiguous()


def aiter_dense(dds, B, qh, ctx, scale, qs, ks, check):
    """dds: the dense_make dicts (one per buffer set, same data). Candidates: every split count the vendor wrapper accepts for the shape."""
    import aiter, aiter.mla
    dev = DEV
    npg = dds[0]['npg']
    qo = torch.arange(B + 1, dtype=torch.int32, device=dev)
    qs_t, ks_t = torch.tensor([qs], dtype=torch.float32, device=dev), torch.tensor([ks], dtype=torch.float32, device=dev)
    fp8 = torch.float8_e4m3fn
    res = {}

    def prep(d):
        padded = torch.zeros(B * qh, 768, dtype=fp8, device=dev)
        padded[:, :576] = d['q'].reshape(-1, 576)
        q = torch.as_strided(padded, (B, qh, 576), (qh * 768, 768, 1))
        return q, padded
    cands = []
    if qh == 128:
        splits = [None]
    else:
        splits = [None, 1, 2, 4, 8, 16, 32]
    for S in splits:
        fns = []
        outs = []
        for d in dds:
            q, keep = prep(d)
            out = torch.zeros(B, qh, 512, dtype=torch.bfloat16, device=dev)
            lse_box = []
            if qh == 128:
                kvb = torch.empty_like(d['pool'].view(-1, 64 * 576))
                sh = pack_kv_shuffled(d['tok'])
                kvb[d['ltd'].long()] = sh
                kvb = kvb.view(-1, 1, 64, 576)
                pt = d['ltd'].view(B, npg)
                sl = torch.full((B,), ctx, dtype=torch.int32, device=dev)
                f = (lambda q=q, kvb=kvb, out=out, pt=pt, sl=sl, keep=keep, lb=lse_box: lb.__setitem__(slice(None), [aiter.mla.mla_decode_fwd(q, kvb, out, None, None, None, None, 1, 64, 1, scale, q_scale=qs_t, kv_scale=ks_t, return_lse=True, kv_layout='kv_shuffled', seq_lens=sl, page_table=pt, causal=False)]))
            else:
                kvb = d['pool'].view(-1, 64, 1, 576)
                nks = S
                if nks is None:
                    nks, indptr = aiter.mla.get_meta_param(None, B, B * npg, qh, 1, aiter.dtypes.fp8)
                    nks = int(nks)
                    indptr = torch.arange(B + 1, dtype=torch.int32, device=dev) * nks
                else:
                    indptr = torch.arange(B + 1, dtype=torch.int32, device=dev) * S
                f = (lambda q=q, kvb=kvb, out=out, d=d, nks=nks, indptr=indptr, keep=keep, lb=lse_box: lb.__setitem__(slice(None), [aiter.mla.mla_decode_fwd(q, kvb, out, qo, d['ltp'], d['ltd'], d['ltl'], 1, 64, 1, scale, num_kv_splits=nks, num_kv_splits_indptr=indptr, q_scale=qs_t, kv_scale=ks_t, return_lse=True, kv_layout='token_major', causal=False)]))
            fns.append(f)
            outs.append((out, lse_box))
        desc = f'aiter mla_decode_fwd qh{qh}' + ('' if qh == 128 else f' splits={"auto" if S is None else S}')
        cands.append((desc, fns, (lambda o=outs[0]: (o[0], o[1][0][1] if o[1] else None))))
    return pick(cands, 'mla', check)


def aiter_sparse(dds, B, qh, ktop, two_src, scale, qs, ks, check):
    """aiter has no fp8 top-k-gather decode with this ABI that runs on gfx1250 (the `mla_v4` sparse code objects take the DSv4 packed e8m0 / sink ABI), so the vendor point is its dense
    ASM `mla_decode_fwd` over the already gathered tokens (kernel only: the gather itself, which our kernels fuse, is not charged): per sequence the valid top-k rows (+ the window rows)
    packed into whole pages."""
    gd = []
    for d in dds:
        rows = []
        n = []
        for b in range(B):
            idx = d['topk'][b].long()
            r = d['pool'][idx[idx >= 0]]
            if d['swa_len']:
                r = torch.cat([r, d['swa'][b * d['swa_cap']:b * d['swa_cap'] + d['swa_len']]])
            n.append(r.shape[0])
            pad = (-r.shape[0]) % 64
            rows.append(torch.cat([r, torch.zeros(pad, 576, dtype=r.dtype, device=r.device)]) if pad else r)
        npg = [(-(-x // 64)) for x in n]
        flat = torch.cat(rows)
        P = flat.shape[0] // 64
        tok = flat.view(P, 64, 576)
        pool = torch.cat([tok[:, :, :512].reshape(P, -1), tok[:, :, 512:].reshape(P, -1)], 1).contiguous()
        ltp = torch.tensor([0] + list(__import__('itertools').accumulate(npg)), dtype=torch.int32, device=DEV)
        ltl = torch.tensor([x - 64 * (p - 1) for x, p in zip(n, npg)], dtype=torch.int32, device=DEV)
        gd.append(dict(q=d['q'], tok=tok, pool=pool, ltd=torch.arange(P, dtype=torch.int32, device=DEV), ltp=ltp, ltl=ltl, npg=max(npg), P=P))
    return aiter_dense(gd, B, qh, 0, scale, qs, ks, check)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #8 prefill: aiter FMHA (bf16 hd192x128 asm / fp8 pertensor hd192x128 asm) and torch SDPA
# ----------------------------------------------------------------------------------------------------------------------------------------------
def prefill_baseline(sets, B, S, H, fp8, causal, topk, scale, check):
    """`sets`: the kernarg dicts of our buffer sets (Q, K, V, ...). There is no vendor block-sparse prefill with our ABI: the `_sparse` rows are compared with the vendor's DENSE kernel
    at the same S (numerics unchecked, a lower bound on what a vendor stack needs), the dense rows are numerically checked against the same reference as ours."""
    import aiter
    import torch.nn.functional as F
    cu = torch.arange(B + 1, dtype=torch.int32, device=DEV) * S
    chk = None if topk else check
    cands = []
    qs, ks, vs = QS_ if False else 1.5, 0.75, 0.5
    if fp8:
        for nm, fn in (('aiter fp8 pertensor hd192x128 asm', None),):
            fns, last = [], []
            for s in sets:
                qd = torch.full((B, H), qs, dtype=torch.float32, device=DEV)
                kd = torch.full((B, H), ks, dtype=torch.float32, device=DEV)
                vd = torch.full((B, H), vs, dtype=torch.float32, device=DEV)
                q, k, v = s['Q'].reshape(B * S, H, 192), s['K'].reshape(B * S, H, 192), s['V'].reshape(B * S, H, 128)
                box = []
                fns.append(lambda q=q, k=k, v=v, qd=qd, kd=kd, vd=vd, box=box: box.__setitem__(slice(None), [aiter.flash_attn_varlen_fp8_pertensor_func(q, k, v, qd, kd, vd, cu, cu, S, S, causal=causal, softmax_scale=scale)]))
                last.append(box)
            cands.append((nm, fns, lambda last=last: (lambda o: (o[0] if isinstance(o, tuple) else o).reshape(B, S, H, 128))(last[0][0])))
    # bf16 (a8w8: the dequantized operands)
    bset = []
    for s in sets:
        if fp8:
            q, k, v = ((s['Q'].float() * qs).bfloat16(), (s['K'].float() * ks).bfloat16(), (s['V'].float() * vs).bfloat16())
        else:
            q, k, v = s['Q'], s['K'], s['V']
        bset.append((q, k, v))
    fns, last = [], []
    for q, k, v in bset:
        box = []
        fns.append(lambda q=q, k=k, v=v, box=box: box.__setitem__(slice(None), [aiter.flash_attn_func(q, k, v, softmax_scale=scale, causal=causal)]))
        last.append(box)
    cands.append(('aiter fmha bf16 hd192x128 asm' + (' (dequantized operands)' if fp8 else ''), fns, lambda last=last: (lambda o: (o[0] if isinstance(o, tuple) else o))(last[0][0])))
    if not fp8 or True:
        fns, last = [], []
        for q, k, v in bset:
            qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            box = []
            fns.append(lambda qt=qt, kt=kt, vt=vt, box=box: box.__setitem__(slice(None), [F.scaled_dot_product_attention(qt, kt, vt, scale=scale, is_causal=causal)]))
            last.append(box)
        cands.append(('torch SDPA bf16', fns, lambda last=last: last[0][0].transpose(1, 2)))
    best = pick(cands, 'prefill', chk)
    if best and topk:
        best = (best[0], best[1], best[2] + ' [dense, no block sparsity]')
    return best


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #9 compressed KV: torch mean + aiter rmsnorm (+ aiter triton MXFP8 quant)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def compress_baseline(sets, R, T, fp8, eps):
    """The vendor composite: mean pool (torch) -> aiter `rms_norm` (bf16) or aiter's fused triton RMSNorm + MXFP8 quantizer. (FlyDSL `fused_compress_attn` is the learned-gating compressor,
    a different operator: not the same computation.)"""
    import aiter
    cands = []
    fns = []
    for s in sets:
        x, g = s['x'], s['gamma']
        if fp8:
            from aiter.ops.triton.quant.fused_mxfp8_quant import fused_rms_mxfp8_quant
            fns.append(lambda x=x, g=g: fused_rms_mxfp8_quant(x.view(T, R, 512).float().mean(1).bfloat16(), g, eps))
        else:
            fns.append(lambda x=x, g=g: aiter.rms_norm(x.view(T, R, 512).float().mean(1).bfloat16(), g, eps))
    cands.append(('torch mean + aiter ' + ('fused_rms_mxfp8_quant' if fp8 else 'rms_norm'), fns, None))
    fns = []
    for s in sets:
        x, g = s['x'], s['gamma']
        def f(x=x, g=g):
            m = x.view(T, R, 512).float().mean(1).bfloat16().float()
            return (m * torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + eps) * g.float()).bfloat16()
        fns.append(f)
    if not fp8:
        cands.append(('torch eager composite', fns, None))
    return pick(cands, 'compress', None)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #10 split reduce: aiter `mla_reduce_v1` (the HIP kernel of csrc/kernels/mla/reduce.cu; the FlyDSL port is H = 16 only and opt-in)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def aiter_reduce(sets, B, H, S, ref, check):
    """`sets`: the kernarg dicts of our buffer sets (OP [B, S, H, 512] f32, LP [B, S, H] f32); the vendor reduces the same partials (rows b * S + s, one reduce tile per sequence) into bf16 O + f32 LSE.
    `ref`: our reference (O, LSE); `check(O)` -> True | message. Native-vs-native: the vendor kernel alone, both its metadata and its output buffers preallocated."""
    import aiter
    dev = DEV
    indptr = torch.arange(B + 1, dtype=torch.int32, device=dev) * S
    fmap = torch.stack([torch.arange(B, dtype=torch.int32, device=dev), torch.arange(1, B + 1, dtype=torch.int32, device=dev)], 1).contiguous()
    pmap = torch.arange(B * S, dtype=torch.int32, device=dev)
    fns, outs = [], []
    for kw in sets:
        po = kw['OP'].reshape(B * S, H, 512)
        pl = kw['LP'].reshape(B * S, H)
        o = torch.empty(B, H, 512, dtype=torch.bfloat16, device=dev)
        l = torch.empty(B, H, dtype=torch.float32, device=dev)
        fns.append(lambda po=po, pl=pl, o=o, l=l: aiter.mla_reduce_v1(po, pl, indptr, fmap, pmap, 1, S, o, l))
        outs.append((o, l))
    return pick([(f'aiter mla_reduce_v1 (HIP, num_kv_splits={S})', fns, lambda: (outs[0][0], outs[0][1]))], 'reduce', check)


def aiter_v41(sets, a8w4, scale, splits, check):
    """Open-source `aiter.ops.mla_sparse_prefill.mla_sparse_prefill_v41` baseline (`backend='asm'` or `None`/`'opus'` depending on installed aiter release)."""
    from aiter.ops.mla_sparse_prefill import mla_sparse_prefill_v41
    from aiter.utility import dtypes
    cands = []
    for backend in (('asm', 'opus') if a8w4 else ('opus', None)):
        fns, outs = [], []
        for s in sets:
            o = torch.empty_like(s['out'])
            ukv = s['unified_kv'].view(dtypes.fp4x2) if a8w4 else s['unified_kv']
            ukvs = s['unified_kv_scale']
            fns.append(lambda s=s, o=o, ukv=ukv, ukvs=ukvs, bk=backend: mla_sparse_prefill_v41(
                s['q'], s['q_scale'], ukv, ukvs, s['kv_indices_prefix'], s['kv_indptr_prefix'],
                s['kv'], s['kv_scale'], s['kv_indices_extend'], s['kv_indptr_extend'],
                s['attn_sink'], scale, out=o, num_kv_splits=splits, backend=bk,
            ))
            outs.append(o)
        cands.append((f'aiter mla_sparse_prefill_v41 ({backend or "auto"})', fns, lambda outs=outs: outs[0]))
    return pick(cands, 'mla_v41', check)
