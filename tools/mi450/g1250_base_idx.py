"""Vendor baselines (FlyDSL / aiter ASM / torch) for tools/mi450/g1250_fam_indexer.py (#11 paged MQA logits, #12 top-K, #13 rotate + MX quantization).

Same protocol as g1250_base_mla.py: CUDA-graph replay of back-to-back calls rotating through the buffer sets, the fastest candidate that passes the numerical check (when the vendor ABI allows the
same operands) is reported; a candidate that raises is printed once and skipped.
"""
import sys
from g1250_bench import *
from g1250_base_mla import pick

import os
AITER_TESTS = os.environ.get('AITER_OP_TESTS', '')   # the vendor library's op_tests directory (its test modules provide the KV-cache packing helpers of the FlyDSL baselines)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #11
# ----------------------------------------------------------------------------------------------------------------------------------------------
def mqa_baseline(dt, d, pt, ctxs, T, H, ctx, scale, stride, ref, inr, sets):
    """FlyDSL JIT-compiles on first use (minutes): never inside the GPU lock. Opt-in with G1250_FLY=1, after a warm-up outside the lock has filled the FlyDSL cache."""
    if os.environ.get('G1250_FLY') != '1':
        print('    (FlyDSL baseline skipped: set G1250_FLY=1 after warming its JIT cache outside the GPU lock)')
        return None
    if dt == 'fp8':
        return mqa_fp8_flydsl(d, pt, ctxs, T, H, ctx, scale, stride, ref, inr, sets)
    return mqa_fp4_flydsl(T, H, ctx, scale, sets)


def mqa_fp8_flydsl(d, pt, ctxs, T, H, ctx, scale, stride, ref, inr, sets):
    """FlyDSL `fp8_paged_mqa_logits` (gfx1250, preshuffled 64-key pages, one query per sequence) on OUR operands: the per-key f32 scale and the `scale` factor are folded into the vendor's layout
    ([P, 64, 1, 132] = 64 x 128 data bytes + 64 f32 scales; relu(dot * ks * scale) = scale * relu(dot * ks) for scale > 0, folded into the head weights)."""
    from aiter.ops.flydsl import flydsl_fp8_paged_mqa_logits
    if AITER_TESTS and AITER_TESTS not in sys.path:
        sys.path.insert(0, AITER_TESTS)
    import test_flydsl_fp8_paged_mqa_logits as tv
    P = d['k_cache'].shape[0]
    outs = [torch.full((T, stride), float('-inf'), device=DEV) for _ in sets]
    cands = [(f'FlyDSL fp8_paged_mqa_logits SplitKV={sk}', None, sk) for sk in (None, 8)]
    res = []
    for desc, _, sk in cands:
        fs = []
        last = []
        for s, o in zip(sets, outs):
            data = s['k_cache'].view(torch.uint8).reshape(P, 64 * 128)
            sc = s['k_scale'].contiguous().view(torch.uint8).reshape(P, 64 * 4)
            kvk = tv.preshuffle_kv_data(torch.cat([data, sc], 1).reshape(P, 64, 1, 132), 128)
            q = s['q'][:T].reshape(T, 1, H, 128)
            w = (s['head_w'][:T] * scale).contiguous()
            out = o
            cl, bt = s['ctx_lens'][:T].contiguous(), s['page_table'][:T].contiguous()
            fs.append(lambda q=q, kvk=kvk, w=w, out=out, cl=cl, bt=bt, sk=sk: flydsl_fp8_paged_mqa_logits(q, kvk, w, out, cl, bt, stride, Preshuffle=True, KVBlockSize=64, SplitKV=sk))
            last.append(out)

        def get(out=last[0]):
            return out
        res.append((desc, fs, get))

    def check(out):
        got = out[:T]
        gi = torch.where(torch.isinf(got), torch.zeros_like(got), got)
        rowmax = ref.masked_fill(~inr, 0).abs().amax(-1, keepdim=True)
        bad = (((gi - ref).abs() > 2e-3 * rowmax + 1e-3 * ref.abs()) & inr).sum().item()
        return True if bad == 0 else f'{bad} elements out of tolerance'
    return pick(res, 'mqa-fp8', check)


def mqa_fp4_flydsl(T, H, ctx, scale, sets):
    """FlyDSL `pa_mqa_logits_fp4` (decode, preshuffled page layout of its own test; timing at the identical shape on the vendor's own FP4 data, numerics not compared: the kernel's page /
    scale layout differs from ours). It is an MFMA kernel (`mfma.scale.f32.16x16x128.f8f6f4`, gfx950): on gfx1250 LLVM aborts the whole process while selecting it (not catchable), so it is skipped there."""
    if 'gfx1250' in torch.cuda.get_device_properties(0).gcnArchName:
        print('    FlyDSL pa_mqa_logits_fp4: MFMA (gfx950) kernel, cannot be compiled for gfx1250 (LLVM: cannot select llvm.amdgcn.mfma.scale); no vendor MXFP4 logits kernel runs on this arch')
        return None
    if AITER_TESTS and AITER_TESTS not in sys.path:
        sys.path.insert(0, AITER_TESTS)
    import test_flydsl_pa_mqa_logits_fp4 as tf
    from aiter.ops.flydsl import flydsl_pa_mqa_logits_fp4
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4 import compute_varctx_schedule
    bk, kvb = 256, 64
    t_max = -(-ctx // bk) * bk
    nblk = t_max // kvb
    B = T
    dev = DEV
    g = torch.Generator(device=dev).manual_seed(3)
    q_bf16 = torch.randn(B, 1, H, 128, generator=g, device=dev, dtype=torch.bfloat16)
    kv_bf16 = torch.randn(B, t_max, 128, generator=g, device=dev, dtype=torch.bfloat16)
    weights = (torch.randn(B, H, generator=g, device=dev) * 0.1).bfloat16()
    q_packed, q_e8 = tf.fp4_quant_e2m1_with_e8m0(q_bf16.reshape(B * H, 128), block_size=32)
    q_packed = q_packed.reshape(B, 1, H, 64)
    q_e8 = q_e8.reshape(B, 1, H, 4)
    m_tiles = H // 16
    qs_pad = ((m_tiles + 3) // 4) * 4
    qe = torch.nn.functional.pad(q_e8.view(torch.uint8).reshape(B, 1, m_tiles, 16, 1, 4).permute(0, 1, 4, 5, 3, 2).contiguous(), (0, qs_pad - m_tiles)).contiguous()
    bt = torch.arange(B * nblk, dtype=torch.int32, device=dev).reshape(B, nblk)
    kv_cache, kv_scale, _, _ = tf.create_paged_preshuffle_kv_fp4(kv_bf16, kvb, B * nblk, bt)
    cl = torch.full((B,), ctx, dtype=torch.int32, device=dev)
    safe, cta_info, total = compute_varctx_schedule(cl, bk, None, t_max, next_n=1)
    out = torch.full((B, t_max), float('-inf'), device=dev)
    fns = []
    nsets = len(sets)
    for i in range(nsets):
        kc, ks_ = (kv_cache, kv_scale) if i == 0 else (kv_cache.clone(), kv_scale.clone())
        fns.append(lambda kc=kc, ks_=ks_: flydsl_pa_mqa_logits_fp4(q_packed, qe, kc, ks_, bt, weights, cl, t_max, weight_scale=1.0, next_n=1, block_k=bk, kv_block_size=kvb, num_warps=4,
                                                                  parallel_unit_num=total, out=out, cta_info=cta_info, total_ctas=total))
    return pick([('FlyDSL pa_mqa_logits_fp4 (decode, vendor layout)', fns, lambda: None)], 'mqa-fp4', None)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #12
# ----------------------------------------------------------------------------------------------------------------------------------------------
def topk_baseline(mode, sets, R, ctx, K, next_n, lens, starts, check_ok):
    """Every native candidate that accepts the operands, the fastest numerically valid one is the reference: `aiter.top_k_per_row_{decode,prefill}` (the library's own dispatch: HIP one-block /
    multi-block, sampled, FlyDSL one-block), the FlyDSL kernels called directly (`flydsl_top_k_per_row_decode`, `flydsl_radix_topk_one_block`; JIT: warm them outside the lock with --warm-jit)
    and `torch.topk` (plain rows only)."""
    import aiter
    cands = []
    fly = None
    try:
        from aiter.ops.flydsl.topk.topk_per_row import flydsl_top_k_per_row_decode, flydsl_radix_topk_one_block
        fly = (flydsl_top_k_per_row_decode, flydsl_radix_topk_one_block)
    except Exception as e:
        print('    FlyDSL top-K unavailable:', str(e)[:100])
    for variant in ('aiter', 'fly_dec', 'fly_ob', 'torch'):
        if variant == 'torch' and mode != 'plain':
            continue
        if variant.startswith('fly') and (fly is None or (variant == 'fly_dec' and mode != 'decode')):
            continue
        fns, last = [], []
        for s in sets:
            lg = s['logits']
            idx = torch.full((R, K), -1, dtype=torch.int32, device=DEV)
            if variant == 'aiter':
                if mode == 'decode':
                    sl = s['seq_lens']
                    fns.append(lambda lg=lg, idx=idx, sl=sl: aiter.top_k_per_row_decode(lg, next_n, sl, idx, R, lg.stride(0), lg.stride(1), K))
                elif mode == 'prefill':
                    rs, re = s['row_starts'], s['row_ends']
                    fns.append(lambda lg=lg, idx=idx, rs=rs, re=re: aiter.top_k_per_row_prefill(lg, rs, re, idx, None, R, lg.stride(0), lg.stride(1), K))
                else:   # no plain form: the decode kernel on full-length rows
                    sl = torch.full((R,), ctx, dtype=torch.int32, device=DEV)
                    fns.append(lambda lg=lg, idx=idx, sl=sl: aiter.top_k_per_row_decode(lg, 1, sl, idx, R, lg.stride(0), lg.stride(1), K))
            elif variant == 'fly_dec':
                sl = s['seq_lens']
                fns.append(lambda lg=lg, idx=idx, sl=sl: fly[0](lg, next_n, sl, idx, R, lg.stride(0), lg.stride(1), K))
            elif variant == 'fly_ob':
                if mode == 'prefill':
                    rs, re = s['row_starts'], s['row_ends']
                elif mode == 'decode':   # row r of sequence b: the first `seq_len - next_n + j + 1` columns
                    sl = s['seq_lens']
                    rs = None
                    re = torch.tensor(lens, dtype=torch.int32, device=DEV)
                else:
                    rs, re = None, torch.full((R,), ctx, dtype=torch.int32, device=DEV)
                fns.append(lambda lg=lg, idx=idx, rs=rs, re=re: fly[1](lg, rs, re, idx, None, R, lg.stride(0), lg.stride(1), K))
            else:
                fns.append(lambda lg=lg, idx=idx: idx.copy_(torch.topk(lg, K, dim=-1, sorted=False).indices))
            last.append(idx)
        desc = {'aiter': 'aiter top_k_per_row_' + (mode if mode != 'plain' else 'decode'), 'fly_dec': 'FlyDSL top_k_per_row_decode', 'fly_ob': 'FlyDSL radix_topk_one_block', 'torch': 'torch.topk'}[variant]
        cands.append((desc, fns, lambda last=last: last[0]))

    def check(idx):
        return True if check_ok(idx) else 'top-K set differs'
    return pick(cands, 'topk', check)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #13
# ----------------------------------------------------------------------------------------------------------------------------------------------
def rotate_baseline(mx, T, H, rms, invrope, sets, P):
    """aiter's DSv4 `rope_rotate_activation` (GPT-J RoPE + Hadamard + MX quantization, fp4 / fp8) and `rotate_activation` / `inverse_rope_group_quant`: the closest vendor operators (the RoPE
    style, the scale rounding and the scale layout differ, so these are TIMING points at the identical shape, not numerical comparisons). `_rms` variants have no vendor equivalent."""
    import aiter
    if rms:
        return None
    from aiter import dtypes
    cands = []
    g = torch.Generator(device=DEV).manual_seed(2)
    cos = torch.randn(P, 32, generator=g, device=DEV).cos().bfloat16()
    sin = torch.randn(P, 32, generator=g, device=DEV).sin().bfloat16()
    pos64 = torch.randint(0, P, (T,), generator=g, device=DEV)
    fns = []
    for s in sets:
        x = s['x']
        if mx == 'mxfp4':
            y = torch.empty(T, H, 64, dtype=dtypes.fp4x2, device=DEV)
            sc = torch.empty(T, H, 4, dtype=torch.uint8, device=DEV).view(dtypes.fp8_e8m0)
            if invrope:
                fns.append(lambda x=x, y=y, sc=sc: aiter.rope_rotate_activation(y, x, cos, sin, pos64, 64, out_scale=sc, group_size=32, scale_layout='none'))
            else:
                fns.append(lambda x=x, y=y, sc=sc: aiter.rotate_activation(y, x, scale=sc, group_size=32, shuffle_scale=False))
        else:
            y = torch.empty(T, H, 128, dtype=dtypes.fp8, device=DEV)
            sc = torch.empty(T * H, 4, dtype=torch.float32, device=DEV)
            if invrope:
                fns.append(lambda x=x, y=y, sc=sc: aiter.rope_rotate_activation(y.view(T * H, 128), x.view(T * H, 128) if False else x, cos, sin, pos64, 64, out_scale=sc, group_size=32))
            else:
                c1, s0 = torch.ones_like(cos), torch.zeros_like(sin)
                fns.append(lambda x=x, y=y, sc=sc, c1=c1, s0=s0: aiter.rope_rotate_activation(y.view(T * H, 128), x, c1, s0, pos64, 64, out_scale=sc, group_size=32))
    cands.append((f'aiter {"rope_rotate_activation" if (invrope or mx == "mxfp8") else "rotate_activation"} ({"fp4" if mx == "mxfp4" else "fp8"} MX quant)', fns, lambda: None))
    return pick(cands, 'rotate', None)
