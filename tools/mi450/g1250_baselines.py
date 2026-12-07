"""Vendor baselines (aiter ASM / FlyDSL / hipBLASLt) for tools/mi450/g1250_fam_gemm.py. Every baseline is timed with the same warm / cold protocol as ours
(CUDA-graph replay of back-to-back calls rotating through the same buffer sets); the best candidate (lowest cold time) is reported."""
from g1250_bench import *


def mangle(name):
    return f'_ZN5aiter{len(name)}{name}E'


def best_of(cands, label):
    """cands: [(desc, [closures])] -> (warm, cold, desc) of the candidate with the lowest cold time; failures are printed once."""
    best = None
    for desc, fns in cands:
        try:
            fns[0](); torch.cuda.synchronize()
            cold = time_torch(fns, cold=True)
            warm = time_torch(fns, cold=False)
        except Exception as e:
            print(f'    [{label}] {desc}: {str(e).splitlines()[0][:110] if str(e) else type(e).__name__}')
            continue
        if best is None or cold < best[1]:
            best = (warm, cold, desc)
    return best


def views_fp8(kw, M):
    a = kw['a'][:M].view(torch.float8_e4m3fn)
    b = kw['b'].view(torch.float8_e4m3fn)
    return a, b


def e8m0(t):
    return t.view(torch.float8_e8m0fnu) if hasattr(torch, 'float8_e8m0fnu') else t


def vendor_a8w8(sets, M, N, K):
    import aiter
    tiles = ['64x512_4x1', '128x128_4x4', '256x256_4x4', '256x256_4x2']
    cands = []
    mk = lambda **o: [(lambda kw=kw, o=o: aiter.gemm_a8w8_mxfp8(*views_fp8(kw, M), e8m0(kw['sa'][:M]), e8m0(kw['sb']), dtype=torch.bfloat16, a_preshuffle=False, **o)) for kw, _, _ in sets]
    cands.append(('aiter default', mk()))
    for t in tiles:
        for sk in (1, 2, 4, 8):
            cands.append((f'aiter {t} splitk={sk}', mk(kernelName=mangle(f'f8gemm_bf16_mxfp8fp8_BpreShuffle_{t}_ps'), splitk=sk)))
    return best_of(cands, 'a8w8')


def vendor_a8w4(sets, M, N, K):
    import aiter
    tiles = ['64x512_4x1', '256x256_4x4']
    mk = lambda **o: [(lambda kw=kw, o=o: aiter.gemm_a8w4_mxfp8(kw['a'][:M].view(torch.float8_e4m3fn), kw['b'], e8m0(kw['sa'][:M]), e8m0(kw['sb']), dtype=torch.bfloat16, a_preshuffle=False, **o)) for kw, _, _ in sets]
    cands = [('aiter default', mk())]
    for t in tiles:
        for sk in (1, 2, 4, 8):
            cands.append((f'aiter {t} splitk={sk}', mk(kernelName=mangle(f'f8gemm_bf16_mxfp8fp4_BpreShuffle_{t}_ps'), splitk=sk)))
    return best_of(cands, 'a8w4')


def vendor_a4w4(sets, M, N, K):
    import aiter
    fp4 = getattr(torch, 'float4_e2m1fn_x2', None)
    mk = lambda **o: [(lambda kw=kw, o=o: aiter.gemm_a4w4(kw['a'][:M].view(fp4), kw['b'].view(fp4), e8m0(kw['sa'][:(M + 31) // 32 * 32]), e8m0(kw['sb']), dtype=torch.bfloat16, bpreshuffle=True, **o)) for kw, _, _ in sets]
    return best_of([('aiter default (bpreshuffle)', mk())], 'a4w4')


def vendor_a16w16(sets, M, N, K):
    fns = [(lambda kw=kw: torch.matmul(kw['a'][:M], kw['b'].t())) for kw, _, _ in sets]
    cands = [('hipBLASLt torch.matmul', fns)]
    try:
        from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16 as fly
        cands.append(('FlyDSL gemm_a16w16 (policy)', [(lambda kw=kw: fly(kw['a'][:M], kw['b'], dtype=torch.bfloat16)) for kw, _, _ in sets]))
    except Exception as e:
        print('    flydsl a16w16 unavailable:', str(e)[:80])
    try:
        from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm as flt
        for bm, bn in ((256, 256), (128, 128)):
            cands.append((f'FlyDSL gemm_a16w16_tdm {bm}x{bn}', [(lambda kw=kw, bm=bm, bn=bn: flt(kw['a'][:M], kw['b'].t(), block_m=bm, block_n=bn, block_k=64, layout='nn')) for kw, _, _ in sets]))
    except Exception as e:
        print('    flydsl a16w16_tdm unavailable:', str(e)[:80])
    return best_of(cands, 'a16w16')


def vendor_bmm_a8w8(sets, B, M, N, K):
    """FlyDSL batched_gemm_a8w8 (gfx1250) on the same shapes (XQ [M, B, K], WQ [B, N, K], Out [M, B, N])."""
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import run_bmm_a8w8_mxfp8_32_gfx1250, run_bmm_a8w8_mxfp8_128_gfx1250
    fp8 = torch.float8_e4m3fn
    cands = []
    for nm, run, wsh in (('mxfp8_32', run_bmm_a8w8_mxfp8_32_gfx1250, (B, N, K // 32)), ('mxfp8_128', run_bmm_a8w8_mxfp8_128_gfx1250, (B, N // 128, K // 128))):
        fns = []
        for kw, _, _ in sets:
            xq = torch.randint(0, 120, (M, B, K), device=DEV, dtype=torch.uint8).view(fp8)
            wq = kw['b'].view(fp8)
            xs = torch.full((M, B, K // (32 if nm == 'mxfp8_32' else 128)), 127, dtype=torch.uint8, device=DEV).view(torch.float8_e8m0fnu)
            ws = torch.full(wsh, 127, dtype=torch.uint8, device=DEV).view(torch.float8_e8m0fnu)
            out = torch.empty(M, B, N, dtype=torch.bfloat16, device=DEV)
            fns.append(lambda run=run, xq=xq, wq=wq, xs=xs, ws=ws, out=out: run(xq, wq, xs, ws, out))
        cands.append((f'FlyDSL batched_gemm_a8w8 {nm}', fns))
    return best_of(cands, 'bmm')


VENDOR = {'a8w8': vendor_a8w8, 'a8w4': vendor_a8w4, 'a4w4': vendor_a4w4, 'a16w16': vendor_a16w16}


def vendor_err(fam, kw, da, db, M):
    """Numerical error of the vendor ASM split-K kernels against the exact f32 reference with OUR tolerance (G1250_VENDOR_ERR=1): the split-K ASM kernels add bf16 tiles into the zeroed output with packed atomics, so
    their error shows what the split-K scheme itself costs (printed, not part of any pass / fail)."""
    import aiter
    from g1250_fam_gemm import check_bf16
    ref = da @ db.t()
    e8 = lambda t: e8m0(t)
    for t in ('256x256_4x2', '64x512_4x1'):
        for sk in (1, 2, 4):
            try:
                if fam == 'a8w8':
                    out = aiter.gemm_a8w8_mxfp8(*views_fp8(kw, M), e8(kw['sa'][:M]), e8(kw['sb']), dtype=torch.bfloat16, a_preshuffle=False, kernelName=mangle(f'f8gemm_bf16_mxfp8fp8_BpreShuffle_{t}_ps'), splitk=sk)
                else:
                    out = aiter.gemm_a8w4_mxfp8(kw['a'][:M].view(torch.float8_e4m3fn), kw['b'], e8(kw['sa'][:M]), e8(kw['sb']), dtype=torch.bfloat16, a_preshuffle=False, kernelName=mangle(f'f8gemm_bf16_mxfp8fp4_BpreShuffle_{t}_ps'), splitk=sk)
                torch.cuda.synchronize()
                ok, note = check_bf16(out[:M], ref)
                print(f'    [vendor-err {fam}] aiter {t} splitk={sk}: {"PASS" if ok else "FAIL"} {note}')
            except Exception as e:
                print(f'    [vendor-err {fam}] aiter {t} splitk={sk}: {str(e).splitlines()[0][:100] if str(e) else type(e).__name__}')
