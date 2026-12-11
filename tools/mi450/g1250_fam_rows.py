"""#18 / #19 / #20 families of tools/mi450/g1250_run.py."""
from g1250_bench import *
from g1250_baselines import best_of


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #18 norm + MX quantization
# ----------------------------------------------------------------------------------------------------------------------------------------------
def mx_out_alloc(M, N, mx, preshuf):
    qn = N if mx in ('fp8', 'mxfp8') else N // 2
    q = torch.full((M, qn), 0xAA, dtype=torch.uint8, device=DEV)
    ms = ceil_to(M, 32)
    s = torch.full((ms if preshuf else M, N // 32), 0xAA, dtype=torch.uint8, device=DEV)
    return q, s, ms


def scale_natural(s, M, N, preshuf):
    if not preshuf:
        return s
    idx = preshuf_index(s.shape[0], N // 32, DEV)
    return s.flatten()[idx.flatten()].view(s.shape[0], N // 32)[:M]


def rows_check_mx(y, q, s, M, N, mx, preshuf, label):
    ok, note = check_mx(y, q, scale_natural(s, M, N, preshuf), mx, label)
    if preshuf:   # rows >= M of the scale tensor must be untouched
        pad = s.view(-1)
        idx = preshuf_index(s.shape[0], N // 32, DEV)
        padrows = (s.flatten()[idx.flatten()].view(s.shape[0], N // 32)[M:] != 0xAA).sum().item()
        if padrows:
            ok = False
            note += f' pad_rows_written={padrows}'
    return ok, note


def aiter_norm_cands(sets, M, N, mx, preshuf, add, eps):
    """[(desc, closures)] of aiter's native norm + MX quant candidates over the buffer sets: the Triton fused kernels and the HIP `rmsnorm_quant` / `add_rmsnorm_quant`
    (group 32, E8M0 scales; the m32k4 scale layout of the HIP op is the gfx1250 pre-shuffled layout). A candidate that cannot be built is skipped (printed once)."""
    cands = []
    try:
        import aiter
        from aiter import dtypes
    except Exception as e:
        print('    aiter unavailable:', str(e)[:100])
        return cands
    # Triton
    try:
        if mx == 'mxfp8':
            if not preshuf:
                from aiter.ops.triton.quant.fused_mxfp8_quant import fused_rms_mxfp8_quant
                cands.append(('Triton fused_rms_mxfp8_quant' + (' (+torch add)' if add else ''), [(lambda s=s: fused_rms_mxfp8_quant(bf16(s['x'].float() + s['res'].float()) if add else s['x'], s['gamma'], eps)) for s in sets]))
        else:
            from aiter.ops.triton.quant.fused_mxfp4_quant import fused_rms_mxfp4_quant
            cands.append(('Triton fused_rms_mxfp4_quant', [(lambda s=s: fused_rms_mxfp4_quant(s['x'], s['gamma'], eps, res1=s['res'] if add else None, shuffle=preshuf, scale_shuffle_padding=preshuf)) for s in sets]))
    except Exception as e:
        print('    Triton norm baseline unavailable:', str(e)[:100])
    # HIP (module_rmsnorm_quant): fp8 out + e8m0 scale [M, N/32]; m32k4 = the pre-shuffled layout ([pad32(M), N/32], pad rows 0x7F)
    try:
        ms = ceil_to(M, 32)
        fns = []
        for s in sets:
            if mx == 'mxfp8':
                out = torch.empty(M, N, dtype=dtypes.fp8, device=DEV)
            else:
                out = torch.empty(M, N // 2, dtype=dtypes.fp4x2, device=DEV)
            sc = torch.empty(ms if preshuf else M, N // 32, dtype=torch.uint8, device=DEV)
            kwx = dict(group_size=32)
            if preshuf and mx == 'mxfp8':
                kwx['scale_layout_m32k4'] = True
            elif preshuf:
                kwx['shuffle_scale'] = True
            if add:
                ro = torch.empty(M, N, dtype=torch.bfloat16, device=DEV)
                fns.append(lambda s=s, out=out, sc=sc, ro=ro, kwx=kwx: aiter.add_rmsnorm_quant(out, s['x'], s['res'], ro, sc, s['gamma'], eps, **kwx))
            else:
                fns.append(lambda s=s, out=out, sc=sc, kwx=kwx: aiter.rmsnorm_quant(out, s['x'], sc, s['gamma'], eps, **kwx))
        cands.append(('HIP ' + ('add_rmsnorm_quant' if add else 'rmsnorm_quant'), fns))
    except Exception as e:
        print('    HIP norm baseline unavailable:', str(e)[:100])
    return cands


def aiter_norm_best(sets, M, N, mx, preshuf, add, eps):
    """(warm, cold, desc) of the fastest native candidate or None"""
    return best_of(aiter_norm_cands(sets, M, N, mx, preshuf, add, eps), '18')


def safe_time_torch(fns):
    if fns is None:
        return None
    try:
        return (time_torch(fns, cold=False), time_torch(fns, cold=True))
    except Exception as e:
        print('    aiter baseline failed:', str(e)[:140])
        return None


def norm_case(case, M, N, mx, preshuf, add, suffix, dotime):
    name = f'{"add_" if add else ""}rmsnorm_quant_{mx}_g1250_{"preshuf_" if preshuf else ""}n{N}{suffix}'
    if not sel(name) or not have(name):
        return
    k = Kern(name)
    eps = 1e-6
    nb = M * N * 2 * (2 if add else 1) + M * N * (1 if mx == 'mxfp8' else 0.5) + M * N // 32 + (M * N * 2 if add else 0)

    def make(i):
        x = randn_bf16(M, N, seed=1 + 10 * i)
        res = randn_bf16(M, N, seed=2 + 10 * i)
        gamma = bf16(torch.rand(N, device=DEV) + 0.5)
        q, s, ms = mx_out_alloc(M, N, mx, preshuf)
        res_out = torch.zeros(M, N, dtype=torch.bfloat16, device=DEV)
        kw = dict(x=x, gamma=gamma, q=q, scale=s, m=M, eps=eps)
        if add:
            kw.update(res=res, res_out=res_out)
        if preshuf:
            kw['ms'] = ms
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    x, res, gamma, q, s = kw['x'], kw.get('res'), kw['gamma'], kw['q'], kw['scale']
    xin = bf16(x.float() + res.float()) if add else x
    xf = xin.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()
    ok, note = rows_check_mx(y, q, s, M, N, mx[2:], preshuf, name)
    if add:
        rok = torch.equal(kw['res_out'], xin)
        ok &= rok
        note += f' res_out_exact={rok}'
    us = ref = None
    if dotime:
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_) for s_ in sets], grid)
        ref = aiter_norm_best(sets, M, N, mx, preshuf, add, eps)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
    record('18', case, name, f'M={M} N={N}', ok, us, ref[2] if ref else 'aiter', ref[:2] if ref else None, note)


def dual_case(case, M, suffix, dotime, Q=1280, KV=512, kbf16=False):
    """Dual RMSNorm + MXFP8 quantization of q [M, Q] and kv [M, KV]. `kbf16`: the aiter `fused_dual_rmsnorm_mxfp8_quant` contract (q -> mxfp8 + e8m0 scales, kv -> bf16, no quantization);
    else both slices are quantized."""
    name = f'dual_rmsnorm_quant_mxfp8{"_kbf16" if kbf16 else ""}_g1250_q{Q}_kv{KV}{suffix}'
    if not sel(name) or not have(name):
        return
    k = Kern(name)
    eps = 1e-6
    nb = M * (Q + KV) * 2 + M * Q * (1 + 1 / 32) + (M * KV * 2 if kbf16 else M * KV * (1 + 1 / 32))

    def make(i):
        kw = dict(x0=randn_bf16(M, Q, seed=3 + 10 * i), x1=randn_bf16(M, KV, seed=4 + 10 * i), g0=bf16(torch.rand(Q, device=DEV) + 0.5), g1=bf16(torch.rand(KV, device=DEV) + 0.5),
                  q0=torch.full((M, Q), 0xAA, dtype=torch.uint8, device=DEV), s0=torch.full((M, Q // 32), 0xAA, dtype=torch.uint8, device=DEV))
        if kbf16:
            kw['k1'] = torch.zeros(M, KV, dtype=torch.bfloat16, device=DEV)
        else:
            kw.update(q1=torch.full((M, KV), 0xAA, dtype=torch.uint8, device=DEV), s1=torch.full((M, KV // 32), 0xAA, dtype=torch.uint8, device=DEV))
        kw.update(m=M, eps=eps)
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ok = True
    notes = []
    for xk, gk, qk, sk, n in (('x0', 'g0', 'q0', 's0', Q), ('x1', 'g1', 'q1', 's1', KV)):
        xf = kw[xk].float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * kw[gk].float()
        if xk == 'x1' and kbf16:
            err = (kw['k1'].float() - y).abs()
            bad = ((err > y.abs() * 0.01 + 1e-3) | torch.isnan(kw['k1'].float())).sum().item()
            o, nt = bad == 0, f'k_bf16 out_of_tol={bad}/{y.numel()}'
        else:
            o, nt = check_mx(y, kw[qk], kw[sk], 'fp8', name)
        ok &= o
        notes.append(nt)
    us = ref = None
    if dotime:
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_) for s_ in sets], grid)
        cands = []
        try:
            from aiter.ops.triton.quant.fused_mxfp8_quant import fused_dual_rmsnorm_mxfp8_quant
            cands.append(('Triton fused_dual_rmsnorm_mxfp8_quant (kv -> bf16)', [(lambda s=s: fused_dual_rmsnorm_mxfp8_quant(s['x0'], s['x1'], s['g0'], s['g1'], eps)) for s in sets]))
        except Exception as e:
            print('    aiter dual baseline unavailable:', str(e)[:100])
        if not kbf16:   # both slices quantized: the native pair of HIP rmsnorm_quant launches is a second candidate
            try:
                import aiter
                from aiter import dtypes
                fs = []
                for s in sets:
                    o0, o1 = torch.empty(M, Q, dtype=dtypes.fp8, device=DEV), torch.empty(M, KV, dtype=dtypes.fp8, device=DEV)
                    c0, c1 = torch.empty(M, Q // 32, dtype=torch.uint8, device=DEV), torch.empty(M, KV // 32, dtype=torch.uint8, device=DEV)
                    fs.append(lambda s=s, o0=o0, o1=o1, c0=c0, c1=c1: (aiter.rmsnorm_quant(o0, s['x0'], c0, s['g0'], eps, group_size=32), aiter.rmsnorm_quant(o1, s['x1'], c1, s['g1'], eps, group_size=32)))
                cands.append(('2 x HIP rmsnorm_quant (q, kv -> mxfp8)', fs))
            except Exception as e:
                print('    HIP dual baseline unavailable:', str(e)[:100])
        ref = best_of(cands, '18')
        notes.append(f'{nb / (us[1] * 1e3):.0f} GB/s cold')
    record('18', case, name, f'M={M} q={Q} kv={KV}', ok, us, ref[2] if ref else 'aiter', ref[:2] if ref else None, ' | '.join(notes))


def fam_norm(case, dotime):
    # S: M = 4, N = 5120 (_w8 vs base); M: M = 128; L: M = 4096, N = 7168 (_nt vs base); --sweep: every width / regime variant, mxfp8 + mxfp4 natural layout
    cfgs = {'S': (4, 5120, ['_w4_pk_one', '_w8', '']), 'M': (128, 5120, ['_w4_pk_one', '_w8', '']), 'L': (4096, 7168, ['_w4_r2_pk_one', '_w2_pk', '_w2', '_nt', ''])}   # the dispatched form first, then the old forms
    sweep = '--sweep' in sys.argv
    if sweep:
        rr = ['_w8_r2', '_w8_r4', '_w8_r8', '_w4_r2', '_w4_r4', '_w4_r8']   # R row slots per CTA
        cfgs = {'S': (4, 5120, ['_lb', '_w2', '_w4', '_w8', '_w16', '_w32', ''] + rr), 'M': (128, 5120, ['_lb', '_w2', '_w4', '_w8', '_w16', '_w32', ''] + rr), 'L': (4096, 7168, ['_lb', '_w2', '_w4', '_w8', '_w16', '_w32', '_nt', ''] + rr)}
    if os.environ.get('G1250_SUFS'):   # experiment: an explicit suffix list for every case (plain mxfp8 / mxfp4 natural forms)
        cfgs = {c: (M, N, os.environ['G1250_SUFS'].split(',')) for c, (M, N, _) in cfgs.items()}
    for c, (M, N, sufs) in cfgs.items():
        if not want(case, c):
            continue
        for suf in sufs:
            for mx in ('mxfp8', 'mxfp4'):
                for preshuf in ((False,) if sweep else (False, True)):
                    for add in (False, True):
                        if '_r' in suf and add:
                            continue
                        norm_case(c, M, N, mx, preshuf, add, suf, dotime)
        if not sweep:
            for suf in (os.environ['G1250_SUFS'].split(',') if os.environ.get('G1250_SUFS') else {'S': ['_w4_pk_one', '_w2', '_w4', '_w8', ''], 'M': ['_w4_pk_one', '_w2', '_w4', '_w8', ''], 'L': ['_pk', '_nt', '']}[c]):
                dual_case(c, M, suf, dotime)
                if os.environ.get('G1250_KBF16', '1') == '1':   # the apples-to-apples form of aiter's fused dual kernel: the kv slice stays bf16
                    dual_case(c, M, suf, dotime, kbf16=True)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #19 clamped SwiGLU + MX quantization
# ----------------------------------------------------------------------------------------------------------------------------------------------
def swiglu_ref(x, D, limit):
    g, u = x[:, :D].float(), x[:, D:].float()
    g = torch.clamp(g, max=limit)
    u = torch.clamp(u, -limit, limit)
    return g * torch.sigmoid(g) * u


def aiter_swiglu_cands(sets, M, D, mx, preshuf, limit):
    """[(desc, closures)]: aiter's unfused pair (HIP `silu_and_mul` with the limit, then the Triton MX quantizer) and the fused HIP `silu_and_mul_quant` (group 32; its fp8 scale is f32 and
    fp4 / pre-shuffled variants write E8M0 bytes: a timing point at the identical shape), over the buffer sets."""
    cands = []
    try:
        import aiter
        from aiter import dtypes
    except Exception as e:
        print('    aiter swiglu baseline unavailable:', str(e)[:100])
        return cands
    try:
        outs = [torch.empty(s['x'].shape[0], D, dtype=torch.bfloat16, device=DEV) for s in sets]

        def mk(s, o):
            def f():
                aiter.silu_and_mul(o, s['x'], limit)
                return mx_quant_aiter(o, mx, preshuf)
            return f
        cands.append(('silu_and_mul + Triton MX quant', [mk(s, o) for s, o in zip(sets, outs)]))
    except Exception as e:
        print('    unfused swiglu baseline unavailable:', str(e)[:100])
    # the HIP kernel writes its scales through a `float*` (one f32 per group, whatever the output dtype) and supports d <= 8192 only: the scale tensor is allocated as f32 [M, D / 32] (a
    # smaller dtype would be overrun) and the pre-shuffled layout has no counterpart
    if D <= 8192 and not preshuf:
        try:
            fns = []
            for s in sets:
                out = torch.empty(M, D if mx == 'mxfp8' else D // 2, dtype=dtypes.fp8 if mx == 'mxfp8' else dtypes.fp4x2, device=DEV)
                sc = torch.empty(M, D // 32, dtype=torch.float32, device=DEV)
                fns.append(lambda s=s, out=out, sc=sc: aiter.silu_and_mul_quant(out, s['x'], sc, 32, limit, False))
            cands.append(('HIP silu_and_mul_quant (f32 scale, timing point)', fns))
        except Exception as e:
            print('    HIP silu_and_mul_quant baseline unavailable:', str(e)[:100])
    return cands


def mx_quant_aiter(x, mx, preshuf):
    if mx == 'mxfp4':
        from aiter.ops.triton.quant import dynamic_mxfp4_quant
        return dynamic_mxfp4_quant(x, shuffle=preshuf) if preshuf else dynamic_mxfp4_quant(x)
    from aiter.ops.triton.quant import dynamic_mxfp8_quant   # noqa
    return dynamic_mxfp8_quant(x)


def swiglu_case(case, M, D, mx, preshuf, suffix, dotime, limit=10.0):
    name = f'swiglu_limit_quant_{mx}_g1250_{"preshuf_" if preshuf else ""}d{D}{suffix}'
    if not sel(name):
        return
    k = Kern(name)
    nb = M * 2 * D * 2 + M * D * (1 if mx == 'mxfp8' else 0.5) + M * D // 32

    def make(i):
        x = randn_bf16(M, 2 * D, seed=5 + 10 * i, scale=4.0)
        q, s, ms = mx_out_alloc(M, D, mx, preshuf)
        kw = dict(x=x, q=q, scale=s, m=M, limit=limit)
        if preshuf:
            kw['ms'] = ms
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    y = swiglu_ref(kw['x'], D, limit)
    ok, note = rows_check_mx(y, kw['q'], kw['scale'], M, D, mx[2:], preshuf, name)
    us = ref = None
    if dotime:
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_) for s_ in sets], grid)
        ref = best_of(aiter_swiglu_cands(sets, M, D, mx, preshuf, limit), '19')
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
    record('19', case, name, f'M={M} D={D}', ok, us, ref[2] if ref else 'aiter', ref[:2] if ref else None, note)


def fam_swiglu(case, dotime):
    sweep = '--sweep' in sys.argv
    cfgs = {'S': (4, 2304, ['_s_lb', '_s', '']), 'M': (128, 2304, ['_s_lb', '_s', '']), 'L': (4096, 18432, ['_sn_lb', '_s_lb', '_sn', '_s', '_nt', ''])}
    if sweep:   # the steps-per-wave variants of the 2-D tile, mxfp8 natural layout only
        cfgs = {'S': (4, 2304, ['_s', '_t2', '_t4', '']), 'M': (128, 2304, ['_s', '_t2', '_t4', '']), 'L': (4096, 18432, ['_s', '_sn', '_t2', '_t4', '_nt_t1', '_nt_t2', '_nt', ''])}
    for c, (M, D, sufs) in cfgs.items():
        if not want(case, c):
            continue
        for suf in sufs:
            for mx in (('mxfp8',) if sweep else ('mxfp8', 'mxfp4')):
                for preshuf in ((False,) if sweep else (False, True)):
                    swiglu_case(c, M, D, mx, preshuf, suf, dotime)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# #20 fused QK-norm + RoPE + paged KV cache
# ----------------------------------------------------------------------------------------------------------------------------------------------
def rope_ref(x, gamma, cs, pos, eps, dn, style='neox'):
    """x [T, H, D] bf16, gamma [D], cs [P, 64] bf16 (cos | sin), pos [T] -> f32 [T, H, D]: RMSNorm of the whole head row, then the rotation of the last 64 elements."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * gamma.float()
    r = y[..., dn:]
    cr = cs[pos.long()].float()
    cos, sin = cr[:, None, :32], cr[:, None, 32:]
    if style == 'neox':
        a, b_ = r[..., :32], r[..., 32:]
        rot = torch.cat([a * cos - b_ * sin, b_ * cos + a * sin], -1)
    else:
        a, b_ = r[..., 0::2], r[..., 1::2]
        rot = torch.stack([a * cos - b_ * sin, b_ * cos + a * sin], -1).flatten(-2)
    return torch.cat([y[..., :dn], rot], -1)


def qknorm_case(case, T, H, cache, dotime, dn=128, style='neox', suffix=''):
    D = dn + 64
    name = f'qknorm_rope_kvcache_g1250_{style}_{cache}_h{H}_dn{dn}_dr64{suffix}'
    if not sel(name) or not have(name):
        return
    k = Kern(name)
    eps = 1e-6
    S = T + 8
    P = 4096 + 16
    k_scale = 0.05
    rb = {'bf16': 2 * D, 'fp8': D}[cache]
    nb = T * H * D * 2 + T * H * rb

    def make(i):
        g = torch.Generator(device=DEV).manual_seed(9 + i)
        x = randn_bf16(T, H, D, seed=7 + 10 * i)
        gamma = bf16(torch.rand(D, device=DEV, generator=g) + 0.5)
        cs = bf16(torch.cat([torch.cos(torch.rand(P, 32, device=DEV, generator=g) * 6.28), torch.sin(torch.rand(P, 32, device=DEV, generator=g) * 6.28)], -1))
        pos = torch.randint(0, P, (T,), device=DEV, dtype=torch.int32, generator=g)
        slot = torch.randperm(S, device=DEV, generator=g)[:T].to(torch.int32)
        if T > 2:
            slot[T // 2] = -1   # a padding token: writes nothing
        cache_t = torch.full((S, H, rb), 0x55, dtype=torch.uint8, device=DEV)
        kw = dict(x=x, key_cache=cache_t, pos=pos, cos_sin=cs, gamma=gamma, slot_mapping=slot, t=T, p=P, eps=eps, s=S)
        if cache == 'fp8':
            kw['k_scale'] = k_scale
        return kw
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    y = rope_ref(kw['x'], kw['gamma'], kw['cos_sin'], kw['pos'], eps, dn, style)
    slot = kw['slot_mapping'].long()
    valid = slot >= 0
    got = kw['key_cache'][slot[valid]]   # [Tv, H, rb]
    yv = y[valid]
    if cache == 'bf16':
        gotf = got.view(torch.bfloat16).float()
        err = (gotf - yv).abs()
        bad = ((err > yv.abs() * 0.01 + 0.01) | torch.isnan(gotf)).sum().item()
        note = f'out_of_tol={bad}/{yv.numel()} maxerr={err.max().item():.4f}'
    else:
        gotf = fp8_to_f32(got) * k_scale
        err = (gotf - yv).abs()
        bad = ((err > yv.abs() * 0.0625 + k_scale * 2.0 ** -8) | torch.isnan(gotf)).sum().item()
        note = f'out_of_tol={bad}/{yv.numel()} maxerr={err.max().item():.4f}'
    touched = torch.zeros(S, dtype=torch.bool, device=DEV)
    touched[slot[valid]] = True
    stray = (kw['key_cache'][~touched] != 0x55).sum().item()
    ok = bad == 0 and stray == 0
    note += f' unwritten_slots_touched={stray}'
    us = ref = None
    if dotime:
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_) for s_ in sets], grid)
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
        cands = []
        f1 = aiter_qknorm_fns(sets, T, H, D, dn, cache, k_scale, eps)
        if f1:
            cands.append(('torch + HIP rms_norm composite', f1))
        if D == 128 and cache == 'bf16':   # a head row aiter's fused HIP op supports: it is the faster native candidate, so it is the reference
            f2 = aiter_qknorm_fused_fns(sets, T, H, D, dn, eps)
            if f2:
                cands.append(('HIP fused_qk_norm_rope_cache_quant_shuffle (in place q path)', f2))
        ref = best_of(cands, '20')
    record('20', case, name, f'T={T} H={H} D={D}', ok, us, ref[2] if ref else 'aiter', ref[:2] if ref else None, note)


def aiter_qknorm_fns(sets, T, H, D, dn, cache, k_scale, eps):
    """The PyTorch + aiter reference of the fused op (aiter's fused HIP op rejects partial-rotary head rows of 192: rotary_dim / 2 must divide by head_dim / 32):
    aiter's RMSNorm kernel, the NeoX rotation and the paged-cache write as torch ops."""
    try:
        import aiter
    except Exception as e:
        print('    aiter unavailable:', str(e)[:80])
        return None

    def mk(s):
        def f():
            x = s['x']
            y = aiter.rms_norm(x.view(-1, D), s['gamma'], eps).view(T, H, D)
            cr = s['cos_sin'][s['pos'].long()]
            cos, sin = cr[:, None, :32], cr[:, None, 32:]
            r = y[..., dn:]
            a, b_ = r[..., :32], r[..., 32:]
            out = torch.cat([y[..., :dn], a * cos - b_ * sin, b_ * cos + a * sin], -1)
            slot = s['slot_mapping'].long().clamp(min=0)   # (a padding token's slot is clamped: the timing loop has no data-dependent shapes, so it is capturable)
            if cache == 'bf16':
                s['key_cache'][slot] = out.contiguous().view(torch.uint8).view(-1, H, 2 * D)
            else:
                s['key_cache'][slot] = (out.float() / k_scale).to(torch.float8_e4m3fn).view(torch.uint8)
        return f
    return [mk(s) for s in sets]


def aiter_qknorm_fused_fns(sets, T, H, D, dn, eps):
    """aiter's fused HIP op on the q path (in place, bf16) for a head row it supports (D = 128: rotary_dim / 2 divisible by D / 32)."""
    try:
        from aiter.ops.fused_qk_norm_rope_cache_quant import fused_qk_norm_rope_cache_quant_shuffle as fq
    except Exception as e:
        print('    aiter fused op unavailable:', str(e)[:80])
        return None
    fns = []
    for s in sets:
        q = s['x'].view(T, H * D).clone()
        k = torch.randn(T, D, device=DEV, dtype=torch.bfloat16)
        blocks, page, xs = max(1, (T + 15) // 16), 16, 8
        kc = torch.zeros(blocks, 1, D // xs, page, xs, device=DEV, dtype=torch.bfloat16)
        vc = torch.zeros(blocks, 1, D, page, device=DEV, dtype=torch.bfloat16)
        ks = torch.ones(blocks, page, device=DEV, dtype=torch.float32)
        slot = (torch.arange(T, device=DEV) % (blocks * page)).to(torch.int64)
        pos = s['pos'].long()
        fns.append(lambda q=q, k=k, kc=kc, vc=vc, ks=ks, slot=slot, pos=pos, s=s: fq(q, k, k, H, 1, 1, D, eps, s['gamma'], s['gamma'], s['cos_sin'], True, pos, kc, vc, slot, 'auto', ks, ks))
    return fns


def fam_qknorm(case, dotime):
    """`G1250_QR` = the head-group variants to run (default `,_r2,_r4,_r8`: the plain one-group form first)"""
    sufs = os.environ.get('G1250_QR', ',_r2,_r4,_r8').split(',')
    for c, T in (('S', 2), ('M', 128), ('L', 4096)):
        if want(case, c):
            for H in (64, 128):
                for suf in sufs:
                    for cache in ('fp8', 'bf16'):
                        qknorm_case(c, T, H, cache, dotime, suffix=suf)
                    if dotime:   # a head row aiter's fused op supports (D = 128)
                        qknorm_case(c, T, H, 'bf16', dotime, dn=64, suffix=suf)


def fam_normsweep(case, dotime):
    """Experiment sweep (env): G1250_N (default 5120), G1250_MS (comma list of M), G1250_SUFS (comma list of kernel suffixes), G1250_DUAL=1: the `kbf16` dual kernel (q = G1250_N, kv = G1250_KV, 512) instead of the plain norm; G1250_MX (mxfp8 | mxfp4), G1250_PS=1 (pre-shuffled scales), G1250_ADD=1 (residual add): the norm form."""
    N = int(os.environ.get('G1250_N') or 5120)
    Ms = [int(x) for x in (os.environ.get('G1250_MS') or '4,128,4096').split(',')]
    sufs = (os.environ.get('G1250_SUFS') or '').split(',')
    for M in Ms:
        for suf in sufs:
            if os.environ.get('G1250_DUAL'):
                dual_case(f'M{M}', M, suf, dotime, Q=N, KV=int(os.environ.get('G1250_KV') or 512), kbf16=True)
            else:
                norm_case(f'M{M}', M, N, os.environ.get('G1250_MX') or 'mxfp8', bool(os.environ.get('G1250_PS')), bool(os.environ.get('G1250_ADD')), suf, dotime)


def fam_normM(case, dotime):
    """M sweep of the width / regime variants (N = 5120, add-less, mxfp8 + mxfp4): where the regimes of dispatch::g1250_row_regime should switch."""
    for mx in ('mxfp8', 'mxfp4'):
        for M in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            row = []
            for suf in ('_lb', '_w8', '_x8', '_x4', '_x2', '_w4', '_w2', '', '_nt'):
                if suf == '_nt' and M % 8:
                    continue
                name = f'rmsnorm_quant_{mx}_g1250_n5120{suf}'
                if not have(name):
                    continue
                k = Kern(name)
                x = randn_bf16(M, 5120, seed=1)
                gamma = bf16(torch.rand(5120, device=DEV) + 0.5)
                nb = M * 5120 * 1.5 + M * 160
                sets = []
                for i in range(nsets_for(nb)):
                    q, s, ms = mx_out_alloc(M, 5120, mx, False)
                    sets.append(dict(x=randn_bf16(M, 5120, seed=1 + i) if i else x, gamma=gamma, q=q, scale=s, m=M, eps=1e-6))
                grid = k.grid(sets[0])
                us = k.time([k.karg(**s_) for s_ in sets], grid)
                row.append(f'{suf or "w1"}={us[1]:.2f}')
            print(f'  [normM {mx}] M={M}: ' + '  '.join(row), flush=True)


def fam_dualM(case, dotime):
    """M sweep of the dual kernel's width / regime variants (`G1250_KBF16=1`: the kbf16 form)."""
    Q, KV = 1280, 512
    kb = os.environ.get('G1250_KBF16', '0') == '1'
    for M in (4, 16, 64, 128, 256, 512, 2048, 4096):
        row = []
        for suf in ('_w8', '_w4', '_w2', '', '_nt'):
            if suf == '_nt' and M % 8:
                continue
            name = f'dual_rmsnorm_quant_mxfp8{"_kbf16" if kb else ""}_g1250_q{Q}_kv{KV}{suf}'
            if not have(name):
                continue
            k = Kern(name)
            nb = M * (Q + KV) * 3.1
            sets = []
            for i in range(nsets_for(nb)):
                d = dict(x0=randn_bf16(M, Q, seed=3 + i), x1=randn_bf16(M, KV, seed=4 + i), g0=bf16(torch.rand(Q, device=DEV) + 0.5), g1=bf16(torch.rand(KV, device=DEV) + 0.5),
                         q0=torch.zeros((M, Q), dtype=torch.uint8, device=DEV), s0=torch.zeros((M, Q // 32), dtype=torch.uint8, device=DEV), m=M, eps=1e-6)
                if kb:
                    d['k1'] = torch.zeros(M, KV, dtype=torch.bfloat16, device=DEV)
                else:
                    d.update(q1=torch.zeros((M, KV), dtype=torch.uint8, device=DEV), s1=torch.zeros((M, KV // 32), dtype=torch.uint8, device=DEV))
                sets.append(d)
            us = k.time([k.karg(**s_) for s_ in sets], k.grid(sets[0]))
            row.append(f'{suf or "w1"}={us[1]:.2f}')
        print(f'  [dualM] M={M}: ' + '  '.join(row), flush=True)
