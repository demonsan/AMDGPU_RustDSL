"""#1 .. #5 GEMM families of tools/mi450/g1250_run.py: FP8 / FP4 / BF16 TDM + WMMA GEMMs, split-K, batched, router GEMV."""
from g1250_bench import *

FAM = {   # base name, A kind, B kind, K per slot
    'a8w8': ('gemm_a8w8_mxfp8', 'fp8', 'fp8', 128),
    'a8w4': ('gemm_a8w4_mxfp', 'fp8', 'fp4', 128),
    'a4w4': ('gemm_a4w4_mxfp4', 'fp4', 'fp4', 256),
    'a16w16': ('gemm_a16w16_bf16', 'bf16', 'bf16', 64),
}
BYTES = {'fp8': 1.0, 'fp4': 0.5, 'bf16': 2.0}
WGPS = 256   # MI450 workgroup processors (the plan functions' `wgps`)


def shuffle_weight_16x16(d):
    """The vendor `shuffle_weight(x, layout=(16, 16))` on the byte rows of a B operand `[..., N, K bytes]` (FP8: K bytes = K, FP4: K / 2): `[N / 16][K bytes / 16][16][16]`, the layout of the `_bps`
    kernels (`tdm_mx::bpre_offset`, checked on the CPU by g1250_model_gemm_ps.py)."""
    *lead, n, kb = d.shape
    nl = len(lead)
    x = d.reshape(*lead, n // 16, 16, kb // 32, 2, 16)   # [.., n16, m, kb, h, e] -> [.., n16, kb, h, m, e]
    return x.permute(*range(nl), nl, nl + 2, nl + 3, nl + 1, nl + 4).reshape(*lead, n, kb).contiguous()


def ps_grid(M, N, bm, bn, wgps=WGPS, cluster=False, cy=4):
    """The persistent (`_ps`) launch of `dispatch::g1250_mx_gemm_ps_plan`: grid (N / BN, GYS) and the kernargs (ty, ystep): GYS balances the rounds of tile rows.
    A cluster launch (`4 x cy`): GYS a multiple of `cy` dividing ty (every workgroup of a cluster runs the same number of tiles), at most `wgps / TX` (the contract: TY = GYS x NR)."""
    tx, ty = N // bn, -(-M // bm)
    if cluster:
        cands = [g for g in range(cy, ty + 1, cy) if ty % g == 0 and tx * g <= wgps]
        if not cands:
            raise ValueError(f'LAUNCH-REFUSED: no uniform cluster GYS dividing ty={ty} (M={M}, bm={bm}) with tx={tx} <= wgps={wgps}')
        gys = max(cands)
        return (tx, gys, 1), ty, gys
    rounds = -(-ty // min(ty, max(1, wgps // tx)))
    gys = -(-ty // rounds)
    return (tx, gys, 1), ty, gys


VENDOR_CACHE = {}


def gen_op(kind, rows, K, alloc_rows, seed, batch=None):
    """One GEMM operand: (data, scale, deq f32 [rows, K]); `alloc_rows` rows are allocated (the pad rows are zero). `batch`: leading dim."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    lead = (batch,) if batch else ()
    if kind == 'bf16':
        d = torch.zeros(*lead, alloc_rows, K, dtype=torch.bfloat16, device=DEV)
        d[..., :rows, :] = bf16(torch.randn(*lead, rows, K, generator=g, device=DEV))
        return d, None, d[..., :rows, :].float()
    sc = torch.zeros(*lead, alloc_rows, K // 32, dtype=torch.uint8, device=DEV)
    sc[..., :rows, :] = (127 + torch.randint(-2, 3, (*lead, rows, K // 32), generator=g, device=DEV)).to(torch.uint8)
    scf = e8m0_to_f32(sc[..., :rows, :]).repeat_interleave(32, dim=-1)
    if kind == 'fp8':
        d = torch.zeros(*lead, alloc_rows, K, dtype=torch.uint8, device=DEV)
        v = torch.randn(*lead, rows, K, generator=g, device=DEV).clamp(-448, 448).to(torch.float8_e4m3fn)
        d[..., :rows, :] = v.view(torch.uint8)
        return d, sc, fp8_to_f32(d[..., :rows, :]) * scf
    d = torch.zeros(*lead, alloc_rows, K // 2, dtype=torch.uint8, device=DEV)
    d[..., :rows, :] = torch.randint(0, 256, (*lead, rows, K // 2), generator=g, device=DEV, dtype=torch.uint8)
    return d, sc, fp4_to_f32(d[..., :rows, :]) * scf


def check_bf16(c, ref, what=''):
    cf = c.float()
    nan = torch.isnan(cf).sum().item()
    rms = ref.pow(2).mean().sqrt().item()
    err = (cf - ref).abs()
    bad = ((err > ref.abs() * 0.0045 + rms * 0.004) | torch.isnan(cf)).sum().item()
    return nan == 0 and bad == 0, f'nan={nan} out_of_tol={bad}/{ref.numel()} maxerr/rms={(err.max() / rms).item():.4f}'


def check_bf16_atomic(c, da, db, S):
    """The check of the atomic split-K forms (`_splitka`): every split's tile is rounded to bf16 and every add of the packed atomics rounds the running sum to bf16 (the vendor split-K ASM scheme): `S` roundings of the
    partials and `S - 1` of the running sums, each at most 2^-8 of the value rounded (bf16 has 8 significant bits: half an ulp is up to 2^-8 of the value), the running sums at most `sum |p_s|`. The bound of an element is therefore `S 2^-8 sum_s |p_s|` (+ 2 % for the second-order terms and
    the f32 accumulation noise of the WMMA), with the exact f32 partial products `p_s` of the S K-ranges: a rigorous worst case for ANY arrival order of the splits, not a statistical tolerance. Returns (ok, note); the note also
    counts the elements outside the STRICT tolerance of `check_bf16` (a single bf16 rounding of the sum), which the scheme cannot meet."""
    M, K = da.shape
    ref = da @ db.t()
    ks = K // S
    absum = sum((da[:, s * ks:(s + 1) * ks] @ db[:, s * ks:(s + 1) * ks].t()).abs() for s in range(S))
    rms = ref.pow(2).mean().sqrt().item()
    cf = c.float()
    err = (cf - ref).abs()
    bound = S * 2.0 ** -8 * 1.02 * absum + 2e-4 * rms
    nan = torch.isnan(cf).sum().item()
    bad = ((err > bound) | torch.isnan(cf)).sum().item()
    strict = ((err > ref.abs() * 0.0045 + rms * 0.004) | torch.isnan(cf)).sum().item()
    return nan == 0 and bad == 0, f'nan={nan} out_of_bound={bad}/{ref.numel()} (rounding bound S*2^-8*sum|p_s|; max err/bound={(err / bound).max().item():.3f}, maxerr/rms={(err.max() / rms).item():.4f}; outside the strict single-rounding tolerance: {strict})'


def tile_dims(tile):
    import re
    m = re.match(r'(\d+)x(\d+)', tile)
    return int(m.group(1)), int(m.group(2))


def gemm_case(fam, case, M, N, K, tile, S=1, epi='', dotime=False, baseline=None, tag='G1'):
    base, ak, bk, kslot = FAM[fam]
    bm, bn = tile_dims(tile)
    import re
    tile, opts = re.match(r'(\d+x\d+(?:w[48])?(?:_c4x[24])?)(.*)', tile).groups()   # `<tile>[_r<slots>][_sp][_la][_m2][_xb][_seg][_bps][_ps]`: the main-loop options go last in the kernel name (`256x256w8`: the 8-wave tile, `w4`: 2 x 2 waves)
    fused = opts.startswith('@f')   # `<tile>@f<opts>` with S > 1: the fused split-K kernel `..._splitkf<S>` (the last split of a tile sums the partials: no reduce kernel)
    atomic = opts.startswith('@a')   # `<tile>@a<opts>` with S > 1: `..._splitka<opts>`: every split adds its bf16 tile into the zeroed C with global_atomic_pk_add_bf16 (the vendor split-K scheme): a zero kernel (G1250_ZERO=kernel, default) or a hipMemsetAsync node (G1250_ZERO=memset) first, no partials, no reduce kernel
    opts = opts[2:] if (fused or atomic) else opts
    name_opts = opts
    opts = opts[:-4] if opts.endswith('_a14') else opts   # `_a14`: .p2align 14 (16 KiB .text alignment), same host contract
    opts = opts[:-3] if opts.endswith('_ov') else opts    # `_ov`: overlapped cross-tile `etdm` `tensor_store_from_lds`, same host contract
    opts = opts[:-3] if opts.endswith('_ph') else opts    # `_ph`: declarative `sched_pattern` Q3 seed hint, same host contract
    opts = opts[:-3] if opts.endswith('_u4') else opts    # `_u4`: 4-slot static ring unroll, same host contract for K % 512 == 0
    fcp = opts.endswith('_fcp')
    opts = opts[:-4] if fcp else opts   # `_fcp`: flat 16-cluster persistent launch over all 256 WGPs
    opts = opts[:-4] if opts.endswith('_xcd') else opts   # `_xcd`: XCD-aware cluster swizzle, same host contract
    opts = opts[:-6] if opts.endswith('_carry') else opts   # `_carry` (after `_etdm`): the cross-tile persistent overlap, same host contract
    opts = opts[:-5] if opts.endswith('_etdm') else opts   # `_etdm` (the very last suffix): the tensor-store epilogue, same host contract (M a multiple of BM)
    o2 = opts[:-4] if opts.endswith('_opt') else opts   # `_opt`: the compiler pipeline (the very last suffix)
    o2 = o2.replace('_q4', '')   # `_q4` (the 4-quadrant window, between `_ps` and `_ssh`) changes the loop, not the host contract
    ssh = o2.endswith('_ssh')   # `_ssh` (the last suffix but `_opt`): the scales in the vendor's shuffled layout (`shuffle_scale_f4`: contiguous 128-byte scale tiles)
    o2 = o2[:-4] if ssh else o2
    bps, ps = o2.endswith('_bps') or o2.endswith('_bps_ps'), o2.endswith('_ps')   # `_bps`: B pre-shuffled (the host shuffles it), `_ps`: the persistent tile loop (grid (N / BN, GYS), kernargs ty / ystep)
    name = f'{base}_g1250_{tile}' + (f'_splitkf{S}' if fused else '_splitka' if atomic else '_splitk' if S > 1 else epi) + name_opts
    k = Kern(name)
    zk = (MemsetKern() if os.environ.get('G1250_ZERO', 'kernel') == 'memset' else Kern('gemm_zero_g1250_bf16')) if atomic else None
    rk = Kern(f'gemm_splitk_reduce_g1250_s{S}{os.environ.get("G1250_REDUCE", "_w8" if N % 8 == 0 else "")}') if S > 1 and not fused and not atomic else None   # the shipped reduce kernel is `_w8` (`dispatch::g1250_gemm_config_epi`); G1250_REDUCE= (empty) times the 4-element one
    rows = ceil_to(M, bm)
    ksplit = K // S

    def make(i):
        a, sa, da = gen_op(ak, M, K, rows, 100 + 7 * i)
        b, sb, db = gen_op(bk, N, K, N, 200 + 7 * i)
        if bps:
            b = shuffle_weight_16x16(b)
        if ssh:
            sa, sb = shuffle_scale_f4(sa), shuffle_scale_f4(sb)
        kw = dict(a=a, b=b, m=M, n=N, k=K)
        if ps:
            cx_d = k.cluster[0] if k.cluster[0] > 0 else 4
            cy_d = k.cluster[1] if k.cluster[1] > 0 else 4
            if fcp:
                ntot = (N // (cx_d * bn)) * (M // (cy_d * bm))
                act = min(WGPS // (cx_d * cy_d), ntot)
                kw.update(ty=ntot, ystep=act)
            else:
                kw.update(ty=-(-M // bm), ystep=ps_grid(M, N, bm, bn, cluster=k.cluster[0] > 0, cy=cy_d)[2])
        if sa is not None:
            kw.update(sa=sa, sb=sb)
        c = torch.full((S, M, N) if S > 1 and not atomic else (M, N), float('nan'), dtype=torch.float32 if S > 1 and not atomic else torch.bfloat16, device=DEV)
        kw['c'] = c
        if S > 1:
            kw['ksplit'] = ksplit
        if fused:
            kw['o'] = torch.full((M, N), float('nan'), dtype=torch.bfloat16, device=DEV)
            kw['cnt'] = torch.zeros(-(-M // bm) * (N // bn) * (k.block[0] // 32), dtype=torch.int32, device=DEV)   # one dword per (tile, wave), zero between launches (the last arriver resets it)
        return kw, da, db
    kw, da, db = make(0)
    if fcp:
        cx_d = k.cluster[0] if k.cluster[0] > 0 else 4
        cy_d = k.cluster[1] if k.cluster[1] > 0 else 4
        grid = (kw['ystep'] * cx_d, cy_d, 1)
    else:
        cy_d = k.cluster[1] if k.cluster[1] > 0 else 4
        grid = ps_grid(M, N, bm, bn, cluster=k.cluster[0] > 0, cy=cy_d)[0] if ps else k.grid(kw, syms={'SPL': S})
    ka = k.karg(**kw)
    out = kw['c'] if atomic else (kw['o'] if fused else torch.empty(M, N, dtype=torch.bfloat16, device=DEV)) if S > 1 else None
    zgrid = zk.grid(dict(nbytes=M * N * 2)) if atomic else None
    seq = ([(zk, [zk.karg(c=kw['c'], ptr=kw['c'], nbytes=M * N * 2)], zgrid)] if atomic else []) + [(k, [ka], grid)]
    if S > 1 and not fused and not atomic:
        rka = rk.karg(part=kw['c'], out=out, m=M, n=N)
        seq.append((rk, [rka], rk.grid(dict(m=M, n=N))))
    run_seq(seq)
    torch.cuda.synchronize()
    ref = da @ db.t()
    c = out if S > 1 else kw['c']
    ok, note = check_bf16_atomic(c, da, db, S) if atomic else check_bf16(c, ref)
    if os.environ.get('G1250_VENDOR_ERR') and S > 1 and not bps:
        from g1250_baselines import vendor_err
        vendor_err(fam, kw, da, db, M)
    if atomic:   # a second run of the same sequence (the zero node resets C): the atomic sums are in arrival order, so the result is checked against the reference each time, not bitwise
        kw['c'].fill_(float('nan'))
        run_seq(seq)
        torch.cuda.synchronize()
        ok2, note2 = check_bf16_atomic(kw['c'], da, db, S)
        ok, note = ok and ok2, note + ' | rerun: ' + note2
    us = refus = None
    if dotime:
        nb = M * K * BYTES[ak] + N * K * BYTES[bk] + M * N * 2
        sets = [(kw, da, db)] + [make(i) for i in range(1, nsets_for(nb))]
        kas = [k.karg(**s_[0]) for s_ in sets]
        seq = ([(zk, [zk.karg(c=s_[0]['c'], ptr=s_[0]['c'], nbytes=M * N * 2) for s_ in sets], zgrid)] if atomic and not os.environ.get('G1250_NOZERO') else []) + [(k, kas, grid)]   # G1250_NOZERO=1: time the atomic kernel alone
        if S > 1 and not fused and not atomic and not os.environ.get('G1250_NOREDUCE'):   # G1250_NOREDUCE=1: time the split-K kernel alone (the reduce kernel's share of the pair)
            outs = [torch.empty(M, N, dtype=torch.bfloat16, device=DEV) for _ in sets]
            seq.append((rk, [rk.karg(part=s_[0]['c'], out=o, m=M, n=N) for s_, o in zip(sets, outs)], rk.grid(dict(m=M, n=N))))
        us = time_seq(seq)
        note += f' {2 * M * N * K / (us[1] * 1e6):.0f} TFLOPS cold'
        if baseline:
            try:
                key = (fam, M, N, K)
                if key not in VENDOR_CACHE:
                    VENDOR_CACHE[key] = baseline(sets, M, N, K)
                r = VENDOR_CACHE[key]
            except Exception as e:
                print('    vendor baseline failed:', str(e).splitlines()[0][:140])
                r = None
            if r:
                refus = (r[0], r[1])
                note += f' | vendor best: {r[2]}'
    record(tag, case, name + (f' +reduce_s{S}' if S > 1 and not fused and not atomic else f' +zero({os.environ.get("G1250_ZERO", "kernel")})' if atomic else ''), f'M={M} N={N} K={K}', ok, us, 'vendor', refus, note)
    return ok, us


# (case, M, N, K, [(tile, S)]) per family: S / M / L shapes of the task and the tile / split-K variants measured on each
SHAPES = {
    'a8w8': [('S', 16, 2560, 5120, [('32x128', 1), ('32x128', 4), ('32x128', 8), ('32x128_r3', 8), ('64x128', 4), ('64x128', 8)]),
             ('M', 128, 4608, 5120, [('128x128', 1), ('128x128', 2), ('128x128', 4), ('128x128_r3', 4), ('64x128', 4), ('64x128_r3', 4)]),
             ('L', 4096, 7168, 7168, [('256x256w8_c4x4_la_seg', 1), ('256x256w8_c4x4_la', 1), ('256x256w8_c4x4_seg', 1), ('256x256w8_c4x4', 1), ('256x256_c4x4', 1), ('256x256_c4x4_la', 1), ('256x256_c4x4_r3_la', 1), ('256x256_c4x4_r3_sp_la', 1), ('256x256_c4x4_sp_la', 1), ('256x256_c4x4_r3_sp', 1), ('256x256_c4x4_r3', 1), ('256x128', 1), ('256x128_r3', 1), ('128x128', 1), ('128x128_r3', 1)])],
    'a8w4': [('S', 16, 4608, 5120, [('32x128', 1), ('32x128', 4), ('32x128', 8), ('32x128_r3', 8), ('64x128', 4)]),
             ('M', 128, 5120, 2304, [('128x128', 1), ('64x128', 1), ('128x128', 3), ('128x128_r3', 3), ('64x128', 2), ('64x128_r3', 3)]),
             ('L', 4096, 6144, 7168, [('256x256_c4x4', 1), ('256x256_c4x4_r3', 1), ('256x128', 1), ('256x128_r3', 1), ('128x128', 1), ('128x128_r3', 1)])],
    'a4w4': [('S', 16, 5120, 2304, [('32x128', 1), ('32x128', 3), ('32x128_r3', 3), ('64x128', 3)]),
             ('M', 128, 4608, 5120, [('128x128', 1), ('64x128', 1), ('128x128', 4), ('128x128_r3', 4), ('64x128', 4), ('64x128_r3', 4)]),
             ('L', 4096, 7168, 7168, [('128x128', 1), ('128x128_r3', 1)])],
    'a16w16': [('M', 128, 512, 512, [('128x128', 1), ('64x128', 1), ('64x128', 2), ('32x128', 1), ('32x128_r3', 1)]),
               ('L', 4096, 8192, 5120, [('256x256w8_c4x4_la_seg', 1), ('256x256w8_c4x4_la', 1), ('256x256_c4x4', 1), ('256x256_c4x4_r3', 1), ('256x128', 1), ('256x128_r3', 1), ('128x128', 1), ('128x128_r3', 1)])],
}


# --bps (silicon-validated: 0 NaN, 0 out of tolerance; Sprint 2): the pre-shuffled-B (`_bps`) 2 x 2-wave (`w4`) / persistent (`_ps`) kernels of `dispatch::g1250_mx_gemm_ps_plan` against the shipped kernel of each case; the Large `256x256w4_r3_la_bps_ps` is the default of `g1250_gemm_config_epi` for mxfp8 (cluster-tile shapes) / mxfp4 (M >= 2048),
# at the S / M / L shapes of the task (S `4 x 4096 x 7168`, M `128 x 7168 x 7168`, L `4096 x 7168 x 7168`; a8w4 L `4096 x 6144 x 7168`)
BPS_SHAPES = {
    'a8w8': [('S', 4, 4096, 7168, [('32x128_r3_la', 7), ('32x128_r3_la_k2_bps', 7), ('32x128_r3_la_bps', 7), ('32x128_r3_la_bps', 8), ('64x128w4_r3_la_bps', 7), ('64x128_r3_la_bps', 7)]),
             ('M', 128, 7168, 7168, [('128x128_r3_la_k2', 4), ('128x128_r3_la_k2_bps', 4), ('128x128_r3_la_bps', 4), ('128x128w4_r3_la_bps', 4), ('64x128w4_r3_la_bps', 4), ('64x256w4_r3_la_bps', 2), ('128x256w4_r4_la_bps_ps', 1)]),
             ('L', 4096, 7168, 7168, [('256x256_c4x4_r3_la', 1), ('256x256w4_r4_la_bps_ps', 1), ('256x256w4_r4_la_bps', 1), ('256x256w4_r3_la_bps_ps', 1), ('256x256w4_r4_bps_ps', 1), ('128x256w4_r4_la_bps_ps', 1), ('256x128w4_r4_la_bps_ps', 1),
                                       # the q4 cluster kernel: `_etdm`, `_etdm_carry`, and `_etdm_carry_u4` (4-slot static ring + precomputed `slot_bases` + `scale_row1`: 69.15 us cold = 6,086 TFLOPS, the shipped default)
                                       ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4', 1)])],
    'a8w4': [('S', 4, 4096, 7168, [('32x128_r3_la', 7), ('32x128_r3_la_k2_bps', 7), ('32x128_r3_la_bps', 7), ('64x128w4_r3_la_bps', 7)]),
             ('M', 128, 7168, 7168, [('64x128_r3_la_k2', 4), ('64x128_r3_la_k2_bps', 4), ('128x128_r3_la_bps', 4), ('128x128w4_r3_la_bps', 4), ('64x128w4_r3_la_bps', 4), ('128x256w4_r4_la_bps_ps', 1)]),
             ('L', 4096, 6144, 7168, [('256x128_la_k2', 1), ('256x256w4_r4_la_bps_ps', 1), ('256x256w4_r4_la_bps', 1), ('256x256w4_r3_la_bps_ps', 1), ('128x256w4_r4_la_bps_ps', 1),
                                       # the q4 cluster kernel, `_etdm`, `_etdm_carry`, and `_etdm_carry_u4_a14` (61.04 us cold = 5,911 TFLOPS, warm loop 48.8 us, the shipped default)
                                       ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4_a14', 1)])],
    'a4w4': [('S', 4, 4096, 7168, [('32x128', 7), ('32x128_r3_la_bps', 7), ('64x128w4_r3_la_bps', 7)]),
             ('M', 128, 7168, 7168, [('128x128_r3_la', 4), ('128x128_r3_la_bps', 4), ('128x128w4_r3_la_bps', 4), ('128x256w4_r4_la_bps_ps', 1)]),
             ('L', 4096, 7168, 7168, [('128x128_r3_la', 1), ('256x256w4_r4_la_bps_ps', 1), ('256x256w4_r4_la_bps', 1), ('256x256w4_r3_la_bps_ps', 1), ('128x256w4_r4_la_bps_ps', 1)])],
}


# --final: the kernel the old dispatch picked and the one the current dispatch picks, per S / M / L case (the rows of docs/g1250-gemm-compose.md section 5)
FINAL = {
    'a8w8': {'S': [('32x128', 8), ('32x128_r3_la', 8)], 'M': [('128x128', 1), ('128x128_r3_la', 4), ('128x128_r3_la_k2', 4)], 'L': [('256x256_c4x4', 1), ('256x256_c4x4_r3_la', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4', 1)]},
    'a8w4': {'S': [('32x128', 4), ('32x128_r3_la', 4), ('32x128_r3_la_k2', 4)], 'M': [('128x128', 1), ('128x128_r3_la', 3), ('64x128_r3_la_k2', 3)], 'L': [('256x256_c4x4', 1), ('256x128_la_k2', 1), ('256x256w4_c4x4_r4_la_co_bps_ps_q4_ssh_opt_etdm_carry_u4_a14', 1)]},
    'a4w4': {'S': [('32x128', 1), ('32x128', 3)], 'M': [('128x128', 1), ('128x128', 4)], 'L': [('128x128', 1), ('128x128_r3_la', 1), ('256x256w4_r3_la_bps_ps', 1)]},
    'a16w16': {'M': [('128x128', 1), ('32x128_r3_la', 1)], 'L': [('256x256_c4x4', 1), ('256x256_c4x4_r3_la', 1)]},
}


def fam_gemm(fam):
    def run(case, dotime):
        for c, M, N, K, variants in (BPS_SHAPES if '--bps' in sys.argv and fam in BPS_SHAPES else SHAPES)[fam]:
            if '--shape' in sys.argv:   # --shape M,N,K: another shape for the case (the generality sweeps of the dispatch rules)
                M, N, K = (int(x) for x in sys.argv[sys.argv.index('--shape') + 1].split(','))
            if '--v' in sys.argv:   # --v tile:S,tile:S,... (the tile string carries the option suffixes)
                variants = [(t.split(':')[0], int(t.split(':')[1])) for t in sys.argv[sys.argv.index('--v') + 1].split(',')]
            elif '--final' in sys.argv:
                variants = FINAL[fam].get(c, [])
            if '--la' in sys.argv:   # every variant also with the A-fragment look-ahead (and the deeper ring)
                variants = list(dict.fromkeys(v for t, S in variants if not t.endswith('_la') for v in ((t, S), (t + '_la', S), (t.partition('_r')[0] + '_r3_la', S))))
            if want(case, c):
                from g1250_baselines import VENDOR
                for tile, S in variants:
                    gemm_case(fam, c, M, N, K, tile, S, dotime=dotime, baseline=VENDOR[fam])
    return run


# ---------------------------------------------------------------------------------------------------------------------------------------------- #1 a4w4: the shipped `tdm_f4` kernels (g1250_gemm_dispatch)
def shuffle_scale_f4(sc):
    """aiter `shuffle_scale_f4`: `[rows / 32][K / 128][32 rows][4 bytes]` of the row-major `[rows, K / 32]` scales (SCALE_SHUF=1)."""
    rows, cols = sc.shape
    return sc.reshape(rows // 32, 32, cols // 4, 4).permute(0, 2, 1, 3).contiguous().reshape(rows, cols)


F4_DEFAULT = {   # the kernels of `g1250_gemm_dispatch::{choose_bf16_aiter_b_shuffled, choose_skinny}` per case (names of the shipped constants)
    'S': ['gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7', 'gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7', 'gemm_g1250_tdm_stage_f4_64x32_ks4_s2_epit_roles_bf16_e7'],
    'M': ['gemm_g1250_tdm_stage_f4_64x32_ks4_s4_epit_roles_lazy_bf16_e7', 'gemm_g1250_tdm_stage_f4_64x64_ks4_s2_epit_roles_bf16_e7'],
    'L': ['gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl',
          'gemm_g1250_tdm_stage_f4_256x128_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl',
          'gemm_g1250_tdm_stage_f4_128x128_ks4_s2_epit_roles_bf16_cw64_pre3_brm_sshuf_row1_nat_mode2_msbg_xb2_cfe_mulshl'],
}


def f4_case(case, M, N, K, name, dotime):
    """One shipped f4 kernel (non-persistent: grid (N / BN, ceil(M / BM)), kernargs a b sa sb c k n) against the exact dequantized reference and the aiter baseline."""
    import re
    bm, bn = (int(x) for x in re.search(r'f4_(\d+)x(\d+)_', name).groups())
    brm, sshuf = '_brm' in name and '_pre3' in name, '_sshuf' in name
    k = Kern(name)
    rows = ceil_to(M, bm)
    persist = '_persist' in name   # persistent cluster kernel: grid (TX, GYS) over `ty = M / BM` tile rows, kernargs tiles_y / lg_tiles_x / ystep = GYS (contract: TY = GYS * NR, `k.grid`)
    ty, tx = rows // bm, N // bn
    gys = int(sys.argv[sys.argv.index('--gys') + 1]) if '--gys' in sys.argv else max([g for g in range(4, ty + 1, 4) if ty % g == 0 and tx * g <= WGPS] or [4])

    def make(i):
        a, sa, da = gen_op('fp4', M, K, rows, 100 + 7 * i)
        b, sb, db = gen_op('fp4', N, K, N, 200 + 7 * i)
        c = torch.full((rows, N), float('nan'), dtype=torch.bfloat16, device=DEV)   # the kernel stores whole tiles: C holds the padded rows (the contract's `c` extent)
        nat = dict(a=a, b=b, sa=sa, sb=sb, m=M, n=N, k=K)
        ours = dict(a=a, b=shuffle_weight_16x16(b) if brm else b, sa=shuffle_scale_f4(sa) if sshuf else sa, sb=shuffle_scale_f4(sb) if sshuf else sb, c=c, m=M, n=N, k=K)
        if persist:
            ours.update(tiles_y=ty, lg_tiles_x=tx.bit_length() - 1 if tx & (tx - 1) == 0 else 0, ystep=gys)
        return ours, nat, da, db
    ours, nat, da, db = make(0)
    grid = k.grid(ours) if persist else (N // bn, -(-M // bm), 1)
    ka = k.karg(**ours)
    k.run(ka, grid)
    torch.cuda.synchronize()
    ok, note = check_bf16(ours['c'][:M], da @ db.t())
    us = refus = None
    if dotime:
        nb = M * K * 0.5 + N * K * 0.5 + M * N * 2
        sets = [(ours, nat, da, db)] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_[0]) for s_ in sets], grid)
        note += f' {2 * M * N * K / (us[1] * 1e6):.0f} TFLOPS cold'
        key = ('a4w4', M, N, K)
        if key not in VENDOR_CACHE:
            try:
                from g1250_baselines import vendor_a4w4
                VENDOR_CACHE[key] = vendor_a4w4([(s_[1], s_[2], s_[3]) for s_ in sets], M, N, K)
            except Exception as e:
                print('    vendor baseline failed:', str(e).splitlines()[0][:140])
                VENDOR_CACHE[key] = None
        r = VENDOR_CACHE[key]
        if r:
            refus = (r[0], r[1])
            note += f' | vendor best: {r[2]}'
    record('G1', case, name, f'M={M} N={N} K={K}', ok, us, 'vendor', refus, note)


F4_SHAPES = {'S': (4, 4096, 7168), 'M': (128, 7168, 7168), 'L': (4096, 7168, 7168)}


def fam_f4(case, dotime):
    for c, (M, N, K) in F4_SHAPES.items():
        if '--shape' in sys.argv:   # --shape M,N,K: another shape for the cases (the generality sweeps of the dispatch rules)
            M, N, K = (int(x) for x in sys.argv[sys.argv.index('--shape') + 1].split(','))
        if want(case, c):
            names = sys.argv[sys.argv.index('--k') + 1].split(',') if '--k' in sys.argv else F4_DEFAULT[c]
            for nm in names:
                if have(nm):
                    f4_case(c, M, N, K, nm, dotime)


# ---------------------------------------------------------------------------------------------------------------------------------------------- #5 batched GEMM
BMM_SHAPES = [('S', 16, 32, 512, 128), ('M', 32, 64, 512, 128), ('L', 64, 1024, 128, 512)]


def bmm_case(kind, case, B, M, N, K, tile, dotime):
    fp8 = kind == 'a8w8'
    name = f'bmm_a8w8_mxfp8_g1250_{tile}' if fp8 else f'bmm_a16w16_bf16_g1250_{tile}'
    tile = tile.partition('_')[0]
    bm, bn = tile_dims(tile)
    if '_etdm' in name and M % bm != 0:
        return
    rows = ceil_to(M, bm)
    g_xcd = 4 if bm >= 256 else 8
    if '_xcd' in name and (M != rows or (rows // bm) % g_xcd != 0 or B % 8 != 0):
        return
    k = Kern(name)
    kind_ = 'fp8' if fp8 else 'bf16'
    es = 1 if fp8 else 2

    def make(i):
        a, sa, da = gen_op(kind_, M, K, rows, 300 + 7 * i, batch=B)
        b, sb, db = gen_op(kind_, N, K, N, 400 + 7 * i, batch=B)
        if fp8 and '_bps' in name:
            b = shuffle_weight_16x16(b)   # the pre-shuffled weight (the vendor `shuffle_weight`), per batch
        if fp8 and '_ssh' in name:
            sa = torch.stack([shuffle_scale_f4(sa[bi]) for bi in range(B)]).contiguous()
            sb = torch.stack([shuffle_scale_f4(sb[bi]) for bi in range(B)]).contiguous()
        c = torch.full((B, M, N), float('nan'), dtype=torch.bfloat16, device=DEV)
        kw = dict(a=a, b=b, c=c, m=M, n=N, k=K, bsa=rows * K * es, bsb=N * K * es, bsc=M * N * 2)
        if fp8:
            kw.update(sa=sa, sb=sb, bssa=rows * K // 32, bssb=N * K // 32)
        return kw, da, db
    kw, da, db = make(0)
    bmm_syms = {'MYG': (rows // bm) // g_xcd, 'BT8': B // 8} if '_xcd' in name else {'BT': B}
    grid = k.grid(kw, syms=bmm_syms)
    ka = k.karg(**kw)
    k.run(ka, grid)
    torch.cuda.synchronize()
    ref = torch.einsum('bmk,bnk->bmn', da, db)
    ok, note = check_bf16(kw['c'], ref)
    us = refus = None
    if dotime:
        nb = B * (M * K + N * K) * es + B * M * N * 2
        sets = [(kw, da, db)] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_[0]) for s_ in sets], grid)
        note += f' {2 * B * M * N * K / (us[1] * 1e6):.1f} TFLOPS cold'
        r = bmm_baseline(kind, sets, B, M, N, K)
        refus = r and (r[0], r[1])
        note += f' | vendor best: {r[2]}' if r else ''
    record('G1', case, name, f'B={B} M={M} N={N} K={K}', ok, us, 'vendor', refus, note)


def bmm_baseline(kind, sets, B, M, N, K):
    """The best of torch.bmm (hipBLASLt) of the dequantized / bf16 operands and, for a8w8, FlyDSL batched_gemm_a8w8 (gfx1250)."""
    from g1250_baselines import best_of, vendor_bmm_a8w8
    cands = []
    fns = []
    res = None
    try:   # the vendor hipBLASLt call may fail (or fault) on a shape: it is a baseline only, so the sweep goes on without it
        for kw, da, db in sets:
            a, b = bf16(da), bf16(db)
            fns.append(lambda a=a, b=b: torch.bmm(a, b.transpose(1, 2)))
        cands.append(('hipBLASLt torch.bmm', fns))
        res = best_of(cands, 'bmm')
    except Exception as e:
        print('    hipBLASLt torch.bmm baseline failed:', str(e).splitlines()[0][:120] if str(e) else type(e).__name__)
    if kind == 'a8w8':
        try:
            fl = vendor_bmm_a8w8(sets, B, M, N, K)
            if fl and (res is None or fl[1] < res[1]):
                res = fl
        except Exception as e:
            print('    FlyDSL bmm baseline failed:', str(e).splitlines()[0][:120])
    return res


# --fast-bmm (silicon-validated, no win: 64x64_r3_bps 5.20 us vs the shipped 64x128 5.37 us cold, FlyDSL ~3.5 us; stays opt-in): `dispatch::g1250_bmm_fast_plan` - the 4-slot ring with the pre-shuffled weight on the 64x64 tile (256 workgroups) at the `L` shape of the task
# (`B = 128, M = 64, N = 128, K = 512`: shipped 8.7 us, FlyDSL 6.2 us) against the shipped tiles and the other fast tiles
BMM_FAST_SHAPES = [('L', 128, 64, 128, 512), ('L2', 64, 1024, 128, 512)]
BMM_FAST_TILES = ('64x128', '128x128', '64x64_r4_bps', '64x64_r3_bps', '64x64_bps', '32x128_r4_bps', '64x128_r4_bps', '64x128w4_r4_bps', '64x64_r4', '128x128_r4_bps')


def fam_bmm(case, dotime):
    if '--fast-bmm' in sys.argv:
        for c, B, M, N, K in BMM_FAST_SHAPES:
            if want(case, c) or (case == 'L' and c == 'L2'):
                for tile in (sys.argv[sys.argv.index('--v') + 1].split(',') if '--v' in sys.argv else BMM_FAST_TILES):   # --v tile,tile,...: other tiles / options
                    bmm_case('a8w8', c, B, M, N, K, tile, dotime)
        return
    for c, B, M, N, K in BMM_SHAPES:
        if not want(case, c):
            continue
        for kind in ('a8w8', 'a16w16'):
            for tile in ('32x128', '64x128', '128x128', '128x128_r3', '64x128_r3'):
                bmm_case(kind, c, B, M, N, K, tile, dotime)


# ---------------------------------------------------------------------------------------------------------------------------------------------- #4b router GEMV
def router_case(case, M, N, K, bf16_out, dotime):
    name = f'router_gemv_bf16_g1250_n{N}_k{K}' + ('_bf16' if bf16_out else '')
    k = Kern(name)

    def make(i):
        x = randn_bf16(M, K, seed=11 + 10 * i)
        w = randn_bf16(N, K, seed=12 + 10 * i, scale=0.05)
        out = torch.full((M, N), float('nan'), dtype=torch.bfloat16 if bf16_out else torch.float32, device=DEV)
        return dict(x=x, w=w, out=out, m=M)
    kw = make(0)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    out1 = kw['out'].clone()
    kw['out'].fill_(float('nan'))
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    ref = kw['x'].float() @ kw['w'].float().t()
    o = kw['out'].float()
    err = (o - ref).abs()
    tol = (1e-2 if bf16_out else 2e-4) * ref.abs().max().item() + 1e-6
    bad = ((err > tol) | torch.isnan(o)).sum().item()
    det = torch.equal(out1, kw['out'])
    ok = bad == 0 and det
    note = f'out_of_tol={bad}/{ref.numel()} maxerr={err.max().item():.2e} bitwise_repeatable={det}'
    us = refus = None
    if dotime:
        nb = N * K * 2 + M * K * 2 + M * N * 4
        sets = [kw] + [make(i) for i in range(1, nsets_for(nb))]
        us = k.time([k.karg(**s_) for s_ in sets], grid)
        fns = [(lambda s=s: torch.matmul(s['x'], s['w'].t())) for s in sets]
        refus = (time_torch(fns, cold=False), time_torch(fns, cold=True))
        note += f' {nb / (us[1] * 1e3):.0f} GB/s cold'
    record('G1', case, name, f'M={M} N={N} K={K}', ok, us, 'hipBLASLt', refus, note)


def fam_router(case, dotime):
    for M in (1, 4, 16):
        if want(case, 'S'):
            for bo in (False, True):
                router_case('S', M, 384, 5120, bo, dotime)


# ---------------------------------------------------------------------------------------------------------------------------------------------- epilogues (#2)
def epi_case(case, M, N, K, tile, epi, dotime=False, fam='a8w8'):
    base, ak, bk, kslot = FAM[fam]
    name = f'{base}_g1250_{tile}{epi}'
    k = Kern(name)
    bm, bn = tile_dims(tile)
    rows = ceil_to(M, bm)
    a, sa, da = gen_op(ak, M, K, rows, 500)
    b, sb, db = gen_op(bk, N, K, N, 501)
    g = torch.Generator(device=DEV).manual_seed(502)
    bias = bf16(torch.randn(N, generator=g, device=DEV))
    res = bf16(torch.randn(M, N, generator=g, device=DEV))
    kw = dict(a=a, b=b, sa=sa, sb=sb, m=M, n=N, k=K)
    if epi in ('_bias', '_bias_add'):
        kw.update(c=torch.full((M, N), float('nan'), dtype=torch.bfloat16, device=DEV), bias=bias)
        if epi == '_bias_add':
            kw['res'] = res
    else:
        mx = 'fp8' if epi == '_qfp8' else 'fp4'
        q = torch.full((M, N if mx == 'fp8' else N // 2), 0xAA, dtype=torch.uint8, device=DEV)
        qs = torch.full((M, N // 32), 0xAA, dtype=torch.uint8, device=DEV)
        kw.update(c=q, qscale=qs)
    grid = k.grid(kw)
    k.run(k.karg(**kw), grid)
    torch.cuda.synchronize()
    y = da @ db.t()
    if epi in ('_bias', '_bias_add'):
        y = y + bias.float() + (res.float() if epi == '_bias_add' else 0)
        ok, note = check_bf16(kw['c'], y)
    else:
        ok, note = check_mx(y, kw['c'], kw['qscale'], mx, name, extra_abs=5e-4 * y.pow(2).mean().sqrt().item())   # + the WMMA accumulation noise
    us = None
    if dotime:
        us = k.time([k.karg(**kw)], grid)
    record('G1', case, name, f'M={M} N={N} K={K}', ok, us, '-', None, note)


def fam_epi(case, dotime):
    for c, M, N, K, tile in (('S', 16, 2560, 5120, '32x128'), ('M', 128, 4608, 5120, '128x128')):
        if want(case, c):
            for epi in ('_bias', '_bias_add', '_qfp8', '_qfp4'):
                epi_case(c, M, N, K, tile, epi, dotime)
