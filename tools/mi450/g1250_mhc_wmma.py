"""Host side of the WMMA mHC kernels `hc_sinkhorn_wmma_g1250_hc4_d<D>[_s<SPLIT>][_rmsnorm_mxfp8[_preshuf]]` (docs/g1250-moe-mhc.md section 4.3): the prepacked bf16 hi / lo `hc_fn`, the
launch split rule, the workspace / counter shapes, and a CPU model of the kernel's lane mapping (`python3 g1250_mhc_wmma.py` runs it: no GPU).

`pack_fn(fn, d)` is done ONCE at weight-load time (like a pre-shuffled GEMM weight; never inside a timed loop).
"""
import sys

import numpy as np

try:
    import torch
except ImportError:   # the mega model below (numpy only) runs without it
    torch = None

WGPS = 256   # the WGPs of one MI450: every CTA of a token tile must be resident (tiles x split <= WGPS)


def wmma_split(t, wgps=WGPS):
    """The column split of the single-launch form: the largest of 1, 2, .., 32 with `tiles x split <= wgps` (T = 2 and 128: 32; 4096: 1)."""
    tiles = -(-t // 16)
    s = 1
    while s < 32 and tiles * s * 2 <= wgps:
        s *= 2
    return s


def wmma_name(d, split, quant=False, preshuf=False):
    return f'hc_sinkhorn_wmma_g1250_hc4_d{d}' + (f'_s{split}' if split > 1 else '') + ('_rmsnorm_mxfp8' if quant else '') + ('_preshuf' if preshuf else '')


def mega_name(d, split, quant=False, preshuf=False, lo=False, xr=''):
    return f'hc_mega_wmma_g1250_hc4_d{d}' + (f'_s{split}' if split > 1 else '') + ('_rmsnorm_mxfp8' if quant else '') + ('_preshuf' if preshuf else '') + ('_xr' + str(xr) if xr else '') + ('_v256' if lo else '')


MEGA_LDS_LIMIT = 326_000   # `g1250_mega::MG_LDS_LIMIT`
WM_TOT_BYTES, WM_TOTP_BYTES = 4096, 2048


def mega_lds_bytes(d, split, slots):
    """`MegaCfg::lds_with`: 8 waves x (`slots` input slots of 5 x 16 rows x 80 B + the operand slot of 4 x 16 rows x 80 B) + the staged collapse `16 (2 D / split + 16)` + the totals"""
    return 8 * (slots * 5 * 16 * 80 + 4 * 16 * 80) + 16 * (2 * (d // split) + 16) + WM_TOT_BYTES + (WM_TOTP_BYTES if split > 1 else 0)


def mega_ring_slots(d, split):
    """`MegaCfg::ring_slots`: two input slots per wave when they fit, else one (D = 7168 at split 1)"""
    return 2 if mega_lds_bytes(d, split, 2) <= MEGA_LDS_LIMIT else 1


def mega_chunk_schedule(iters, nslots):
    """The input ring of one wave's column loop (`mega_main_stage`: prologue issues, the rolled loop of two steps per pass, the two peeled tail steps), as events: every chunk is issued into a slot, waited for,
    read exactly once from the slot it was issued to, in order, and a slot is refilled only after its previous chunk was read (`read_in` completes its reads before the refill is issued); nothing is left in flight."""
    assert iters >= 1 and (iters <= 2 or iters % 2 == 0)
    content = [None] * nslots          # chunk issued into the slot and not yet read
    inflight, order = [], []

    def issue(c, s):
        assert content[s] is None, f'chunk {c} issued into slot {s} while chunk {content[s]} is unread'
        content[s] = c
        inflight.append(c)

    def step(it, first_issue_after_read=None):
        s = it % nslots
        # wait: the slot's own chunk has landed (a 2-slot ring leaves the other slot's copies in flight, a 1-slot ring waits for all)
        assert content[s] == it, f'step {it} reads slot {s} holding {content[s]}'
        if nslots == 1:
            inflight.clear()
        else:
            inflight[:] = [c for c in inflight if c > it]
        order.append(it)
        content[s] = None              # read_in done
        if first_issue_after_read is not None and first_issue_after_read < iters:
            issue(first_issue_after_read, s)

    issue(0, 0)
    if iters > 1 and nslots == 2:
        issue(1, 1)
    if iters <= 2:
        for u in range(iters):
            step(u, (u + 1) if nslots == 1 and u + 1 < iters else None)
    else:
        for m in range(iters // 2 - 1):
            for u in range(2):
                it = 2 * m + u
                step(it, it + nslots)
        for u in range(2):
            it = iters - 2 + u
            step(it, (it + 1) if nslots == 1 and u + 1 < 2 else None)
    assert order == list(range(iters)), order
    assert all(c is None for c in content), content
    return order


def pk_fma(a, b, c):
    """`v_pk_fma_f32` per lane: the product and the sum rounded once to f32"""
    return ((a.astype(np.float64) * b.astype(np.float64)) + c.astype(np.float64)).astype(np.float32)


def model_mix(rng, lo):
    """The elementwise pass of one chunk step (`mega_main_stage`, pairs of two rows): `h_out_j = post_j sub + sum_h comb[h][j] h_in_h`, the collapse `x = sum_j pre_j h_out_j` (both in the shipped per-element order),
    the sums of squares of `h_out` and of the bf16-rounded `x`. `lo`: the mix accumulates stream by stream and each output row folds into the collapse / the sum of squares as it is produced (the sum of squares in j-major
    order); the shipped form unpacks everything first (e-major). Returns (h_out [4, 8, 2], x [8, 2], sum h_out^2 [2], sum x^2 [2], the float64 reference of the same)."""
    bf = lambda a: (a.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)   # truncation to bf16 values (inputs are bf16 data)
    h = bf(rng.standard_normal((4, 8, 2)) * 2)
    sub = bf(rng.standard_normal((8, 2)))
    post = rng.standard_normal((4, 2)).astype(np.float32)
    comb = rng.standard_normal((4, 4, 2)).astype(np.float32)     # [h][j]
    pre = rng.standard_normal((4, 2)).astype(np.float32)
    rnd = lambda a: ((a.astype(np.float32).view(np.uint32) + np.uint32(0x7FFF) + ((a.astype(np.float32).view(np.uint32) >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)   # bf16 round to nearest even
    vals = np.zeros((4, 8, 2), np.float32)
    if lo:
        for j in range(4):
            vals[j] = sub * post[j]
        for hh in range(4):
            for j in range(4):
                vals[j] = pk_fma(h[hh], comb[hh][j], vals[j])
    else:
        for j in range(4):
            t = sub * post[j]
            for hh in range(4):
                t = pk_fma(h[hh], comb[hh][j], t)
            vals[j] = t
    rf = rnd(vals)
    coll = np.zeros((8, 2), np.float32)
    sr = np.zeros(2, np.float32)
    if lo:
        for j in range(4):
            for e in range(8):
                coll[e] = rf[j][e] * pre[0] if j == 0 else pk_fma(rf[j][e], pre[j], coll[e])
                sr = pk_fma(rf[j][e], rf[j][e], sr)
    else:
        for e in range(8):
            t = rf[0][e] * pre[0]
            for j in range(1, 4):
                t = pk_fma(rf[j][e], pre[j], t)
            coll[e] = t
            for j in range(4):
                sr = pk_fma(rf[j][e], rf[j][e], sr)
    y = rnd(coll)
    sx = np.zeros(2, np.float32)
    for e in range(8):
        sx = pk_fma(y[e], y[e], sx)
    # float64 reference
    v64 = np.zeros((4, 8, 2))
    for j in range(4):
        v64[j] = sub.astype(np.float64) * post[j] + sum(h[hh].astype(np.float64) * comb[hh][j] for hh in range(4))
    return rnd(vals), rf, y, sr, sx, (v64, (rf.astype(np.float64) ** 2).sum((0, 1)))


def pack_fn(fn, d):
    """`hc_fn` f32 [24, 4 d] -> the A operands of the WMMA kernels: a bf16 tensor [4 streams, d / 32 blocks, 3 operands, 32 lanes, 16] (384 d bytes).

    hi = bf16(fn), lo = bf16(fn - hi). Operand 0 = hi of the projections 0 .. 15, operand 1 = lo of 0 .. 15, operand 2 = rows 0 .. 7: hi of the projections 16 .. 23, rows 8 .. 15: lo of 16 .. 23.
    Lane `l` (row `l % 16`, half `l / 16`) holds the 16 columns `32 kb + 16 half + e` of the stream (the B operand, h_in, has the same K mapping)."""
    assert fn.shape == (24, 4 * d) and fn.dtype == torch.float32 and d % 32 == 0
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.float()).to(torch.bfloat16)
    hi, lo = hi.reshape(24, 4, d), lo.reshape(24, 4, d)
    ops = torch.stack([hi[:16], lo[:16], torch.cat([hi[16:], lo[16:]], 0)])          # [3, 16, 4, d]
    ops = ops.reshape(3, 16, 4, d // 32, 2, 16)                                      # [op, row, j, kb, half, e]
    return ops.permute(2, 3, 0, 4, 1, 5).contiguous()                                # [j, kb, op, half, row, e]


def alloc_split(t, d, split, dev):
    """(ws, ctr) of the split forms: the flat f32 partial workspace (two slabs: `tiles x split` slots of 16 x 32 projection partials, then `tiles x split` slots of 16 sums of squares of x_next;
    NaN: an unwritten partial shows) and the u32 arrival counters [tiles, 32], zeroed ONCE (the kernel never resets them: a launch adds `split` to each used word). The counters belong to ONE
    (shape, split): never share them between splits, never run a partial grid (a 1-CTA launch) on them without zeroing them again, and keep tiles x split <= the visible WGPs."""
    tiles = -(-t // 16)
    ws = torch.full((tiles * split * 528,), float('nan'), dtype=torch.float32, device=dev)
    ctr = torch.zeros((tiles, 32), dtype=torch.int32, device=dev)
    return ws, ctr


# ---------------------------------------------------------------------------------------------------------------------------------- CPU model of the kernel's dataflow
def model_dots(h_in, fn, t, d):
    """(dots [t, 24], sumsq [t]) computed exactly like the projection stage: per (stream, block) the three WMMAs (A operands of `pack_fn`, B = h_in with the lane mapping, the hardware K order
    permuted differently from ours) and the Gram `h x h`, then the `RED` slot mapping of the reduce stage."""
    fnp = pack_fn(fn, d).float()                       # [4, kb, 3, half, row, 16]
    tiles = -(-t // 16)
    hp = torch.zeros(tiles * 16, 4, d, dtype=torch.float32)
    hp[:t] = h_in.float().reshape(t, 4, d)
    out = torch.zeros(tiles * 16, 25)
    kidx = torch.empty(2, 16, dtype=torch.long)    # hardware K index of (half, e): any bijection works (A and B use the same)
    for hf in range(2):
        for e in range(16):
            kidx[hf, e] = (e // 8) * 16 + hf * 8 + e % 8
    for tl in range(tiles):
        acc0 = torch.zeros(16, 16)       # [m, n]
        acc1 = torch.zeros(16, 16)
        sq = torch.zeros(16, 16)
        for j in range(4):
            for kb in range(d // 32):
                hb = hp[tl * 16:(tl + 1) * 16, j, kb * 32:(kb + 1) * 32]      # [token n, 32 columns]
                # B frag of lane (n, half): columns 16 half + e; the matrix B[k, n] with k = hardware index of (half, e)
                B = torch.zeros(32, 16)
                for hf in range(2):
                    for e in range(16):
                        B[kidx[hf, e]] = hb[:, 16 * hf + e]
                mats = []
                for op in range(3):
                    A = torch.zeros(16, 32)   # [m, k]
                    for hf in range(2):
                        for e in range(16):
                            A[:, kidx[hf, e]] = fnp[j, kb, op, hf, :, e]
                    mats.append(A)
                acc0 += mats[0] @ B + mats[1] @ B
                acc1 += mats[2] @ B
                Ah = B.t().contiguous()       # A = h: row m = token, k as B
                sq += Ah @ B
        # the RED / reduce mapping: acc0 slot m (projection m), acc1 hi rows 0..7 -> projections 16 + m, lo rows 8..15 -> 16 + m - 8, Gram diagonal
        for n in range(16):
            for s in range(24):
                if s < 16:
                    v = acc0[s, n]
                else:
                    v = acc1[s - 16, n] + acc1[s - 16 + 8, n]
                out[tl * 16 + n, s] = v
            out[tl * 16 + n, 24] = sq[n, n]
    return out[:t, :24], out[:t, 24]


def ws_written(ws, t, split, quant):
    """Every partial slot of the workspace was written (no NaN left): slab 1 always, slab 2 (the x_next sums of squares) for the quantized forms."""
    n1 = -(-t // 16) * split * 512
    return (not torch.isnan(ws[:n1]).any().item()) and (not quant or not torch.isnan(ws[n1:]).any().item())


def selftest(d=256, t=21):
    g = torch.Generator().manual_seed(5)
    h = (torch.randn(t, 4, d, generator=g)).to(torch.bfloat16)
    fn = torch.randn(24, 4 * d, generator=g) * 0.02
    dots, ss = model_dots(h, fn, t, d)
    hf = h.float().reshape(t, 4 * d)
    ref_d = hf @ fn.t()
    ref_s = (hf * hf).sum(-1)
    e1 = ((dots - ref_d).abs().max() / ref_d.abs().max()).item()
    e2 = ((ss - ref_s).abs().max() / ref_s.abs().max()).item()
    # the hi / lo pair reproduces fn to ~2^-17 relative: the projection error is f32 accumulation level
    assert e1 < 1e-5 and e2 < 1e-6, (e1, e2)
    assert tuple(pack_fn(fn, d).shape) == (4, d // 32, 3, 2, 16, 16) and pack_fn(fn, d).numel() * 2 == 384 * d
    assert [wmma_split(t) for t in (1, 2, 128, 1024, 4096)] == [32, 32, 32, 4, 1], [wmma_split(t) for t in (1, 2, 128, 1024, 4096)]
    print(f'g1250_mhc_wmma selftest: dots rel err {e1:.2e}, sumsq rel err {e2:.2e}, splits ok')


def mega_selftest():
    # (1) the LDS budget: the shipped two-slot kernels keep their sizes (the compiled kernels' `.group_segment_fixed_size`: D = 5120 split 1 311,552 B, split 32 154,880 B), D = 7168 at split 1 takes ONE input slot and fits
    assert mega_lds_bytes(5120, 1, 2) == 311552 and mega_ring_slots(5120, 1) == 2
    assert mega_lds_bytes(5120, 32, 2) == 154880 and mega_ring_slots(5120, 32) == 2
    assert mega_lds_bytes(7168, 1, 2) == 377088 > MEGA_LDS_LIMIT and mega_ring_slots(7168, 1) == 1
    assert mega_lds_bytes(7168, 1, 1) == 325888 <= 320 * 1024 and mega_ring_slots(7168, 32) == 2
    for d in (256, 512, 1024, 2560, 5120, 5568, 7168):
        for split in (1, 2, 4, 8, 16, 32):
            if d % (32 * split) == 0:
                assert mega_lds_bytes(d, split, mega_ring_slots(d, split)) <= MEGA_LDS_LIMIT, (d, split)
    # (2) the input ring schedule of one wave (every chunk once, in order, no slot refilled before it was read): the chunk counts of the kernels (D / split / 32 chunks over 8 waves, groups of 4 chunks at split 1)
    seen = []
    for d, split in ((256, 1), (512, 1), (1024, 1), (5120, 1), (7168, 1), (5120, 32), (7168, 32), (7168, 4)):
        nch = d // split // 32
        iters = -(-nch // 8)
        slots = mega_ring_slots(d, split)
        if iters <= 2 or iters % 2 == 0:
            mega_chunk_schedule(iters, slots)
            seen.append((d, split, iters, slots))
    for iters in (1, 2, 4, 6, 20, 28):
        for slots in (1, 2):
            mega_chunk_schedule(iters, slots)
    # (3) the low-register mix: the same h_out / collapse as the shipped pass bit for bit (per-element operation order kept), the sums of squares equal within f32 rounding of a 32-term sum, both against float64
    rng = np.random.default_rng(21)
    worst_ss = 0.0
    for _ in range(200):
        seed = int(rng.integers(1 << 30))
        s, l = model_mix(np.random.default_rng(seed), lo=False), model_mix(np.random.default_rng(seed), lo=True)
        assert np.array_equal(s[0], l[0]) and np.array_equal(s[1], l[1]) and np.array_equal(s[2], l[2]), 'h_out / collapse differ'
        assert np.array_equal(s[4], l[4]), 'sum x^2 differs'
        v64, ss64 = s[5]
        worst_ss = max(worst_ss, float(np.abs(l[3].astype(np.float64) - ss64).max() / ss64.max()), float(np.abs(s[3].astype(np.float64) - ss64).max() / ss64.max()))
    assert worst_ss < 2e-6, worst_ss
    print(f'g1250_mhc_wmma mega selftest: LDS budget ok (D = 7168 split 1: 1 input slot, 325,888 B), input ring schedules ok ({len(seen)} kernel shapes + 12 synthetic), low-register mix == shipped mix bit-exact (h_out, collapse, sum x^2), sum h_out^2 within {worst_ss:.1e} of float64 (200 draws)')


if __name__ == '__main__':
    mega_selftest()
    if torch is not None:
        selftest()
    else:
        print('torch not installed: the WMMA projection selftest is skipped')
    sys.exit(0)
