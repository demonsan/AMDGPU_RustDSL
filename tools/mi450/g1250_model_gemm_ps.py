"""CPU model of the pre-shuffled-B (`_bps`) and persistent (`_ps`) forms of the gfx1250 TDM + WMMA GEMM (docs/g1250-gemm-compose.md, section 6): numpy float64, no GPU, no torch needed.

What it checks (the kernel's own address arithmetic, restated line for line from `amdgpu_stage::gemm::tdm_mx`):

1. the B pre-shuffle layout. `shuffle_weight_16x16` is the vendor's `shuffle_weight(x, layout=(16, 16))` on the bytes of a row (`x.view(N / 16, 16, K / 32, 2, 16).permute(0, 2, 3, 1, 4)`); the kernel's
   `bpre_offset` (`[N / 16][K bytes / 16][16][16]`) is asserted equal to it for FP8 (K bytes = K) and FP4 (K bytes = K / 2) B.
2. the lane program of one workgroup tile over a K loop: every wave's TDM slice of the pre-shuffled B (a tensor row = a 16-row block of a K slot, `16 b_bytes` contiguous bytes, no LDS pad; stride
   `16 kb_b`; K offset `16 koff_bytes`), of A (rows of `a_bytes` + 16-byte pad), and of the E8M0 scales is copied into an LDS image; the lanes then read their fragments with the kernel's addresses
   (`bbase = wj tn 16 b_by + 256 h + 16 m`, block `j` at `16 j b_by`, atom `s` at `16 s bsub`, chunk `c` at `512 c`; `abase = (wi tm 16 + m) apitch + 16 h`, chunk `c` at `32 c`) and the model of the scaled
   `16x16x128` atom (lane `(h, m)` holds row `m`, K bytes `16 h + 32 c`; one E8M0 byte per 32 K) accumulates the tile. The tile is compared with `dequant(A) dequant(B)^T` (float64) for a8w8, a8w4, a4w4
   (K 128 / 256 per slot, `_k2`), tiles 64x64, 32x128, 64x128w4, 128x128w4, 256x256w4 (4-wave 2 x 2 tiles included: 8 x 8 blocks per wave) and a ring of 2 .. 4 slots.
2b. the operand-SWAPPED tile program of the `_etdm` epilogue (`MxGemmCfg::etdm`: `D^T = B A^T`, the atom's A operand is the B fragment, its B operand the A fragment; the FP8 x FP4 `a8w4` form is issued as
   `v_wmma_scale_f32_16x16x128_f8f6f4 .. matrix_a_fmt:MATRIX_FMT_FP4` = `WmmaKind::ScaleF4F8_16x16x128`: A 8 dwords (FP4), B 16 dwords (FP8)): the accumulators are `C^T` blocks; the lane `(h, m)` of block `(i, j)`
   holds `C[16 i + m, 16 j + 8 h .. + 8]`, which `epi_tdm_store_bf16_stage` packs to bf16 and stores with one 16-byte `ds_store_b128` at the row pitch `32 tn + 16`; the staged chunk is compared with the bf16 rounding of the float64
   reference (0 differences), as is the swapped tile itself (0.00e+00 against the float64 dequantisation reference).
3. the LDS plan of the planar B-first ring: every (A slot, B slot) pair of a K slot lies in different 64 KB LDS segments, the ring fits the 320 KiB.
4. the persistent tile walk: workgroup `(x, y)` of a `(TX, GYS)` grid takes the tile rows `y, y + GYS, ..` below `TY` (the kernel's loop: first row `y`, `ystep`, exit at `>= TY`, row clamped to
   `TY - 1`): every tile is visited exactly once for any `TX`, `TY` and any `GYS <= TY` (e.g. the DSv4 L shape: 28 x 16 tiles of 256 x 256 = 448 tiles, not a multiple of 256).

    python tools/mi450/g1250_model_gemm_ps.py        # exits 1 on any mismatch
"""
import itertools
import sys

import numpy as np

SEG = 64 * 1024
LDS_LIMIT = 320 * 1024


# ---------------------------------------------------------------------------------------------------------------- number formats
def fp8_e4m3_table():
    t = np.zeros(256)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            t[b] = np.nan
        elif e == 0:
            t[b] = (-1) ** s * m / 8 * 2.0 ** -6
        else:
            t[b] = (-1) ** s * (1 + m / 8) * 2.0 ** (e - 7)
    return t


FP8 = fp8_e4m3_table()
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def e8m0(b):
    return 2.0 ** (b.astype(np.float64) - 127)


def dequant(raw, bits, scales):
    """raw: [rows, K bytes] uint8 -> [rows, K] float64 (FP4: low nibble = the even element), block-32 E8M0 `scales` [rows, K / 32]"""
    if bits == 8:
        v = FP8[raw]
    else:
        v = np.empty((raw.shape[0], raw.shape[1] * 2))
        v[:, 0::2] = FP4[raw & 15]
        v[:, 1::2] = FP4[raw >> 4]
    return v * np.repeat(e8m0(scales), 32, axis=1)


def rand_operand(rng, rows, k, bits):
    if bits == 8:
        raw = rng.integers(0, 256, (rows, k), dtype=np.uint8)
        raw[(raw & 0x7F) == 0x7F] = 0x38   # no NaN
    else:
        raw = rng.integers(0, 256, (rows, k // 2), dtype=np.uint8)
    return raw


# ---------------------------------------------------------------------------------------------------------------- 1. the pre-shuffle layout
def shuffle_weight_16x16(raw):
    """the vendor `shuffle_weight(x, layout=(16, 16))` on a [N, K bytes] byte matrix"""
    n, kb = raw.shape
    return raw.reshape(n // 16, 16, kb // 32, 2, 16).transpose(0, 2, 3, 1, 4).reshape(n, kb)


def bpre_offset(n, kb, k_bytes):
    """`amdgpu_stage::gemm::tdm_mx::bpre_offset`"""
    return (n // 16) * 16 * k_bytes + (kb // 16) * 256 + (n % 16) * 16 + kb % 16


def check_layout(rng):
    for n, kb in [(16, 64), (64, 128), (48, 512), (256, 1024)]:
        raw = rng.integers(0, 256, (n, kb), dtype=np.uint8)
        sh = shuffle_weight_16x16(raw).reshape(-1)
        mine = np.empty(n * kb, np.uint8)
        for r in range(n):
            for c in range(kb):
                mine[bpre_offset(r, c, kb)] = raw[r, c]
        assert (sh == mine).all(), f"bpre_offset != shuffle_weight for {n}x{kb}"
    return "bpre_offset == shuffle_weight(layout=(16, 16)) on FP8 / FP4 byte rows"


# ---------------------------------------------------------------------------------------------------------------- 2. the tile program
KINDS = {
    # name: (a_bits, b_bits, K per slot, atoms per slot, A dwords, B dwords)
    "a8w8": (8, 8, 128, 1, 16, 16),
    "a8w4": (8, 4, 128, 1, 16, 8),
    "a4w4": (4, 4, 256, 2, 8, 8),
    "a8w8_k2": (8, 8, 256, 2, 16, 16),
    "a8w4_k2": (8, 4, 256, 2, 16, 8),
}
TILES = {  # name: (bm, bn, wm, wn)
    "32x128": (32, 128, 2, 2),
    "64x64": (64, 64, 2, 2),
    "64x128w4": (64, 128, 2, 2),
    "128x128w4": (128, 128, 2, 2),
    "256x256w4": (256, 256, 2, 2),
    "128x256w4": (128, 256, 2, 2),
    "64x128": (64, 128, 2, 4),
}


def lds_plan(kind, tile, slots, bpre):
    """the LDS byte offsets of the ring (`build_mx_gemm`): planar B / A / (SA, SB interleaved per slot), or the shipped interleaved ring group"""
    ab, bb, ks, nsub, adw, bdw = KINDS[kind]
    bm, bn, wm, wn = TILES[tile]
    a_by, b_by = ks * ab // 8, ks * bb // 8
    s_by = 4 * nsub
    a_pitch, b_pitch = a_by + 16, b_by + (0 if bpre else 16)
    sz = dict(A=bm * a_pitch, B=bn * b_pitch, SA=bm * s_by, SB=bn * s_by)
    al = lambda x: (x + 15) // 16 * 16
    plan = {}
    at = 0
    order = ["B", "A"] if bpre else ["A", "B"]
    if bpre:
        for r in order:
            plan[r] = [at + s * al(sz[r]) for s in range(slots)]
            at += slots * al(sz[r])
        for s in range(slots):
            pass
        plan["SA"] = [at + s * (al(sz["SA"]) + al(sz["SB"])) for s in range(slots)]
        plan["SB"] = [plan["SA"][s] + al(sz["SA"]) for s in range(slots)]
        at += slots * (al(sz["SA"]) + al(sz["SB"]))
    else:
        grp = al(sz["A"]) + al(sz["B"]) + al(sz["SA"]) + al(sz["SB"])
        for s in range(slots):
            o = s * grp
            plan.setdefault("A", []).append(o)
            plan.setdefault("B", []).append(o + al(sz["A"]))
            plan.setdefault("SA", []).append(o + al(sz["A"]) + al(sz["B"]))
            plan.setdefault("SB", []).append(o + al(sz["A"]) + al(sz["B"]) + al(sz["SA"]))
        at = slots * grp
    return plan, sz, at


def check_lds(kind, tile, slots):
    plan, sz, total = lds_plan(kind, tile, slots, True)
    assert total <= LDS_LIMIT, f"{kind} {tile} x{slots}: {total} B > 320 KiB"
    if slots * sz["B"] < SEG:
        return total, False   # the whole B ring is inside segment 0 (a small tile): nothing to separate
    for s in range(slots):
        wa = set(range(plan["A"][s] // SEG, (plan["A"][s] + sz["A"] - 1) // SEG + 1))
        wb = set(range(plan["B"][s] // SEG, (plan["B"][s] + sz["B"] - 1) // SEG + 1))
        assert not (wa & wb), f"{kind} {tile} slot {s}: A in segments {wa}, B in {wb}"
    return total, True


def check_carry_lds(kind):
    """`MxGemmCfg::carry` (`_carry`): the 4-slot planar ring with the A and B slots padded to `carry_slot_min` bytes (half of one epilogue chunk's staging region of 4 waves x 4 block rows x 16 rows x 272 B). The staging
    chunk 0 lies over the A ring's slots 2 and 3, chunk 1 over the B ring's: both inside the dead slots, disjoint from slots 0 and 1 of EVERY ring (the next tile's carried K slots), the whole ring <= 320 KiB."""
    tile, slots = "256x256w4", 4
    plan, sz, total = lds_plan(kind, tile, slots, True)
    nw, pitch, cb = 4, 32 * 8 + 16, 4
    need = nw * cb * 16 * pitch
    smin = (need // 2 + 15) // 16 * 16
    padded = {r: max(sz[r], smin) if r in ("A", "B") else sz[r] for r in sz}
    al = lambda x: (x + 15) // 16 * 16
    # the planar plan with the padded A / B slot sizes (B ring first, then A, then the scale tiles)
    at, p = 0, {}
    for r in ("B", "A"):
        p[r] = [at + s * al(padded[r]) for s in range(slots)]
        at += slots * al(padded[r])
    p["SA"] = [at + s * (al(sz["SA"]) + al(sz["SB"])) for s in range(slots)]
    p["SB"] = [p["SA"][s] + al(sz["SA"]) for s in range(slots)]
    at += slots * (al(sz["SA"]) + al(sz["SB"]))
    assert at <= LDS_LIMIT, f"{kind}: carry LDS {at} > 320 KiB"
    regions = {"EPIW0": (p["A"][2], p["A"][2] + 2 * al(padded["A"])), "EPIW1": (p["B"][2], p["B"][2] + 2 * al(padded["B"]))}
    for name, (lo, hi) in regions.items():
        assert hi - lo >= need, f"{kind} {name}: {hi - lo} B < {need} B"
        for r in ("A", "B", "SA", "SB"):
            for s in (0, 1):
                a, b = p[r][s], p[r][s] + padded[r]
                assert hi <= a or b <= lo, f"{kind} {name} overlaps the carried slot {s} of {r}"
    assert regions["EPIW0"][1] <= regions["EPIW1"][0] or regions["EPIW1"][1] <= regions["EPIW0"][0], "the two chunk regions overlap"
    return at, need


LAST = {}

# the dwords of the atom's A / B operand per issued form (`WmmaKind::{a,b}_dwords`): the swapped FP8 x FP4 atom is FP4 (8 dwords) x FP8 (16 dwords)
ATOM_DWORDS = {"F8F8": (16, 16), "F8F4": (16, 8), "F4F8": (8, 16), "F4F4": (8, 8)}


def bf16_bits(x):
    """round-to-nearest-even bf16 of float64 values (through float32), as the uint16 bits `v_cvt_pk_bf16_f32` produces"""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def etdm_stage_image(acc_blocks, tm, tn, pitch, cb=4):
    """the epilogue's staging of ONE wave (`epi_tdm_store_bf16_stage`): per chunk of `cb` block rows the lane (h, m) of block (i, j) stores its 8 accumulator values (= C[16 i + m, 16 j + 8 h + v]: the swapped
    accumulator holds C^T) as 8 packed bf16 = ONE 16-byte store at `(16 ii + m) pitch + 32 j + 16 h`; returns the chunk images [chunks][cb 16 pitch bytes]"""
    chunks = []
    for c in range(tm // cb):
        img = np.zeros(cb * 16 * pitch, np.uint8)
        for ii in range(cb):
            for j in range(tn):
                dt = acc_blocks[(c * cb + ii) * tn + j]   # the D^T block: dt[v + 8 h, m]
                for h, m in itertools.product(range(2), range(16)):
                    vals = dt[8 * h:8 * h + 8, m]
                    off = (16 * ii + m) * pitch + 32 * j + 16 * h
                    img[off:off + 16] = bf16_bits(vals).view(np.uint8)
        chunks.append(img)
    return chunks


def run_tile(rng, kind, tile, slots, bpre, nslots_k, gx=1, gy=1, unit=False, swap=False):
    """one workgroup tile (tile column gx, tile row gy) of C = A B^T over `nslots_k` K slots; returns (max abs error, tile size)"""
    ab, bb, ks, nsub, adw, bdw = KINDS[kind]
    bm, bn, wm, wn = TILES[tile]
    nw = wm * wn
    tm, tn = bm // (16 * wm), bn // (16 * wn)
    a_by, b_by = ks * ab // 8, ks * bb // 8
    s_by = 4 * nsub
    K = nslots_k * ks
    M, N = bm * (gy + 1), bn * (gx + 1)
    A = rand_operand(rng, M, K, ab)
    B = rand_operand(rng, N, K, bb)
    SA = rng.integers(125, 130, (M, K // 32), dtype=np.uint8)
    SB = rng.integers(125, 130, (N, K // 32), dtype=np.uint8)
    if unit:
        SA[:], SB[:] = 127, 127   # E8M0 127 = 2^0
    ref = dequant(A, ab, SA) @ dequant(B, bb, SB).T
    kb_a, kb_b, kb_s = K * ab // 8, K * bb // 8, K // 32
    Bg = shuffle_weight_16x16(B).reshape(-1) if bpre else B.reshape(-1)
    Ag, SAg, SBg = A.reshape(-1), SA.reshape(-1), SB.reshape(-1)
    plan, sz, total = lds_plan(kind, tile, slots, bpre)
    lds = np.zeros(total + 64, np.uint8)
    a_pitch, b_pitch = a_by + 16, b_by + (0 if bpre else 16)
    row0, col0 = gy * bm, gx * bn
    if swap:
        # `etdm`: the issued atom's A operand is the B fragment, its B operand the A fragment; the dwords must be the atom's (FP8 x FP4 -> FP4 x FP8 swaps the 16 / 8-dword operands)
        form = {(8, 8): "F8F8", (8, 4): "F8F4", (4, 4): "F4F4"}[(ab, bb)]
        sform = {"F8F8": "F8F8", "F8F4": "F4F8", "F4F4": "F4F4"}[form]
        assert ATOM_DWORDS[sform] == (ATOM_DWORDS[form][1], ATOM_DWORDS[form][0]) and ATOM_DWORDS[sform] == (bdw, adw), (kind, sform)
    acc = np.zeros((tm * tn, nw, 16, 16))   # [block][wave][row][col]
    rpa, rpb = bm // nw, bn // nw
    for t in range(nslots_k):
        slot = t % slots
        koff = t * ks
        # ---- the producer: every wave loads its slice of A, B, SA, SB (`MxGemmBody::stage`)
        for w in range(nw):
            # A: rows [row0 + w rpa, +rpa) x a_by bytes at the slot's K, LDS pitch a_pitch
            for r in range(rpa):
                src = (row0 + w * rpa + r) * kb_a + koff * ab // 8
                dst = plan["A"][slot] + (w * rpa + r) * a_pitch
                lds[dst:dst + a_by] = Ag[src:src + a_by]
            # B
            if bpre:
                # one tensor row = a 16-row block of the slot: 16 b_by contiguous bytes, stride 16 kb_b, K offset 16 koff bytes
                b_org = (col0 + w * rpb) * kb_b + 16 * (koff * bb // 8)
                for r in range(rpb // 16):
                    src = b_org + r * 16 * kb_b
                    dst = plan["B"][slot] + w * (rpb * b_pitch) + r * 16 * b_by
                    lds[dst:dst + 16 * b_by] = Bg[src:src + 16 * b_by]
            else:
                for r in range(rpb):
                    src = (col0 + w * rpb + r) * kb_b + koff * bb // 8
                    dst = plan["B"][slot] + (w * rpb + r) * b_pitch
                    lds[dst:dst + b_by] = Bg[src:src + b_by]
            for r in range(rpa):
                src = (row0 + w * rpa + r) * kb_s + koff // 32
                dst = plan["SA"][slot] + (w * rpa + r) * s_by
                lds[dst:dst + s_by] = SAg[src:src + s_by]
            for r in range(rpb):
                src = (col0 + w * rpb + r) * kb_s + koff // 32
                dst = plan["SB"][slot] + (w * rpb + r) * s_by
                lds[dst:dst + s_by] = SBg[src:src + s_by]
        # ---- the consumer: every lane of every wave reads its fragments with the kernel's addresses, the atom model accumulates
        ac, bc = adw // 4, bdw // 4
        asub, bsub = adw * 8, bdw * 8
        for w in range(nw):
            wi, wj = w // wn, w % wn
            for s in range(nsub):
                def frag(base, nchunk, step, epb):
                    """the 16 x 128 operand of a block: lane (h, m) reads `nchunk` 16-byte chunks at `base(h, m) + step c` and holds K bytes 16 h + 32 c of row m"""
                    out = np.zeros((16, 128))
                    for h, m in itertools.product(range(2), range(16)):
                        for c in range(nchunk):
                            addr = base(h, m) + step(c)
                            chunk = lds[addr:addr + 16]
                            kbyte = 16 * h + 32 * c
                            out[m, kbyte * epb:(kbyte + 16) * epb] = decode_chunk(chunk, epb)
                    return out
                # bbase / block offset / atom / chunk address (`build_mx_gemm`, `MxGemmBody::window`)
                bfrags, sbs = [], []
                for j in range(tn):
                    if bpre:
                        base = lambda h, m, j=j: plan["B"][slot] + wj * (tn * 16 * b_by) + 256 * h + 16 * m + j * 16 * b_by + s * 16 * bsub
                        step = lambda c: 512 * c
                    else:
                        base = lambda h, m, j=j: plan["B"][slot] + (wj * tn * 16 + m) * b_pitch + 16 * h + j * 16 * b_pitch + s * bsub
                        step = lambda c: 32 * c
                    bfrags.append(frag(base, bc, step, 2 if bb == 4 else 1))
                    sbs.append(np.array([int(lds[plan["SB"][slot] + (wj * tn * 16 + j * 16 + m) * s_by + 4 * s + q]) for m in range(16) for q in range(4)], np.uint8).reshape(16, 4))
                for i in range(tm):
                    abase = lambda h, m, i=i: plan["A"][slot] + (wi * tm * 16 + m) * a_pitch + 16 * h + i * 16 * a_pitch + s * asub
                    af = frag(abase, ac, lambda c: 32 * c, 2 if ab == 4 else 1)
                    sa = np.array([int(lds[plan["SA"][slot] + (wi * tm * 16 + i * 16 + m) * s_by + 4 * s + q]) for m in range(16) for q in range(4)], np.uint8).reshape(16, 4)
                    for j in range(tn):
                        # the scaled atom: one E8M0 byte per 32 K of each row
                        sca = np.repeat(e8m0(sa), 32, axis=1)
                        scb = np.repeat(e8m0(sbs[j]), 32, axis=1)
                        if swap:
                            acc[i * tn + j, w] += (bfrags[j] * scb) @ (af * sca).T   # D^T = B A^T
                        else:
                            acc[i * tn + j, w] += (af * sca) @ (bfrags[j] * scb).T
    # ---- compare the tile
    worst = 0.0
    cmodel = np.zeros((bm, bn))
    for w in range(nw):
        wi, wj = w // wn, w % wn
        for i, j in itertools.product(range(tm), range(tn)):
            r0, c0 = row0 + wi * tm * 16 + i * 16, col0 + wj * tn * 16 + j * 16
            want = ref[r0:r0 + 16, c0:c0 + 16]
            got = acc[i * tn + j, w].T if swap else acc[i * tn + j, w]
            cmodel[wi * tm * 16 + i * 16:wi * tm * 16 + i * 16 + 16, wj * tn * 16 + j * 16:wj * tn * 16 + j * 16 + 16] = got
            worst = max(worst, float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30)))
    LAST.update(A=A[row0:row0 + bm], B=B[col0:col0 + bn], C=cmodel, stage_diffs=0)
    if swap and tm % 4 == 0 and tn == 8:
        # the `pad272` staging of `epi_tdm_store_bf16_stage` (the `256x256w4` tile: 4 block rows per chunk, 2 chunks per wave): every staged bf16 row equals the bf16 rounding of the float64 reference row
        pitch = 32 * tn + 16
        diffs = 0
        for w in range(nw):
            wi, wj = w // wn, w % wn
            for c, img in enumerate(etdm_stage_image([acc[v, w] for v in range(tm * tn)], tm, tn, pitch)):
                for r in range(64):
                    row = row0 + wi * tm * 16 + c * 64 + r
                    want = bf16_bits(ref[row, col0 + wj * tn * 16:col0 + wj * tn * 16 + 16 * tn]).view(np.uint8)
                    diffs += int((img[r * pitch:r * pitch + 32 * tn] != want).sum())
        LAST["stage_diffs"] = diffs
        assert diffs == 0, f"{kind}: the etdm staging image differs from the bf16 reference in {diffs} bytes"
    return worst, bm * bn


def negative_control(rng):
    """the model is not vacuous: feeding the plain (un-shuffled) B bytes to the pre-shuffled address program, or the shuffled bytes to the plain one, must FAIL"""
    global shuffle_weight_16x16
    real = shuffle_weight_16x16
    try:
        shuffle_weight_16x16 = lambda raw: raw          # the host forgot to pre-shuffle
        bad, _ = run_tile(rng, "a8w8", "64x128w4", 4, True, 4)
        shuffle_weight_16x16 = lambda raw: real(raw)    # (restored below)
    finally:
        shuffle_weight_16x16 = real
    assert bad > 1e-3, "negative control did not fail"
    return bad


def torch_check(rng):
    """the `_bps` a8w8 tile program (unit E8M0 scales) against `torch._scaled_mm` (CPU, FP8 E4M3 x FP8 E4M3 -> f32, per-tensor scale 1) and the FP4 a8w4 / a4w4 programs against torch.matmul of the dequantized operands"""
    try:
        import torch
    except ImportError:
        return "torch not installed: the float64 numpy dequant reference stands in for torch._scaled_mm"
    err, _ = run_tile(rng, "a8w8", "64x128w4", 4, True, 5, gx=0, gy=0, unit=True)
    a8 = torch.from_numpy(LAST["A"].copy()).view(torch.float8_e4m3fn)
    b8 = torch.from_numpy(LAST["B"].copy()).view(torch.float8_e4m3fn)
    one = torch.tensor(1.0)
    try:
        want = torch._scaled_mm(a8, b8.t(), scale_a=one, scale_b=one, out_dtype=torch.float32).double().numpy()
        how = "torch._scaled_mm"
    except Exception:   # a torch build without the CPU FP8 matmul
        want = (a8.float() @ b8.float().t()).double().numpy()
        how = "torch.matmul of the FP8 operands"
    rel = float(np.abs(LAST["C"] - want).max() / np.abs(want).max())
    assert rel < 1e-6, f"a8w8 bps tile vs {how}: {rel}"
    for kind in ("a8w4", "a4w4"):
        run_tile(rng, kind, "64x128w4", 4, True, 4, gx=0, gy=0, unit=True)
        ab = KINDS[kind][0]
        a = torch.from_numpy(dequant(LAST["A"], ab, np.full((LAST["A"].shape[0], LAST["A"].shape[1] * (1 if ab == 8 else 2) // 32), 127, np.uint8)))
        b = torch.from_numpy(dequant(LAST["B"], 4, np.full((LAST["B"].shape[0], LAST["B"].shape[1] * 2 // 32), 127, np.uint8)))
        r = float((torch.from_numpy(LAST["C"]) - a @ b.t()).abs().max() / (a @ b.t()).abs().max())
        assert r < 1e-12, f"{kind}: {r}"
    return f"a8w8 `_bps` tile vs {how}: max relative error {rel:.1e}; a8w4 / a4w4 tiles vs torch.matmul of the dequantized operands: exact"


def decode_chunk(chunk, epb):
    if epb == 1:
        return FP8[chunk]
    v = np.empty(32)
    v[0::2] = FP4[chunk & 15]
    v[1::2] = FP4[chunk >> 4]
    return v


# ---------------------------------------------------------------------------------------------------------------- 4. the persistent tile walk
def walk(tx, ty, gys):
    """every workgroup (x, y) of the grid (tx, gys): the rows y, y + gys, .. below ty (`build_mx_gemm`: the loop variable starts at y, the exit test is `y + gys >= ty`, the row is clamped to ty - 1)"""
    seen = {}
    for x in range(tx):
        for y0 in range(gys):
            y = y0
            while True:
                row = max(min(y, ty - 1), 0)
                seen[(x, row)] = seen.get((x, row), 0) + 1
                y += gys
                if y >= ty:
                    break
    return seen


def check_walk():
    cases = [(28, 16, 9), (28, 16, 16), (28, 16, 1), (1, 1, 1), (3, 7, 2), (14, 32, 18), (28, 16, 256 // 28), (5, 5, 5), (7, 13, 4)]
    for tx, ty, gys in cases:
        seen = walk(tx, ty, gys)
        assert gys <= ty
        assert set(seen) == {(x, y) for x in range(tx) for y in range(ty)}, (tx, ty, gys)
        assert all(v == 1 for v in seen.values()), f"a tile computed twice: {tx} {ty} {gys}"
    return f"{len(cases)} grids: every tile exactly once (the L shape of 448 tiles on 28 x 9 workgroups: {max(len(range(y, 16, 9)) for y in range(9))} rows per workgroup at most)"


def main():
    rng = np.random.default_rng(1250)
    print("1.", check_layout(rng))
    ok = True
    n_cases = 0
    for kind, tile, slots, nk, bpre in [
        ("a8w8", "64x128w4", 4, 6, True), ("a8w8", "64x128w4", 4, 6, False), ("a8w8", "32x128", 3, 5, True), ("a8w8", "64x64", 4, 4, True), ("a8w8", "64x128", 3, 4, True),
        ("a8w4", "64x128w4", 4, 6, True), ("a8w4", "128x128w4", 3, 4, True), ("a8w4", "32x128", 2, 3, True),
        ("a4w4", "64x128w4", 4, 4, True), ("a4w4", "64x64", 3, 4, True), ("a4w4", "32x128", 2, 3, False),
        ("a8w8_k2", "64x128w4", 3, 3, True), ("a8w4_k2", "64x64", 4, 4, True), ("a8w8", "256x256w4", 4, 4, True), ("a8w4", "256x256w4", 4, 4, True), ("a4w4", "256x256w4", 4, 4, True),
    ]:
        gx, gy = (1, 1) if tile != "256x256w4" else (1, 0)
        err, size = run_tile(rng, kind, tile, slots, bpre, nk, gx=gx, gy=gy)
        n_cases += 1
        flag = "ok" if err < 1e-9 else "FAIL"
        ok &= err < 1e-9
        print(f"2. {kind:8} {tile:10} slots {slots} K slots {nk} {'bps' if bpre else 'plain'} tile ({gx},{gy}): max relative error {err:.2e} {flag}")
    for kind, tile, slots, nk in [("a8w8", "64x128w4", 4, 4), ("a8w4", "64x128w4", 4, 4), ("a8w4", "128x256w4", 4, 4), ("a8w8", "256x256w4", 4, 4), ("a8w4", "256x256w4", 4, 4)]:
        gx, gy = (1, 1) if tile != "256x256w4" else (1, 0)
        err, size = run_tile(rng, kind, tile, slots, True, nk, gx=gx, gy=gy, swap=True)
        n_cases += 1
        flag = "ok" if err == 0.0 or err < 1e-12 else "FAIL"
        ok &= err < 1e-12
        print(f"2b. {kind:8} {tile:10} slots {slots} K slots {nk} bps SWAPPED (`etdm`: D^T = B A^T, {'FP4 x FP8 atom' if kind == 'a8w4' else 'FP8 x FP8 atom'}) tile ({gx},{gy}): max relative error {err:.2e}" + (f", bf16 staging image diffs {LAST['stage_diffs']}" if tile == "256x256w4" else "") + f" {flag}")
    for kind, tile, slots in [("a8w8", "256x256w4", 4), ("a8w4", "256x256w4", 4), ("a4w4", "256x256w4", 4), ("a8w8", "128x128w4", 4), ("a8w8", "64x64", 4), ("a8w8_k2", "128x256w4", 3), ("a8w8", "32x128", 4)]:
        total, sep = check_lds(kind, tile, slots)
        print(f"3. {kind:8} {tile:10} slots {slots}: LDS {total} B, " + ("A / B slots in different 64 KB segments" if sep else "B ring inside segment 0 (small tile, no separation to check)"))
    for kind in ("a8w8", "a8w4"):
        total, need = check_carry_lds(kind)
        print(f"3b. {kind:8} 256x256w4 `_carry`: LDS {total} B (<= 320 KiB), staging chunks of {need} B over the dead slots 2 / 3 of the A / B rings, disjoint from the carried slots 0 / 1 of every ring")
    print("4.", check_walk())
    print(f"5. negative control (B not pre-shuffled): relative error {negative_control(rng):.2e} (must be large)")
    if not ok:
        print("FAILED")
        return 1
    print(f"OK: {n_cases} tile programs (bit-exact against the float64 reference up to summation order), layout and walk checks")
    print("6.", torch_check(rng))
    return 0


if __name__ == "__main__":
    sys.exit(main())
