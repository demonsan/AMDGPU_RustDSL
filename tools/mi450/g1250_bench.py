#!/usr/bin/env python3
"""Numerical check + S / M / L timing of the gfx1250 G5 / G1 kernel families against torch references and the vendor libraries.

Runs inside a ROCm + torch environment on the node, INSIDE the caller's GPU lock and under `timeout -s KILL` (see docs/mi450-nodes.md):
    HIP_VISIBLE_DEVICES=0 timeout -s KILL 90 python3 g1250_bench.py <dir> <family> [--case S|M|L|all] [--time]
`<dir>` holds `libg1250_pylaunch.so` (tools/mi450/g1250_pylaunch.cpp) and, per kernel, the `<name>.co` / `<name>.json` that
`amdc emit <name> --target gfx1250 --backend own --out <name>.s --co <name>.co --info <name>.json` writes.

Every case: every launch is validated against the kernel's formal contract (`Kern.check_contract`) and executed under a polled watchdog (`libg1250_pylaunch.so`),
then compared with the reference (0 NaN, 0 out-of-tolerance elements required), and, with --time, timed as the median of back-to-back / hipGraph launches.
Cluster kernels (`*_c4x4`, `*_c`) are only launched with their valid cluster dims.
"""
import ctypes, gc, json, math, os, struct, sys, time
import torch

D = sys.argv[1] if len(sys.argv) > 1 else '.'
LIB = ctypes.CDLL(os.path.join(D, 'libg1250_pylaunch.so'))
LIB.g1250_pl_load.restype = ctypes.c_void_p
LIB.g1250_pl_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
LIB.g1250_pl_seq.restype = ctypes.c_int
LIB.g1250_pl_seq.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong), ctypes.c_int,
                             ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), ctypes.c_uint, ctypes.c_long,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
LIB.g1250_pl_memset.restype = ctypes.c_void_p
LIB.g1250_pl_seq_graph.restype = ctypes.c_int
LIB.g1250_pl_seq_graph.argtypes = LIB.g1250_pl_seq.argtypes
DEV = 'cuda'
# --warm-jit: the vendor baselines (FlyDSL / Triton / HIP-JIT) are built and called ONCE per candidate so that their on-disk JIT caches are filled; our own kernels are neither loaded nor launched,
# nothing is timed and no result is checked (run it outside the GPU lock: tools/mi450/g1250_node_run.sh warm).
WARM = '--warm-jit' in sys.argv
ONLY = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else []   # --only a,b: run only the kernels whose name contains one of the substrings (keeps a locked run under its time limit)


def sel(name):
    return not ONLY or any(o in name for o in ONLY)


def have(name):
    """the code object of `name` was emitted into the run directory (optional kernel forms are skipped when it was not)"""
    return WARM or any(os.path.exists(os.path.join(D, sub, name + '.co')) for sub in ('', 'co'))


RESULTS = []   # (family, case, kernel, shape, ok, our_us, ref_name, ref_us, note)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# launching
# ----------------------------------------------------------------------------------------------------------------------------------------------
class _KaBlob(bytes):
    """Kernarg byte buffer carrying host-side metadata `(vals_by_offset, tensor_nbytes_by_name, ptrs_by_name)` for pre-launch contract checks."""
    def __new__(cls, raw, vals, nbytes, ptrs):
        obj = super().__new__(cls, raw)
        obj._vals, obj._nbytes, obj._ptrs = vals, nbytes, ptrs
        return obj


class Kern:
    def __init__(self, name):
        self.name = name
        if WARM:
            self.args, self.block, self.cluster, self.info, self.h = {}, (1, 1, 1), (0, 0, 0), {}, None
            return
        base = os.path.join(D, 'co') if os.path.exists(os.path.join(D, 'co', name + '.co')) else D   # code objects in <dir> or <dir>/co
        self.info = json.load(open(os.path.join(base, name + '.json')))
        self.h = LIB.g1250_pl_load(os.path.join(base, name + '.co').encode(), name.encode())
        self.args = {a['name']: a for a in self.info['args']}
        self.block = tuple(self.info['block'])
        self.cluster = (0, 0, 0)
        if '_c4x4' in name:
            self.cluster = (4, 4, 1)
        elif '_c4x2' in name:
            self.cluster = (4, 2, 1)
        elif '_c4x1' in name:
            self.cluster = (4, 1, 1)
        elif '_c2x1' in name:
            self.cluster = (2, 1, 1)
        elif '_c1x4' in name:
            self.cluster = (1, 4, 1)

    def karg(self, **kw):
        if WARM:
            return b''
        buf = bytearray(-(-self.info['kernarg_size'] // 8) * 8)
        vals, nbytes, ptrs = {}, {}, {}
        for k, v in kw.items():
            if k not in self.args:   # reference-only operands of a harness case (e.g. the f32 `fn` next to its prepacked `fnp`)
                continue
            a = self.args[k]
            o = a['offset']
            if a['kind'] == 'ptr':
                if hasattr(v, 'data_ptr'):
                    p = int(v.data_ptr())
                    nb = int(v.numel() * v.element_size())
                    nbytes[k] = nb
                else:
                    p = int(v)
                ptrs[k] = p
                struct.pack_into('<Q', buf, o, p)
            elif a['kind'] == 'f32':
                vals[o] = float(v)
                struct.pack_into('<f', buf, o, vals[o])
            else:
                vals[o] = int(v)
                struct.pack_into('<i', buf, o, vals[o])
        missing = {n for n, a in self.args.items() if a['kind'] != 'pad'} - set(kw)   # alignment padding words are not operands
        assert not missing, f'{self.name}: kernel arguments not given: {missing}'
        return _KaBlob(bytes(buf), vals, nbytes, ptrs)

    def check_contract(self, ka, grid, cluster=None):
        """Host-side pre-launch safety gate (enforces `<kernel>.json` tensor extents, scalar ranges/sets, grid/cluster, and VGPR budget BEFORE HIP launch)."""
        if WARM or not self.info:
            return
        cl = self.cluster if cluster is None else cluster
        if any(g <= 0 for g in grid):
            raise ValueError(f'LAUNCH-REFUSED {self.name}: non-positive grid {grid}')
        if self.info.get('dynamic_cluster'):
            mx = int(self.info.get('cluster_dims', 1))
            wgs = (cl[0] * cl[1] * cl[2]) if any(cl) else 1
            if any(cl) and any(x <= 0 for x in cl):
                raise ValueError(f'LAUNCH-REFUSED {self.name}: invalid cluster {cl}')
            if any(cl) and (cl[1] != 1 or cl[2] != 1):
                raise ValueError(f'LAUNCH-REFUSED {self.name}: dynamic cluster={cl} must lie along x: (S, 1, 1)')
            if wgs < 1 or wgs > mx:
                raise ValueError(f'LAUNCH-REFUSED {self.name}: cluster={cl} ({wgs} wgs) outside 1..={mx}')
        elif cl != self.cluster:
            raise ValueError(f'LAUNCH-REFUSED {self.name}: fixed cluster={self.cluster}, caller passed {cl}')
        for ax in range(3):
            if cl[ax] > 1 and grid[ax] % cl[ax] != 0:
                raise ValueError(f'LAUNCH-REFUSED {self.name}: grid[{ax}]={grid[ax]} not divisible by cluster[{ax}]={cl[ax]}')
        threads = self.block[0] * self.block[1] * self.block[2]
        waves_per_simd = max(1, -(-((threads + 31) // 32) // 4))
        vgpr = int(self.info.get('vgpr', 0))
        if vgpr > 1024 // waves_per_simd:
            raise ValueError(f'LAUNCH-REFUSED {self.name}: vgpr={vgpr} exceeds SIMD limit {1024 // waves_per_simd} at threads={threads}')
        if not isinstance(ka, _KaBlob):
            return
        ct = self.info.get('contract') or {}
        vals = ka._vals
        if self.info.get('dynamic_cluster') and 'passes' in self.args:
            pv = vals.get(self.args['passes']['offset'])
            wgs = (cl[0] * cl[1] * cl[2]) if any(cl) else 1
            if pv is not None:
                pv_i = int(pv)
                if wgs != pv_i or (pv_i > 1 and tuple(cl) != (pv_i, 1, 1)):
                    raise ValueError(f'LAUNCH-REFUSED {self.name}: dynamic cluster {cl} must be ({pv_i}, 1, 1) for passes={pv_i}')
        for kr in ct.get('ka_range', ()):
            v = vals.get(kr['offset'])
            if v is not None:
                if v < kr['lo'] or (kr.get('hi') is not None and v > kr['hi']):
                    raise ValueError(f"LAUNCH-REFUSED {self.name}: ka@{kr['offset']}={v} outside [{kr['lo']}, {kr.get('hi')}]")
        for ks in ct.get('ka_set', ()):
            v = vals.get(ks['offset'])
            if v is not None and v not in ks['values']:
                raise ValueError(f"LAUNCH-REFUSED {self.name}: ka@{ks['offset']}={v} not in {ks['values']}")
        syms = {}
        sym_bounds = {s['name']: (s.get('lo'), s.get('hi')) for s in ct.get('syms', ())}
        sym_lo = {k: int(lo) for k, (lo, _) in sym_bounds.items() if lo is not None}

        def ev_known(e):
            if 'c' in e: return int(e['c'])
            if 'ka' in e: return int(vals[e['ka']]) if e['ka'] in vals else None
            if 'grid' in e: return int(grid[e['grid']])
            if 'sym' in e: return syms.get(e['sym'])
            if 'add' in e:
                a, b = ev_known(e['add'][0]), ev_known(e['add'][1])
                return None if a is None or b is None else a + b
            if 'sub' in e:
                a, b = ev_known(e['sub'][0]), ev_known(e['sub'][1])
                return None if a is None or b is None else a - b
            if 'mul' in e:
                a, b = ev_known(e['mul'][0]), ev_known(e['mul'][1])
                return None if a is None or b is None else a * b
            if 'ceil_div' in e:
                a = ev_known(e['ceil_div'][0])
                d = ev_known(e['ceil_div'][1]) if isinstance(e['ceil_div'][1], dict) else int(e['ceil_div'][1])
                return None if a is None or not d else -(-a // d)
            if 'floor_div' in e:
                a = ev_known(e['floor_div'][0])
                d = ev_known(e['floor_div'][1]) if isinstance(e['floor_div'][1], dict) else int(e['floor_div'][1])
                return None if a is None or not d else a // d
            return None

        for _ in range(3):
            for ki in ct.get('ka_is', ()):
                e, v = ki['ext'], vals.get(ki['offset'])
                if v is None:
                    continue
                iv = int(v)
                if 'sym' in e:
                    syms.setdefault(e['sym'], iv)
                elif 'mul' in e:
                    l, r = e['mul'][0], e['mul'][1]
                    for s_side, f_side in ((l, r), (r, l)):
                        if 'sym' in s_side:
                            fv = ev_known(f_side)
                            if fv and fv > 0:
                                if iv % fv != 0:
                                    raise ValueError(f"LAUNCH-REFUSED {self.name}: ka@{ki['offset']}={iv} not divisible by {fv} ({e})")
                                syms.setdefault(s_side['sym'], iv // fv)
                elif 'add' in e and 'sym' in e['add'][0] and 'c' in e['add'][1]:
                    syms.setdefault(e['add'][0]['sym'], iv - int(e['add'][1]['c']))
            for gd in ct.get('grid', ()):
                e, gv = gd['ext'], int(grid[gd['axis']])
                if 'sym' in e:
                    syms.setdefault(e['sym'], gv)
                elif 'mul' in e:
                    l, r = e['mul'][0], e['mul'][1]
                    for s_side, f_side in ((l, r), (r, l)):
                        if 'sym' in s_side:
                            fv = ev_known(f_side)
                            if fv and fv > 0:
                                if gv % fv != 0:
                                    raise ValueError(f"LAUNCH-REFUSED {self.name}: grid[{gd['axis']}]={gv} not divisible by {fv} ({e})")
                                syms.setdefault(s_side['sym'], gv // fv)

        for nm, sv in syms.items():
            lo, hi = sym_bounds.get(nm, (None, None))
            if (lo is not None and sv < int(lo)) or (hi is not None and sv > int(hi)):
                raise ValueError(f"LAUNCH-REFUSED {self.name}: sym {nm}={sv} outside [{lo}, {hi}]")
        for ki in ct.get('ka_is', ()):
            v = vals.get(ki['offset'])
            exp = ev_known(ki['ext'])
            if v is not None and exp is not None and int(v) != exp:
                raise ValueError(f"LAUNCH-REFUSED {self.name}: ka@{ki['offset']}={v} != contract {exp} ({ki['ext']})")
        for gd in ct.get('grid', ()):
            exp = ev_known(gd['ext'])
            if exp is not None and int(grid[gd['axis']]) != exp:
                raise ValueError(f"LAUNCH-REFUSED {self.name}: grid[{gd['axis']}]={grid[gd['axis']]} != contract {exp} ({gd['ext']})")

        def ev_min(e):
            if 'c' in e: return int(e['c'])
            if 'ka' in e: return int(vals[e['ka']]) if e['ka'] in vals else None
            if 'grid' in e: return int(grid[e['grid']])
            if 'sym' in e:
                nm = e['sym']
                return syms[nm] if nm in syms else sym_lo.get(nm)
            if 'add' in e:
                a, b = ev_min(e['add'][0]), ev_min(e['add'][1])
                return None if a is None or b is None else a + b
            if 'sub' in e:
                a, b = ev_min(e['sub'][0]), ev_min(e['sub'][1])
                return None if a is None or b is None else a - b
            if 'mul' in e:
                a, b = ev_min(e['mul'][0]), ev_min(e['mul'][1])
                return None if a is None or b is None else a * b
            if 'ceil_div' in e:
                a = ev_min(e['ceil_div'][0])
                d = ev_min(e['ceil_div'][1]) if isinstance(e['ceil_div'][1], dict) else int(e['ceil_div'][1])
                return None if a is None or not d else -(-a // d)
            if 'floor_div' in e:
                a = ev_min(e['floor_div'][0])
                d = ev_min(e['floor_div'][1]) if isinstance(e['floor_div'][1], dict) else int(e['floor_div'][1])
                return None if a is None or not d else a // d
            return None

        for td in ct.get('tensors', ()):
            nm = td['arg']
            req = ev_min(td['alloc_bytes'])
            if req is None or req <= 0:
                continue
            if nm in ka._ptrs and ka._ptrs[nm] == 0:
                raise ValueError(f"LAUNCH-REFUSED {self.name}: null pointer for required tensor '{nm}' (need >= {req} B)")
            if nm in ka._nbytes and ka._nbytes[nm] < req:
                raise ValueError(f"LAUNCH-REFUSED {self.name}: tensor '{nm}' has {ka._nbytes[nm]} B < contract alloc_bytes {req} B (grid={grid})")

    def grid(self, kw, syms=None):
        """The launch grid from the kernel's own contract (grid extents over kernarg values), 1 on an axis it does not list."""
        if WARM:
            return (1, 1, 1)
        vals = {a['offset']: kw[n] for n, a in self.args.items() if a['kind'] != 'ptr' and n in kw}
        g = [1, 1, 1]
        done = {}
        syms = dict(syms or {})
        for ki in self.info['contract']['ka_is']:   # symbols fixed by an equality over a kernarg value: sym * c, sym + c, sym
            e, v = ki['ext'], vals.get(ki['offset'])
            if v is None: continue
            if 'sym' in e: syms.setdefault(e['sym'], int(v))
            elif 'mul' in e and 'sym' in e['mul'][0] and 'c' in e['mul'][1]: syms.setdefault(e['mul'][0]['sym'], int(v) // e['mul'][1]['c'])
            elif 'mul' in e and 'grid' in e['mul'][0] and 'c' in e['mul'][1]: done[e['mul'][0]['grid']] = int(v) // e['mul'][1]['c']
            elif 'add' in e and 'sym' in e['add'][0] and 'c' in e['add'][1]: syms.setdefault(e['add'][0]['sym'], int(v) - e['add'][1]['c'])

        def ev(e):
            if 'c' in e: return e['c']
            if 'ka' in e: return int(vals[e['ka']])
            if 'sym' in e: return syms[e['sym']]
            if 'grid' in e: return done[e['grid']]
            if 'mul' in e: return ev(e['mul'][0]) * ev(e['mul'][1])
            if 'add' in e: return ev(e['add'][0]) + ev(e['add'][1])
            if 'ceil_div' in e: return -(-ev(e['ceil_div'][0]) // ev(e['ceil_div'][1])) if isinstance(e['ceil_div'][1], dict) else -(-ev(e['ceil_div'][0]) // e['ceil_div'][1])
            raise ValueError(e)
        for gd in sorted(self.info['contract']['grid'], key=lambda x: x['axis']):
            g[gd['axis']] = ev(gd['ext'])
            done[gd['axis']] = g[gd['axis']]
        for a, v in done.items(): g[a] = v
        return tuple(g)

    def run(self, ka, grid, cluster=None, **kw):
        if WARM:
            return (1.0, 1.0, 1.0)
        return run_seq([(self, [ka], grid, cluster)], **kw)

    def time(self, kas, grid, budget_ms=4.0, cluster=None):
        """`kas`: the kernarg blobs of N buffer sets. Returns (warm_us on set 0, cold_us rotating over all sets)."""
        if WARM:
            return (1.0, 1.0)
        return time_seq([(self, kas, grid, cluster)], budget_ms)


class MemsetKern:
    """A `hipMemsetAsync` node (a memset node inside the captured hipGraph) as a member of a launch sequence: the zeroing of the `C` of an atomic split-K GEMM (`_splitka`). Kernarg = {u64 pointer, u64 bytes}."""
    def __init__(self):
        self.name, self.block, self.cluster, self.info, self.args = 'hipMemsetAsync', (1, 1, 1), (0, 0, 0), {}, {}
        self.h = None if WARM else LIB.g1250_pl_memset()

    def karg(self, ptr=None, nbytes=0, **kw):
        return b'' if WARM else struct.pack('<QQ', int(ptr.data_ptr()), int(nbytes))

    def check_contract(self, ka, grid, cluster=None):
        pass

    def grid(self, kw, syms=None):
        return (1, 1, 1)


def _norm_seq(seq):
    return [(it[0], it[1], it[2], it[0].cluster if len(it) < 4 or it[3] is None else it[3]) for it in seq]


def run_seq(seq, iters=0, deadline_ms=5000, warm=20, samples=7, lds=0, nsets=1):
    """seq: [(Kern, [kernarg blobs of the buffer sets], grid[, cluster])] launched in order as one unit."""
    if WARM:
        return 1.0, 1.0, 1.0
    seq = _norm_seq(seq)
    n = len(seq)
    for k, kas, g, c in seq:
        for ka in kas:
            k.check_contract(ka, g, c)
    hs = (ctypes.c_void_p * n)(*[k.h for k, _, _, _ in seq])
    bufs = [ctypes.create_string_buffer(b''.join(kas), sum(len(x) for x in kas)) for _, kas, _, _ in seq]
    kap = (ctypes.c_void_p * n)(*[ctypes.addressof(x) for x in bufs])
    szs = (ctypes.c_ulong * n)(*[len(kas[0]) for _, kas, _, _ in seq])
    gg = (ctypes.c_uint * (3 * n))(*[v for _, _, g, _ in seq for v in g])
    bb = (ctypes.c_uint * (3 * n))(*[v for k, _, _, _ in seq for v in k.block])
    cc = (ctypes.c_uint * (3 * n))(*[v for _, _, _, c in seq for v in c])
    out = (ctypes.c_double * 3)()
    torch.cuda.synchronize()
    LIB.g1250_pl_seq(n, hs, kap, szs, nsets, gg, bb, cc, lds, deadline_ms, iters, warm, samples, out)
    return out[0], out[1], out[2]


LAST_LOOP = [0.0, 0.0]   # warm / cold of the host launch loop (one hipModuleLaunchKernel per call) of the last `time_seq`: the legacy protocol, printed next to the graph numbers
GRAPH = os.environ.get('G1250_TIMING', 'graph') != 'loop'   # default: ours is replayed from ONE captured hipGraph, the protocol of `time_torch` (the vendor side); G1250_TIMING=loop: the host launch loop only


def run_seq_graph(seq, iters, deadline_ms=30000, warm=20, samples=7, nsets=1):
    """`run_seq` as ONE captured hipGraph of `iters` sequences (set i % nsets), replayed `samples` times: (median, min, max) us per sequence, or None when capture is unavailable."""
    seq = _norm_seq(seq)
    n = len(seq)
    for k, kas, g, c in seq:
        for ka in kas:
            k.check_contract(ka, g, c)
    hs = (ctypes.c_void_p * n)(*[k.h for k, _, _, _ in seq])
    bufs = [ctypes.create_string_buffer(b''.join(kas), sum(len(x) for x in kas)) for _, kas, _, _ in seq]
    kap = (ctypes.c_void_p * n)(*[ctypes.addressof(x) for x in bufs])
    szs = (ctypes.c_ulong * n)(*[len(kas[0]) for _, kas, _, _ in seq])
    gg = (ctypes.c_uint * (3 * n))(*[v for _, _, g, _ in seq for v in g])
    bb = (ctypes.c_uint * (3 * n))(*[v for k, _, _, _ in seq for v in k.block])
    cc = (ctypes.c_uint * (3 * n))(*[v for _, _, _, c in seq for v in c])
    out = (ctypes.c_double * 3)()
    torch.cuda.synchronize()
    if LIB.g1250_pl_seq_graph(n, hs, kap, szs, nsets, gg, bb, cc, 0, deadline_ms, iters, warm, samples, out) != 0:
        return None
    return out[0], out[1], out[2]


def time_seq(seq, budget_ms=4.0):
    """(warm_us on set 0, cold_us rotating over all sets) per sequence; every entry of `seq` has the same number of sets. Default protocol: a captured hipGraph replay (the vendor side's protocol, `time_torch`);
    the host-loop numbers of the same call are kept in `LAST_LOOP`."""
    if WARM:
        return 1.0, 1.0
    seq = _norm_seq(seq)
    nsets = len(seq[0][1])
    first = [(k, [kas[0]], g, c) for k, kas, g, c in seq]
    t1 = run_seq(first)[0]
    t1 = run_seq(first)[0]
    iters = int(min(2000, max(10, budget_ms * 1e3 / max(t1, 1.0))))
    warm = run_seq(first, iters=iters, deadline_ms=20000)[0]
    cold = warm
    if nsets > 1:
        iters = max(iters, nsets * 2)
        cold = run_seq(seq, iters=iters, deadline_ms=30000, nsets=nsets)[0]
    LAST_LOOP[:] = [warm, cold]
    if not GRAPH:
        return warm, cold
    gi = int(min(500, max(10, budget_ms * 1e3 / max(t1, 1.0))))   # the graph length of `time_torch`
    gw = run_seq_graph(first, max(gi, 2), nsets=1)
    if gw is None:
        return warm, cold
    if nsets == 1:
        return gw[0], gw[0]
    gc = run_seq_graph(seq, max(gi, 2 * nsets), nsets=nsets)
    return (gw[0], gc[0]) if gc else (warm, cold)



COLD_BYTES = 1.5e9   # working set rotated through for the cold timing (exceeds L2 + the last-level cache)
MAX_SETS = 48


def nsets_for(nbytes):
    return int(min(MAX_SETS, max(1, math.ceil(COLD_BYTES / max(nbytes, 1)))))


def time_torch(fns, samples=7, budget_ms=4.0, cold=False):
    """Median us per call of the closures `fns` (called round-robin; a CUDA-graph replay of back-to-back calls when capture works, else a plain loop).
    With cold=False only fns[0] is timed (warm)."""
    fns = fns if cold else fns[:1]
    if WARM:   # one call per candidate fills the JIT cache
        fns[0](); torch.cuda.synchronize()
        return 0.0
    for f in fns[:2]:
        f(); f()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); fns[0](); e1.record(); torch.cuda.synchronize()
    t1 = max(e0.elapsed_time(e1) * 1e3, 1.0)
    n = int(min(500, max(10, budget_ms * 1e3 / t1)))
    n = max(n, 2 * len(fns))
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            fns[0]()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for i in range(n):
                fns[i % len(fns)]()
        run = g.replay
        run(); torch.cuda.synchronize()
    except Exception as ex:
        print(f'    (graph capture unavailable: {str(ex)[:60]}; plain loop)')
        def run():
            for i in range(n):
                fns[i % len(fns)]()
    us = []
    for _ in range(samples):
        e0.record(); run(); e1.record(); e1.synchronize()
        us.append(e0.elapsed_time(e1) * 1e3 / n)
    us.sort()
    return us[len(us) // 2]


def record(fam, case, kern, shape, ok, us, ref_name, ref_us, note=''):
    """us / ref_us: (warm, cold) tuples or None."""
    RESULTS.append((fam, case, kern, shape, ok, us, ref_name, ref_us, note))
    if WARM:
        return
    gc.collect()
    torch.cuda.empty_cache()   # a long single-process sweep keeps the allocator small (one hipBLASLt fault was seen in a sweep that did not)
    f = lambda t: '-' if not t else f'{t[0]:.2f}/{t[1]:.2f}'
    ratio = f'{ref_us[1] / us[1]:.2f}x' if (us and ref_us) else '-'
    print(f'  [{fam} {case}] {kern} {shape}: {"PASS" if ok else "FAIL"}  ours(warm/cold us)={f(us)}{(" [loop " + f"{LAST_LOOP[0]:.2f}/{LAST_LOOP[1]:.2f}" + "]") if (us and GRAPH and LAST_LOOP[1]) else ""}  {ref_name}={f(ref_us)}  (cold ref/ours {ratio}) {note}', flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# reference helpers
# ----------------------------------------------------------------------------------------------------------------------------------------------
FP4_LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def bf16(x):
    return x.to(torch.bfloat16)


def fp8_to_f32(q):
    return q.view(torch.float8_e4m3fn).float()


def fp4_to_f32(q):
    """packed FP4 bytes [.., N/2] (element 2i in the low nibble) -> f32 [.., N]"""
    lut = FP4_LUT.to(q.device)
    lo, hi = (q & 15).long(), (q >> 4).long()
    return torch.stack([lut[lo], lut[hi]], -1).flatten(-2)


def e8m0_to_f32(s):
    return torch.exp2(s.float() - 127.0)


def mx_ref_exp(y, mx):
    """expected biased E8M0 exponent per 32-block of y [M, N] (f32): fp8 RoundUp (ceil(log2(amax / 448))), fp4 Even (rounded-mantissa floor(log2) - 2)"""
    M, N = y.shape
    amax = y.view(M, N // 32, 32).abs().amax(-1)
    if mx == 'fp8':
        e = torch.ceil(torch.log2(amax.double() / 448.0))
        e = torch.where(amax > 0, e, torch.full_like(e, -127.0))
        return (e + 127).clamp(0, 254).to(torch.int32)
    bits = amax.view(torch.int32)
    e = (((bits + (1 << 21)) >> 23) & 0xFF) - 2
    return e.clamp(0, 254)


def preshuf_index(rows, k_scales, dev):
    r = torch.arange(rows, device=dev).view(-1, 1)
    ks = torch.arange(k_scales, device=dev).view(1, -1)
    return ((r >> 5) * (k_scales >> 3) + (ks >> 3)) * 256 + (ks & 3) * 64 + (r & 15) * 4 + ((ks >> 2) & 1) * 2 + ((r >> 4) & 1)


def check_mx(y, q, s_nat, mx, label, extra_abs=0.0):
    """Compare a kernel's MX output (q bytes, natural-layout scale bytes [M, N/32]) with the f32 reference y. Returns (ok, note)."""
    M, N = y.shape
    eref = mx_ref_exp(y, mx)
    elo, ehi = mx_ref_exp(y * (1 - 3e-5), mx), mx_ref_exp(y * (1 + 3e-5), mx)   # a block whose amax sits within 3e-5 of an exponent boundary may round either way
    smis = ((s_nat.int() != elo) & (s_nat.int() != ehi)).sum().item()
    sk = e8m0_to_f32(s_nat)
    deq = (fp8_to_f32(q) if mx == 'fp8' else fp4_to_f32(q)).view(M, N // 32, 32) * sk.unsqueeze(-1)
    yb = y.view(M, N // 32, 32)
    nan = torch.isnan(deq).sum().item()
    err = (deq - yb).abs()
    if mx == 'fp8':
        tol = yb.abs() * 0.0635 + sk.unsqueeze(-1) * (2.0 ** -8) + extra_abs
    else:
        tol = sk.unsqueeze(-1) * 1.001 + 1e-30 + extra_abs
    bad = ((err > tol) | torch.isnan(deq)).sum().item()
    ok = nan == 0 and bad == 0 and smis == 0
    return ok, f'nan={nan} out_of_tol={bad}/{y.numel()} scale_mismatch={smis}/{eref.numel()} maxerr/scale={(err / sk.unsqueeze(-1).clamp_min(1e-30)).max().item():.3f}'


def randn_bf16(*shape, seed=0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return bf16(torch.randn(*shape, generator=g, device=DEV) * scale)


def want(case, c):
    return case == 'all' or case == c


def ceil_to(a, b):
    return -(-a // b) * b
