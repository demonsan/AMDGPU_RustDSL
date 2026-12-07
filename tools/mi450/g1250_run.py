#!/usr/bin/env python3
"""Driver: python3 g1250_run.py <dir> <family> [--case T|S|M|L|all] [--time] [--only <kernel-name substrings, comma separated>] [--warm-jit] [--fast-mla]   (see g1250_bench.py for the rules).
--warm-jit: build and call every vendor baseline once (fills the FlyDSL / Triton / HIP-JIT caches), launch nothing of ours, time nothing: run it OUTSIDE the GPU lock (tools/mi450/g1250_node_run.sh warm)."""
import sys
from g1250_bench import *
from g1250_fam_rows import fam_norm, fam_swiglu, fam_qknorm, fam_normM, fam_dualM, fam_normsweep
from g1250_fam_gemm import fam_gemm, fam_f4, fam_bmm, fam_router, fam_epi
from g1250_fam_indexer import fam_mqa, fam_topk, fam_rotate
from g1250_fam_mla import fam_mla_dense, fam_mla_reduce, fam_mla_sparse, fam_mla_prefill, fam_mla_compress, fam_mla_dense_sweep, fam_mla_sparse_sweep, fam_mla_v41
from g1250_fam_moe_mhc import fam_moe_gate, fam_moe_sort_scatter, fam_moe_grouped, fam_mhc

FAMILIES = {'moe_gate': fam_moe_gate, 'moe_sort_scatter': fam_moe_sort_scatter, 'moe_grouped': fam_moe_grouped, 'mhc': fam_mhc, 'mqa': fam_mqa, 'topk': fam_topk, 'rotate': fam_rotate, 'mla_dense': fam_mla_dense, 'mla_dense_sweep': fam_mla_dense_sweep, 'mla_sparse_sweep': fam_mla_sparse_sweep, 'mla_prefill': fam_mla_prefill, 'mla_compress': fam_mla_compress, 'mla_sparse': fam_mla_sparse, 'mla_reduce': fam_mla_reduce, 'mla_v41': fam_mla_v41, 'dualM': fam_dualM, 'normM': fam_normM, 'normsweep': fam_normsweep, 'epi': fam_epi, 'bmm': fam_bmm, 'router': fam_router, 'a4w4f4': fam_f4, 'norm': fam_norm, 'swiglu': fam_swiglu, 'qknorm': fam_qknorm, **{f: fam_gemm(f) for f in ('a8w8', 'a8w4', 'a4w4', 'a16w16')}}

if __name__ == '__main__':
    fam = sys.argv[2]
    if '--fast-mla' in sys.argv:   # the OPT-IN fast MLA generation (docs/g1250-mla-v4.md section 9) wherever a fast kernel exists; the code objects must have been emitted (`g1250_node_run.sh emit`)
        import g1250_fam_mla
        g1250_fam_mla.FAST_MLA = True
        g1250_fam_mla.HG128 = '--hg128' in sys.argv
        g1250_fam_mla.P2 = '--p2' in sys.argv
    case = sys.argv[sys.argv.index('--case') + 1] if '--case' in sys.argv else 'all'
    FAMILIES[fam](case, '--time' in sys.argv or WARM)   # --warm-jit: baselines only, once each (g1250_bench.WARM)
    torch.cuda.synchronize()
    nfail = sum(1 for r in RESULTS if not r[4])
    print(f'SUMMARY {fam}: {len(RESULTS)} cases, {nfail} FAIL' + ('  (--warm-jit: JIT caches warmed, results ignored)' if WARM else ''))
    sys.exit(0 if WARM else (1 if nfail else 0))
