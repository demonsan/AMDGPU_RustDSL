"""End-to-end multi-GPU verification & 3-round interleaved A/B benchmark:
AMDGPU_RustDSL (`RustGemmA2AOp`, `RustA2aGemmOp`) vs Mori FlyDSL (`GemmA2AOp`, `A2aGemmOp`).

Run on MI355X (gfx950) with:
  MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo python3 -m torch.distributed.run --standalone --nproc_per_node=8 python/tests/bench_mori_fused.py
  HIP_VISIBLE_DEVICES=0,1,2,3 MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo python3 -m torch.distributed.run --standalone --nproc_per_node=4 python/tests/bench_mori_fused.py
"""
from __future__ import annotations

import argparse
import os
import statistics

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.a2a_gemm import A2aGemmOp
from mori.ops.gemm_a2a import GemmA2AOp
from mori.ops.gemm_ar import preshuffle_b

import amdgpu_jit as aj


def build_graph(fn):
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def time_graph(g, *, warmup: int = 15, iters: int = 50) -> float:
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    for i in range(iters):
        ev[i].record()
        g.replay()
    ev[iters].record()
    torch.cuda.synchronize()
    gaps = sorted(ev[i].elapsed_time(ev[i + 1]) * 1000.0 for i in range(iters))
    t = torch.tensor([gaps[iters // 2]], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def bench_gemm_a2a(comm, rank: int, world: int, rounds: int):
    if world == 8:
        cases = [
            ("70B_M2048", 2048, 10240, 8192, 128, 4),
            ("70B_M4096", 4096, 10240, 8192, 256, 8),
            ("70B_M8192", 8192, 10240, 8192, 256, 8),
            ("405B_M4096", 4096, 18432, 16384, 256, 8),
        ]
    else:
        cases = [
            ("M3_M2048", 2048, 9216, 6144, 128, 4),
            ("M3_M4096", 4096, 9216, 6144, 128, 8),
            ("M3_M8192", 8192, 9216, 6144, 256, 8),
        ]

    if rank == 0:
        print(
            f"\n=== GEMM+A2A (P={world}, {rounds}-round interleaved CUDA Graph) ===\n"
            f"{'case':11s} {'shape':17s} {'bm':>3s} {'ch':>2s} | {'Mori-2k':>9s} | {'Rust-1k':>9s} | {'Rust-2k':>9s} | {'Mori/Best':>9s} | relL2(M/R1/R2)",
            flush=True,
        )
        print("-" * 116, flush=True)

    for tag, M, N, K, bm, ch in cases:
        g_a = torch.Generator(device="cuda").manual_seed(100 + rank)
        g_b = torch.Generator(device="cuda").manual_seed(42)
        a_fp8 = (torch.randn(M, K, generator=g_a, device="cuda") / 4).to(torch.float8_e4m3fn)
        b_raw = (torch.randn(N, K, generator=g_b, device="cuda") / 4).to(torch.float8_e4m3fn)
        b_shuf = preshuffle_b(b_raw)
        sa = (torch.rand(M, generator=g_a, device="cuda") * 0.04 + 0.02).float()
        sb = (torch.rand(N, generator=g_b, device="cuda") * 0.04 + 0.02).float()

        shard_n = N // world
        col0, col1 = rank * shard_n, rank * shard_n + 128
        refs = []
        for s_rk in range(world):
            g_s = torch.Generator(device="cuda").manual_seed(100 + s_rk)
            a_s = (torch.randn(M, K, generator=g_s, device="cuda") / 4).to(torch.float8_e4m3fn)
            sa_s = (torch.rand(M, generator=g_s, device="cuda") * 0.04 + 0.02).float()
            refs.append((a_s[:32].float() @ b_raw[col0:col1].float().T) * (sa_s[:32, None] * sb[None, col0:col1]))

        def check_out(out, label):
            v = out.view(world, M, shard_n)
            rl = max(((v[s, :32, :128].float() - refs[s]).norm() / refs[s].norm().clamp_min(1e-12)).item() for s in range(world))
            assert rl < 3e-3, f"gemm_a2a {label} {tag} rank {rank} relL2={rl:.3e}"
            return rl

        # Measure Mori, then Rust-1k, then Rust-2k using a fresh per-round communicator only if needed,
        # or 1 Mori + 1 Rust open/close per case (only 2 VMM allocs per case, well inside 4 GiB VMM heap!).
        res = {"mori": [], "r1k": [], "r2k": []}
        rls = {}
        with GemmA2AOp(comm, n=N, k=K, m_max=M, quant="ptpc", chunks=ch) as mop:
            o = [None]
            g = build_graph(lambda: o.__setitem__(0, mop(a_fp8, b_shuf, sa, sb)))
            rls["mori"] = check_out(o[0], "mori")
            # Warmup to steady state, then collect `rounds` medians
            time_graph(g, warmup=20, iters=30)
            for _ in range(rounds):
                res["mori"].append(time_graph(g))
        dist.barrier()
        with aj.RustGemmA2AOp(comm, n=N, k=K, m_max=M, quant="ptpc", chunks=ch, block_m=bm, single_kernel=True, wt_staging=True) as rop:
            if tag == cases[0][0]:
                rop.self_test()
            o1, o2 = [None], [None]
            rop.single_kernel = True
            g1 = build_graph(lambda: o1.__setitem__(0, rop(a_fp8, b_shuf, sa, sb)))
            rop.single_kernel = False
            g2 = build_graph(lambda: o2.__setitem__(0, rop(a_fp8, b_shuf, sa, sb)))
            time_graph(g1, warmup=20, iters=30)
            for r in range(rounds):
                for k, g in ([("r1k", g1), ("r2k", g2)] if r % 2 == 0 else [("r2k", g2), ("r1k", g1)]):
                    res[k].append(time_graph(g))
            # Post-replay correctness verification (checks replay-only corruption after graph replays!).
            o1[0].zero_()
            g1.replay(); torch.cuda.synchronize(); dist.barrier()
            rls["r1k"] = check_out(o1[0], "r1k_replay")
            o2[0].zero_()
            g2.replay(); torch.cuda.synchronize(); dist.barrier()
            rls["r2k"] = check_out(o2[0], "r2k_replay")
        dist.barrier()
        tm, t1, t2 = (statistics.median(res[k]) for k in ["mori", "r1k", "r2k"])
        best = min(t1, t2)
        if rank == 0:
            print(
                f"{tag:11s} {M:5d}x{N:5d}x{K:5d} {bm:3d} {ch:2d} | {tm:6.1f} us | {t1:6.1f} us | {t2:6.1f} us | {tm/best:8.3f}x | {rls['mori']:.2e}/{rls['r1k']:.2e}/{rls['r2k']:.2e}",
                flush=True,
            )


def bench_a2a_gemm(comm, rank: int, world: int, rounds: int):
    if world == 8:
        cases = [
            ("70B_M2048", 2048, 8192, 8192, 1, "segment"),
            ("70B_M4096", 4096, 8192, 8192, 2, "tile"),
            ("70B_M8192", 8192, 8192, 8192, 8, "tile"),
        ]
    else:
        cases = [
            ("M3_M2048", 2048, 6144, 6144, 1, "segment"),
            ("M3_M4096", 4096, 6144, 6144, 2, "segment"),
            ("M3_M8192", 8192, 6144, 6144, 4, "segment"),
        ]

    if rank == 0:
        print(
            f"\n=== A2A+GEMM (P={world}, {rounds}-round CUDA Graph) ===\n"
            f"{'case':11s} {'shape':17s} {'ch':>2s} | {'Mori-2k':>9s} | {'Rust-tile1k':>11s} | {'Rust-seg1k':>10s} | {'Mori/Best':>9s} | relL2(M/T/S)",
            flush=True,
        )
        print("-" * 110, flush=True)

    for tag, M, N, K, ch, mwait in cases:
        k_shard = K // world
        g_b = torch.Generator(device="cuda").manual_seed(42)
        b_raw = (torch.randn(N, K, generator=g_b, device="cuda") / 4).to(torch.float8_e4m3fn)
        b_shuf = preshuffle_b(b_raw)
        sb = (torch.rand(N, generator=g_b, device="cuda") * 0.04 + 0.02).float()
        g_a = torch.Generator(device="cuda").manual_seed(200 + rank)
        a_local = (torch.randn(world * M, k_shard, generator=g_a, device="cuda") / 4).to(torch.float8_e4m3fn)
        g_sa = torch.Generator(device="cuda").manual_seed(300 + rank)
        sa = (torch.rand(M, generator=g_sa, device="cuda") * 0.04 + 0.02).float()

        a_gath = torch.empty((32, K), device="cuda", dtype=torch.float32)
        for s_rk in range(world):
            g_s = torch.Generator(device="cuda").manual_seed(200 + s_rk)
            a_s = (torch.randn(world * M, k_shard, generator=g_s, device="cuda") / 4).to(torch.float8_e4m3fn)
            a_gath[:, s_rk * k_shard:(s_rk + 1) * k_shard] = a_s[rank * M:rank * M + 32].float()
        fp32_ref = (a_gath @ b_raw[:128].float().T) * (sa[:32, None] * sb[None, :128])

        def check_out(out, label):
            rl = ((out[:32, :128].float() - fp32_ref).norm() / fp32_ref.norm().clamp_min(1e-12)).item()
            assert rl < 3e-3, f"a2a_gemm {label} {tag} rank {rank} relL2={rl:.3e}"
            return rl

        res = {"mori": [], "tile": [], "seg": []}
        rls = {}
        with A2aGemmOp(comm, n=N, k=K, m_max=M, chunks=ch, wait=mwait, acquire="none") as mop:
            sb_m = mop.send_buffer(M); sb_m.copy_(a_local)
            torch.cuda.synchronize(); dist.barrier()
            o = [None]
            g = build_graph(lambda: o.__setitem__(0, mop(sb_m, b_shuf, sa, sb)))
            rls["mori"] = check_out(o[0], "mori")
            time_graph(g, warmup=20, iters=30)
            for _ in range(rounds):
                res["mori"].append(time_graph(g))
        dist.barrier()
        with aj.RustA2aGemmOp(comm, n=N, k=K, m_max=M, chunks=ch, wait="tile", acquire="none", waves=8, single_kernel=True) as rop:
            if tag == cases[0][0]:
                rop.self_test()
            sb_r = rop.send_buffer(M); sb_r.copy_(a_local)
            torch.cuda.synchronize(); dist.barrier()
            ot, os_ = [None], [None]
            rop.wait = "tile"
            gt = build_graph(lambda: ot.__setitem__(0, rop(sb_r, b_shuf, sa, sb)))
            rop.wait = "segment"
            gs = build_graph(lambda: os_.__setitem__(0, rop(sb_r, b_shuf, sa, sb)))
            time_graph(gt, warmup=20, iters=30)
            for r in range(rounds):
                for k, g in ([("tile", gt), ("seg", gs)] if r % 2 == 0 else [("seg", gs), ("tile", gt)]):
                    res[k].append(time_graph(g))
            # Post-replay correctness verification: zero output, replay graph, and check against FP32 reference!
            ot[0].zero_()
            gt.replay(); torch.cuda.synchronize(); dist.barrier()
            rls["tile"] = check_out(ot[0], "tile_8w_replay")
            os_[0].zero_()
            gs.replay(); torch.cuda.synchronize(); dist.barrier()
            rls["seg"] = check_out(os_[0], "seg_8w_replay")
        dist.barrier()
        tm, tt, ts = (statistics.median(res[k]) for k in ["mori", "tile", "seg"])
        best = min(tt, ts)
        if rank == 0:
            print(
                f"{tag:11s} {M:5d}x{N:5d}x{K:5d} {ch:2d} | {tm:6.1f} us | {tt:8.1f} us | {ts:7.1f} us | {tm/best:8.3f}x | {rls['mori']:.2e}/{rls['tile']:.2e}/{rls['seg']:.2e}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ops", nargs="+", default=["gemm_a2a", "a2a_gemm"], choices=["gemm_a2a", "a2a_gemm"])
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()

    if rank == 0:
        abi = aj.verify_mori_cco_abi(force=True)
        print(f"Mori CCO ABI verified against installed cco.hpp ({len(abi)} fields exact)", flush=True)
    dist.barrier()

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)

    with Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=(4 << 30)) as comm:
        if "gemm_a2a" in args.ops:
            bench_gemm_a2a(comm, rank, world, args.rounds)
        if "a2a_gemm" in args.ops:
            bench_a2a_gemm(comm, rank, world, args.rounds)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
