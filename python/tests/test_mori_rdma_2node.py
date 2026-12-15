"""End-to-end 2-node (2x8 = 16x MI355X) cross-node RDMA validation & benchmark over Pollara AINIC.

Supports testing:
  - `transport="ionic"` (direct GPU-initiated Pensando Ionic IBGDA: Fast Path vs Locked Baseline)
  - `transport="proxy"` (`ccoProxy` KIWI LL8 GPU->Host-Proxy RDMA)
  - `connection="rail"` (same-rail) and `connection="crossnode"` (full-mesh cross-rail!)
"""

import argparse
import os
import statistics
import torch
import torch.distributed as dist
from mori.cco import Communicator, UniqueId
from amdgpu_jit.mori_rdma import RustCrossNodeRdmaOp, verify_mori_rdma_abi


def bench_iters(fn, warmup=10, iters=50, rounds=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    meds = []
    for _ in range(rounds):
        dist.barrier()
        torch.cuda.synchronize()
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        meds.append(e0.elapsed_time(e1) * 1e3 / iters)
    return statistics.median(meds)


def bench_graph(fn, warmup=10, iters=50, rounds=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    meds = []
    for _ in range(rounds):
        dist.barrier()
        torch.cuda.synchronize()
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        meds.append(e0.elapsed_time(e1) * 1e3 / iters)
    return statistics.median(meds)


def run_suite(transport: str, connection: str, fast: bool, rank: int, world: int):
    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    tag = f"{transport}({'fast' if fast else 'locked'}, conn={connection})"
    max_slab = 2 << 20  # 2 MiB/slab -> 32 MiB send + 32 MiB stage + 32 MiB recv

    with Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=(4 << 30)) as comm:
        with RustCrossNodeRdmaOp(
            comm,
            max_slab_bytes=max_slab,
            transport=transport,
            connection=connection,
            fast=fast,
            verify_abi=False,
        ) as op:
            assert op.num_nodes >= 2, f"need >=2 nodes, got {op.num_nodes}"
            rail_peer = ((op.my_node ^ 1) * op.lsa_size) + op.lsa_rank
            # Cross-rail peer on remote node when full-mesh (`connection="crossnode"`)
            xrail_peer = ((op.my_node ^ 1) * op.lsa_size) + ((op.lsa_rank + 1) % op.lsa_size)
            xrail_src = ((op.my_node ^ 1) * op.lsa_size) + ((op.lsa_rank - 1) % op.lsa_size)

            # 1) Same-rail bidirectional GPUDirect RDMA Put+Signal (+ rapid 20x random-refresh hazard test!)
            if rank == 0:
                print(
                    f"\n=== [{tag}] Test 1: 2-Node ({op.num_nodes}x{op.lsa_size}={world} GPUs) Same-Rail GPUDirect RDMA Put+Signal ===",
                    flush=True,
                )
            for nbytes in (4096, 65536, 262144, 1 << 20, 4 << 20, 16 << 20):
                nwords = nbytes // 4
                sbuf = op.send_buffer(max_slab, dtype=torch.int32).view(-1)[:nwords]
                rbuf = op.recv_buffer(max_slab, dtype=torch.int32).view(-1)[:nwords]
                n_reps = 20 if nbytes == 4096 else 5
                for rep in range(n_reps):
                    ptag = (rank + 1) * 1000003 + rep * 97 + 13
                    exp_tag = (rail_peer + 1) * 1000003 + rep * 97 + 13
                    sbuf.copy_(torch.arange(nwords, device="cuda", dtype=torch.int32) + ptag)
                    rbuf.zero_()
                    torch.cuda.synchronize()
                    dist.barrier()
                    op.put_signal(rail_peer, nbytes, wait_peer=True, do_flush=True)
                    torch.cuda.synchronize()
                    exp = torch.arange(nwords, device="cuda", dtype=torch.int32) + exp_tag
                    bad = (rbuf != exp).sum().item()
                    assert bad == 0, f"[{tag}] rank {rank} P2P mismatch nbytes={nbytes} rep={rep}: bad={bad}"
                    dist.barrier()

                us = bench_graph(
                    lambda nb=nbytes: op.put_signal(rail_peer, nb, wait_peer=True, do_flush=True),
                    warmup=20,
                    iters=100 if nbytes <= 262144 else (40 if nbytes <= (4 << 20) else 20),
                    rounds=5,
                )
                unidir_gbps = (nbytes * 8.0) / (us * 1e3)
                agg_8rail_gbps = unidir_gbps * op.lsa_size
                if rank == 0:
                    print(
                        f"  [{tag}] P2P {nbytes:10d} B | {us:7.2f} us | {unidir_gbps:6.2f} Gb/s/rail (unidir) | {agg_8rail_gbps:7.2f} Gb/s (8 rails) | OK",
                        flush=True,
                    )

            # 1b) Full-mesh Cross-Rail Put+Signal verification when connection="crossnode"
            if connection in ("crossnode", "full") and op.lsa_size >= 2:
                nbytes = 65536
                nwords = nbytes // 4
                sbuf = op.send_buffer(max_slab, dtype=torch.int32).view(-1)[:nwords]
                rbuf = op.recv_buffer(max_slab, dtype=torch.int32).view(-1)[:nwords]
                for rep in range(5):
                    ptag = (rank + 1) * 777773 + rep * 31
                    exp_tag = (xrail_src + 1) * 777773 + rep * 31
                    sbuf.copy_(torch.arange(nwords, device="cuda", dtype=torch.int32) + ptag)
                    rbuf.zero_()
                    torch.cuda.synchronize()
                    dist.barrier()
                    op.put_signal(xrail_peer, nbytes, wait_peer=True, do_flush=True)
                    torch.cuda.synchronize()
                    exp = torch.arange(nwords, device="cuda", dtype=torch.int32) + exp_tag
                    bad = (rbuf != exp).sum().item()
                    assert bad == 0, f"[{tag}] rank {rank} CROSS-RAIL mismatch rep={rep}: bad={bad}"
                    dist.barrier()
                xus = bench_graph(
                    lambda: op.put_signal(xrail_peer, nbytes, wait_peer=True, do_flush=True),
                    warmup=20,
                    iters=100,
                    rounds=5,
                )
                if rank == 0:
                    print(
                        f"  [{tag}] CROSS-RAIL (r -> (r+1)%8 remote) 65536 B | {xus:7.2f} us | {(nbytes*8)/(xus*1e3):6.2f} Gb/s/rail | bad=0 OK!",
                        flush=True,
                    )

            # 2) Hybrid World Barrier (proxy transport)
            if op._k_bar is not None:
                for _ in range(50):
                    op.rail_barrier()
                torch.cuda.synchronize()
                bar_us = bench_graph(lambda: op.rail_barrier(), warmup=10, iters=100, rounds=5)
                if rank == 0:
                    print(f"  [{tag}] Hybrid World Barrier ({world} GPUs, Graph): {bar_us:6.2f} us OK", flush=True)

            # 3) 16-GPU Single-Kernel Hierarchical 2-Stage Multi-Node All-to-All (only on fast / proxy)
            if fast or transport == "proxy":
                if rank == 0:
                    print(
                        f"\n=== [{tag}] Test 2: {world}-GPU Single-Kernel Hierarchical 2-Stage Multi-Node All-to-All ===",
                        flush=True,
                    )
                for slab in (4096, 65536, 262144, 1 << 20, 2 << 20):
                    s_i32 = op.send_buffer(slab, dtype=torch.int32)
                    w_per_slab = slab // 4
                    for rep in range(5):
                        torch.manual_seed(5000 + rep * 100 + rank)
                        inp = torch.randint(-100000, 100000, (world, w_per_slab), dtype=torch.int32)
                        ref = torch.empty_like(inp)
                        dist.all_to_all_single(ref, inp)
                        s_i32.copy_(inp.cuda())
                        op.recv_buffer(slab, dtype=torch.int32).zero_()
                        torch.cuda.synchronize()
                        dist.barrier()
                        out = op.all_to_all(slab, dtype=torch.int32)
                        torch.cuda.synchronize()
                        bad = (out.cpu() != ref).sum().item()
                        assert bad == 0, f"[{tag}] rank {rank} hier A2A mismatch slab={slab} rep={rep}: bad={bad}"
                        dist.barrier()

                    us = bench_graph(
                        lambda sb=slab: op.all_to_all(sb),
                        warmup=10,
                        iters=60 if slab <= 262144 else (30 if slab <= (1 << 20) else 15),
                        rounds=5,
                    )
                    rdma_bytes_per_gpu = (op.num_nodes - 1) * op.lsa_size * slab
                    rdma_gbps_per_rail = (rdma_bytes_per_gpu * 8.0) / (us * 1e3)
                    total_a2a_gbs = (world * slab) / (us * 1e3)
                    if rank == 0:
                        print(
                            f"  [{tag}] Hier-A2A slab={slab:7d} B (RDMA={rdma_bytes_per_gpu//1024:5d} KiB/rail) | {us:7.2f} us | {rdma_gbps_per_rail:6.2f} Gb/s/rail | {total_a2a_gbs:6.2f} GB/s algbw | OK",
                            flush=True,
                        )
    dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["ionic_fast", "ionic_locked", "proxy"])
    ap.add_argument("--connection", default="rail", choices=["rail", "crossnode", "full"])
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()

    if rank == 0:
        abi = verify_mori_rdma_abi(force=True)
        print(f"Mori RDMA ABI verified against installed headers ({len(abi)} fields exact)", flush=True)
    dist.barrier()

    for m in args.modes:
        if m == "ionic_fast":
            run_suite("ionic", args.connection, True, rank, world)
        elif m == "ionic_locked":
            run_suite("ionic", args.connection, False, rank, world)
        elif m == "proxy":
            run_suite("proxy", args.connection, True, rank, world)
        else:
            raise ValueError(f"unknown mode {m}")

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("\nALL 2-NODE (16-GPU) CROSS-NODE RDMA TESTS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
