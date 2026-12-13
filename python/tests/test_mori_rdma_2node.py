"""End-to-end 2-node (2x8 = 16x MI355X) cross-node RDMA validation & benchmark over Pollara AINIC."""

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


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()

    if rank == 0:
        abi = verify_mori_rdma_abi(force=True)
        print(f"Mori RDMA ABI verified against installed headers ({len(abi)} fields exact)", flush=True)
    dist.barrier()

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)

    max_slab = 2 << 20  # 2 MiB per slab -> 32 MiB send + 32 MiB stage + 32 MiB recv = 96 MiB window
    with Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=(4 << 30)) as comm:
        with RustCrossNodeRdmaOp(comm, max_slab_bytes=max_slab, connection="rail", verify_abi=False) as op:
            assert op.num_nodes >= 2, f"need >=2 nodes, got {op.num_nodes}"
            rail_peer = ((op.my_node ^ 1) * op.lsa_size) + op.lsa_rank

            # ------------------------------------------------------------------
            # Test 1: Point-to-Point Bidirectional Same-Rail GPUDirect RDMA Put+Signal
            # ------------------------------------------------------------------
            if rank == 0:
                print(
                    f"\n=== Test 1: 2-Node ({op.num_nodes}x{op.lsa_size}={world} GPUs) Bidirectional Same-Rail GPUDirect RDMA Put+Signal ===",
                    flush=True,
                )
            for nbytes in (4096, 65536, 262144, 1 << 20, 4 << 20, 16 << 20):
                nwords = nbytes // 4
                sbuf = op.send_buffer(max_slab, dtype=torch.int32).view(-1)[:nwords]
                rbuf = op.recv_buffer(max_slab, dtype=torch.int32).view(-1)[:nwords]
                # 5x back-to-back random-pattern refresh stress
                for rep in range(5):
                    tag = (rank + 1) * 1000003 + rep * 97 + 13
                    exp_tag = (rail_peer + 1) * 1000003 + rep * 97 + 13
                    sbuf.copy_(torch.arange(nwords, device="cuda", dtype=torch.int32) + tag)
                    rbuf.zero_()
                    torch.cuda.synchronize()
                    dist.barrier()
                    op.put_signal(rail_peer, nbytes, wait_peer=True, do_flush=True)
                    torch.cuda.synchronize()
                    exp = torch.arange(nwords, device="cuda", dtype=torch.int32) + exp_tag
                    bad = (rbuf != exp).sum().item()
                    assert bad == 0, f"rank {rank} P2P RDMA mismatch nbytes={nbytes} rep={rep}: bad={bad}"
                    dist.barrier()

                us = bench_iters(
                    lambda nb=nbytes: op.put_signal(rail_peer, nb, wait_peer=True, do_flush=True),
                    warmup=10,
                    iters=40 if nbytes <= (4 << 20) else 20,
                    rounds=5,
                )
                # Bidirectional: each NIC sends nbytes AND receives nbytes simultaneously
                unidir_gbps = (nbytes * 8.0) / (us * 1e3)
                agg_8rail_gbps = unidir_gbps * op.lsa_size
                if rank == 0:
                    print(
                        f"  P2P RDMA Put+Signal {nbytes:10d} B | {us:7.2f} us | {unidir_gbps:6.2f} Gb/s/rail (unidir) | {agg_8rail_gbps:7.2f} Gb/s (8 rails)",
                        flush=True,
                    )

            # ------------------------------------------------------------------
            # Test 2: 16-GPU 2-Stage Hybrid World Barrier (LSA + Same-Rail RDMA)
            # ------------------------------------------------------------------
            if rank == 0:
                print(
                    f"\n=== Test 2: {world}-GPU 2-Stage Hybrid World Barrier (LSA + Same-Rail RDMA) ===",
                    flush=True,
                )
            for _ in range(50):
                op.rail_barrier()
            torch.cuda.synchronize()
            bar_us = bench_graph(lambda: op.rail_barrier(), warmup=10, iters=100, rounds=5)
            if rank == 0:
                print(f"  Hybrid World Barrier ({world} GPUs, CUDA Graph): {bar_us:6.2f} us OK", flush=True)

            # ------------------------------------------------------------------
            # Test 3: 16-GPU Single-Kernel Hierarchical Multi-Node All-to-All
            # ------------------------------------------------------------------
            if rank == 0:
                print(
                    f"\n=== Test 3: {world}-GPU Single-Kernel Hierarchical 2-Stage Rail-Only All-to-All ===",
                    flush=True,
                )
            for slab in (4096, 65536, 262144, 1 << 20, 2 << 20):
                s_i32 = op.send_buffer(slab, dtype=torch.int32)
                w_per_slab = slab // 4
                # 5x random-refresh exact byte-for-byte verification against dist.all_to_all_single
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
                    assert bad == 0, f"rank {rank} hier A2A mismatch slab={slab} rep={rep}: bad={bad}"
                    dist.barrier()

                us = bench_graph(
                    lambda sb=slab: op.all_to_all(sb),
                    warmup=10,
                    iters=40 if slab <= (1 << 20) else 20,
                    rounds=5,
                )
                # Inter-node traffic per GPU = (num_nodes - 1) * lsa_size * slab (unidir)
                rdma_bytes_per_gpu = (op.num_nodes - 1) * op.lsa_size * slab
                rdma_gbps_per_rail = (rdma_bytes_per_gpu * 8.0) / (us * 1e3)
                total_a2a_gbs = (world * slab) / (us * 1e3)  # GB/s per GPU (algbw)
                if rank == 0:
                    print(
                        f"  Hier-A2A slab={slab:7d} B (RDMA={rdma_bytes_per_gpu//1024:5d} KiB/rail) | {us:7.2f} us | {rdma_gbps_per_rail:6.2f} Gb/s/rail | {total_a2a_gbs:6.2f} GB/s algbw | OK",
                        flush=True,
                    )

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("\nALL 2-NODE (16-GPU) CROSS-NODE RDMA TESTS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
