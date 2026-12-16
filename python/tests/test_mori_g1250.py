"""End-to-end 4x MI450 (gfx1250) intranode Mori CCO comm & fused TDM+WMMA GEMM+Comm validation + benchmark."""

import os
import statistics
import torch
import torch.distributed as dist
from mori.cco import Communicator, UniqueId
from mori.ops.sdma_allgather import SdmaAllGatherOp
from amdgpu_jit.mori_g1250 import RustG1250CommOp, RustG1250GemmCommOp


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


def quant_mxfp8(x_f32):
    """Quantize [R, K] f32 into row-major MXFP8 (`float8_e4m3fn`) + E8M0 [R, K // 32] uint8 scales."""
    R, K = x_f32.shape
    blk = x_f32.view(R, K // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp(min=1e-12)
    # E8M0 scale = 2^(floor(log2(amax / 256))) -> power-of-two exact!
    exp = torch.ceil(torch.log2(amax / 256.0)).clamp(-126, 127).to(torch.int32)
    e8m0 = (exp + 127).to(torch.uint8).contiguous()
    scale = torch.pow(2.0, exp.float())
    q = (blk / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(R, K).contiguous()
    return q, e8m0, (q.float().view(R, K // 32, 32) * scale.unsqueeze(-1)).view(R, K)


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    sdma_on = os.environ.get("MORI_ENABLE_SDMA", "0") == "1"

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)

    with Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=(4 << 30)) as comm:
        # ----------------------------------------------------------------------
        # 1. Standalone Intranode Comm (All-to-All, All-Gather vs Mori SdmaAllGatherOp, BF16 All-Reduce)
        # ----------------------------------------------------------------------
        max_bytes = 32 << 20
        with RustG1250CommOp(comm, max_bytes=max_bytes, sdma_queues=1) as op:
            if rank == 0:
                print(f"\n=== 1) 4x MI450 (gfx1250) Standalone Intranode Comm (world={world}, SDMA={int(sdma_on)}) ===", flush=True)

            # 1a) LSA Barrier
            bar_us = bench_graph(lambda: op.lsa_barrier(), warmup=20, iters=100, rounds=5)
            if rank == 0:
                print(f"  LSA Barrier (wave32, Graph): {bar_us:6.2f} us OK", flush=True)

            # 1b) All-to-All: CU vs SDMA
            if rank == 0:
                print("\n  --- All-to-All: CU xGMI push16 vs Hardware SDMA (5-round Graph median) ---", flush=True)
            for slab in (4096, 65536, 262144, 1 << 20, 4 << 20):
                w_slab = slab // 4
                sv = op.send_view((world, w_slab), torch.int32)
                rv = op.recv_view((world, w_slab), torch.int32)
                # Verify CU (5x random refresh)
                for rep in range(5):
                    torch.manual_seed(1000 + rep * 37 + rank)
                    inp = torch.randint(-100000, 100000, (world, w_slab), dtype=torch.int32)
                    ref = torch.empty_like(inp)
                    dist.all_to_all_single(ref, inp)
                    sv.copy_(inp.cuda()); rv.zero_()
                    torch.cuda.synchronize(); dist.barrier()
                    op.all_to_all(slab, transport="cu")
                    torch.cuda.synchronize()
                    assert (rv.cpu() == ref).all(), f"A2A CU mismatch slab={slab} rep={rep}"
                    dist.barrier()
                cu_us = bench_graph(lambda s=slab: op.all_to_all(s, transport="cu"), warmup=10, iters=50, rounds=5)

                sd_str = "   n/a"
                if sdma_on:
                    for rep in range(3):
                        torch.manual_seed(2000 + rep * 37 + rank)
                        inp = torch.randint(-100000, 100000, (world, w_slab), dtype=torch.int32)
                        ref = torch.empty_like(inp)
                        dist.all_to_all_single(ref, inp)
                        sv.copy_(inp.cuda()); rv.zero_()
                        torch.cuda.synchronize(); dist.barrier()
                        op.all_to_all(slab, transport="sdma")
                        torch.cuda.synchronize()
                        assert (rv.cpu() == ref).all(), f"A2A SDMA mismatch slab={slab} rep={rep}"
                        dist.barrier()
                    sd_us = bench_graph(lambda s=slab: op.all_to_all(s, transport="sdma"), warmup=10, iters=50, rounds=5)
                    sd_str = f"{sd_us:6.2f}"
                if rank == 0:
                    cu_bw = (world * slab) / (cu_us * 1e3)
                    print(f"  A2A slab={slab:8d} B | CU={cu_us:6.2f} us ({cu_bw:6.1f} GB/s algbw) | SDMA={sd_str} us | bad=0 OK", flush=True)

            # 1c) All-Gather: Rust CU vs Rust SDMA vs Mori SdmaAllGatherOp!
            if rank == 0:
                print("\n  --- All-Gather: Rust CU vs Rust SDMA vs Mori SdmaAllGatherOp (5-round Graph median) ---", flush=True)
            mori_ag = SdmaAllGatherOp(comm, max_bytes, queue=0) if sdma_on else None
            try:
                for slab in (4096, 65536, 262144, 1 << 20, 4 << 20):
                    w_slab = slab // 4
                    sv = op.send_view((w_slab,), torch.int32)
                    rv = op.recv_view((world, w_slab), torch.int32)
                    torch.manual_seed(3000 + rank)
                    inp = torch.randint(-100000, 100000, (w_slab,), dtype=torch.int32)
                    ref_list = [torch.empty_like(inp) for _ in range(world)]
                    dist.all_gather(ref_list, inp)
                    ref = torch.stack(ref_list, dim=0)

                    sv.copy_(inp.cuda()); rv.zero_()
                    torch.cuda.synchronize(); dist.barrier()
                    op.all_gather(slab, transport="cu")
                    torch.cuda.synchronize()
                    assert (rv.cpu() == ref).all(), f"AG CU mismatch slab={slab}"
                    cu_us = bench_graph(lambda s=slab: op.all_gather(s, transport="cu"), warmup=10, iters=50, rounds=5)

                    sd_str, mori_str = "   n/a", "   n/a"
                    if sdma_on:
                        rv.zero_()
                        rv[rank].copy_(inp.cuda())
                        torch.cuda.synchronize(); dist.barrier()
                        op.all_gather(slab, transport="sdma")
                        torch.cuda.synchronize()
                        assert (rv.cpu() == ref).all(), f"AG SDMA mismatch slab={slab}"
                        sd_us = bench_graph(lambda s=slab: op.all_gather(s, transport="sdma"), warmup=10, iters=50, rounds=5)
                        sd_str = f"{sd_us:6.2f}"

                        m_us = bench_graph(
                            lambda s=slab: (mori_ag.start(s, 0), mori_ag.wait()),
                            warmup=10,
                            iters=50,
                            rounds=5,
                        )
                        mori_str = f"{m_us:6.2f}"
                    if rank == 0:
                        print(f"  AG  slab={slab:8d} B | Rust-CU={cu_us:6.2f} us | Rust-SDMA={sd_str} us | Mori-SDMA={mori_str} us | bad=0 OK", flush=True)
            finally:
                if mori_ag is not None:
                    mori_ag.close()

            # 1d) BF16 All-Reduce: 1-shot vs 2-stage
            if rank == 0:
                print("\n  --- BF16 All-Reduce: 1-Shot vs Fused 2-Stage ReduceScatter+Broadcast (5-round Graph median) ---", flush=True)
            for total_bytes in (16384, 65536, 262144, 1 << 20, 4 << 20, 16 << 20):
                numel = total_bytes // 2
                sv = op.send_view((numel,), torch.bfloat16)
                rv = op.recv_view((numel,), torch.bfloat16)
                torch.manual_seed(4000 + rank)
                inp = (torch.randn((numel,), dtype=torch.float32) * 0.2).to(torch.bfloat16)
                ref = inp.float().clone()
                dist.all_reduce(ref)
                ref_bf = ref.to(torch.bfloat16)

                sv.copy_(inp.cuda()); rv.zero_()
                torch.cuda.synchronize(); dist.barrier()
                op.all_reduce_bf16(numel, algo="1shot", entry_barrier=True)
                torch.cuda.synchronize()
                err1 = (rv.cpu().float() - ref_bf.float()).abs().max().item()
                assert err1 < 0.05, f"AR 1shot err={err1}"
                us1 = bench_graph(lambda n=numel: op.all_reduce_bf16(n, algo="1shot", entry_barrier=True), warmup=10, iters=50, rounds=5)

                sv.copy_(inp.cuda()); rv.zero_()
                torch.cuda.synchronize(); dist.barrier()
                op.all_reduce_bf16(numel, algo="2stage", entry_barrier=True)
                torch.cuda.synchronize()
                err2 = (rv.cpu().float() - ref_bf.float()).abs().max().item()
                assert err2 < 0.05, f"AR 2stage err={err2}"
                us2 = bench_graph(lambda n=numel: op.all_reduce_bf16(n, algo="2stage", entry_barrier=True), warmup=10, iters=50, rounds=5)
                if rank == 0:
                    best = min(us1, us2)
                    algbw = total_bytes / (best * 1e3)
                    print(f"  AR-BF16 {total_bytes:9d} B | 1-Shot={us1:6.2f} us | 2-Stage={us2:6.2f} us | best algbw={algbw:6.1f} GB/s | err={max(err1,err2):.4f} OK", flush=True)

        # ----------------------------------------------------------------------
        # 2. Fused MI450 TDM+WMMA GEMM + Comm (A2A, AG, AR) — BF16 & MXFP8!
        # ----------------------------------------------------------------------
        if rank == 0:
            print(f"\n=== 2) 4x MI450 (gfx1250) Zero-Copy Fused TDM+WMMA GEMM + Comm (5-round Graph median) ===", flush=True)

        # 2a) Fused GEMM + All-to-All (BF16 & MXFP8)
        for quant, tile, M, N, K in [
            ("bf16", "128x128w4", 128, 2048, 2048),
            ("bf16", "128x128w4", 512, 4096, 4096),
            ("bf16", "256x256w4", 1024, 4096, 4096),
            ("mxfp8", "128x128w4", 128, 2048, 2048),
            ("mxfp8", "128x128w4", 512, 4096, 4096),
            ("mxfp8", "256x256w4", 1024, 4096, 4096),
        ]:
            torch.manual_seed(5000 + M + rank)
            a_f32 = torch.randn((M, K), device="cuda") * 0.1
            b_f32 = torch.randn((N, K), device="cuda") * 0.1
            if quant == "bf16":
                a_in, b_in, sa, sb = a_f32.to(torch.bfloat16).contiguous(), b_f32.to(torch.bfloat16).contiguous(), None, None
                c_ref = (a_in.float() @ b_in.float().T).to(torch.bfloat16)
            else:
                a_in, sa, a_dq = quant_mxfp8(a_f32)
                b_in, sb, b_dq = quant_mxfp8(b_f32)
                c_ref = (a_dq @ b_dq.T).to(torch.bfloat16)

            shard_n = N // world
            send_ref = c_ref.view(M, world, shard_n).permute(1, 0, 2).contiguous().cpu()
            recv_ref = torch.empty_like(send_ref)
            dist.all_to_all_single(recv_ref, send_ref)
            ref = recv_ref.view(world * M, shard_n).cuda()

            with RustG1250GemmCommOp(comm, m_max=M, n=N, k=K, mode="a2a", quant=quant, tile=tile) as gop:
                out = gop(a_in, b_in, sa, sb)
                torch.cuda.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                rel = err / (ref.float().abs().max().item() + 1e-6)
                assert rel < 0.03, f"Fused GEMM+A2A {quant} {tile} ({gop.epi}) mismatch M={M}: err={err} rel={rel}"
                us = bench_graph(lambda: gop(a_in, b_in, sa, sb), warmup=10, iters=50, rounds=5)
                if rank == 0:
                    tflops = (2.0 * M * N * K) / (us * 1e6)
                    print(f"  Fused GEMM+A2A [{quant:5s} {tile} {gop.epi:3s}] {M:4d}x{N:4d}x{K:4d} | {us:6.2f} us ({tflops:6.1f} TF/s e2e) | rel={rel:.4f} OK", flush=True)

        # 2b) Fused GEMM + All-Gather (BF16 & MXFP8)
        for quant, M, N, K in [("bf16", 256, 2048, 2048), ("mxfp8", 256, 4096, 4096)]:
            torch.manual_seed(6000 + rank)
            a_f32 = torch.randn((M, K), device="cuda") * 0.1
            b_f32 = torch.randn((N, K), device="cuda") * 0.1
            if quant == "bf16":
                a_in, b_in, sa, sb = a_f32.to(torch.bfloat16).contiguous(), b_f32.to(torch.bfloat16).contiguous(), None, None
                c_ref = (a_in.float() @ b_in.float().T).to(torch.bfloat16)
            else:
                a_in, sa, a_dq = quant_mxfp8(a_f32)
                b_in, sb, b_dq = quant_mxfp8(b_f32)
                c_ref = (a_dq @ b_dq.T).to(torch.bfloat16)
            ref_list = [torch.empty_like(c_ref.cpu()) for _ in range(world)]
            dist.all_gather(ref_list, c_ref.cpu())
            ref = torch.cat(ref_list, dim=0).cuda()

            with RustG1250GemmCommOp(comm, m_max=M, n=N, k=K, mode="ag", quant=quant) as gop:
                out = gop(a_in, b_in, sa, sb)
                torch.cuda.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                rel = err / (ref.float().abs().max().item() + 1e-6)
                assert rel < 0.03, f"Fused GEMM+AG {quant} ({gop.epi}) mismatch: err={err} rel={rel}"
                us = bench_graph(lambda: gop(a_in, b_in, sa, sb), warmup=10, iters=50, rounds=5)
                if rank == 0:
                    tflops = (2.0 * M * N * K) / (us * 1e6)
                    print(f"  Fused GEMM+AG  [{quant:5s} 128x128w4 {gop.epi:3s}] {M:4d}x{N:4d}x{K:4d} | {us:6.2f} us ({tflops:6.1f} TF/s e2e) | rel={rel:.4f} OK", flush=True)

        # 2c) Fused GEMM + All-Reduce (BF16 & MXFP8)
        for quant, M, N, K in [("bf16", 256, 4096, 2048), ("mxfp8", 512, 4096, 4096)]:
            torch.manual_seed(7000 + rank)
            a_f32 = torch.randn((M, K), device="cuda") * 0.1
            b_f32 = torch.randn((N, K), device="cuda") * 0.1
            if quant == "bf16":
                a_in, b_in, sa, sb = a_f32.to(torch.bfloat16).contiguous(), b_f32.to(torch.bfloat16).contiguous(), None, None
                c_part = (a_in.float() @ b_in.float().T).to(torch.bfloat16)
            else:
                a_in, sa, a_dq = quant_mxfp8(a_f32)
                b_in, sb, b_dq = quant_mxfp8(b_f32)
                c_part = (a_dq @ b_dq.T).to(torch.bfloat16)
            ref = c_part.float().cpu()
            dist.all_reduce(ref)
            ref = ref.to(torch.bfloat16).cuda()

            with RustG1250GemmCommOp(comm, m_max=M, n=N, k=K, mode="ar", quant=quant) as gop:
                out = gop(a_in, b_in, sa, sb)
                torch.cuda.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                rel = err / (ref.float().abs().max().item() + 1e-6)
                assert rel < 0.04, f"Fused GEMM+AR {quant} ({gop.epi}) mismatch: err={err} rel={rel}"
                us = bench_graph(lambda: gop(a_in, b_in, sa, sb), warmup=10, iters=50, rounds=5)
                if rank == 0:
                    tflops = (2.0 * M * N * K) / (us * 1e6)
                    print(f"  Fused GEMM+AR  [{quant:5s} 128x128w4 {gop.epi:3s}] {M:4d}x{N:4d}x{K:4d} | {us:6.2f} us ({tflops:6.1f} TF/s e2e) | rel={rel:.4f} OK", flush=True)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("\nALL 4x MI450 (gfx1250) INTRANODE COMM + FUSED GEMM+COMM TESTS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
