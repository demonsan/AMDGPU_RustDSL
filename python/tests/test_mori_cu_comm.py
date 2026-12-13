import os, statistics
import torch
import torch.distributed as dist
from mori.cco import Communicator, UniqueId
from mori.ops.gemm_ar import preshuffle_b
from amdgpu_jit.mori_ops import RustGemmA2AOp, RustA2aGemmOp


def quant_fp8_pt(x):
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    sc = (amax / 448.0).to(torch.float32)
    q = (x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), sc.squeeze(-1).contiguous()


def bench_graph(fn, warmup=10, iters=50, rounds=5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    dist.barrier()
    meds = []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        dist.barrier()
        torch.cuda.synchronize()
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        meds.append(e0.elapsed_time(e1) * 1e3 / iters)
    return statistics.median(meds), out


def run_gemm_a2a(comm, rank, world, sdma_on):
    if rank == 0:
        print(f"\n=== GEMM + A2A (world={world}, MORI_ENABLE_SDMA={int(sdma_on)}): CU vs SDMA (5-round CUDA Graph median us) ===", flush=True)
    groups = [
        (4096, 4096, [64, 128, 256, 512, 1024]),
        (8192, 4096, [512, 1024, 2048, 4096]),
    ]
    for N, K, ms in groups:
        if N % (world * 128) != 0:
            continue
        m_max = max(ms)
        shard_n = N // world
        torch.manual_seed(100 + rank)
        b_bf = torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.1
        b_fp8, b_sc = quant_fp8_pt(b_bf)
        b_pre = preshuffle_b(b_fp8)

        can_sdma = sdma_on and (N % (world * 256) == 0)
        op_cu = RustGemmA2AOp(comm, n=N, k=K, m_max=m_max, transport="cu", war_credit=True, verify_abi=False)
        op_sd = RustGemmA2AOp(comm, n=N, k=K, m_max=m_max, transport="sdma", verify_abi=False) if can_sdma else None
        try:
            for M in ms:
                torch.manual_seed(1000 + M + rank)
                a_bf = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.1
                a_fp8, a_sc = quant_fp8_pt(a_bf)
                c_ref = (a_fp8.float() * a_sc[:, None]) @ (b_fp8.float() * b_sc[:, None]).T
                send_ref = c_ref.view(M, world, shard_n).permute(1, 0, 2).contiguous().to(torch.bfloat16).cpu()
                recv_ref = torch.empty_like(send_ref)
                dist.all_to_all_single(recv_ref, send_ref)
                ref = recv_ref.view(world * M, shard_n).cuda()

                out_cu = op_cu(a_fp8, b_pre, a_sc, b_sc)
                torch.cuda.synchronize()
                err = (out_cu.float() - ref.float()).abs().max().item()
                rel = err / (ref.float().abs().max().item() + 1e-6)
                assert rel < 0.03, f"rank {rank} GEMM+A2A CU mismatch M={M}: max_err={err} rel={rel}"
                # 3x random refresh stress
                for rep in range(3):
                    a2 = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.1
                    a2_f8, a2_sc = quant_fp8_pt(a2)
                    c2 = (a2_f8.float() * a2_sc[:, None]) @ (b_fp8.float() * b_sc[:, None]).T
                    s2 = c2.view(M, world, shard_n).permute(1, 0, 2).contiguous().to(torch.bfloat16).cpu()
                    r2 = torch.empty_like(s2)
                    dist.all_to_all_single(r2, s2)
                    o2 = op_cu(a2_f8, b_pre, a2_sc, b_sc)
                    torch.cuda.synchronize()
                    r2_gpu = r2.view(world * M, shard_n).cuda()
                    e2 = (o2.float() - r2_gpu.float()).abs().max().item()
                    assert e2 / (r2_gpu.float().abs().max().item() + 1e-6) < 0.03, f"refresh {rep} failed"

                cu_us, _ = bench_graph(lambda: op_cu(a_fp8, b_pre, a_sc, b_sc))
                sdma_str, ratio_str = "   n/a", "   n/a"
                if op_sd is not None and M >= 128:
                    sd_us, _ = bench_graph(lambda: op_sd(a_fp8, b_pre, a_sc, b_sc))
                    sdma_str = f"{sd_us:6.2f}"
                    ratio_str = f"{sd_us / cu_us:5.2f}x"
                if rank == 0:
                    bm, bn = op_cu.tile_for(M)
                    print(
                        f"  GEMM+A2A M={M:4d} N={N:4d} K={K:4d} ({bm:3d}x{bn:3d}) | CU={cu_us:6.2f} us | SDMA={sdma_str} us | SDMA/CU={ratio_str} | rel={rel:.4f} OK",
                        flush=True,
                    )
        finally:
            op_cu.close()
            if op_sd is not None:
                op_sd.close()


def run_a2a_gemm(comm, rank, world, sdma_on):
    if rank == 0:
        print(f"\n=== A2A + GEMM (world={world}, MORI_ENABLE_SDMA={int(sdma_on)}): CU vs SDMA (5-round CUDA Graph median us) ===", flush=True)
    groups = [
        (4096, 4096, [64, 128, 256, 512, 1024]),
        (4096, 8192, [256, 512, 1024, 2048]),
    ]
    for N, K, ms in groups:
        m_max = max(ms)
        ks = K // world
        torch.manual_seed(200 + rank)
        b_bf = torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.1
        b_fp8, b_sc = quant_fp8_pt(b_bf)
        b_pre = preshuffle_b(b_fp8)

        can_sdma = sdma_on and (N % 256 == 0)
        op_cu = RustA2aGemmOp(comm, n=N, k=K, m_max=m_max, transport="cu", verify_abi=False)
        op_sd = RustA2aGemmOp(comm, n=N, k=K, m_max=m_max, transport="sdma", verify_abi=False) if can_sdma else None
        try:
            for M in ms:
                torch.manual_seed(2000 + M + rank)
                a_send_bf = torch.randn((world * M, ks), device="cuda", dtype=torch.float32) * 0.1
                a_send_f8, _ = quant_fp8_pt(a_send_bf)
                a_sc = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.05

                recv_f8 = torch.empty((world, M, ks), dtype=torch.uint8)
                dist.all_to_all_single(recv_f8, a_send_f8.view(torch.uint8).view(world, M, ks).cpu())
                a_full = recv_f8.cuda().view(torch.float8_e4m3fn).permute(1, 0, 2).contiguous().view(M, K)
                ref = ((a_full.float() * a_sc[:, None]) @ (b_fp8.float() * b_sc[:, None]).T).to(torch.bfloat16)

                sb = op_cu.send_buffer(M)
                sb.copy_(a_send_f8)
                out_cu = op_cu(sb, b_pre, a_sc, b_sc)
                torch.cuda.synchronize()
                err = (out_cu.float() - ref.float()).abs().max().item()
                rel = err / (ref.float().abs().max().item() + 1e-6)
                assert rel < 0.03, f"rank {rank} A2A+GEMM CU mismatch M={M}: max_err={err} rel={rel}"
                # 10x rapid back-to-back random refresh stress (verifies single seg==1 buffer_inv coherency!)
                for rep in range(10):
                    a2 = torch.randn((world * M, ks), device="cuda", dtype=torch.float32) * 0.1
                    a2_f8, _ = quant_fp8_pt(a2)
                    r2 = torch.empty((world, M, ks), dtype=torch.uint8)
                    dist.all_to_all_single(r2, a2_f8.view(torch.uint8).view(world, M, ks).cpu())
                    af2 = r2.cuda().view(torch.float8_e4m3fn).permute(1, 0, 2).contiguous().view(M, K)
                    ref2 = ((af2.float() * a_sc[:, None]) @ (b_fp8.float() * b_sc[:, None]).T).to(torch.bfloat16)
                    sb.copy_(a2_f8)
                    o2 = op_cu(sb, b_pre, a_sc, b_sc)
                    torch.cuda.synchronize()
                    e2 = (o2.float() - ref2.float()).abs().max().item()
                    assert e2 / (ref2.float().abs().max().item() + 1e-6) < 0.03, f"a2a_gemm refresh {rep} failed"

                sb.copy_(a_send_f8)
                cu_us, _ = bench_graph(lambda: op_cu(sb, b_pre, a_sc, b_sc))
                sdma_str, ratio_str = "   n/a", "   n/a"
                if op_sd is not None and M >= 256:
                    sb2 = op_sd.send_buffer(M)
                    sb2.copy_(a_send_f8)
                    sd_us, _ = bench_graph(lambda: op_sd(sb2, b_pre, a_sc, b_sc))
                    sdma_str = f"{sd_us:6.2f}"
                    ratio_str = f"{sd_us / cu_us:5.2f}x"
                if rank == 0:
                    bm, bn = op_cu.tile_for(M)
                    ch = op_cu.chunks_for(M, tr="cu", bm=bm)
                    print(
                        f"  A2A+GEMM M={M:4d} N={N:4d} K={K:4d} ({bm:3d}x{bn:3d},ch={ch}) | CU={cu_us:6.2f} us | SDMA={sdma_str} us | SDMA/CU={ratio_str} | rel={rel:.4f} OK",
                        flush=True,
                    )
        finally:
            op_cu.close()
            if op_sd is not None:
                op_sd.close()


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    sdma_on = os.environ.get("MORI_ENABLE_SDMA", "0") == "1"

    # Fresh Communicator per op family so Mori's per-comm SDMA queue cap is never exceeded on 8 GPUs
    uid1 = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid1, src=0)
    with Communicator.init(world, rank, UniqueId.from_bytes(uid1[0]), per_rank_vmm=(4 << 30)) as comm:
        run_gemm_a2a(comm, rank, world, sdma_on)
    dist.barrier()
    uid2 = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid2, src=0)
    with Communicator.init(world, rank, UniqueId.from_bytes(uid2[0]), per_rank_vmm=(4 << 30)) as comm:
        run_a2a_gemm(comm, rank, world, sdma_on)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
