# Mori CCO 通算融合：接入指南与性能优化方法论（`gfx950` / MI355X）

本文档总结 `AMDGPU_RustDSL` 在 MI355X（`gfx950` / CDNA4）上原生支持节点内通算融合（`GEMM + All-to-All` 与 `All-to-All + GEMM`）的**完整使用方法**与 **Profile 驱动的性能优化方法论**。

核心设计原则：**零改动 Mori 上游源码、零 LLVM CodeGen 依赖、零 FlyDSL 依赖**，全部 52 个设备内核（38 个节点内 SDMA + 9 个节点内 CU xGMI P2P 直推 + 5 个跨节点 RDMA）通过 `amdc gpu-verify --strict` 形式化验证（0 error, 0 unproven）。在大 M 形态（P=8 Llama-3.1-70B / 405B、P=4 6144/9216 形态）上 **13 / 13** 全面超越 Mori FlyDSL；在无 SDMA（`MORI_ENABLE_SDMA=0`）与小/中 M 序列并行（SP，`M = 64..2048`）形态上，原生 CU xGMI P2P 零拷贝直推比 SDMA 再提速 **1.05×–1.73×**；跨节点 GPUDirect RDMA 已在 2 节点 × 8 卡（16× MI355X）8 轨 AMD Pollara AINIC（`ionic_0..ionic_7`）集群上完成全链路真机验证。

---

## 1. 整体架构：Host 复用 Mori CCO + Device 原生 RustDSL 发射

通算融合拆分为**控制面**与**数据/同步热路径**两层，各取所长：

```text
Host (Python, python/amdgpu_jit/mori_ops.py)
  ├─ 复用 mori.cco.Communicator / RegisteredWindow / DevCommHandle
  │    (VMM 对称窗口分配、xGMI P2P 映射、ROCr/Anvil SDMA 队列创建、IPC peer 信号映射)
  ├─ 启动时 fail-closed 校验 Mori C++ ABI (verify_mori_cco_abi -> hipcc 编译探测 cco.hpp)
  └─ 封装 RustGemmA2AOp / RustA2aGemmOp (支持 CUDA Graph、显式非默认 stream、partial-M)
          │
          ▼  (传递 dev_comm.ptr 与 win.handle，单一 .co 跨所有 rank 通用)
Device (RustDSL -> 原生 gfx950 ISA)
  ├─ L4 编译器原语与验证器 (amdgpu-dsl / amdgpu-codegen)
  │    AtomicOp::SwapU32、Op::AtomicGlobalU64、Stmt::FenceSystem{wb,inv}、
  │    Op::RemotePtr (计入 Ledger::remote_view)、VGPR PtrLo/PtrHi/PtrCat、
  │    gfx950 s_sleep / ExecFromMask (含 EXEC 边界常量 VGPR 缓存失效)、
  │    带 cpol!=0 的全局读 DCE 保护与 sched/order.rs 保序
  ├─ L2 Mori CCO 设备原语库 (crates/amdgpu-stage/src/{mori_cco.rs, mori_rdma.rs})
  │    MoriCcoAbi、Window::lsa_ptr、SdmaCtx、CU xGMI P2P 原语 (cu_copy_b128、
  │    cu_release_signal_u32、cu_acquire_signal_u32、cu_all_to_all_barrier)、
  │    跨节点 RDMA 原语 (MoriRdmaAbi、IbgdaWin、ProxyCtx KIWI LL8 环、IonicEndpoint IBGDA)
  └─ 内核族 (crates/amdgpu-kernels/src/comm/)
       ├─ phases.rs      : 6 个单 block 控制/回退 phase 内核
       ├─ rdma_ops.rs    : 5 个跨节点 RDMA 内核 (ccoProxy Put+Signal / Hybrid Barrier / Hier-A2A + Ionic IBGDA)
       ├─ gemm_a2a.rs    : 4-wave FP8 PTPC GEMM+A2A (SDMA, 256x256 / 128x256)
       ├─ gemm_a2a_8w.rs : 8-wave 半 tile 乒乓 GEMM+A2A (SDMA, 405B 高 K 形态)
       ├─ gemm_a2a_cu.rs : 4-wave 零拷贝 epilogue push16 GEMM+A2A (CU xGMI P2P, 64x128/128x256/256x256)
       ├─ a2a_gemm_8w.rs : 8-wave 半 tile 乒乓 A2A+GEMM (SDMA 默认主力)
       ├─ a2a_gemm.rs    : 4-wave FP8 PTPC A2A+GEMM (SDMA 备选 waves=4)
       └─ a2a_gemm_cu.rs : 专用 Push CTA + 单 `seg==1` acquire A2A+GEMM (CU xGMI P2P, 64x128/128x256/256x256)
```

### 1.1 为什么不通过 bitcode 链接 Mori C++ 设备函数？

1. **避免跨函数调用寄存器膨胀**：外部 bitcode 调用或 LLVM ABI 会破坏手调 8-wave 的 `VGPR + AGPR <= 256` 严格预算，容易把 8 waves/CU 挤掉到 4 waves/CU。
2. **保持全链路静态可验证**：RustDSL 原生发射所有 SDMA 写包、门铃、原子锁与屏障指令，使 `amdc gpu-verify --strict` 对所有张量访存（`ptr_a`/`ptr_b`/`ptr_c`/`ptr_sfa`/`ptr_sfb`）保持 100% 越界证明，同时仅对指针追踪的 CCO 控制句柄记录显式 `RemotePtr` 信任账本（`Ledger::remote_view`）。
3. **跨 rank 共享单个二进制**：通过 `rank`/`world_size` kernarg 参数化，单一 `.co` 服务全部 rank，冷启动 JIT 速度比 FlyDSL（每 rank/每形状展开编译）快一个量级。

---

## 2. 使用 Mori CCO 的完整指南

### 2.1 环境与前置条件

在 MI355X（`gfx950`）节点上，需确保：
- 已安装开启 `BUILD_CCO_SDMA=ON` 的 `mori` 包及 ROCm `hipcc` / `clang`；
- 已编译 `amdc`（`cargo build --release --bin amdc`）；
- 多卡运行时设置以下环境变量：

```bash
export MORI_ENABLE_SDMA=1          # 开启 SDMA 传输（若设为 0，transport="auto" 自动无感切换至纯 CU xGMI P2P 模式）
export MORI_SOCKET_IFNAME=lo       # 单机多卡使用环回接口即可
export AMDGPU_JIT_AMDC=/path/to/target/release/amdc
export AMDGPU_JIT_CLANG=/opt/rocm/llvm/bin/clang
export PYTHONPATH=/path/to/AMDGPU_RustDSL/python
```

### 2.1.1 双传输模式：`transport="auto" | "sdma" | "cu"`

`RustGemmA2AOp` 与 `RustA2aGemmOp` 均支持 `transport` 参数（默认 `"auto"`）：
- **`transport="cu"`**：纯 CU xGMI P2P 直推，不申请任何 SDMA 队列（`sdma_queue_count=0`），完全无需 `MORI_ENABLE_SDMA=1`，支持 `M` 为 64 的倍数（含 `64×128` 小 shape SP 专精 tile）。
- **`transport="sdma"`**：强制使用 SDMA 硬件引擎（适合大 M 带宽受限形态）。
- **`transport="auto"`**（推荐默认）：
  - 当环境未开启 SDMA 或 `N` 不满足 256 对齐时，自动走 CU；
  - 当 SDMA 可用时，`GEMM+A2A` 对 `M <= 1024` 选 CU、`M >= 2048` 选 SDMA；`A2A+GEMM` 对 `M <= 1024`（以及 `chunks >= 4` 或 `chunks=None` 时的 `M <= 2048`）选 CU、更大 M 选 SDMA。

> **重要提示 — `CCO_UNCACHED_WINDOW`**：Mori CCO 默认分配 uncached 对称窗口（`CCO_UNCACHED_WINDOW=1`）。若外部显式设 `CCO_UNCACHED_WINDOW=0`，`RustA2aGemmOp` 会主动拒绝 `acquire="none"`，强制使用默认 `acquire="inv"`（含 system release/acquire fence），避免读到 L2 残留旧数据。

### 2.2 ABI 防漂移自动校验（Fail-Closed）

`crates/amdgpu-stage/src/mori_cco.rs` 中的 `MoriCcoAbi` 与已安装 Mori 的 `cco.hpp` 结构体布局严格对应：

| C++ 结构体 | 大小 | 关键字段偏移 |
|---|---:|---|
| `ccoWindowDevice` | 32 B | `winBase=0`, `stride4G=8`, `lsaRank=12` |
| `ccoDevComm` | 256 B | `rank=0`, `worldSize=4`, `lsaSize=8`, `lsaRank=12`, `sdma=168` |
| `ccoSdmaContext` | 32 B | `sdmaNumQueue=0`, `deviceHandles=8`, `signalBuf=16`, `peerSignalPtrs=24` |
| `ccoSdmaQueueDeviceHandle` | 56 B | `queueBuf=0`, `rptr=8`, `wptr=16`, `doorbell=24`, `cachedWptr=32`, `committedWptr=40`, `cachedHwReadIndex=48` |

`RustGemmA2AOp` 和 `RustA2aGemmOp` 构造时默认调用 `amdgpu_jit.verify_mori_cco_abi()`（采用 `hipcc --offload-arch=gfx950` 编译微型 probe 验证全部 19 个字段/常量，进程内缓存）。若 `cco.hpp` 缺失、`hipcc` 不可用或任何字段偏移不匹配，**立即 fail-closed 抛出 `RuntimeError`**，绝不静默跳过。

### 2.3 Python 算子接入示例

两个算子与 Mori 的 `GemmA2AOp` / `A2aGemmOp` 接口兼容，支持 `with` 上下文管理、CUDA Graph 捕获回放、显式非默认 `torch.cuda.Stream` 及 `m < m_max`（partial-M）：

```python
import os
import torch
import torch.distributed as dist
import amdgpu_jit as aj
from mori.cco import Communicator, UniqueId

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group(backend="cpu:gloo")
rank, world = dist.get_rank(), dist.get_world_size()

# 1. 初始化 Mori CCO Communicator (复用 VMM 池与 SDMA 队列)
uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
dist.broadcast_object_list(uid, src=0)
with Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=(4 << 30)) as comm:

    # 2. GEMM + All-to-All (FP8 PTPC; N 须为 world * 256 倍数; K 须为 256 倍数)
    #    自动对 k > 8192 (如 405B) 切换 8-wave 半 tile 乒乓内核，k <= 8192 使用 4-wave
    with aj.RustGemmA2AOp(comm, n=10240, k=8192, m_max=4096, quant="ptpc", single_kernel=True) as op:
        op.self_test()  # 验证 SDMA 实际搬运字节而非静默空跑
        # a_fp8: [M, K] float8_e4m3fn, b_preshuf: [N, K] preshuffled float8_e4m3fn
        # a_scale: [M] fp32, b_scale: [N] fp32
        out = op(a_fp8, b_preshuf, a_scale, b_scale)  # 返回 [world * M, N // world] bf16

    # 3. All-to-All + GEMM (FP8 PTPC; 默认 waves=8, acquire="inv", single_kernel=True)
    #    在 uncached CCO 窗口 (默认) 下可设 acquire="none" 获取最高性能
    with aj.RustA2aGemmOp(comm, n=8192, k=8192, m_max=4096, wait="tile", acquire="none") as op:
        op.self_test()
        # 推荐零拷贝写法：直接写入 op.send_buffer(M) ([world * M, K // world])
        sbuf = op.send_buffer(4096)
        sbuf.copy_(a_local)
        out = op(sbuf, b_preshuf, a_scale, b_scale)  # 返回 [M, N] bf16
```

### 2.4 在自定义 RustDSL 内核中使用 `amdgpu_stage::mori_cco`

若要开发新的通算融合算子（如 `gemm_ar`、`ag_gemm`、`moe_dispatch_gemm`），可直接组合 `crates/amdgpu-stage/src/mori_cco.rs` 中的设备原语：

1. **打开对称窗口地址**：
   `let w = Window::load(&mut b, win_ptr, &abi);`
   `let dst = w.lsa_ptr(&mut b, peer, byte_off);`（返回已打 `RemotePtr` 标签的 64-bit 远程指针）。
2. **SDMA 写包与提交**：
   - 多 CTA 并发向同一 `(peer, qid)` 提交（如 `gemm_a2a` 分 chunk 选举）：先 `acquire_lock`，再 `sdma.put(...)`（内部走 `ReserveSlot` + `ccoSdmaPublishInChainOrder` ballot 链防 SIMT 死锁），再 `release_lock`。
   - 单 wave 独占提交多 chunk（如 `a2a_gemm` Block-0 poster，1 lane 对应 1 peer 队列）：用 `sdma.put_chunks_sole_producer(...)`，一次 `atomic_add_u64` 预留全部 slot，提前发布 `committedWptr`，逐 chunk 立即敲门铃启动传输。
3. **跨 rank 信号等待与回绕安全**：
   - 必须使用 `spin_reach_u32`（基于有符号差值 `(i32)(cur - target) < 0`），避免 32 位单调信号计数器回绕死锁。
   - **禁止**对张量载荷指针（`ptr_a`/`ptr_b`/`ptr_c`/`ptr_sfa`/`ptr_sfb`）使用 `RemotePtr`；应通过精确契约 + `buffer_desc_dyn` 让 `gpu-verify --strict` 证明边界。

### 2.5 常见集成坑点与排查

- **Mori VMM 并发大窗口限制**：在同一个 `Communicator` 内同时开启多个超大窗口可能触发 `ccoMemAlloc: hipMemSetAccess failed (invalid argument)`；用完算子务必 `close()`（或使用 `with` 块顺序切换）。
- **ROCm `clang-22` HSA metadata YAML 1.1 陷阱**：kernarg 名称不能叫 `"n"`（YAML 1.1 解析器会将其误判为布尔值 `false` 导致 `invalid HSA metadata`），一律命名为 `"n_dim"`。
- **动态 `--specialize` 与符号契约一致**：MUBUF descriptor 的 `num_records` 表达式必须与 `arg_tensor` 契约的因子形式一致（例如 `ptr_b` 契约若写为 `world_size * shard_n * k`，则 descriptor 也必须用 `world_size * shard_n * k`，否则仅特化 `n_dim` 时会导致符号区间不匹配触发 `GV-BUF-OVER`）。
- **显式修改 `EXEC` 的常量缓存陷阱**：使用 `with_mask_lo` / `exec_from_mask` 修改活动 lane 时，L4 `lower.rs` 已在全目标（含 `gfx950`）触发 `unit_boundary()`，防止在缩窄后的 `EXEC` 下复用被部分 lane 写入的常量 VGPR。

---

## 3. 通算融合 Profile 与性能优化方法论

以下优化均源于在 8× MI355X 上做的 **纯 GEMM vs 融合总耗时解耦** 与 **FlyDSL `.hsaco` 反汇编逐指令对比**，每一项都经过实机 A/B 验证（既记录正向收益，也记录证伪的弯路）。

### 3.1 优化总览与量化收益

| # | 优化手段 | 目标瓶颈 | 实测收益（MI355X） |
|---|---|---|---|
| 1 | **真 4-Phase 8-Wave 半波乒乓**（`44–52 VGPR + 192 AGPR <= 256`） | 4-wave 在高 K / uncached window 下 HBM 延迟暴露；旧版 8-wave 伪乒乓导致双半波同时打 MFMA / 同时等 LDS | `a2a_gemm` 8-wave 较首版提速 `-57 ~ -87 µs`；`405B_M4096` 纯 GEMM `1036 → 910 µs`（`-126 µs`） |
| 2 | **无缩放 8B MFMA + 寄存器级 `permlane16_swap + ds_bpermute` Epilogue** | 12B `v_mfma_scale` 冗余操作数 + 4 象限 LDS 中转 epilogue 产生 8 次 `lgkmcnt(0)` 阻塞 | 零 LDS epilogue、`4` 次 `wait_lds(0)` 合并 `b128` 写；8 卡纯 GEMM **`395.0 µs` 反超 Mori `400.8 µs`** |
| 3 | **循环携带 3-SALU 分段寻址** | 每 K-tile 乘移除法 + `select` 产生 ~24 条 SALU + 4 次 `s_mul_i32` | 87.5% 非段边界 tile 仅 3 条 `s_add_u32` + 1 次未跳转分支，消除 `seg_1k` ~18–33 µs 开销 |
| 4 | **`seg == 0` 本地计算重叠 + 零休眠轮询** | `wait="tile"` 在 K-loop 前空等全部 peer，浪费本地 `send[rank]`（12.5%–25% 计算量）；`s_sleep(1)` 增加唤醒尾延迟 | `70B_M2048` / `M4096` 及 `M3_*` 缩短 `-5 ~ -11 µs` |
| 5 | **消除 CU 0 尾块空转（`Block 0 → tile 0`、`Block tiles-1 → quiet_queue`）** | Block 0 承担 `quiet_queue` 被迫执行最后 chunk，导致 CU 0 在 `t=0` 空转 ~98 µs 拖慢全卡 4 波 CTA | **`70B_M4096` `277 → 242.7 µs`（`1.142×`）**、**`70B_M8192` `456 → 429.6 µs`（`1.061×`）** |
| 6 | **单 kernel 内联终结同步 + 系统域 `sc0 sc1` 写穿** | 2-kernel 边界 launch 延迟 + 全 L2 `buffer_wbl2` 刷脏；`a2a_gemm` `barrier1` 无需等 `C` 写出 `vmcnt(0)` | `gemm_a2a` 消除全 L2 writeback；`a2a_gemm` `barrier1` 与 `C` 写出重叠 |
| 7 | **Chunk-Major + 组内 XCD 列主序 Swizzle + Rank 旋转 Self-Last** | 消除 P-to-1 xGMI incast、隐藏最后一个远端 SDMA put、提升每 XCD 4 MB L2 权重面板命中率 | `gemm_a2a` 最高 **`1.121×`**；`a2a_gemm` 小/中 M 形态再省 `-2 ~ -3.5 µs` |

### 3.2 关键原理详解

#### (1) 真 8-Wave 半波乒乓的正确写法（`a2a_gemm_8w.rs` / `gemm_a2a_8w.rs`）

在 `gfx950` 上，512 线程 = 8 waves = 每 SIMD 2 个 wave。要同时满足 **2 waves/SIMD 满占用（`VGPR + AGPR <= 256`）** 与 **0% 矩阵管线空转**：
- 将 8 个 wave 按 `wm = wave_id >> 2` 分为两个半组（Role 0 = waves `0..3`，Role 1 = waves `4..7`），在 prologue 后令 Role 1 多执行一次 `s_barrier` 形成 1 个 barrier 相位错开；
- 严格区分 **纯访存相位** 与 **纯计算相位**（4 相位/tile）：
  - **Phase A（纯访存）**：`ds_read(B0, A0, B1)` + `stage(A1(k+1))` + `wait_lds(0)` + `s_barrier`
  - **Phase B（纯计算）**：`s_setprio(1); 16× v_mfma_f32_16x16x128_f8f6f4 (c00, c01); s_setprio(0); s_barrier`
  - **Phase C（纯访存）**：`ds_read(A1)` + `stage(B0, A0, B1(k+2))` + `wait_vm(6)` + `wait_lds(0)` + `s_barrier`
  - **Phase D（纯计算）**：`s_setprio(1); 16× v_mfma_f32_16x16x128_f8f6f4 (c10, c11); s_setprio(0); s_barrier`
- 当 Role 0 在 Phase B/D 执行 16 条连续 MFMA（512 cycles）时，Role 1 正在 Phase A/C 执行全部 LDS 读与 HBM DMA，反之亦然；`wait_vm(6)` 保证下两轮的 6 条 HBM DMA 跨越整个计算相位保持在飞。
- 为满足 `gpu-verify --strict` 的 `GV-BAR`（分支 barrier 平衡）与 `GV-PROTO`（版本仿射周期），用对称 `if (wm == 1) { emit(true) } else { emit(false) }` 并在 peeled tail 中直接基于退出后的循环计数器 `vk` 构造 `SlotIdx` 版本。

#### (2) 无 LDS 寄存器级 Epilogue（`v_permlane16_swap_b32` + `ds_bpermute_b32`）

`mfma_16x16x128`（A/B 交换后）每个 lane 仅持有同行的 4 个 bf16（8 B），直接 `buffer_store_b64` 会因每 16 lane 跨 16 个步长行导致严重非合并写（实测比 LDS 中转慢 `+28 µs`）。改用纯寄存器两步转置：
1. 对相邻两个 N-tile（`tj = 0, 1`）的打包 dword 执行两次 `permlane16_swap`，使每 lane 持有连续 8 个 bf16（16 B）；
2. 计算 `src_lane = (((q & 1) << 1) | (q >> 1)) << 4 | (lane >> 2)`（`q = lane & 3`），执行 4 次 `ds_bpermute_b32`，使连续 4 个 lane 凑齐同一行连续 64 B（16 lane 覆盖 4 个连续行 × 64 B），最终直接发射 128-bit 合并 `buffer_store_b128`（`gemm_a2a` 附加 `CachePolicy::SYSTEM` 即 `sc0 sc1` 写穿），**彻底消除 LDS epilogue 占用、消除 epilogue barrier 与 `ds_write` 流量**。

#### (3) 消除 Block 0 在 CU 0 上的 98 µs 空洞（`a2a_gemm_8w.rs`）

- **传统 2-kernel 做法的隐藏瓶颈**：Block 0 发出全部 chunk 的 SDMA put 后，为了在 kernel 末尾调用 `sdma.quiet_queue()`，被迫去执行最后一个 chunk（`tile = tiles - 1`）。在 `70B_M8192`（1024 CTA = 4 波 × 256 CU，8 chunk）中，Block 0 在 `t = 0` 就被调度到 CU 0 上，导致 CU 0 干等 Chunk 7 长达 ~98 µs，拖慢整卡后续 3 波 CTA。
- **单 kernel 协同解耦**：
  1. `put_chunks_sole_producer` 在敲第一个门铃前先写入最终 `committedWptr = end_all`（唯一生产者安全），使任意 CTA 均可安全调用 `quiet_queue`；
  2. **Block 0** 敲完门铃立刻执行 **`tile = 0`（Chunk 0）**，CU 0 零空转；
  3. **Block `tiles - 1`**（本来就处于最后一波 CTA 的最后 chunk）在 epilogue 末尾并行执行 `sdma.quiet_queue()`（此时 SDMA 早已完成，仅 1 次读）；
  4. 最后到达的 CTA（`is_last`）在发出 `C` 全局存储后直接执行 `barrier1`（所有 `recv` 读早在 K-loop 结束时已退休，无需等 `C` 的 `vmcnt(0)`）。

#### (4) 实证中证伪的“直觉优化”（避免重复踩坑）

1. **直接 `buffer_store_b64` 替代 LDS epilogue**：慢 `+28 µs`（未做 lane 转置前每 16 lane 跨 16 行写，合并度暴跌）；必须配合 `permlane16_swap + ds_bpermute`。
2. **在 `a2a_gemm_8w` 中翻转象限为 `(c00, c10)` 以把 `A0+A1` 同放 Phase C**：慢 `+26 µs`（Phase A 增至 20 条 `ds_read` 且 Phase C 连续突发 4 条 uncached HBM 读拥塞请求队列）。
3. **在 `a2a_gemm_8w` 4-phase 循环内把 `b.wait_lds(0)` 挪到 `s_barrier` 之后**：触发 `gpu-verify` WAR 竞态报错（Role 1 尚未完成上一轮 LDS 读就被 Role 0 覆写）；保持 4-phase 内 `wait_lds(0)` 在 `barrier` 前（Phase C 的 `wait_lds(0)` 已被 `wait_vm(6)` 完全掩盖，0 周期开销）。
4. **在 `a2a_gemm_8w` 中改为 8-barrier 循环**：比 4-barrier 慢 `+21 µs`（动态循环含分支，额外 256 次 `s_barrier` 抵消了 DMA 均匀化收益）。
5. **在 `a2a_gemm_8w` 中用 `b.bind_cond` 跨 `begin_if` 复用条件**：`begin_if` 内部修改变量/SALU 会覆盖 `SCC` 导致跳过 `seg_wait`；必须先物化为 SGPR 标志或直接把 `seg_wait` 折叠进同一个 `begin_if(at_boundary)` 块内。

---

## 4. 8× MI355X 实测性能（5 轮 CUDA Graph 中位数，13 / 13 全胜）

测试环境：单节点 8× MI355X（`gfx950`），`python/tests/bench_mori_fused.py --rounds 5`，所有结果与精确 FP32 参考对比 `relL2 = 1.65e-3 .. 1.71e-3`（含回放后清零再校验及 5× 连续全新随机输入防陈旧数据压力测试）。

### 4.1 `GEMM + A2A`（FP8 PTPC，7 / 7 超越）

| 拓扑 | 用例 | 形状 (`M×N×K`) | Tile / Chunks | Mori FlyDSL (2-kernel) | RustDSL (`_fused_1k`) | RustDSL (`_fused_wt`) | 加速比 (`Mori/Best`) |
|---|---|---|---|---:|---:|---:|---:|
| P=8 (Llama-3.1-70B) | `70B_M2048` | `2048×10240×8192` | `128×256` c4 | 231.8 µs | 216.9 µs | **216.5 µs** | **1.070×** |
| P=8 (Llama-3.1-70B) | `70B_M4096` | `4096×10240×8192` | `256×256` c8 | 363.3 µs | **335.8 µs** | **335.8 µs** | **1.082×** |
| P=8 (Llama-3.1-70B) | `70B_M8192` | `8192×10240×8192` | `256×256` c8 | 653.6 µs | **583.2 µs** | 583.6 µs | **1.121×** |
| P=8 (Llama-3.1-405B) | `405B_M4096` | `4096×18432×16384` | `256×256` 8w c8 | 1007.2 µs | **995.7 µs** | 996.2 µs | **1.012×** |
| P=4 (MiniMax-M3) | `M3_M2048` | `2048×9216×6144` | `128×256` c4 | 257.3 µs | **238.4 µs** | 238.6 µs | **1.079×** |
| P=4 (MiniMax-M3) | `M3_M4096` | `4096×9216×6144` | `128×256` c8 | 441.1 µs | **411.6 µs** | **411.6 µs** | **1.072×** |
| P=4 (MiniMax-M3) | `M3_M8192` | `8192×9216×6144` | `256×256` c8 | 761.4 µs | 755.3 µs | **755.2 µs** | **1.008×** |

### 4.2 `A2A + GEMM`（FP8 PTPC，8-wave 半 tile 乒乓，`acquire="none"`，6 / 6 超越）

| 拓扑 | 用例 | 形状 (`M×N×K`) | Chunks | Mori FlyDSL (2-kernel) | RustDSL (`8w_tile_1k`) | RustDSL (`8w_seg_1k`) | 加速比 (`Mori/Best`) |
|---|---|---|---|---:|---:|---:|---:|
| P=8 (Llama-3.1-70B) | `70B_M2048` | `2048×8192×8192` | c1 | 149.4 µs | **147.1 µs** | 148.2 µs | **1.015×** |
| P=8 (Llama-3.1-70B) | `70B_M4096` | `4096×8192×8192` | c2 | 277.3 µs | **242.7 µs** | 245.7 µs | **1.142×** |
| P=8 (Llama-3.1-70B) | `70B_M8192` | `8192×8192×8192` | c8 | 455.9 µs | **429.6 µs** | 447.4 µs | **1.061×** |
| P=4 (MiniMax-M3) | `M3_M2048` | `2048×6144×6144` | c1 | 129.3 µs | **128.6 µs** | 129.3 µs | **1.006×** |
| P=4 (MiniMax-M3) | `M3_M4096` | `4096×6144×6144` | c2 | 189.4 µs | **188.5 µs** | 189.8 µs | **1.005×** |
| P=4 (MiniMax-M3) | `M3_M8192` | `8192×6144×6144` | c4 | 310.7 µs | **309.8 µs** | 310.4 µs | **1.003×** |

### 4.3 CU xGMI P2P 直推模式（无 SDMA & 小/中 M SP 场景，4× / 8× MI355X）

参考 Plugin POC SP-QKV 小 shape 方案，CU 直推路径在 `crates/amdgpu-stage/src/mori_cco.rs` 与 `gemm_a2a_cu.rs` / `a2a_gemm_cu.rs` 中实现：
- **`gemm_a2a_cu`（零拷贝 epilogue `push16`）**：GEMM CTA 在 epilogue 中直接通过 `global_store_dwordx4 ... sc0 sc1`（`CachePolicy::SYSTEM`）将结果按 `dest = (bx * BN) / shard_n` 零拷贝直推至对端 `w.lsa_ptr(dest, my_recv_slot)`，省去本地 staging 写 + SDMA 读的整趟 HBM 往返与门铃延迟；末 CTA 执行 `cu_all_to_all_barrier` 并推进 `epoch`。
- **`a2a_gemm_cu`（专用 XCD 均衡 Push CTA + 单 `seg == 1` acquire）**：`(P - 1) * chunks` 个专用 Push CTA 使用 4× 展开 `global_load_dwordx4 ... nt` + `global_store_dwordx4 ... sc0 sc1` 直推对端 `recv[rank]` 并按 W4-C1 顺序（`buffer_wbl2 sc0 sc1` → `signal_store_u32`）写对端 per-`(chunk, src)` u32 信号；GEMM CTA 在 `t = 0` 立即计算本地 `seg == 0`，随后在 `seg = 1..P-1` 边界自旋等待信号，且**仅在 `seg == 1` 执行一次 `buffer_inv sc0 sc1`**（一次性失效 `epoch - 1` 残留的 `recv` 缓存行，彻底避免 `seg = 2..P-1` 重复失效把共享 B 权重踢出 L2；8 卡 `M=256/512` 实测分别节省 `-15.4 µs` 与 `-31.2 µs`）。
- **单波 CU 留白选 tile**：`GEMM+A2A` 在 `M <= 512` 且 `(M/64)*(N/128) <= 256` 时选用 `64×128`，超出则切 `128×256` 减半 B 访存；`A2A+GEMM` 为并发 Push CTA 预留 CU 余量（`<= 128` GEMM CTA 才选 `64×128`，否则切 `128×256` 避免溢出第二波）。

实测数据（8× MI355X 节点，5 轮 CUDA Graph 中位数，含 `MORI_ENABLE_SDMA=0` 纯 CU 验证与 10× 连续随机刷新压测，`rel <= 0.0051` 全部 `OK`）：

| 算子 | 形状 (`M×N×K`) | 4× CU (`MORI_ENABLE_SDMA=0/1`) | 4× SDMA | 4× `SDMA/CU` | 8× CU | 8× SDMA | 8× `SDMA/CU` |
|---|---|---:|---:|---:|---:|---:|---:|
| `GEMM+A2A` | `64×4096×4096` (`64×128`) | **25.90 µs** | n/a | — | **26.25 µs** | n/a | — |
| `GEMM+A2A` | `128×4096×4096` (`64×128`) | **28.33 µs** | 48.95 µs | **1.73×** | **28.04 µs** | 47.41 µs | **1.69×** |
| `GEMM+A2A` | `256×4096×4096` (`64×128`) | **33.94 µs** | 53.18 µs | **1.57×** | **31.24 µs** | 50.94 µs | **1.63×** |
| `GEMM+A2A` | `512×4096×4096` (`64×128`) | **48.32 µs** | 66.77 µs | **1.38×** | **39.43 µs** | 60.04 µs | **1.52×** |
| `GEMM+A2A` | `1024×4096×4096` (`128×256`) | **77.34 µs** | 84.90 µs | **1.10×** | **59.29 µs** | 66.09 µs | **1.11×** |
| `GEMM+A2A` | `1024×8192×4096` (`128×256`) | **132.30 µs** | 138.91 µs | **1.05×** | **96.79 µs** | 102.73 µs | **1.06×** |
| `GEMM+A2A` | `2048×8192×4096` (`auto→SDMA`) | 323.61 µs | **226.80 µs** | 0.70× | 253.43 µs | **151.21 µs** | 0.60× |
| `A2A+GEMM` | `64×4096×4096` (`64×128`) | **32.82 µs** | n/a | — | **34.81 µs** | n/a | — |
| `A2A+GEMM` | `128×4096×4096` (`64×128`) | **33.92 µs** | n/a | — | **36.46 µs** | n/a | — |
| `A2A+GEMM` | `256×4096×4096` (`64×128`) | **37.81 µs** | 58.22 µs | **1.54×** | **40.15 µs** | 67.91 µs | **1.69×** |
| `A2A+GEMM` | `512×4096×4096` (`128×256`) | **48.47 µs** | 64.83 µs | **1.34×** | **48.98 µs** | 73.98 µs | **1.51×** |
| `A2A+GEMM` | `1024×4096×4096` (`128×256`) | **60.54 µs** | 78.18 µs | **1.29×** | **56.83 µs** | 87.14 µs | **1.53×** |
| `A2A+GEMM` | `256×4096×8192` (`64×128`) | **59.38 µs** | 87.62 µs | **1.48×** | **62.14 µs** | 100.46 µs | **1.62×** |
| `A2A+GEMM` | `512×4096×8192` (`128×256`) | **77.73 µs** | 99.21 µs | **1.28×** | **78.52 µs** | 108.01 µs | **1.38×** |
| `A2A+GEMM` | `1024×4096×8192` (`128×256`) | **99.17 µs** | 120.28 µs | **1.21×** | **90.52 µs** | 124.38 µs | **1.37×** |
| `A2A+GEMM` | `2048×4096×8192` (`256×256`) | **157.70 µs** | 166.84 µs | **1.06×** | **130.28 µs** | 162.36 µs | **1.25×** |
| `A2A+GEMM` | `2048×8192×8192` (`256×256`, c4) | — | — | — | **136.80 µs** | 148.6 µs (Mori) | **1.086×** |

---

## 5. 验证与复现命令

```bash
# 1. Rust 单测、4 层 DAG 不变量检查、与严格 GPU 语义形式化验证 (全部 47 个内核: 38 SDMA + 9 CU)
cargo test -p amdgpu-dsl --lib
cargo test -p amdgpu-codegen --test mori_l4_prims
cargo test -p amdgpu-stage
cargo test -p amdc --test layer_check
amdc gpu-verify \
  mori_a2a_sdma_drain mori_a2a_sdma_scatter \
  mori_a2a_gemm_arm mori_a2a_gemm_push mori_a2a_gemm_barrier0 mori_a2a_gemm_barrier1 \
  gemm_a2a_fp8_256x256_fused_1k gemm_a2a_fp8_256x256_8w_fused_1k gemm_a2a_fp8_128x256_fused_1k \
  gemm_a2a_fp8_64x128_cu_1k gemm_a2a_fp8_128x256_cu_1k gemm_a2a_fp8_256x256_cu_1k \
  a2a_gemm_fp8_256x256_8w_tile_1k a2a_gemm_fp8_256x256_8w_seg_1k \
  a2a_gemm_fp8_64x128_cu_1k a2a_gemm_fp8_128x256_cu_1k a2a_gemm_fp8_256x256_cu_1k --strict

# 2. 纯 CU (MORI_ENABLE_SDMA=0) 与 CU vs SDMA 小/中 M SP 校验和基准
HIP_VISIBLE_DEVICES=0,1,2,3 MORI_ENABLE_SDMA=0 MORI_SOCKET_IFNAME=lo \
  python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  python/tests/test_mori_cu_comm.py

MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  python/tests/test_mori_cu_comm.py

# 2. 8 卡 / 4 卡精度校验 + 5 轮 CUDA Graph A/B 基准
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  python/tests/bench_mori_fused.py --rounds 5

HIP_VISIBLE_DEVICES=0,1,2,3 MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  python/tests/bench_mori_fused.py --rounds 5
```

---

## 6. 跨节点 RDMA 通信扩展（`mori_rdma.rs` / `rdma_ops.rs` / `mori_rdma.py`）

为支持多节点 MI355X 集群（覆盖 **Rail-Only** 与 **Full-Mesh** 两种网络拓扑），在 `crates/amdgpu-stage/src/mori_rdma.rs` 与 `crates/amdgpu-kernels/src/comm/rdma_ops.rs` 中原生实现了 Mori CCO scale-out 的两套跨节点设备传输：

1. **`ProxyCtx`（`ccoProxy` KIWI SPSC LL8 GPU→Host-Proxy RDMA）**：
   - 数据面全程 **GPUDirect RDMA 零拷贝**（对称 GPU HBM 窗口通过 `ibv_reg_dmabuf_mr` 注册），控制面通过主机内存 RC QP 驱动，**无需 `amd-peermem` 或 dmabuf CQ 环**，可直接运行于 8 轨 AMD Pollara AINIC（`ionic_0..ionic_7`）及主流 RoCEv2 集群。
   - 原生发射 64B LL8 环行（`4× global_store_dwordx4 ... sc0 sc1`）支持 `put`（1 行）、`put_signal`（2 行，同 QP 融合 RDMA Write + `WindowSignalSet`/`WindowSignalAdd`）、`signal`、`put_value` 与 `flush`（`atomic_add_u64` ticket + `flushDone` 等待）。
2. **`IonicEndpoint`（`ccoGda` Direct GPU-to-NIC Pensando Ionic IBGDA — 向量化 `B128` + Single-Owner Batch Fast Path）**：
   - 彻底去除了三网卡运行时分发与 bitcode 链接；提供 `IonicEndpoint::from_raw(...)`（0 跳 kernarg 直传）及全部采用 **`global_store_dwordx4`（`B128`）** 向量化写入 64B 大端 `ionic_v1_wqe`（`RDMA_WRITE` / `RDMA_WRITE_INLINE` / `RDMA_READ` / `ATOMIC_FA`）。
   - **Single-Owner Batch Fast Path（`post_batch_put_inline_signal`）**：针对单生产者 QP 彻底去掉 `atomic_add(postIdx)` 与 `postSendLock`；先并发拍入 `data put + 8B inline ready/signal put` 的全部 WQE body（4× `B128`）→ `1× wait_vm(0)`（防 NIC 预取撕裂 `COLOR` 位）→ 拍入 2× `B128` WQE header → **末尾统一 1 次 `buffer_wbl2 sc0 sc1` + 1 次 64-bit PCIe MMIO 门铃写** + 1 次 `B64` 持久化 `postIdx|dbTouchIdx`，并内置 `ensure_sq_credit` 防 SQ 环回绕覆盖。
   - 多生产者安全路径 `ring_doorbell` 亦使用 `CachePolicy::SYSTEM`（`sc0 sc1`）释放 `postSendLock`，避免 8-XCD 环境下 L2 锁陈旧死锁。

### 6.1 2 节点 RoCEv2 网络拓扑探查与实测（Rail-Only 与 Full-Mesh 双验证）

遵循 `ROCm/mori` `cluster-network-topology` 方法论（同次分配正对照 + IP/RDMA 双层分离判定），已在两类 2×8=16× MI355X（8 轨 AMD Pollara `ionic_0..ionic_7`）集群上完成全链路真机校验：
- **拓扑 A（IP Full-Mesh / RDMA Rail-Only，MTU 协商 `1024`，无 `amd-peermem`）**：验证 `ccoProxy` 路径（`connection="rail"`），8 / 8 同轨达 ~94%–96% 线速。
- **拓扑 B（IP + RDMA 双层 Full-Mesh，MTU `9000` / 4096B RoCE MTU，含 `ib_peer_mem` + `ionic_dv_pd_set_dmabuf_alloc` + `IONIC_CCQE`）**：验证 **Direct GPU-Initiated `IonicEndpoint` IBGDA** 全部 9 个内核（含 `ionic_fast` vs `ionic_locked` A/B、跨轨 Cross-Rail 与 16-GPU `mori_rdma_ionic_hier_a2a_ccqe`）。

### 6.2 2 节点 × 8 卡（16× MI355X）真机实测结果（`python/tests/test_mori_rdma_2node.py`）

全部 **9 / 9** 个跨节点 RDMA 内核通过 `amdc gpu-verify --strict`（**0 error, 0 unproven**），`verify_mori_rdma_abi()` 校验 **37 / 37** 个结构体字段精确一致；所有测试均通过 5×–20× 连续随机刷新逐字节零误差校验（`bad=0`）：

#### (1) Direct GPU-Initiated Ionic IBGDA（Full-Mesh 400 Gb/s MTU 9000，零 CPU 代理线程）

| 测试项 | 规模 | `ionic_fast`（Single-Owner `B128` 批） | 对比项 | 单轨单向 RDMA 带宽 | 8 轨聚合单向 / 双向带宽 |
|---|---|---:|---:|---:|---:|
| P2P 4 KiB Eager / Graph (`fast` vs `locked`) | `4 KiB` | **18.15 µs / 22.09 µs** | `locked`: 20.53 / 25.45 µs (**-3.36 µs**) | 1.51 Gb/s | 12.1 / 24.1 Gb/s |
| P2P 同轨 RDMA `Put+InlineSignal` (Graph) | `64 KiB` | **25.61 µs** | `proxy`: 24.77 µs | 20.47 Gb/s | 163.8 / 327.6 Gb/s |
| P2P 同轨 RDMA `Put+InlineSignal` (Graph) | `256 KiB` | **32.35 µs** | `proxy`: 31.46 µs | 64.83 Gb/s | 518.6 / 1037.3 Gb/s |
| P2P 同轨 RDMA `Put+InlineSignal` (Graph) | `1 MiB` | **58.89 µs** | `proxy`: 59.71 µs | 142.44 Gb/s | 1139.5 / 2279.1 Gb/s |
| P2P 同轨 RDMA `Put+InlineSignal` (Graph) | `4 MiB` | **164.77 µs** | `proxy`: 167.20 µs | 203.65 Gb/s | 1629.2 / 3258.4 Gb/s |
| P2P 同轨 RDMA `Put+InlineSignal` (Graph) | `16 MiB` | **589.23 µs** | `proxy`: 598.63 µs | **227.78 Gb/s** | **1822.3 / 3644.6 Gb/s**（~98% 线速） |
| P2P 跨轨 **Cross-Rail** (`r → (r+1)%8`, Graph) | `64 KiB` | **30.00 µs** | `bad=0` OK | 17.48 Gb/s | — |
| 16-GPU 单核分级 All-to-All (`ionic_hier_a2a`) | `slab=4 KiB` (`32 KiB`/轨) | **30.32 µs** | — | 8.64 Gb/s | 2.16 GB/s/GPU algbw |
| 16-GPU 单核分级 All-to-All (`ionic_hier_a2a`) | `slab=64 KiB` (`512 KiB`/轨) | **51.15 µs** | — | 82.00 Gb/s | 20.50 GB/s/GPU algbw |
| 16-GPU 单核分级 All-to-All (`ionic_hier_a2a`) | `slab=256 KiB` (`2 MiB`/轨) | **117.19 µs** | — | 143.16 Gb/s | 35.79 GB/s/GPU algbw |
| 16-GPU 单核分级 All-to-All (`ionic_hier_a2a`) | `slab=1 MiB` (`8 MiB`/轨) | **375.59 µs** | — | 178.68 Gb/s | 44.67 GB/s/GPU algbw |
| 16-GPU 单核分级 All-to-All (`ionic_hier_a2a`) | `slab=2 MiB` (`16 MiB`/轨, `512 MiB` 总交换) | **721.32 µs** | — | **186.07 Gb/s** | **46.52 GB/s/GPU algbw** |

同台直接对比 Mori 原生 HIP `-O3` `ccoGda<PSD>`（`cco_scale_out.hpp` 直接编译，不含 `cco_device_wrapper.cpp` bitcode 开销；同一 `Communicator` / `RegisteredWindow`，16× MI355X）：

| 对比项 | RustDSL `Ionic-Fast` | Mori `ccoGda` Immediate | 相对 Mori-Imm | Mori `ccoGda` CallerOrdered | 相对 Mori-CO |
|---|---:|---:|---:|---:|---:|
| **纯 WQE Post 突发（16× 异步 + 1 flush）** | **5.16 µs/op** | 5.88 µs/op | **1.14×** | 7.49 µs/op | **1.45×** |
| **4 KiB Eager Put+Signal+Wait+Flush** | **17.42 µs** | 20.35 µs | **1.168×** (`-2.93 µs`) | 21.71 µs | **1.246×** (`-4.29 µs`) |
| **4 KiB Graph Put+Signal+Wait+Flush** | **22.06 µs** | 25.26 µs | **1.145×** (`-3.20 µs`) | 26.76 µs | **1.213×** (`-4.70 µs`) |
| **64 KiB Graph Put+Signal+Wait+Flush** | **26.38 µs** | 29.10 µs | **1.103×** (`-2.72 µs`) | 30.32 µs | **1.149×** (`-3.94 µs`) |
| **256 KiB Graph Put+Signal+Wait+Flush** | **32.74 µs** | 35.88 µs | **1.096×** (`-3.14 µs`) | 37.04 µs | **1.131×** (`-4.30 µs`) |
| **1 MiB Graph Put+Signal+Wait+Flush** | **60.04 µs** | 63.50 µs | **1.058×** (`-3.46 µs`) | 64.00 µs | **1.066×** (`-3.96 µs`) |
| **16 MiB Graph Put+Signal+Wait+Flush** | **589.78 µs** | 604.21 µs | **1.024×** (`-14.43 µs`) | 594.95 µs | **1.009×** (`-5.17 µs`) |
| **反汇编指令数 / SGPR 占用** | **~240 行 / 22 SGPR** | 1,402 行 / 68 SGPR | **5.8× 更小 / 3.1× 更省** | 1,032 行 / 68 SGPR | **4.3× 更小 / 3.1× 更省** |

#### (2) `ccoProxy` GPU→Host-Proxy RDMA（Rail-Only MTU 1024，无需 `amd-peermem`）

| 测试项 | 规模 | 实测延迟 | 单轨单向 RDMA 带宽 | 8 轨聚合单向 / 双向带宽 |
|---|---|---:|---:|---:|
| P2P 双向同轨 RDMA `Put+Signal` | `4 KiB` | **16.63 µs** | 1.97 Gb/s | 15.8 / 31.5 Gb/s |
| P2P 双向同轨 RDMA `Put+Signal` | `16 MiB` | **1992.15 µs** | **67.37 Gb/s** | **539.0 / 1078.0 Gb/s**（~96% 线速） |
| 16-GPU 两阶段混合全局屏障（Graph） | 16 GPUs | **21.43 µs** | — | — |
| 16-GPU 单核分级 All-to-All (`proxy_hier_a2a`) | `slab=4 KiB` (`32 KiB`/轨) | **29.77 µs** | 8.80 Gb/s | 2.20 GB/s/GPU algbw |
| 16-GPU 单核分级 All-to-All (`proxy_hier_a2a`) | `slab=2 MiB` (`16 MiB`/轨, `512 MiB` 总交换) | **2122.25 µs** | **63.24 Gb/s** | **15.81 GB/s/GPU algbw**（~94% 线速） |

> **两阶段零拷贝设计要点**：`mori_rdma_proxy_hier_a2a` 在 Stage 1 通过节点内 xGMI `cu_copy_b128` 将发往远端同轨对端的 8 份分片直接聚拢至连续的 `stage[rnode][0..7]`，Stage 2 由每张卡的 Pollara AINIC 一次连续 `put_signal` 直写对端 `recv[my_node*8 ..]`，**彻底消除 Stage 3 二次搬运**，同时天然兼容 Rail-Only 与 Full-Mesh 拓扑。

```bash
# 2 节点 x 8 卡跨节点 RDMA 校验与基准 (Node 0 & Node 1 分别执行)
GLOO_SOCKET_IFNAME=ens3 MORI_SOCKET_IFNAME=ens3 MORI_IB_GID_INDEX=1 \
MORI_IB_PATH_MTU=1024 MORI_ENABLE_DMABUF_REG=1 \
  torchrun --nnodes=2 --nproc_per_node=8 --node_rank=<0|1> \
  --master_addr=<NODE0_IP> --master_port=29735 \
  python/tests/test_mori_rdma_2node.py
```

---

## 7. MI450（`gfx1250`，wave32）节点内通信与通算融合（`g1250_comm.rs` / `tdm_mx.rs` / `mori_g1250.py`）

针对 `gfx1250`（MI450，wave32、多 L2 / SE、TDM + WMMA）的架构特性，补齐了完整的节点内 Mori CCO 通信原语、独立集体通信算子与零拷贝 TDM+WMMA 通算融合内核：

### 7.1 `gfx1250` 底层适配与根因优化要点
- **通用指令映射（`crates/amdgpu-codegen/src/target/gfx1250/emit.rs`）**：`buffer_wbl2/inv sc0 sc1` → `global_wb/inv scope:SCOPE_SYS`（区分 `SCOPE_DEV`）；`global_atomic_{add,swap,add_x2}` 统一发射 `scope:SCOPE_DEV` + `th:TH_ATOMIC_RETURN`，保障跨多 L2 切片原子一致性。
- **通用 `gfx1250` `auto SWaitVm` 不排空 `storecnt`（`crates/amdgpu-codegen/src/target/gfx1250/waits.rs`）**：`gfx1250` 将 `LOAD_CNT` 与 `STORE_CNT` 硬件解耦；`sched/waits.rs` 插入的自动寄存器依赖 `SWaitVm` 仅守卫 `Kind::Load`（普通 `Kind::Store` 不写寄存器）。修复后 `auto SWaitVm` 仅发射 `s_wait_loadcnt`，不再在循环回边对远端 xGMI / HBM 流水写插入虚假的 `s_wait_storecnt 0x0`（显式 `wait_vm(0)` 仍严格双排空），直接令 4 MiB CU A2A/AG 提速 **1.78×–1.87×**（`38.8 µs → 20.7–21.7 µs`，**~800 GB/s algbw**），`GEMM+AG` CU 提速 **3×–4.3×**。
- **Mori CCO wave32、标量 `Window::load` 与 SDMA 包格式（`crates/amdgpu-stage/src/mori_cco.rs`）**：
  - `Window::load` 加载窗口元数据后即刻标量化至 SGPR（并提供 `lsa_ptr_uniform` 供 TDM 描述符使用），消除下游循环内元数据 load 等待并省 3–4 VGPR。
  - `SdmaPktCfg::gfx1250()` 严格匹配 `CCO_SDMA_SCOPE_FIELDS`（`COPY_LINEAR`: `DW0=0x1000_0001` (`npd=1`), `DW2=0x0c0c_0000` (`src/dst_scope=SYS`); `ATOMIC_ADD64`: `DW0=0x5e30_000a` (`scope=SYS`)），并同步至 `put_chunks_sole_producer`。
  - `mori_g1250_a2a_sdma` 采用多 CTA 并行本地自拷贝（消除单 CTA 4 MiB HBM 拷贝瓶颈，`99.9 µs → 28.1 µs`）；`mori_g1250_ar_bf16_{1shot,2stage}` 内联可选入口屏障（单核完成独立 AR）并加入 `world==4` 2× 展开流水加载（单迭代 8 路并发 `B128` xGMI 读 + 8 路流水广播写）。
  - wave32 ballot 仅读低 32-bit 寄存器；多 XCD/SE 下跨 GPU/跨 CTA 自旋均使用 `CachePolicy::SYSTEM`（`scope:SCOPE_SYS`）；多 CTA 末 CTA 屏障前每个 CTA 各自执行 `fence_system_release`（`global_wb scope:SCOPE_SYS`）。
- **MI450 专属硬件 TDM 直写对端 LSA（`crates/amdgpu-stage/src/gemm/tdm_mx.rs`）**：
  - `build_mx_gemm_comm` 新增 `epi_tdm_store_bf16_comm_stage`（`cfg.etdm = true`）：将转置 WMMA 累加器按无 bank 冲突 `pad272` 暂存至 LDS 后，直接调用硬件 **`tensor_store_from_lds ... th:TH_STORE_NT scope:SCOPE_SYS`** 写入对端 LSA flat-VA（`GEMM+AG` 从同一份 LDS 暂存块并发发起 `world_size` 路 TDM 广播写，零重打包、零 `ds_load` gather、零 VALU 逐元素地址计算）。

### 7.2 已交付 20 个 MI450（`gfx1250`）内核（20 / 20 通过 `gfx1250` 严格验证与 `hang-scan` clean）
- **8 个独立节点内通信内核**（`crates/amdgpu-kernels/src/comm/g1250_comm.rs`）：
  `mori_g1250_lsa_barrier`、`mori_g1250_a2a_cu`、`mori_g1250_a2a_sdma`、`mori_g1250_ag_cu`、`mori_g1250_ag_sdma_start`、`mori_g1250_ag_sdma_wait`、`mori_g1250_ar_bf16_1shot`、`mori_g1250_ar_bf16_2stage`（单核融合 Reduce-Scatter + Broadcast + 内联入口屏障）。
- **12 个零拷贝通算融合内核**（`MXFP8` & `BF16` TDM+WMMA，含 4 个硬件 TDM 直写对端 LSA 变体）：
  - CU 直写：`gemm_a2a_{mxfp8,bf16}_g1250_{128x128w4,256x256w4}_cu_1k`、`gemm_ag_{mxfp8,bf16}_g1250_128x128w4_cu_1k`、`gemm_ar_{mxfp8,bf16}_g1250_128x128w4_1k`。
  - **TDM 直写对端 LSA**：`gemm_a2a_mxfp8_g1250_{128x128w4,256x256w4}_tdm_1k`、`gemm_ag_mxfp8_g1250_128x128w4_tdm_1k`、`gemm_ar_mxfp8_g1250_128x128w4_tdm_1k`。

### 7.3 4× MI450（`gfx1250`，`world=4`）对照组 A/B 实机结果（5 轮中位数，同机同次运行）

#### (1) 独立集体通信：RustDSL vs RCCL vs Mori `SdmaAllGatherOp`

| 集体通信 | 规模 (`slab` / `total`) | RustDSL CU | RustDSL SDMA | Mori `SdmaAllGatherOp` | RCCL | 相对 Mori | 相对 RCCL |
|---|---|---:|---:|---:|---:|---:|---:|
| All-to-All | `4 KiB` / `64 KiB` / `256 KiB` | **10.58 / 10.91 / 10.51 µs** | 18.17 / 18.91 / 19.03 µs | — | 30.44 / 32.67 / 45.05 µs | — | **2.88× / 3.00× / 4.29×** |
| All-to-All | `1 MiB` / `4 MiB` | **12.22 / 21.71 µs** (`773 GB/s` algbw) | 21.03 / 28.06 µs | — | 110.24 / 140.13 µs | — | **9.02× / 6.45×** |
| All-Gather | `4 KiB` / `64 KiB` / `256 KiB` | **11.06 / 10.64 / 10.70 µs** | 18.39 / 19.01 / 19.38 µs | 20.68 / 20.85 / 21.38 µs | 32.26 / 33.59 / 44.95 µs | **1.87× / 1.96× / 2.00×** | **2.92× / 3.16× / 4.20×** |
| All-Gather | `1 MiB` / `4 MiB` | **12.04 / 20.74 µs** (`809 GB/s` algbw) | 21.21 / 28.03 µs | 23.08 / 29.84 µs | 112.38 / 138.95 µs | **1.92× / 1.44×** | **9.33× / 6.70×** |
| BF16 All-Reduce | `16 KiB` / `64 KiB` / `256 KiB` / `1 MiB` | **15.41 / 15.84 / 16.46 / 18.73 µs** (`1-Shot`) | — | — | 14.09 / 14.48 / 15.17 / 18.00 µs | — | 0.91×–0.96× |
| BF16 All-Reduce | `4 MiB` / `16 MiB` | **24.09 / 66.88 µs** (`2-Stage`) | — | — | 29.58 / 52.25 µs | — | **1.23×** / 0.78× |

#### (2) 通算融合：零拷贝 Fused (`TDM Peer Store` / `CU`) vs Unfused（同款独立 TDM GEMM + RCCL）

| 模式 & 精度 & Tile | 形状 (`M×N×K`) | 独立 TDM GEMM | Unfused (GEMM+RCCL) | Fused-CU | **Fused-TDM** | 相对 Unfused | 端到端有效算力 |
|---|---|---:|---:|---:|---:|---:|---:|
| `GEMM+A2A` `MXFP8 128×128w4` | `128×2048×2048` | 8.59 µs | 56.09 µs | 18.19 µs | **17.85 µs** | **3.14×** | 60.2 TF/s |
| `GEMM+A2A` `MXFP8 128×128w4` | `512×4096×4096` | 16.51 µs | 87.29 µs | 27.81 µs | **27.65 µs** | **3.16×** | **621.3 TF/s** |
| `GEMM+A2A` `MXFP8 256×256w4` | `1024×4096×4096` | 35.31 µs | 172.81 µs | 56.81 µs | **44.50 µs** (`1.28×` vs CU) | **3.88×** | **772.1 TF/s** |
| `GEMM+A2A` `BF16 128×128w4` | `512×4096×4096` | 38.68 µs | 109.57 µs | **49.21 µs** | — | **2.23×** | 349.1 TF/s |
| `GEMM+A2A` `BF16 256×256w4` | `1024×4096×4096` | 86.58 µs | 226.59 µs | **108.67 µs** | — | **2.09×** | 316.2 TF/s |
| `GEMM+AG` `MXFP8 128×128w4` | `256×4096×4096` | 16.08 µs | 96.31 µs | 66.34 µs | **32.77 µs** (`2.02×` vs CU) | **2.94×** | **262.1 TF/s** |
| `GEMM+AG` `BF16 128×128w4` | `256×2048×2048` | 19.26 µs | 66.63 µs | **46.97 µs** | — | **1.42×** | 45.7 TF/s |
| `GEMM+AR` `MXFP8 128×128w4` | `512×4096×4096` | 16.70 µs | 47.57 µs | 40.27 µs | **39.95 µs** | **1.19×** | **430.0 TF/s** |
| `GEMM+AR` `BF16 128×128w4` | `256×4096×2048` | 19.59 µs | 48.70 µs | **41.14 µs** | — | **1.18×** | 104.4 TF/s |

所有内核均在 4× MI450 真机通过逐字节零误差校验（`bad=0`）及 FP32 参考精度校验（`MXFP8 rel <= 0.0011`，`BF16 rel <= 0.00006`）。

```bash
# MI450 (gfx1250) 节点内通信与通算融合校验和基准
AMDGPU_JIT_ARCH=gfx1250 MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  torchrun --standalone --nproc_per_node=4 python/tests/test_mori_g1250.py
```
