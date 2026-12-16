# gfx1250 Attention Mono: aligning work, weights and scratch by AID

[Back to the Mono guide](g1250-attn-mono.md) · **BM128 W16; M = 128 unless noted.** Stock remains the default.
This note separates three decisions: route work to a requester, pack weights for that consumer, and give scratch writers and readers one address map.

Two [joint layouts](#joint-aid-placement) are implemented as explicit opt-in BM128 W16 symbols, separate from the [upper-PV diagnostic](#upper-pv-only-implemented-opt-in):

* `_joint_hw` (9 TDM) combines dynamic routing with W/SW placement for WQ_B, WO_A and WO_B, grouped O/SA placement and one map for the full `[16,80)` MiB partial arena, including producer-keyed S6 reads. **One verify-only attempt completed 19 parity calls but was EXCLUDED from qualification. No timing process ran.**
* `_joint_qy_hw` (27 TDM) adds Q/ML/Y/YS placement with split TDM for Q and Y. **Static only; never loaded or run.**

Use normalized AID labels 0 and 1 for both requesters and address homes. Their correspondence is an SPX/NPS1 observation, not a silicon guarantee.
A mismatch means a modeled AID crossing, not generic cross-die traffic, a cache miss, an HBM transaction or a latency prediction.

## AID 感知调度与阶段间亲和性

**调度决定谁来算，地址布局决定读写哪个地址。** 这里用 AID 0 和 1 区分两个域。看一次交接时，先问写数据和读数据的工作组是否在同一个域，再问地址归属哪个域。`route_hw` 只调整任务分工，让相邻阶段尽量在同一个预测域内交接数据。这就是这里说的“亲和性”。它不要求同一个工作组接着算，也不保证数据的 HBM 归属域与请求方相同。

### 工作组不动，只换任务编号

一次启动仍有 16 个簇（cluster），每簇 16 个工作组（WG，也称 TG）。[内核](../crates/amdgpu-stage/src/g1250_attn_mono.rs)从 `TTMP9[3:0]` 取原始簇号 `c`，从 `TTMP6[3:0]` 取簇内编号 `w`。原始 TG 号是 `16*c + w`，不是 AID 编号。

S0 开始前，只有原始 WG0 的 wave 0 读取一次 `v = HW_ID2[5:0]`。这是本次启动实际观察到的队列和管线组合，不是 AID 读数。[路由代码](../crates/amdgpu-stage/src/g1250_attn_mono/aid.rs)把 `v` 和对应的旋转量 `t` 编成一个标签，写入设备可见的工作区，同时记录出现过的键。借助已有的 S0→S1 全局同步，所有 wave 都能读到同一标签，取低三位作为 `t`。这样广播一次即可，不必让各个 WG 独立猜测路由。

S1→S2 全局同步后，每个簇用同一个 `t` 算出自己的任务：

* `d = ((c + t) >> 2) & 1` 选逻辑半区，预测请求来自哪个 AID；`rank = (c & 3) | ((c >> 1) & 4)` 删除簇号的第 2 位（从 0 数起），给半区内的 8 个簇编号。只知道 `d` 还不够，`rank` 才能区分它们各自负责的任务。
* 逻辑簇号为 `8*d + rank`，逻辑 TG 号为 `16*(8*d + rank) + w`。`c` 和 `c ^ 4` 的 `rank` 相同，`d` 必然相反。因此只要所有簇共用同一个旋转量，不论它取什么值，每个半区的 `rank` 都恰好覆盖 0–7 各一次，256 个任务不重不漏。
* 这是确定的一一映射，不改变硬件派发，也不用原子计数器抢任务。原有原子操作仍用于同步。`w` 不变，所以每 4 个 WG 组成的物理 Quad、组播掩码和簇内 leader 都不变。S5 结束后、S5→S6 全局同步前恢复原始编号。

一一映射能证明任务覆盖，不能证明物理归属。归一化的 AID 0/1 标签及其与地址归属的对应关系仍来自特定环境下的观测。[主机检查](../tools/mi450/g1250_mono_queue.py)只接受下文列出的 5 个键；遇到未知键或标签记录不一致，整批结果作废。

### 以注意力头 16 为例

以下编号从 0 开始。设 `v=16`，则 `t=7`。

1. **S2 写 Q。** 原始 `c=12, w=0`（TG 192）得到 `d=0, rank=4`，即预测 AID 0 上的逻辑 TG 64。每个 TG 输出 128 列，每个头有 512 列，所以它写的是头 16 的前 128 列。
2. **S3 读 Q。** token 40 在编号为 5 的八行块中（行 40–47），头 16 属于头组 1（头 16–31）。原始簇 2 的 `w=12..15` 满足 `d=0, rank=2`，行块号 `2*rank + (w >> 3) = 5`，半区内头组号 `(w >> 2) & 1 = 1`。这 4 个 WG 分别处理 4 个 KV 分片。因此读写双方在**不同簇、同一半区**。
3. **S4 读分组 O。** S3 合并分片、做逆 RoPE 并量化后，每 8 个头重新分组。S4 的组 2 读取头 16–23，仍在半区 0。
4. **S5 读 Y。** 半区 0 负责输入维度 `K=0..4095`，拆成 1536、1536、1024 三段，每段都为**全部 5120 个输出列**计算部分和。分的是 K，不是把输出维度 N 切成两半。S6 再合并两个半区的 6 份部分和。

### 怎样量化阶段间的亲和性

按[各阶段的索引公式](../crates/amdgpu-stage/src/g1250_attn_mono.rs)，对每条边分别列出每个生产 WG 写入、每个消费 WG 读取的有效字节集合。两者有交集就把这个有向 WG 对计一次，交集再大也不重复计。两端按原始簇号和同一个 `t` 预测出的域不同，才算跨域。计数在组播或请求合并之前进行，不计缩放因子、填充、被屏蔽的元素或空任务。

| 交接（M = BM = 128，W16） | 计算方法 | WG 对总数 | 其中跨域 | 同步范围 |
|---|---|---:|---:|---|
| S1→S2：QR | 128 个行写入者 × 256 个投影 WG | 32768 | 16384 | 全局，16 个 leader |
| S2→S3：Q | 256 个列块 × 16 个八行块 × 4 个 KV 分片 | 16384 | 0 | 每半区 8 个 leader |
| S3→S4：分组 O | 256 个写入者 × 2 组 × 4 个 K 分片 × 8 个输出块 | 16384 | 0 | 每半区 8 个 leader |
| S4→S5：Y | 256 个写入者 × 各自所在分片的 40 个输出块 | 10240 | 0 | 每半区 8 个 leader |
| S5→S6：6 份部分和 | 160 个 32 列读取者 × 6 个分片 | 960 | 480 | 全局，16 个 leader |

对 5 个键分别建模，结果都与表中一致。首尾两次交接需要全局同步：每行 QR 都要供两个域各 128 个 S2 工作组读取，S6 的每个列块都要读两边各 3 份部分和，所以这两条边各有一半的 WG 对跨域。中间三次交接只需各半区独立同步，但跨簇数据仍用 `SCOPE_DEV`。例如 Q 的 16384 对中有 14336 对跨簇，虽然没有一对跨域。

**不要把 S3 内部的 PV 当成 S3→S4 的输出。** S3 写入 FP32 的 PV 分片，再在同一簇内同步并读回合并；S4 内部的 K 分片归约也只需簇内同步。这两处用 `cluster_barrier` 和 `RW_SE`。S3 交给 S4 的是量化后的分组 O 和缩放因子（A/SA）。`pv_hi_hw` 只改 S3 内部 PV 数组上半段的地址（每个半区各 16 MiB），不改 A/SA 或表中的分工。表中是逻辑依赖，不是硬件计数器；不能据此断言硬件请求变少或带宽提高。

## Recover the access sets

The [graph](../crates/amdgpu-kernels/src/mono/dsv41_attn_mono.graph.json) marks logical edges and sync phases, not all scratch: it exposes six WO_B splits but not the 64 MiB internal PV array.
Check rendezvous in the [builder](../crates/amdgpu-kernels/src/mono/mod.rs). It builds a Rust DSL [Function](../crates/amdgpu-dsl/src/lib.rs), serialized as [irv1](../crates/amdgpu-dsl/src/ir_text.rs), **not** ordinary rustc IR.
[Statement facts](../crates/amdgpu-dsl/src/facts.rs) give SSA definitions/uses, variable dependencies and effects such as DMA, reads, writes and barriers, not physical homes.
From the repository root with a source-matched `amdc`, set `$ir` to a new temporary output path:

```powershell
$g = 'crates/amdgpu-kernels/src/mono/dsv41_attn_mono.graph.json'
amdc opgraph $g
amdc opgraph $g --roofline --m 128
amdc print-ir dsv41_attn_mono_g1250_bm128_route_hw --stage dsl --out $ir
amdc ir-check $ir
```

In the earlier offline study, six symbols round-tripped: the BM128 base and suffixes `_route_hw`, `_aid_hw`, `_wqb_w_hw`, `_woa_w_hw`, `_wob_w_hw`.
Frozen `route_hw` text: SHA-256 prefix `ad650f55dcb00b8a`, 15,425 statements, 13,619 values. IDs below apply only to that IR.

Walk **backward** from each access; group by kernarg base, byte window **and lifetime**, not the region name `scratch` or descriptor ID.
A PV `BufferStoreN` (B128, immediate 16) uses `%v5196` → `BufferRsrc(%v5195, 67108864)` → `PtrAdd(%v26, 16777216)` → `KernargPtr(248)`.
Its `%v7121` selects a byte offset or `0x7ffffff0` (masked); `%v7301` loads through the same descriptor with `%v7256`.
S4's `%v8960` starts at the same 16 MiB but denotes a later partial. Conversely S5 `%v10254` and S6 `%v11563` name the same handoff at 24 MiB.

The test [eval_i32](../crates/amdgpu-kernels/tests/attn_mono_1250.rs#L261) is a starting point, not an analyzer. Follow branches, loop variables and selects in the [stages](../crates/amdgpu-stage/src/g1250_attn_mono.rs).
Pseudocode for the frozen address slices (256 WGs × 512 threads × five accepted rotations):

```text
defs = index SSA definitions; bind m_rows = 128
for t in accepted rotations, WG in range(256), tid in range(512):
  bind cluster = WG >> 4, w = WG & 15, WorkitemId = tid, published tag low bits = t
  evaluate i32 defs on demand (ReadFirstLane uses tid & ~31); revisit on loop/input changes
  for each executed Buffer{Load,Store}N:
    (arg, delta, limit) = trace BufferRsrc through PtrAdd chain to KernargPtr; limit = num_records
    off = (voff or 0) + soff + imm; n = bytes(ty)
    skip explicit OOB; require 0 <= off and off+n <= limit for active accesses
    record (arg, lifetime, [delta+off, delta+off+n), read/write, requester)
  for each executed TensorLoadToLds, once per issuing wave (lane 0 after uniformity check):
    trace g0 RsrcCat to global pointer and LDS destination; decode g1 SgprCat8
    record mask, padding and each in-bounds source row [base+r*stride, base+r*stride+width)
```

For these byte tiles [descriptor construction](../crates/amdgpu-dsl/src/lib.rs#L4441) gives `g1[0] & 65535` for the mask and `g1[3] >> 16`, `g1[4]`, `g1[5]` for width, height, stride.
Count wave 0 of **each** participating WG for Quad multicast and all 16 waves for S4 unicast, before any merging.
For PV, repeat each rotation separately with uniform conflict flags 0/8/4/2 (share widths 8/4/2/1), stepping by two rows within each pass and retaining masks.
This does not cover mixed flags, every mask or indirect KV addresses.

## Route the consumer and pack its weights

In [route_hw](../crates/amdgpu-stage/src/g1250_attn_mono/aid.rs), raw WG0 wave 0 publishes one tag before S0. All waves use its low three bits after the full S0→S1 sync.
For raw cluster `c` and WG index `w` within it, the [accepted keys](../tools/mi450/g1250_mono_queue.py) and forward route are:

```text
key v:      0  1  16  32  48
rotation t: 0  4   7   6   5
d = ((c + t) >> 2) & 1                 rank = (c & 3) | ((c >> 1) & 4)
task_cluster = 8*d + rank               logical_TG = 16*task_cluster + w
physical_Quad = w >> 2                  mask = 15 << (4*physical_Quad)
```

`c` and `c ^ 4` have equal rank and opposite `d`, so the map is bijective without moving Quad members.
S2 assigns Q heads 0–31/32–63 to `d` = 0/1; S3 keeps that half across KV splits. S4 takes groups 0–3/4–7 and S5 takes three K splits per half.
Raw IDs return before the full S5→S6 sync. Predict the S6 requester from raw `c` and `t`, **not** the split being read.

Each weight-only variant below moves one projection. Both joint symbols apply all three maps together. `route_hw` keeps linear layouts; `aid_hw` also moves WO_A activations and scales.
For 2 MiB-aligned pools, count W payload only (MiB, excluding SW). Each requester consumes half; linear puts half of that off-home.

| Weight-only suffix | Consumer determining placement | W total | Linear nonhome/requester | Mapped nonhome/requester |
|---|---|---:|---:|---:|
| `_wqb_w_hw` | S2 output heads; four 4 KiB tails per granule | 40 | 10 | 0 |
| `_woa_w_hw` | S4 output groups | 32 | 8 | 0 |
| `_wob_w_hw` | S5 input K half, not output column | 40 | 10 | 0 |

Host scatter and kernel lookup must agree. SW needs its own packing: 32 KiB for WO_A; 40 KiB padded to 64 KiB for either B projection.
For each weight-only IR, check a mixed synthetic W/SW page-phase map and its bitwise complement on each of the five accepted rotations (10 checks per projection). Complement both scatter and lookup, keeping the modeled homes and route fixed. These are address counts, not samples of actual scratch homes or benchmarks.

The elected tag alone cannot establish WG homes. Require independent direct/replay observations on the same stream and configuration.
Calibrate each live aligned allocation twice in the same label basis, reject weak or inconsistent pages and unknown keys, and recalibrate after reallocation.

## Give both ends of a scratch edge one map

Charge `Nd` for logical bytes at **each** read or write by AID `d` whose home differs. Minimize the worse total first, then the sum.
For a single copy and fixed byte counts `b0(e), b1(e)` per element, either home charges the other side. Ignoring packing constraints gives:

```text
minimize lexicographically (max(N0,N1), N0+N1)     N0+N1 >= sum_e min(b0(e), b1(e))
```

Both joint symbols use the **full-arena map P** to pair corresponding 16 KiB granules. Count granules `j`, 32 KiB pairs `U` and 2 MiB pages from the **2 MiB-aligned scratch base** (kernarg byte 248), not a tensor or descriptor base. `phase` has one bit per page.

```text
flip(U) = (phase[U >> 6] ^ (U >> 2) ^ (U >> 5)) & 1
home(j) = (j & 1) ^ flip(j >> 1)
slot(d,U) = scratch + ((2*U + (d ^ flip(U))) << 14)
```

For the partial arena, `x` is the byte offset within linear half `d` at `[16+32*d, 48+32*d)` MiB. Then `P(d,x) = slot(d, 512 + (x >> 14)) + (x & 16383)`.

Substitution cancels the XOR terms, giving home `d`. Opposite owners select different slots, pairs never overlap and the byte within a slot is unchanged.
Rebase the **full** effective address, including split `soff` and immediates, and adjust descriptor bounds; never permute an OOB sentinel into range.

| Lifetime in [16,80) MiB | FP32 values per half | `x` within half (MiB) | Write + read, both halves (MiB) | Linear nonhome/AID (MiB) | P nonhome/AID (MiB) |
|---|---|---|---:|---:|---:|
| S3 PV → split combine | 4 × 128 × 32 × 512 | [0,32) | 64 + 64 | 32 | 0 |
| S4 WO_A K partial → reduction | 4 × 128 × 4096 | [0,8) | 16 + 16 | 8 | 0 |
| S5 WO_B → S6 | 3 × 128 × 5120 | [8,15.5) | 15 + 15 | ≈7.5 (phase/rotation dependent) | 3.75 |

Each active aligned 16-byte block has one write and one read per lifetime. PV and WO_A reduce within the producer cluster; `RW_SE` cache reuse especially can hide these endpoints.
**S3→S4 is only half-synchronized.** Permuting all PV alone lets a fast half's linear S4 overwrite the other half's live PV. Both joint symbols therefore use P across all three lifetimes. After raw IDs return, S6 still looks up each WO_B partial by **producer** `d = floor(split/3)`, not by reader. Splits `k` and `k+3` select opposite 16 KiB slots in the same pair.
Each final element has six distinct FP32 partials, three from each half. Whichever AID reads them, three have opposite writers, costing at least one nonhome endpoint each.

```text
128 * 5120 * 3 * 4 B = 7,864,320 B = 7.5 MiB aggregate; equal S6 column ownership => 3.75 MiB/AID
```

P attains both bounds for **only these three edges** under fixed accesses and single copies. Reassociating sums changes numerics and protocol.

### Joint AID placement

`dsv41_attn_mono_g1250_bm128_joint_hw` and `dsv41_attn_mono_g1250_bm128_joint_qy_hw` keep the `route_hw` S2–S5 permutation and synchronization. Both map grouped O (A) and its scales (SA) at 80 and 84 MiB for the S3 writer and S4 reader. Only the [static Q/Y candidate](#split-tdm-layout-static-only) also moves Q, ML, Y and YS.

#### ABI and reverse control

The [kernarg](../crates/amdgpu-stage/src/g1250_attn_mono/aid.rs) stays **288 B**. Bytes 0–283 are unchanged. Byte 284 holds a by-value i32 with `ka_range 0..=31`: `joint_slot` for `_joint_hw`, `joint_qy_slot` for `_joint_qy_hw`. This is a slot index, not a phase mask or pointer.

The reserved scratch tail holds 32 × 32 B records starting at `90 MiB - 2048 B`. Record `i` starts at `scratch + (90 MiB - 2048 B) + 32*i`. The 1,024 B table is disjoint from `stamps` at 89 MiB and the 260 B `hw_route_desc` at `90 MiB - 512 B`.

[Record order](../tools/mi450/g1250_mono_queue.py) (eight dwords): `[w0 wqb_map, w1 woa_map, w2 wob_map, w3 arena_phases, w4 aux_phases, 0, 0, 0]`. Within each field the first 2 MiB page is the low bit. Unused bits are zero.

* `w0`, `w2`: W pages 0–19 in bits 0–19, SW in bit 20 (64 KiB padded). `w1`: W pages 0–15 in bits 0–15, SW in bit 16 (32 KiB).
* `w3`: scratch pages 8–39, one bit per page of the partial arena. For `g = x >> 14`, the phase bit is `(w3 >> (g >> 6)) & 1`.
* `w4`: bits 0–2 cover scratch pages 40–42 (A/SA). Bits 3–7 cover pages 3–7 (Q/ML/Y/YS) for `_joint_qy_hw` and are zero for `_joint_hw`.

**Reverse (`remote`) changes placement, never dynamic routing.** Keep the measured phases intact. XOR all five fields with `(0x1fffff, 0x1ffff, 0x1fffff, 0xffffffff, 0x7)` respectively (`0xff` for the last mask in the static Q/Y layout). Use the same complemented maps for host W/SW scatter and the table entry, so both ends of every scratch handoff also agree. For reverse `_joint_hw`, [`mla_error`](../tools/mi450/g1250_fam_attn_mono.py#L1304) gathers A/SA with the matching `aux_bits ^ 7`.

#### Static manifest and CPU verification

The read-only IR auditor [`audit_bm128_w16_aid`](../crates/amdgpu-kernels/src/mono/aid_cert.rs) checks `route_hw`, `pv_hi_hw` and both joint symbols before lowering. It checks stages, synchronization, metadata and tensor descriptors, scratch lifetimes and aliasing. It enumerates all 256 WGs for all five accepted keys to check routing and logical producer–consumer pairs. Active and masked address checks use boundary cases, not an exhaustive proof. The certificate explicitly reports `static_logical_model_only: true`.

| BM128 W16 | Recognized instructions | VGPR/SGPR | Spills | Buffer loads | Buffer stores | `s_load` | TDM | Atomics | `wait_alu` | Barrier waits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `route_hw` | 11,525 | 256/75 | 0 | 341 | 73 | 36 | 9 | 27 | 559 | 127 |
| `joint_hw` | 11,926 | 256/75 | 0 | 350 | 73 | 37 | 9 | 27 | 584 | 127 |
| `joint_qy_hw` | 12,788 | 256/75 | 0 | 352 | 73 | 37 | 27 | 27 | 578 | 127 |

These static counts use the newer backend. An independent rebuild without the joint feature matched both ASM and code-object (CO) hashes for **21/21 prior variants** in the 23-object set built with the **same newer backend**. This comparison does not extend across backend versions.

CPU checks passed for the updated joint scope: 10/10 stage tests, 8/8 integration tests, 87/87 `hang_rules_1250` tests, 144 Mono Host unit tests and 9 ordinary Host unit tests.

#### Split API and GPU status

One verify-only GPU attempt for 9-TDM `_joint_hw` completed **19 in-process parity calls against the [local reference](g1250-attn-mono.md#numerics-and-validation)**: five shared cases (including the adversarial case), two BM128 controls (stock and `route_hw`) and six each for `local` and `remote`. Immediate postflight showed another client and its queues, so exclusive access could not be confirmed. **EXCLUDED from qualification.** No timed process ran. The observation establishes neither contention nor any performance effect.

The 27-TDM `_joint_qy_hw` remains static only; it was never loaded or run. The [v2 shim](../tools/mi450/g1250_fam_attn_mono.py#L262) rejects the static-only name on load and checks the actual HIP kernel name again at [dispatch](../tools/mi450/g1250_fam_attn_mono.py#L332).

After the [mandatory preflight](g1250-attn-mono.md#mandatory-launch-protocol), [`run_joint_only`](../tools/mi450/g1250_mono_joint.py#L148) requires seven distinct, valid live handles: stock BM16/48/80/96/128, BM128 `route_hw` and BM128 `joint_hw`. Before calibration, `mono_check_fn` compares each name returned by `hipKernelNameRef` with the expected symbol. A name match does not identify the binary: the caller must verify and retain each expected CO and its loaded module throughout the run. Verification (`verify_only=True`) supports `seq_len` 8/4/2/1; timing requires 8.

The runner probes each endpoint's `[16,86)` MiB scratch window and each W/SW store twice. It requires 19 parity checks covering both orientations, tails and changed SWA before timing. The planned comparisons are `route_aa`, `route_vs_local` and `local_vs_remote`. X/Y keep their scratch and weight banks through crossover; both graphs retire before repacking and checking the records for the next phase.

### Upper PV only (implemented opt-in)

`dsv41_attn_mono_g1250_bm128_pv_hi_hw` keeps `route_hw` scheduling. Only the [S3 FP32 PV stores and split-combine reads](../crates/amdgpu-stage/src/g1250_attn_mono.rs) use [the new offsets](../crates/amdgpu-stage/src/g1250_attn_mono/aid.rs). The two upper windows survive the dispatch: S4 and S5 reuse only `[0,8)` and `[8,15.5)` MiB **within each half**. Keeping those aliases linear prevents a fast half from overwriting the other half's live PV without adding a full rendezvous.

Leave the low 16 MiB of each half linear. Pair only the unaliased `[32,48)` and `[64,80)` MiB windows. Here `u` is a relative 16 KiB granule index within each upper half (`0..1023` inclusive); `U` is an **absolute 32 KiB pair index** from the scratch base.

```text
# 16 MiB <= x < 32 MiB
u = (x - 16 MiB) >> 14
U = 1024 + 1024*(u >> 9) + (u & 511)
address = slot(d,U) + (x & 16383)
```

Since `32 MiB / 32 KiB = 1024` and each 16 MiB window holds 512 pairs, the absolute pair ranges are `[1024,1536)` and `[2048,2560)`. At the gap, `u=511` gives `U=1535` and `u=512` gives `U=2048`; the last `u=1023` gives `U=2559`. Each pair occurs once per owner, and the two owners select opposite slots, covering 16 + 16 MiB without collisions.

The full phase array uses `phase[U >> 6]` (pages 16–23, then 32–39). The [launch word](../tools/mi450/g1250_mono_queue.py) packs those 16 phases in that order as `p`, first page low. In `flip(U)` use `(word >> (u >> 6)) & 1`: the shift is 0–15, never an absolute page number ≥32. Only the phase index skips the gap, not `U`.

**One binary, three controls.** The first 284 kernarg bytes are unchanged. `pv_hi_map` is a by-value i32 at byte 284 of 288, bits 17–31 zero. The controls are mutually exclusive, not symbol suffixes. The model counts **all** PV write + read endpoints per AID, including the unchanged lower halves.

| Control | Word at launch | Addressing | Modeled nonhome MiB/AID |
|---|---|---|---:|
| `identity` | `p OR (1 << 16)` | Keep address work but select the original linear offsets. | 32 |
| `local` | `p` | Use the calibrated phases at both ends. | 16 |
| `remote` | `p XOR 0xffff` | Complement only the low 16 bits at launch; swap slots at both ends. | 48 |

Neither the bound phases nor the route changes for `remote`. These are logical bytes, not measured requests, fabric bandwidth or latency. The 64 MiB PV descriptor still starts at 16 MiB. The split reader selects columns with its own split but addresses each **producer** split separately. Masks select the original OOB sentinel last. FP32 arithmetic, ML statistics, linear grouped A/SA at 80/84 MiB, KV, weights and scales, TDM, cache policies, nine ticket pairs and route history are unchanged.

#### Split API and calibration

After the [mandatory preflight](g1250-attn-mono.md#mandatory-launch-protocol) (`verify_cluster_launch`), the entry point is [`run_pv_only(shim, handles, device, observer, probe_path, *, verify_only=False, seq_len=8)`](../tools/mi450/g1250_mono_pv.py). It requires assertions enabled and exactly seven distinct, verified handles: stock BM16/48/80/96/128 and BM128 `route_hw` and `pv_hi_hw`. Exact-name lookup only; no registry listing, profile or CLI mode. Verification accepts sequence lengths 8/4/2/1; timing requires 8.

* Keep one indexed current device and stream. X and Y each own a separate live, contiguous, 2 MiB-aligned **90 MiB** byte workspace at a fixed address. Check base, extent, device and disjointness from the other workspace, activations and weights. Keep allocations and packed arguments live through graph retirement. Phases follow the endpoint, not the A/B role; never reuse them across calls or reallocations.
* On **each** endpoint independently probe pages `[16,24)` and `[32,40)` as two eight-page windows, twice per window (four reads per endpoint, eight total). Require matching repeat bits, fresh evidence per read, `label_xor=1`, raw bits equal to normalized bits XOR `0xff`, zero weak pages and eight finite class agreements in `[0.90,1]` matching that read's evidence. Reject malformed or inconsistent evidence. `calibration_s` covers probe loading, allocation and these checks, not observer checkpoints, parity, building the weight rotations, graph capture or timing.
* Check direct and replay observers before and after probing and at the end; timed processes also check before and after building rotations. Check tickets, timeout and key history on the actual launches. Stop on calibration, binding, launch or verification failure; no fallback or retry. The probe samples only the first 16 of 128 granules per page. Neither it nor the elected tag verifies every physical address or requester.

The five fixed comparisons are `route_aa` (noise), `route_vs_identity` (address overhead control), `route_vs_local` (net including decode), `identity_vs_local` (linear vs mapped in one binary) and `local_vs_remote` (orientation). `route` means `route_hw`. In each timed process all legs share the same 16 original weight sets, in order, without repacking. Each comparison crosses X/Y and AB/BA over 16 pairs (eight crosses), six graph replays per event block. The [host](../tools/mi450/g1250_fam_attn_mono.py) retires both graphs before resetting in place and swapping roles. Capture and calibration are outside the timed blocks.

#### Evidence and limits

* **Historical static comparison (before the backend update).** In the earlier 20→21 object manifest, all 20 prior assembly and code-object hashes matched. Relative to `route_hw`, recognized assembly lines were 11,543→11,564, `s_load` 36→37 and total `s_wait_alu` 566→571. Both had 256 VGPRs, 75 SGPRs, no spills or private scratch, 320 KiB LDS, 512 threads/WG and 16 WGs/cluster. Both had 341 buffer loads, 73 buffer stores, nine TDM, 27 atomics, one HW read and 127 barrier waits. These are static counts, not dynamic traffic.
* **Address checks.** The [Rust IR test](../crates/amdgpu-kernels/tests/attn_mono_1250.rs#L607) confines map uses to PV vector offsets: **8 stores + 32 loads** (static B128 instructions, paired at immediates 0 and 16, `RW_SE`). A separate offline IR audit covered **90 cases**: five keys × three controls × six cases each (M=128 with uniform share widths 8/4/2/1, M=97 width 1 and M=1 width 4). It checked active addresses against the absolute pairs and inactive accesses against the masks, not all mixed sharing patterns or physical homes.
* **Correctness.** One verify-only process succeeded and two timed processes completed. All three had zero weak pages and minimum class agreement 1.0. Each passed **25 parity calls**: five shared cases, BM128 stock and route, then six per PV control, including tails and changed-SWA graph replay. **Only for M=128, `seq_len=8`**, after the synchronized repeat and before changing SWA, all three controls matched `route_hw` bitwise on the entire **32 MiB** upper PV gathered in logical order and on `h_out`, `x_ffn`, `gates_out` and `win_kv`. This is not bitwise agreement with the FP32 reference or a production guarantee.

**Timing: both processes EXCLUDED in full** (BM128 W16, M=128, `seq_len=8`, no profiler). Admission required finite positive times and clocks, every event-block mean ≤130 µs per dispatch, a per-leg wall/event median gap <10% of the event median and median absolute crossed route A/A ≤1%. A single oversized block disqualified all five comparisons; no trimming.

| Timed process | Event blocks over 130 µs/dispatch | Maximum block mean (µs/dispatch) | Immediate check → follow-up |
|---|---:|---:|---|
| 1 | 6 | 165.39 | Non-idle (1% busy) → idle |
| 2 | 5 | 167.18 | Non-idle (1% busy) → idle |

The post-run readings do not establish contention or explain the spikes. **Zero admitted processes: no net gain or orientation effect can be inferred.** Testing stopped; no further trials. These exclusions are separate from the earlier routing and weight comparisons.

### Earlier standalone calibration check

This earlier check was separate from the upper-PV experiment, the 456-dispatch observer study and the standalone `route_hw` timings. It ran on the same gfx1250 device as the subsequent upper-PV test, not the one used for the earlier standalone routing timings (SPX/NPS1, ROCm 10.1 userspace, no profiler). It used one process on the default stream. The single-cluster observer smoke test and full no-TDM `cluster_check` passed, the latter both directly and in a graph.

Before and after the page reads, each checkpoint comprised four direct dispatches and four replays of a 16-node observer graph. **136/136 full observer dispatches** matched the route prediction; only `v=1` and `v=16` appeared.

In 2 MiB page indices, the scratch probe covered 40 pages `[3,43)` and separately rechecked the overlapping `[40,43)` on the same live 90 MiB allocation. Three separate weight-sized windows held 21, 17 and 21 pages. Both reads of each window matched, with fresh `label_xor=1` on every read, zero weak pages and minimum class agreement 1.0. The pinned probe samples only the **first 16 of 128 granules per page**, so it does not directly test every address bit.

Separate offline arithmetic using those phase bits mapped all 4,096 arena granules and, independently, all 2,048 upper-only granules without collisions under the assumed home model. That standalone check launched no layout kernel. These checks imply neither timing nor traffic, and the phase bits are not reusable.

### Split TDM layout (static only)

`_joint_qy_hw` implements the following layout within the same 90 MiB allocation. Q and Y use split multicast TDM; ML uses buffer accesses and each Y scale slab (YS) keeps a single contiguous descriptor.

| Tensor | Scratch interval (MiB) | Pairs | Packing |
|---|---|---:|---|
| RoPE Q | [6.375,14.375) | 256 | 16-head slabs |
| ML split statistics, **not PV** | [14.375,14.625) | 8 | `(split,m,h%32)`, 8 B per max/sum record per half |
| Y | [14.625,15.75) | 36 | 3 × 192 KiB per domain |
| Y scales | [15.75,15.8125) | 2 | 3 × 6 KiB in two 16 KiB slots per domain |
| Partials | [16,80) | 2048 | P across lifetimes |
| Grouped O / O scales | [80,84) / [84,84.125) | 128 / 4 | `[group,split,row,1024]` / `[group,row,128]` |

QR and its scales end at byte 6,657,024 (exclusive). Q starts at `204 × 32768 = 6,684,672`, leaving a 27 KiB gap. After Y scales, 192 KiB remain free before 16 MiB. Pages 3–42 need 40 scratch phases; those plus weight phases cannot share one 32-bit word.

**Index examples.** Use `slot(d,U) + offset` at both ends. Indices are zero-based: row `m`, head `h`, KV split `s`, domain-local Y slab `a` and column `k` within that slab.

```text
# Q: 16 heads per group, 512 BF16 components per head
head_group = h >> 4; d = h >> 5
U = 204 + 128*(head_group & 1) + m
offset = 1024*(h & 15) + 2*component

# ML: one 8-byte max/sum record, same d as Q
x = 8*((128*s + m)*32 + (h & 31))
U = 460 + (x >> 14); offset = x & 16383

# Y: d = S5 input half, a = 0, 1, 2; 128 rows at 1536 bytes each
x = 1536*m + k
U = 468 + 12*a + (x >> 14); offset = x & 16383

# Y scales: one byte per 32 columns, 48-byte padded pitch
U = [504, 504, 505][a]
offset = [0, 6144, 0][a] + 48*m + (k >> 5)
```

**Do not concatenate the three scale slabs before mapping.** Slabs 0 and 1 share the selected slot of pair 504; slab 2 starts in its own slot of pair 505. This keeps each 6 KiB scale descriptor contiguous instead of splitting slab 2 across slots.

Each domain's S5 splits use **1536/1536/1024** columns (12/12/8 blocks of 128). TDM still requests the full padded slabs. The uniform tail branch skips computation on the last four blocks of slab 2, so neither the unused data nor its scales contribute. The eight dummy WGs per domain still participate in multicast and barriers using slab 2; mask their weight accesses and output stores, not their physical Quad membership.

**Why rebasing alone fails.** All S2 Quads in both domains consume the same pair-aligned 160 KiB QR input. Each of its five full pairs contributes 16 KiB off-home for either requester: **80 KiB per logical descriptor** even after rebasing by full pairs. QR scales are also shared; external KV homes are unknown.

For Q and Y, the modeled nonhome counts below are **per contiguous source descriptor** over existing starts and possible page phases, before merging and including the unused Y tail. They describe the linear layout, not physical traffic or bounds on the split layout.

| Source | Request (KiB) | Granules touched | Possible nonhome (KiB) | Split 16 KiB pieces × [width, rows] | Padded LDS step (B) |
|---|---:|---:|---|---|---:|
| Q | 128 | 9 | 59, 64, 69 | 8 × [1024, 16] | 16,640 |
| Y | 192 | 13 | 92, 96, 100 | 12 × [128, 128] | 17,408 |

One contiguous descriptor cannot span the noncontiguous slots. The pieces follow the logical byte stream with source stride equal to width. Replacing one Q descriptor with eight and one Y descriptor with twelve brings the static TDM count to `9 + 7 + 11 = 27`. Static checks do not establish runtime multicast safety.
S4's 8 KiB O unicast spans 29,696 bytes in stock (seven 4096-byte strides plus 1024) versus 8,192 in the existing `aid_hw` split-major layout.

### What would falsify the probe?

* Reject any live alias, missing block, changed mask, out-of-range address or failed byte round trip in either orientation. Require repeat parity and changed-input replay including SWA.
* Follow [launch safety](g1250-attn-mono.md#mandatory-launch-protocol) and [multicast rules](g1250-attn-mono.md#work-ownership). Check [gate RMS](g1250-attn-mono.md#numerics-and-validation) independently: kernel and local reference share `1e-6` instead of `1e-20`.
* Hold routing fixed. Complement the phases for both writer and reader in the same binary for reverse. Only the upper-PV diagnostic includes an identity map retaining address work as an overhead control against `route_hw`.
* Cross X/Y allocations and AB/BA order with matched A/A controls. The upper-PV plan required two admitted processes. In each, a net win required `local` faster than `route_hw` in at least 5/8 crosses and a signed median reduction larger than its own A/A noise. Orientation separately required `remote` slower than `local` by the same criteria. Neither test had eligible timings.
