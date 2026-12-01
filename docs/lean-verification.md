# Lean 4 形式化验证：统一 GPU 生命周期、账本与端到端正确性证明

> 对应代码：[`formal/`](../formal/lakefile.lean)、[`crates/amdgpu-codegen/src/lean_export.rs`](../crates/amdgpu-codegen/src/lean_export.rs)、[`crates/amdc/src/main.rs`](../crates/amdc/src/main.rs)（`amdc lean-verify`）；测试门禁：[`crates/amdgpu-kernels/tests/lean_verify.rs`](../crates/amdgpu-kernels/tests/lean_verify.rs)、[`formal/Tests/Statements.lean`](../formal/Tests/Statements.lean)、[`formal/Tools/contract_index.py`](../formal/Tools/contract_index.py)。
> 相关文档：[`rust-safety.md`](rust-safety.md)（L1/L2/L3 安全边界）、[`trust-inventory.md`](trust-inventory.md)（信任账本）、[`gpu-semantics-verifier.md`](gpu-semantics-verifier.md)（O1–O4 协议模型）、[`gfx1250-hang-rules.md`](gfx1250-hang-rules.md)（G5 与 Mode 2 规则）。

---

## 1. 为什么需要 Lean 4 层（消解 L3 TCB）

如 [`rust-safety.md`](rust-safety.md) §0 所述，仓库的安全保证原本分为三层：

1. **L1（宿主机内存安全）**：全部 12 个 crate 声明 `#![forbid(unsafe_code)]`、零第三方依赖、禁用构造扫描。
2. **L2（Rust 类型级借用生命周期）**：`amdgpu-safeasm` 利用 Rust 借用检查器阻止在途矩阵寄存器覆写。
3. **L3（生成的 GPU 代码语义安全与正确性）**：由过程式 Rust 验证器（`gpu_verify.rs`、`gpu_protocol.rs`、`gpu_verify_1250.rs`）检查。

此前 L3 的几十个检查器本身是几千行过程式 Rust 代码——属于未被形式化证明的可信计算基（TCB）。本模块借鉴 Apache-2.0 开源项目 `mlc-ai/tx-verify` 的方法学（参见 [`formal/NOTICE`](../formal/NOTICE)），引入纯标准库 **Lean 4（`v4.35.0`，零 Mathlib 依赖）** 形式化层，把“Rust 验证器做见证搜索（certificate generation）、Lean 4 内核做独立类型检查（proof checking）”统一起来：

- **可自动扩展到全部 51 个出厂生产 kernel**（覆盖 `gfx950` FMHA/GEMM 与 `gfx1250` 最高 7,313 条指令的持久集群 MXFP4 GEMM 及 MLA decode）：`amdc lean-verify --shipped` 自动导出四类机器检验证书并交由 Lean 4 内核逐项核验。
- **端到端四性质 `Correct` 证明**（`safe`、`progress`、`terminates`、`result`，以及非空实现性 `realizable_result` 与公平调度退出 `exits`）：在代表性 `gfx1250` kernel（`probe_g1250_add` 与含多 wave TDM + workgroup barrier 的 `probe_g1250_tdm`）上完成完整的行为级机器证明。

---

## 2. 四层统一形式化架构

| 验证层 | Rust 编译器对应模块 | Lean 4 审阅模型（TCB） | 证明机制与定理 |
|---|---|---|---|
| **1. 信任账本（Trust Ledger）** | `gpu_verify.rs`（`Report::ledger()` + `unchecked`）+ `gpu_verify_1250::trusted_items` + `Contract` | [`formal/Assumption/Ledger.lean`](../formal/Assumption/Ledger.lean) | 显式列出全部 10 类信任项（`hostContract`、`assumeTrusted`、`tileTrustPeriodic`、`regionTrust`、`wgStructural`、`asmOpaque`、`timingTrust`、`hazardTrust`、G5 launch 事实与 `untrackedAccess`），由 `ledger_audited`（`rfl`）独立交叉核对计数 |
| **2. 空间与契约算术（Presburger & 非线性非负算术）** | `Contract::tiles` / `extents`（`alloc` + `logical`）/ `ka_ranges` / `ka_sets` / `sym_ranges` | `Int` 线性与非线性非负命题（`ext_arith`） | 100% 翻译全部声明张量范围（不丢弃乘积、减法或整除），由 `ext_arith`（`omega` + `Int.mul_nonneg` / `Int.add_nonneg` / `Int.ediv_nonneg`）证明 workgroup 规模对齐、LDS 容量上限、tile 边界与非别名两两不相交，以及符号张量范围非负性（`spatial_and_contract_arith`） |
| **3. 四轴共享/全局生命周期（O1–O4 Protocol）** | `gpu_protocol.rs`（全周期 `1..=nmax` 模拟、精确有符号 `ver : Int`） | [`formal/Core/SharedLifetime.lean`](../formal/Core/SharedLifetime.lean) | 定义命题规范 `ProtoSafe`（`O1_CompleteBeforePublish` `ord ≤ doneOrd < pub`、`O2_ConsumerValid`、`O3_ConsumerRaceFree`、`O3_WriteWriteSafe` 写写无竞态、`CarrySafe` 跨持久 tile 携带存活、`ReusePairSafe` 别名复用无竞态、`TailStoreSafe` 持久尾轮排空）；由 [`LifetimeSound.lean`](../formal/Lemmas/LifetimeSound.lean) 的 `checkProtoBool_sound` 证明布尔检查器对 `ProtoSafe` 的可靠性（`shared_lifetime_safe`） |
| **4. RA 后 `gfx1250` 汇编与 Mode-2 物理寄存器生命周期** | `gpu_verify_1250.rs`（空文本与间接/未解析跳转 fail-closed 拦截、G5 防挂死、Mode-2 `VA_VDST`/`VM_VSRC`、VGPR MSB `v0..v1023`） | [`formal/Core/AsmLifetime.lean`](../formal/Core/AsmLifetime.lean) | 定义非空程序（`blocks ≠ []`）任意可达 CFG 路径（含任意循环迭代次数与命名屏障 `!isFirst` 约束）归纳安全谓词 `AsmPathSafe`；Rust 导出基本块 CFG 与不动点状态见证 `asmWitness`，由 `checkAsmWitness_sound` 证明单遍见证核验蕴含全路径安全（`asm_lifetime_safe`） |
| **5. 指令级端到端四性质正确性（`Correct`）** | `probes::g1250::{probe_g1250_add, probe_g1250_tdm}` | [`formal/Core/Correctness.lean`](../formal/Core/Correctness.lean)、[`ProbeG1250Add/Spec.lean`](../formal/Kernels/ProbeG1250Add/Spec.lean)、[`ProbeG1250Tdm/Spec.lean`](../formal/Kernels/ProbeG1250Tdm/Spec.lean) | 在平坦 4 字节对齐内存模型与显式指针不重叠契约（`disjointBytes`）上建立 33 条 `AddInst`（含完整 IEEE-754 binary32 RNE `ieeeAddF32`）与 32 条 `TdmInst`（含 `tensor_load_to_lds`、`s_wait_tensorcnt`、`s_barrier_signal/wait`、`ds_load_b32`、`s_wait_dscnt`）指令级步进语义，机械化证明 `projectToAsm = asmProg`、`safe`、`progress`、`terminates`、`result`、`realizable_result` 与 `exits`，并与实时编译出的 `asmProg` 及 `tdmRingProto` 做字节级同步校验 |

---

## 3. 审阅边界与防作弊门禁（`#check_theorem` 与 `contract_index.py`）

为防止证明过程中混入 `sorry`、自定义 `axiom` 或修改规格定义，项目实施双重门禁：

1. **公理与模块边界门禁（[`formal/Tests/StatementCheck.lean`](../formal/Tests/StatementCheck.lean) / [`Statements.lean`](../formal/Tests/Statements.lean)）**：
   - `#check_theorem "<ReviewedPrefix>" <thm>` 遍历定理传递闭包中的所有公理，**仅允许 Lean 4 标准库的三条公理**（`propext`、`Classical.choice`、`Quot.sound`）；出现 `sorryAx` 或任何用户 `axiom` 立即编译失败。
   - 检查定理类型（statement）引用的全部常量名称前缀与定义模块，只允许来自审阅规格命名空间（`Core.*`、`Assumption.*`、`Kernels.<K>.Spec` 及 Lean 标准库），严禁定理陈述引用 `Lemmas.*`、`Tactics.*`、`Kernels.<K>.Theorem` 或同文件 `Kernels.<K>.Proof` 命名空间中的证明辅助定义。
2. **规则契约索引门禁（[`formal/Tools/contract_index.py`](../formal/Tools/contract_index.py)）**：
   - 解析 `Core/` 与 `Assumption/` 中的全部形式化规则文档块（`PROG-*`、`THREAD-*`、`PROTO-*`、`ASM-*`、`CORRECT`），校验 [`formal/Core/README.md`](../formal/Core/README.md) 中的索引表最新且无重复或缺失字段。

---

## 4. 目录结构

```text
formal/
├── lean-toolchain                  # leanprover/lean4:v4.35.0（纯标准库，零外部依赖）
├── lakefile.lean                   # Lake 包配置（AMDGPU 库，-s512000 栈空间）
├── NOTICE                          # Apache-2.0 方法学致谢说明
├── Core/
│   ├── README.md                   # 自动校核的硬件语义契约规则索引表
│   ├── Data.lean                   # Launch、MemLoc、ByteVal、VGPR MSB 四窗口区间与 SGPR 集合
│   ├── SharedLifetime.lean         # O1–O4 tile/ring/alias/tail_stores 协议规范 ProtoSafe
│   ├── AsmLifetime.lean            # gfx1250 G5 防挂死与 Mode-2 物理寄存器生命周期 AsmPathSafe
│   └── Correctness.lean            # Correct（safe / progress / terminates / result / realizable_result / exits）
├── Assumption/
│   └── Ledger.lean                 # Assumption 分类与 LedgerSummary 审计账本
├── Lemmas/
│   └── LifetimeSound.lean          # checkProtoBool_sound 与 checkAsmWitness_sound 可靠性定理
├── Tactics/
│   └── KernelRfl.lean              # 内核级布尔反射辅助策略
├── Kernels/
│   ├── ProbeG1250Add/              # probe_g1250_add 的 Spec.lean（审阅规格）与 Theorem.lean（四性质证明）
│   └── ProbeG1250Tdm/              # probe_g1250_tdm（+ 2-slot TDM ring）的 Spec.lean 与 Theorem.lean
├── Tests/
│   ├── StatementCheck.lean         # #check_theorem 公理与 Spec/Proof 命名空间边界门禁宏
│   └── Statements.lean             # 端到端定理公理与模块边界门禁
└── Tools/
    └── contract_index.py           # 契约规则索引生成与 --check 门禁
```

---

## 5. 常用命令

```bash
# 1. 构建全部 Lean 4 形式化核心库、端到端 kernel 证明与 Statements 门禁（零警告模式）
cd formal && lake --wfail build
lake env lean Tests/Statements.lean

# 2. 校验形式化硬件契约索引表
python3 formal/Tools/contract_index.py --check

# 3. 对单个或多个 kernel 运行端到端 Rust -> Lean 4 导出与内核验证
amdc lean-verify probe_g1250_add probe_g1250_tdm probe_g1250_tdm_ring mla_g1250_qh16_p1

# 4. 对全部 51 个出厂生产 kernel（gfx950 + gfx1250 GEMM + MLA）并行做 Lean 4 验证
amdc lean-verify --shipped --jobs 32

# 5. 仅导出生成的 .lean 证书文件供人工审阅
amdc lean-verify mla_g1250_qh16_p1 --emit-lean /tmp/lean_out --export-only

# 6. 运行正向与 15 项负向生命周期/账本/边界变异回归测试（未安装 elan/lake 时自动打印 SKIPPED）
cargo test --release -p amdgpu-kernels --test lean_verify
```

环境变量说明：
- `AMDC_LEAN_LAKE` / `ELAN_HOME`：指定 `lake` 可执行文件路径（未设置时自动查找 `$ELAN_HOME/bin/lake`、`~/.elan/bin/lake` 与 `PATH`）。
- `AMDC_FORMAL_DIR`：显式指定 `formal/` 目录位置（默认从当前工作目录或源码树自动定位）。
