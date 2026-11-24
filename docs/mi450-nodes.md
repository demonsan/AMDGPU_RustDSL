# MI450 (gfx1250) test nodes: access, toolchain, GPU runs, hang policy

Two shared 4-GPU nodes carry gfx1250 GPUs (wave 32, 256 CUs each) and the ROCm clang 24 toolchain at `/opt/rocm`. This page is the operating manual for running our build, tests and GPU code on them. It contains infrastructure rules only.

| | node1 | node2 |
|---|---|---|
| ssh | `user@192.0.2.1` (the host name does not resolve from the workstation) | `user@gpu-node.example.invalid` |
| GPU lock | none installed (cooperate by checking `amd-smi`) | **mandatory**: every GPU command through `/usr/local/bin/gpu-lock` |
| big disk | `/data/user` (`/data` is about 98 % full: keep the footprint small, delete build trees) | the home directory (`/` is about 96 % full) |
| CPUs / RAM | 256 / 503 GB | 256 |

Both nodes are shared with other teams and with the other sessions of this project (one account, `user`). Nobody owns a GPU: pick an idle one every time and never touch a process you did not start.

## 0. node3 (the third node)

| | node3 |
|---|---|
| login | `amd@192.0.2.3`, a **shared** account; **password login only**: never install an ssh key or set up passwordless login there (user policy). `mi450-exec.ps1 -Node node3` logs in through a local credential-helper helper kept outside the repository; use only `mi450-exec` for this node (no direct `ssh` / `scp`) |
| work dir | `/data/user/amdrustdsl` (`$BASE`; sessions under `$BASE/ws/<Tag>`). The account is shared with other people: touch nothing outside `/data/user` |
| GPU lock | per-GPU `gpu-lock` (`pergpu`: `gpurun` locks only `IDLE_GPU`, `gpu-lock -g <n>`); same rules as on node2 |
| host compiler | Ubuntu 26.04: gcc 16 ships no libstdc++ headers, so the HIP hosts are compiled against gcc 15. The runner exports `HIPCC_COMPILE_FLAGS_APPEND` / `CCC_OVERRIDE_OPTIONS=+--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`; the `### CCC_OVERRIDE_OPTIONS` / `unused argument` lines in the build output are expected |
| vendor code objects | copied to `$BASE/vendor/gfx1250/{f4gemm,mla}` (the same files as on node2) |
| known test result | `co_oracle` (`the_in_process_code_object_is_byte_identical_to_clangs_for_every_reachable_kernel`) **fails there by design**: the node's clang (ROCm 10.3) is not the pinned assembler, so its code objects differ. Do not chase it; the gate there is the md5 / co / added / cert manifests, the other tests and `lite_contract` as everywhere |
| profiler | the release `rocprofv3` lacks the gfx1250 derived metrics, and most SQ / TX counters read 0 without PME arming (shared GPU state: needs the user's authorisation; see the profiling-tool skill). Do not arm PME or install a profiler runtime without that authorisation |

## 0b. node4 (`mi450-exec.ps1 -Node node4`, 2026-11-22)

| | node4 |
|---|---|
| login | `user@gpu-node.example.invalid` (workstation ssh alias `mi450-node4-user`), **key login** (reservation system reservation). A shared node: other users are active; never touch their processes |
| work dir | `/data/user/amdrustdsl` (`$BASE`, writable; `/data` has about 2 TB free). Toolchain: rustup 1.83.0 (minimal profile) installed in user space at `$BASE/cargo` / `$BASE/rustup`; no system install |
| GPUs | **one** gfx1250 GPU visible (`amd-smi list`: GPU 0, BDF 0001:01:00.0; `rocminfo`: one gfx1250 agent) |
| GPU lock | `/usr/local/bin/gpu-lock` is the **old whole-node** wrapper (`exec flock -x /var/lib/gpu-lock/amd-gpu.lock "$@"`: no `-g`, no `--help`). `gpurun` uses it as is (the system binary is not replaced); other users' jobs queue on the same lock |
| ROCm | `/opt/rocm` = `/opt/rocm-rc8`, AMD clang / llvm-mc 24.0.0git (c7ceccf9); `rocprofv3` 1.4.2. `amd-smi` is under `/opt/rocm/bin` (on the runner's `PATH`, not on a plain ssh one) |
| host compiler | Ubuntu 24.04, gcc 13 (no extra flags needed) |
| known test result | as on node3: `co_oracle` (the node's clang is not the pinned assembler) and `lite_contract` (no pinned `llc`) fail by design |
| gate (2026-11-22) | gfx950 md5 / co / added / cert manifests 0 differences, `gen_ir_codec --check` clean, cargo 829 passed / 2 failed (the two above, 181 targets); G1 `probe_g1250_add` 1 WG and 4096 WGs `PROBE_OK` on GPU 0 under the lock |
| not done here | no PME arming, no SPM, no PMC, no undocumented mode bits (user rules after the node3 hang) |
| kernel prologue | our gfx1250 prologue's `s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1` is MODE.REPLAY_MODE (multi-group XNACK replay), as public LLVM sets it for gfx1250 entry functions (`llvm/lib/Target/AMDGPU/SIInsertWaitcnts.cpp`, the `hasWaitXcnt() && isXNACKEnabled()` entry block); the node's clang emits the same line first in every gfx1250 kernel |

## 1. `_scripts/mi450-exec.ps1` (`tools/mi450/mi450-exec.ps1`)

```
mi450-exec.ps1 -Node node1|node2|node3|node4 [-Sync -Repo <worktree>] [-PayloadFile x.sh | -Payload '<bash>'] [-Tag <session>]
               [-TimeoutSec 600] [-GpuTimeoutSec 120] [-GpuIdx N] [-NoGpu]
```

- **Sync** (`-Sync`): the tracked and untracked-but-not-ignored files of the worktree (uncommitted edits included) go over as one `tar` (about 3 MB) to `$W/src`; no history, no `.git`. A sync only replaces `$W/src`; build output survives.
- **Payload**: a bash script run on the node by a login shell (transport: base64, so there is no quoting problem; keep `;`-heavy one-liners in a file). The node's login banner is filtered; the exit code of the payload is the exit code of the script (250: ssh / sync failure, 251: no idle GPU).
- **Sessions** (`-Tag`, default `sched`): the work directory is `$BASE/ws/<Tag>` (`$BASE` = `/data/user/amdrustdsl` on node1, `~/amdrustdsl` on node2). It holds `src/` (the synced tree), `target/` (the cargo target dir, kept between runs) and the logs. **Two sessions must use two tags**: the account is shared, and a shared fixed path was already the cause of one session executing another's payload (payload files are now `mktemp` files).
- **Environment of the payload**: `BASE`, `W` (work dir), `SRC` (`$W/src`), `CARGO_TARGET_DIR` (`$W/target`), `CARGO_HOME` / `RUSTUP_HOME` (shared, `$BASE/cargo`, `$BASE/rustup`), `PATH` (cargo and `/opt/rocm/bin`), `IDLE_GPU`, `GPU_TIMEOUT`, and the function `gpurun`.
- **Hard timeouts**: the whole payload runs under `timeout -s KILL <TimeoutSec>`; `timeout` puts the command in its own process group and kills the group, so child processes die with it.

## 2. Picking and using a GPU

- **Idle test** (done by the bootstrap, once per run; use `-GpuIdx` to force a GPU): `amd-smi metric` says `gfx_activity` below 5 % and `used_vram` below 2 GB. The first such GPU becomes `IDLE_GPU`. With none idle, `gpurun` refuses (exit 251): wait, do not share a busy GPU. A time-of-check race with another user is possible on node1 (no lock there), so check again before a long run (`amd-smi process`).
- **`gpurun CMD ...`** runs `CMD` with `HIP_VISIBLE_DEVICES=$IDLE_GPU` under `timeout -s KILL $GPU_TIMEOUT` (`-GpuTimeoutSec`, default 120 s) and, on node2, under `/usr/local/bin/gpu-lock`. Rules, from the lock's own conventions: take the lock **once, at the leaf GPU command** (builds, `cargo`, emitting code objects never take it); never nest `gpurun`; keep the command in the foreground; do not hold the lock while analysing results.
- A GPU command always goes through `gpurun`. Building a code object or running the CPU test suite does not.

## 3. Hang policy (every GPU run has a hard limit)

1. Every GPU run has two limits: the host-side watchdog of the program (the smoke host polls the launch and leaves with exit 124 after `SMOKE_WATCHDOG_S`, default 20 s, **without** touching the device again: no synchronize, free or reset, which can hang too) and `gpurun`'s `timeout -s KILL`.
2. On a timeout `gpurun` prints `HANG: ...` and returns 137 (or 124). **Stop there**: report the case (kernel, shape, node, GPU, what ran before), do not retry blindly, do not run the same kernel on another GPU "to see", and do not try to recover the device (no reset, no killing other users' processes).
3. A kernel that hangs the device can leave the GPU busy for everyone: check `amd-smi` (activity / VRAM) before using that GPU again, and tell the node's owners when it stays busy.
4. A new kernel family or a changed synchronization pattern is first run in the smallest configuration (one workgroup, a few iterations) under a short limit (10 - 20 s), then scaled up.
5. Compile-time rules (the verifier) are the first line of defence against hangs: see the repository's verification rules for the synchronization patterns that are rejected before a kernel ever reaches a GPU.

## 4. Rust toolchain and our build

- **Toolchain**: rustup in the user directory (`$BASE/cargo`, `$BASE/rustup`, no root, minimal profile, about 0.5 GB), **pinned to 1.83.0**, the version of `tools/container/Containerfile` (newer cargo versions lay test binaries out differently and break `amdgpu-safeasm`'s compile-fail test). `tools/mi450/install-rust.sh` installs it idempotently; there is no podman on these nodes, so `tools/container/cargo.sh` is not used.
- **Build and test** (payloads `tools/mi450/build.sh`, `tools/mi450/test.sh`): `mi450-exec.ps1 -Node node1 -NoGpu -Sync -Repo . -PayloadFile tools/mi450/build.sh`, then `test.sh`. Measured on both nodes with `-j 64`: **the release build of the workspace takes about 12 s and `cargo test --release --no-fail-fast` about 85 s: 653 passed, 1 failed, 5 ignored (164 targets)**. The one failure (`lite_contract`) needs the pinned `llc` (`ROCM_LLVM_BIN`), which the nodes do not ship; it is an environment gap, not a regression (the LLVM-tail tests are part of the back-end work for these targets).
- Keep the tree small: `target/` is about 1 GB per session. Delete `$W/target` when a session ends (`rm -rf` of your own `$BASE/ws/<Tag>` only).

## 5. gfx1250 smoke (`tests/gpu/smoke_host.cpp`, `tests/gpu/smoke_kernel.hip`, `tools/mi450/smoke.sh`)

A trivial kernel (`out[i] = 3 i + 1`) is built with the node's ROCm clang as a bare gfx1250 code object, loaded with `hipModuleLoad`, launched through a polled (never blocking) event wait, and checked: `SMOKE_OK` (exit 0) or `SMOKE_FAIL` / `SMOKE_HANG`. Last result on both nodes (GPU 0): `device: AMD Radeon Graphics arch: gfx1250 CUs: 256 wave: 32`, `bad=0 SMOKE_OK`; on node2 the run went through `gpu-lock`.
`smoke_host <co> [kernel] [n] [block]` loads any code object whose kernel has the `(int* out, int n)` kernarg shape, so the same host runs the code objects our emitter produces once it targets this architecture. `tools/mi450/watchdog-test.sh` checks the hang path (a command that outlives its limit prints `HANG` and returns 137) on both nodes.

## 6. Quick reference

| task | command |
|---|---|
| sync the worktree and build | `mi450-exec.ps1 -Node node1 -NoGpu -Sync -Repo . -Tag mine -PayloadFile tools/mi450/build.sh` |
| run the test suite | `... -NoGpu -Tag mine -TimeoutSec 3000 -PayloadFile tools/mi450/test.sh` |
| GPU smoke | `... -Tag mine -GpuTimeoutSec 60 -PayloadFile tools/mi450/smoke.sh` |
| which GPU is idle | `... -PayloadFile` with `echo "$IDLE_GPU"` (empty: none idle) |
| clean up | a payload that does `rm -rf "$W/target"` |

## 7. Performance counters on node3 (`tools/mi450/pmc_run.sh`)

**STANDING RULES (2026-11-24, the user's diagnosis: high-power kernels can currently trigger system-instability hangs, especially with
PMC enabled):** (1) **no PMC at all** on any node, any kernel, until further notice - `pmc_run.sh` counter passes and `rpc_run.sh`
profiles are refused (`tools/mi450/cluster_guard.sh`), kernel traces only; (2) **limit sustained high-power runs** - `energy_ab.sh`
caps every kernel run at 2 s and the rounds at 2, sleeps at least 10 s between legs and refuses a payload of more than ~60 s of
GPU-busy time; (3) **after any anomaly, stop** and report (no retry, no second tool).

**Earlier rule (2026-11-24, after two node losses, `docs/gfx1250-hang-rules.md`): counter passes on CLUSTER / multicast kernels are
FORBIDDEN** - the persistent-cluster GEMMs (PCC / persist family, `_c4x4_*`), the vendor ps kernel, anything launched with a cluster -
with rocprofv3 `--pmc` or rocprof-compute `profile`. Kernel traces (`pmc_run.sh <tag> <gpu> trace ..`) stay allowed. `pmc_run.sh`
(counter passes) and `rpc_run.sh` (profile) refuse such a run (`tools/mi450/cluster_guard.sh`: a code object argument whose metadata
has `.cluster_workgroups` > 1, an assembly text with it, `CLUSTER=x,y` with x * y > 1 in the environment, or the vendor ps code
object). There is **no environment override**: only a flag file `.allow_cluster_pmc` next to `tools/mi450/cluster_guard.sh` (intentionally absent from the repository), created by hand for one run the
USER approved, whose first line is today's date (`YYYY-MM-DD`) and whose second line is `approved-by: <name>`; delete it afterwards and
never commit it.

**smi queries on node2 / node4 (2026-11-24):** both nodes were lost within minutes of an `amd-smi` / `rocm-smi` query after GPU work.
`mi450-exec.ps1` therefore refuses a payload for node2 / node4 that mentions `amd-smi` / `rocm-smi` except `timeout N amd-smi list` (which
may feed pipes / redirects),
requires `-GpuIdx N` for GPU payloads there (no amd-smi idle-GPU probe), and shadows `amd-smi` / `rocm-smi` in the payload's shell
with functions that refuse anything but a timed `amd-smi list` (scripts the payload calls are covered too). On a node whose GPU
enumeration looks wrong: stop and report, never try a second tool.

The only working PMC stack on node3 is rocprofv3 1.4.1 (ROCm 10.2.0) inside the docker image
`<node-image>`. The host's
`/opt/rocm-10.2.0a20261013` (rocprofv3 1.4.2) is not used. `pmc_run.sh` pins that image.

```
bash tools/mi450/pmc_run.sh <tag> <gpu> "<COUNTER ...>" <app> [args]   # one counter pass (per dispatch)
bash tools/mi450/pmc_run.sh <tag> <gpu> trace <app> [args]              # kernel trace + stats
bash tools/mi450/pmc_run.sh <tag> <gpu> list                            # the counters offered
python3 tools/mi450/pmc_sum.py <pass dir> [kernel substring] [--all]    # per-kernel medians of a pass
```

- **Exclusive:** every pass holds the **whole-node** `gpu-lock`, so no other job runs on any GPU during the capture.
- **Bounded:** passes have hard timeouts inside and outside the container, and a 2 GB file-size cap.
- **No SPM / streaming / thread trace / PME:** such options are refused; only per-dispatch counter passes and kernel traces are allowed.
- **Container:** `--rm`, in the foreground, `--network none`, `/dev/kfd` + `/dev/dri`, only `/data/user` mounted, the GPU passed as
  `HIP_VISIBLE_DEVICES`.
- **Root inside:** the image's ROCm lives under `/root`, so the pass runs as the container's root, in the pass directory, and hands its
  output back to the caller (chown). Give the application **absolute paths**.
- **Output:** `/data/user/amdrustdsl/pmc/<tag>/pass_NNN/run_counter_collection.csv`, plus `log.txt` and `request.txt`.
- **Run it from an `mi450-exec` `-NoGpu` payload.** The GPU mode's `gpurun` already locks, so calling `pmc_run.sh` under it would nest
  `gpu-lock`.
- Our hosts and code objects built on the host run unchanged inside the image.

**What counts (2026-11-21, every offered counter swept over an MLA run: `tools/mi450/pmc_sweep.sh`):**

| block | counts | reads 0 |
|---|---|---|
| SQ | `SQ_WAVES` (exact: wave count of the grid), `SQ_ITEMS` (exact: work-items), `SQ_BUSY_CYCLES`, `SQ_CYCLES` | every per-instruction / per-wave counter: `SQ_INSTS_*` (VALU, SALU, LDS, SMEM, FLAT, WMMA, TRANS), `SQ_INST_CYCLES_*`, `SQ_INST_LEVEL_*`, `SQ_WAIT_*`, `SQ_WAVE_CYCLES`, `SQ_LEVEL_WAVES`, `SQ_VALU_WMMA_FLOP_*`, `SQ_IFETCH_*` (40 counters, also for HIP-compiled kernels) |
| GRBM | `GRBM_GUI_ACTIVE`, `GRBM_COUNT`, `GRBM_CP_BUSY`, `GRBM_CPC_BUSY`, `GRBM_SPI_BUSY`, `GRBM_UTCL2_BUSY` | |
| GL2 | `GL2C_READ` / `WRITE` / `HIT` / `MISS` / `REQ` / `*_SECTORS`, `GL2C_EA_RDREQ*` / `WRREQ*` (memory traffic), `GL2C_BUSY`, `GL2A_BUSY` | 21 GL2C sub-counters |
| SQC | `SQC_ICACHE_*` / `SQC_DCACHE_*` (instruction / scalar caches) | 12 |
| TA / TX / SPI / CPC / GL1 | | all (TX 53, SPI 9, CPC 10 and others) |

So the instruction-mix, LDS, wait and WMMA-busy questions cannot be answered with this stack: those counters read 0 for every kernel. The
static reports (`amdc lds-banks`, `amdc vgpr-banks`) and the shader-clock stamps remain the tools for those. What PMC adds is exact wave /
work-item counts, SQ / GUI busy cycles, and L2 / memory traffic (read / write sectors, DRAM requests, hit rate) per dispatch.

**Enabling the zero SQ counters:** nothing found that would turn them on without SPM.
- The image's `rocprofv3 --help` has no SQ control / stage-mask option for counter passes; the `--att-perfcounter*` options belong to thread trace and are gfx9-only.
- aqlprofile's environment knobs are SPM-only (`AQLPROFILE_SPM_*`, `ROCP_SPM_KFD_MODE`).
- `config.yaml` defines `SQ_INSTS_VALU` for gfx1250 as SQ event 128, with no requirement noted.
- It is the same for HIP-compiled kernels, so it is a property of this stack, not of our code objects.

**First traffic measurements (2026-11-21, `tools/mi450/pmc_traffic.sh`; medians over the timed dispatches; GL2C sector = 32 B, checked against the output sizes):**

| run | L2 read | L2 write | L2 hit rate | DRAM write req | `GRBM_GUI_ACTIVE` |
|---|---|---|---|---|---|
| GEMM D, 8192^3 | 2.31 GB | 268 MB (f32 C) | 90 % | 1.049 M | 1.92 M |
| GEMM M (4x4 multicast), 8192^3 | 805 MB | 268 MB | 80 % | 1.049 M | 1.99 M |
| GEMM PCC, 8192^3 | 805 MB | 268 MB | 80 % | 1.049 M | 1.92 M |
| vendor f4gemm (bf16 C), 8192^3 | 615 MB | 134 MB | 87 % | 0.525 M | 1.30 M |
| GEMM D, 4096^3 | 292 MB | 67 MB | 81 % | 0.263 M | 675 k |
| GEMM M, 4096^3 | 103 MB | 67 MB | 61 % | 0.263 M | 666 k |
| GEMM PCC, 4096^3 | 102 MB | 67 MB | 61 % | 0.263 M | 661 k |
| vendor f4gemm, 4096^3 | 81 MB | 34 MB | 78 % | 0.132 M | 516 k |
| MLA `_ws`, 128 x 8192 | 619 MB | 4.3 MB | 3.4 % | 33 k | 997 k |
| vendor MLA, 128 x 8192 | 618 MB | 2.2 MB | 3.5 % | 8.8 k | 1096 k |

- **GEMM:**
  - The operand reads are L2 hits in the timed loop (DRAM read requests are a few thousand: the inputs stay resident). DRAM traffic is the output.
  - Multicast cuts our L2 reads 2.9x (2.31 GB to 805 MB at 8192^3), but they are still 1.3x the vendor's (615 MB).
  - Our f32 output writes twice the vendor's bf16 bytes.
- **MLA:** both kernels stream the KV cache once (590 B per token: 576 B of KV plus about 2.5 %, every read a DRAM miss).
  - Ours writes 2x the output bytes (4.3 MB vs 2.2 MB).
  - Ours needs 9 % fewer busy cycles at this shape.

**PME (tomorrow's retry of the zero SQ counters):**
- `pmc_run.sh` only **checks** PME, never arms it. Arming is persistent shared GPU state and the user's step: `sudo <skill>/scripts/pm_enable.sh` on the host, from the profiling-tool skill.
- **The check:** before each counter pass it runs the skill's `pm_enable.sh --check` (`PMC_PME_TOOL`, default `$HOME/profiling-tool/scripts/pm_enable.sh`; host-side, read only) and records the result in `pass_NNN/pme.txt`:
  - `armed` (8/8), `not-armed`, or `unknown`;
  - with no umr installed the state stays `unknown`: the tool would otherwise build umr itself.
- **Requiring it:** `PMC_REQUIRE_PME=1` refuses a pass (exit 5) unless PME is armed.
- **The retry:** `tools/mi450/pmc_sq_retry.sh` runs with that requirement.
  - It reruns the SQ instruction / LDS / WMMA / wait counters, first on `probe_g1250_add` (known per-wave instruction counts), then on MLA `_ws2` at ctx 1000 vs 2048.
  - It stops at the first refusal.
- **Before the retry (2026-11-21 state of node3):** neither the skill nor `umr` is installed there; passwordless sudo is available.

**Read bandwidth (2026-11-22, `tools/mi450/bw.sh`, GPU 0).**
- **The probes:** `probe_g1250_bw_load` (global_load_b128) and `probe_g1250_bw_tdm` (one wave per workgroup, 4-slot TDM ring of 16 KiB rows), with the host `tests/gpu/g1250_bw_host.cpp`.
- **What a run is:** each workgroup streams its own chunk once and every byte is checked; the result is the median of 20 timed launches after a warm-up, at most 4 GiB (32-bit offsets).

| source size | global_load GB/s | TDM GB/s |
|---|---|---|
| 64 MiB | 7 252 | 10 878 |
| 256 MiB | 11 435 | 12 837 |
| 1 GiB | 14 004 | 15 583 |
| 4 GiB (16 KiB x 16 per workgroup) | 15 101 | **18 508** |
| 4 GiB (x 64 per workgroup) | 15 152 | 18 068 |

- **Achievable HBM read bandwidth on node3 is about 18.5 TB/s with TDM streaming**, and about 15.1-15.5 TB/s with vector loads.
- **Counter calibration (same probes, 1 GiB):**
  - `GL2C_READ_SECTORS` = 33.55 M = 1 GiB / 32 B;
  - `GL2C_EA_RDREQ` = `GL2C_MISS` = 4.20 M = 1 GiB / 256 B, so **DRAM read bytes = `GL2C_EA_RDREQ` x 256**.
  - Applied to the MLA at 128 x 8192, that is 2.374 M x 256 = 608 MB, the KV stream.

**The MLA's page op at the roof (2026-11-22, `tools/mi450/bw_page.sh`).**
- **The probe:** `probe_g1250_bw_page` is the `_ws` page load exactly:
  - one 36 864-byte tile per op (data size 8, 4608 x 1), with the `PageLayout` pad;
  - one op per wave, 4 waves per workgroup, one load in flight per wave (issue, wait, fold, next).
- **Variants:** `_nopad` (no pad) and `_1wg` (the `_ws` LDS of 308 736 bytes, so one workgroup and 4 pages in flight per CU).
- **Results (4 GiB, 2 rounds):** 18.2-18.6 TB/s (pad), 18.3-18.5 (no pad), 18.3-18.7 (one workgroup per CU), against 18.2-18.5 for the 16 KiB-row ring.
- **Reading:** the op shape, the pad and the MLA's occupancy all reach the DRAM roof. The MLA's 69-79 % comes from the time no page load is in flight (the dependence between a page's consume and the next issue), not from the TDM op.
- **The PMC skill runtime:** `/data/user/profiling-tool`, the rocprofiler-sdk develop build 1.5.0, run inside the pinned image with deps resolved and PME not armed (unknown).
  - Its `pmc_collect.py` also reads `SQ_INSTS_VALU` / `SALU` / `LDS` / `SQ_WAVE_CYCLES` = 0 on `probe_g1250_add` (`SQ_WAVES` = 32768, exact).
  - So the SQ instruction counters are not a runtime matter; PME is the remaining suspect.

**PME armed, SQ counters working (2026-11-22, user-authorised).**
- **umr:** built under `/data/user/umr-build` from `/data/user/umr-src` (freedesktop umr @3c978ab, `UMR_NO_LLVM`). No system-wide install was needed.
- **Arming:** `tools/mi450/pm_enable.sh` ran the skill's `pm_enable.sh` under the whole-node `gpu-lock`, with all 4 GPUs at 0 % GFX activity. Log: `/data/user/amdrustdsl/pmc/pm_enable_20261122_025928.log`.
  - **What changed:** on **GPU 0 only** (card1, 0001:01:00.0), the 8 per-XCD PME registers 0x3b120 + XCD x 0x40000 went from 0x0 to 0x400. The check afterwards reports 8/8 armed.
  - GPUs 1-3 are untouched (`pmc_run.sh` reports them `not-armed`).
  - The state is persistent until a reboot or reset.
- **`pmc_run.sh`:** checks the PME state of the card of the GPU it is given (default tool and umr under `/data/user`). Use **GPU 0** with `PMC_REQUIRE_PME=1`.
- **Plausibility on `probe_g1250_add` (static: 17 VALU, 12 s_* lines per wave, of which 10 are SALU):**
  - `SQ_INSTS_VALU` = 136 for 8 waves and 557 056 for 32 768 waves: exactly 17 per wave;
  - `SQ_INSTS_SALU` = 10 per wave;
  - `SQ_INSTS_SMEM` = 0 (the kernargs are preloaded).
- **Now counting:** `SQ_INSTS_LDS`, `SQ_INSTS_VEC32_VALU_WMMA`, `SQ_INST_CYCLES_VALU_WMMA`, `SQ_INST_CYCLES_LDS`, `SQ_WAIT_ANY`, `SQ_WAIT_INST_ANY` and `SQ_WAVE_CYCLES` (MLA `_ws2` values in `tools/mi450/pmc_sq_retry.sh` output).
## 7b. rocprofiler-compute on node3 (`tools/mi450/rpc_run.sh`, 2026-11-24)

**Available, works for gfx1250, with caveats.** The pinned image (§7) ships `rocprof-compute` **3.10.0** (git e99c9df0e9, the same
rocprofiler-sdk 1.4.1) in `/root/venv/rocm-venv`, with the gfx1250 SoC model (`rocprof_compute_soc/soc_gfx1250.py`) and the gfx1250
analysis configs (panels 0 top stats, 1 system, 2 SoL, 5 CPC, 6 SPI, 7 WGP, 8 TXA, 9 GL0 + LDS, 10 TXD, 11 GL1, 12 GLARB, 13 GL2, 14 EA,
15 CH, 16 UTCL1, 17 GRBM). No clone of develop was needed.

```
RPC_OPTS="-k <kernel substring>" bash tools/mi450/rpc_run.sh <tag> <gpu> profile <app> [args]   # whole-node gpu-lock, inside the image
bash tools/mi450/rpc_run.sh <tag> <gpu> analyze [-k <top-kernel index>] [-b <blocks>]          # no GPU; text report
```

- **Rules:** as `pmc_run.sh` (§7): whole-node `gpu-lock` for `profile`, hard timeouts inside and outside the container, `--rm --network
  none`, only `/data/user` mounted, the GPU as `HIP_VISIBLE_DEVICES`; SPM / PC sampling / thread trace / roofline / PME options refused;
  `--no-roof` always; PME only checked (read only; GPU 0 is armed, §7). Run it from an `mi450-exec -NoGpu` payload (no nested lock).
- **Analyze mode needs python packages the image lacks** (dash, textual, plotext, sqlalchemy, tabulate, and the pinned numpy 1.26.4 /
  pandas 2.2.3): installed once with `pip --target /data/user/rpc_pydeps` in a throw-away container (network on, no GPU) and put first on
  `PYTHONPATH` by the script. Profile mode needs none of them.
- **Cost:** one profile = about 20 application replays (counter passes); our hosts and code objects built on the host run unchanged
  inside the image. Output: `/data/user/amdrustdsl/rpc/<tag>/workload/` (rocpd + CSV), `analyze` writes text.
- **`-k`** in `analyze` is the index in the "Top Kernels" table, not a name; `--name` is ignored with `-d` (the script uses `-d`).

**Smoke (`probe_g1250_add`, 1 workgroup):** the instruction mix is exact (7.5: 264 instructions per dispatch of 8 waves = 17 VALU + 10
SALU + ... per wave, VMEM 32), so the SQ counters work with PME armed. **Known-bad formulas in 3.10.0 for gfx1250** (do not quote them):
- `2.1.16 Active WGPs` / `2.1.17 IPC` read 0 for a 1-workgroup kernel, and `7.12.3 Pipeline Utilization - XDL` exceeds 100 % (111 %)
  on our GEMM;
- `9.4.1-9.4.3 LDS Utilization - Load / Store / Atomics` give values far above 100 % for a kernel with no LDS instructions;
- the SPI busy metrics fail (`NameError: ammolite__SE_NUM`), so panel 6's busy rows are empty;
- panel 7.11 (instruction issue stalls) has only the TDM issue stall rate: there is no stall-reason breakdown for gfx1250 in this
  version.

**First comparison: our bf16 PCC-S vs the vendor ps, 16384² x 8192 (one profile each, GPU 0; per-dispatch averages; profiled
durations are diagnostic only):**

| metric (panel) | ours | vendor |
|---|---|---|
| Wave Life (7.4.0), cycles | 16.3 M | 12.9 M |
| Total instructions (7.5.0) | 166.5 M | 144.6 M |
| VALU incl. WMMA (7.5.2) | 80.6 M | 71.9 M |
| Internal (waits, nops, barriers: 7.5.1) | **25.4 M** | **13.8 M** |
| SMEM (7.5.4) | 72 704 | 1 024 |
| LDS instructions (7.7.0) | 43.0 M | 43.0 M |
| TDM instructions (7.6.14) | 557 k | 592 k |
| WMMA FP4 ops (7.10.6) | 268.4 M | 268.4 M |
| LDS utilization (9.4.0) | 59 % | 77 % |
| **LDS stall rate (9.4.10)** | **29.8 %** | **7.6 %** |
| **Segment conflict stall rate - LDS (9.4.9)** | **29.7 %** | **3.5 %** |
| LDS bank conflict stall rate (9.4.4) | 0 | 0 |
| GL2 hit rate (2.1.25) | 76.9 % | 83.5 % |
| EA stalled by SDP (14.4.0) | 15.4 % | 0.9 % |
| DRAM write outstanding (14.3.4) | 13.7 | 5.5 |
| VGPRs / LDS allocation (7.2) | 504 / 294 912 B | 512 / 327 680 B |

Reading: the same work (identical WMMA, LDS-instruction and TDM counts within 6 %) but ours spends **8x the LDS "segment conflict"
stall** of the vendor (29.7 % vs 3.5 %; no bank conflicts in either), 1.8x the internal (wait / barrier / nop) instructions and 70x the
SMEM instructions, and its epilogue writes stall at the memory side (EA stalled by SDP 15 % vs 1 %). The segment conflict (TDM writes
into an LDS segment that the waves' `ds_load`s read at the same time, or the ring / staging layout mapping several streams onto one LDS
segment) is the first lead for the vendor's shorter waits; the formula and the LDS segment geometry are not documented, so it needs a
targeted A/B (e.g. the ring slot placement / pad) before it is trusted.

**What the LDS "segment conflict" is (2026-11-24; reference notes SPG quotes + B0 microbenchmarks, the gfx1250 counter config):** the LDS is
64 banks x 4 B in 6 rows of 64 SRAMs ("segments") of 64 KiB, `ADDR[18:0] = {Segment[2:0], SRAM[7:0], Bank[5:0], Byte[1:0]}`, so
segment = LDS address >> 16. A WGP has two LDS ports, one per SIMD parity ({0, 2} pipe 0, {1, 3} pipe 1); both are served in one clock only
on different segments (B0: b128 256 B/clk per WGP on one segment, 511 on two; a single wave sees no effect). Panel 9.4.9 is
`TX_PERF_SEL_VMW_CROSS_PORT_SEGMENT_CONFLICT_LDS_STALLED_CYCLES` (TCP event 164, "cycles stalled secondary LDS port due to segment
conflict even though secondary port was available") / `TX_PERF_SEL_VMW_VMW_BUSY` (TCP-wide busy: A/B only). Related: 168
`RAM_STALL_FOR_GL1_READ_LDS` (TDM / async returns into LDS pre-empt `ds_*`), 172 `RAM_STALL_SECONDARY_PORT_LDS`, 133 / 134
`LDS_BANK_CONFLICT_ROW0/1`. So a conflict is pipe-0 `ds_*` vs pipe-1 `ds_*` in the same 64 KiB window in the same cycle; the fix is layout /
read order (the two pipes' hot data in different windows), not fewer waves.

## 8. Sustained power / energy A/B (`tools/mi450/energy_ab.sh`)

At 16384^2 (and from 8192^2 up) every GEMM kernel, ours and the vendor's, sits at the node's 2.5 kW socket cap once it loops for more than a few
milliseconds: time = energy per WMMA / power, so a kernel that spends fewer joules per WMMA wins even with more cycles per tile, and the usual 12-launch
timing loop hides the throttling (our bf16 kernel is 8 - 17 % slower sustained than in bursts, the vendor 1 - 2 %). `energy_ab.sh` is a `mi450-exec`
payload (Docker flow; the GPU run goes through `gpurun`) that loops each kernel for `SECONDS_RUN` seconds while `amd-smi metric --power --clock` is
sampled every ~0.3 s, and prints per run the loaded samples, the mean socket power, the mean GFX clock, the time per launch, nJ per WMMA and the time
against the first kernel of the list. The kernels and shapes come from a config (`tools/mi450/energy_ab.conf`, or another file named by
`ENERGY_AB_CONF`; wrapper payloads such as `energy_ab_8192.sh` set it):

```
SHAPES="16384x16384x8192 8192x8192x4096"      # MxNxK
SECONDS_RUN=6  ROUNDS=2
KERNELS=( "label|own|<kernel name for amdc emit>|<BPRESHUF mode>"  "vendorB|vendorB"  "vendorAB|vendorAB" )
pwsh tools/mi450/mi450-exec.ps1 -Node node3 -Sync -Tag <tag> -Repo . -TimeoutSec 3000 -GpuTimeoutSec 2600 -PayloadFile tools/mi450/energy_ab.sh
```