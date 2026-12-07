# Running on MI450 (gfx1250) nodes: workflow and safety rules

A generic guide for running this project's kernels, hosts and profilers on shared MI450 machines. Machine names, accounts, paths and
container tags are deliberately not recorded here; they live in the local (unpublished) configuration of `tools/mi450/mi450-exec.ps1`.

## 1. Driver script

`tools/mi450/mi450-exec.ps1` runs a bash payload on a configured node: optional sync of the working tree (`-Sync -Repo <checkout>`), a build
of `amdc` / the hosts, and GPU work through `gpurun` (one GPU per call, `-GpuIdx <n>`), or CPU-only work (`-NoGpu`). Every payload has a
hard wall-clock deadline (`-TimeoutSec`) and every GPU leaf a hard GPU timeout (`-GpuTimeoutSec`); a leaf that overruns is killed and
reported as `HANG`.

- Payloads: write them with LF line endings; make a build failure fail the payload (`cargo build ... || exit 4`) so a stale binary is never
  used.
- Container mode: on nodes configured for it, `gpurun` runs its command inside a pinned ROCm 10.2 container (the GPU lock and the GPU
  selection are taken on the host). Hosts are built inside the same image (`mxbuild <compiler command>`); code objects assembled on the
  host run unchanged.

`tools/mi450/g1250_node_run.sh` is the node-side half of the G1250 family harness (`g1250_run.py`): `emit` (code objects, CPU only), `stage` (harness + launcher library into the reference ROCm container), `warm` (`--warm-jit`: every
vendor FlyDSL / Triton / HIP-JIT baseline is built and called once so that its on-disk cache is filled; outside the GPU lock, only while the lock is free) and `run` (ONE short invocation under the lock with `timeout -s KILL 90`).
Every vendor JIT compile (minutes) belongs in `warm`, never in a locked run.

## 2. Picking and using a GPU

- Take the per-GPU lock for timing / correctness runs; never run outside the lock and never hold it longer than the run.
- Leave GPUs used by other people alone; if the GPU or node you need is busy, wait or report - do not force a lock.
- Do not run device-management or metric queries inside GPU payloads; read device state only from separate, short, CPU-only calls.

## 3. Hang policy

- Every GPU run has a hard limit inside and outside the container, plus the host's own watchdog (`PROBE_WATCHDOG_S`).
- New or changed kernels: one workgroup (or one cluster) first, then the target shapes.
- Persistent cluster kernels from the vendor library: never at K <= 512 (see `docs/gfx1250-hang-rules.md`).
- After any anomaly (hang, fault, a node that stops answering): stop, report, and do not retry until the node has been checked.

## 4. Measurement

- Same-process paired measurement (`CO2=` / `KERNEL2=` in the hosts), alternating rounds, min or median of N; compare only within one
  node.
- Sustained energy A/B at the power cap: `tools/mi450/energy_ab.sh` (configuration files `tools/mi450/energy_ab*.conf`; kinds `own`,
  `vendorB`, `vendorAB`, `vco` for any vendor-ABI code object; limits in section 5). Bursts of a few launches hide throttling;
  sustained numbers are the reference for large GEMMs.

## 5. Performance counters and high-power runs

High-power kernels can currently trigger system instability, especially with performance counters enabled. Counter collection uses
the public ROCm profilers (`rocprofv3`, `rocprof-compute`) inside the pinned container, for ANY kernel, but only as short runs:

- `tools/mi450/pmc_run.sh <tag> <gpu> "<COUNTER ...>" <app> [args]`: one per-dispatch counter pass (`tools/mi450/pmc_sum.py` gives
  per-kernel medians). `tools/mi450/rpc_run.sh <tag> <gpu> profile|analyze ...`: rocprof-compute (`RPC_OPTS="-k <kernel> -b <blocks>"`
  for a kernel / block filter; `analyze -k <top-kernel index>`).
- Both go through `tools/mi450/pmc_guard.sh`: at most **30 s per counter pass** and **60 s per rocprof-compute profile** (all its passes),
  the application itself a short run (a few launches, not a sustained loop); a **cool-down of at least 10 s** between passes; at most
  **60 s of pass time in any 15-minute window**; a pass that ends with a non-zero status (kill, hang, error) leaves an anomaly marker that
  refuses every later pass until a person has checked the node and removed it.
- Only per-dispatch counter passes and kernel traces; no streaming / thread-trace modes from these scripts.
- A node configured `"nopmc": true` in the local node file (`tools/mi450/nodes.example.json` documents the field) allows no PMC at all:
  `mi450-exec.ps1` exports `MX_NOPMC=1` and refuses payloads that call a counter tool directly or override it; `pmc_run.sh` (counter
  passes and `list`), `rpc_run.sh profile` and `pmc_guard.sh` refuse. Kernel traces (no counters) stay allowed, under the same limits.
- Sustained energy runs (`tools/mi450/energy_ab.sh`) are capped the same way: at most 2 s per run, at most 2 rounds, at least 10 s
  cool-down between legs, about 60 s of GPU-busy time per payload.
- On some nodes the driver script refuses device-metric queries (`amd-smi` / `rocm-smi` metric calls) inside payloads (only a bounded
  `amd-smi list` is allowed) and a GPU payload must name its GPU (`-GpuIdx`).
- After any anomaly: stop and report.

**rocprof-compute 3.10.0 on gfx1250 - metrics observed to be wrong** (do not quote them): `Active WGPs` / `IPC` read 0 for small grids;
`Pipeline Utilization - XDL` exceeds 100 %; `LDS Utilization - Load / Store / Atomics` exceeds 100 % for kernels without LDS
instructions; the SPI busy expressions fail to evaluate; panel 7.11 has no stall-reason breakdown for gfx1250. Its analyze mode needs
python packages (dash, textual, plotext, pinned numpy / pandas) that may be missing from a ROCm image; install them into a private
directory and put it on `PYTHONPATH`.

**Reading L2 counters:** compare misses (and memory-side requests), not hit rates: a kernel that splits its requests into smaller ones
raises the hit rate without changing the misses.
