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
  `vendorB`, `vendorAB`, `vco` for any vendor-ABI code object). Bursts of a few launches hide throttling; sustained numbers are the
  reference for large GEMMs.

## 5. Performance counters

Counter collection uses the public ROCm profilers (`rocprofv3`, `rocprof-compute`) inside the pinned container.

- `tools/mi450/pmc_run.sh <tag> <gpu> "<COUNTER ...>" <app> [args]`: one per-dispatch counter pass; `tools/mi450/pmc_sum.py` gives
  per-kernel medians.
- `tools/mi450/rpc_run.sh <tag> <gpu> profile|analyze ...`: rocprof-compute (profile always `--no-roof` unless a block filter is given;
  `RPC_OPTS="-k <kernel> -b <blocks>"` for a kernel / block filter; `analyze -k <top-kernel index>`).
- Only per-dispatch counter passes and kernel traces; no streaming / thread-trace modes from these scripts.
- Counter passes on cluster / multicast kernels are suspended by default (a guard in the profiling scripts); an approved isolation run
  (`PMC_ALLOW_CLUSTER=1`) goes step by step: the kernel alone without a profiler, then one trivial counter on a one-cluster launch, then
  the real pass, checking that the node answers between steps.
- Device-wide counters (L2 / memory: `GL2C_*`, `GL2C_EA_*`, `GRBM_*`) are per device and need only the GPU's own lock.

**rocprof-compute 3.10.0 on gfx1250 - metrics observed to be wrong** (do not quote them): `Active WGPs` / `IPC` read 0 for small grids;
`Pipeline Utilization - XDL` exceeds 100 %; `LDS Utilization - Load / Store / Atomics` exceeds 100 % for kernels without LDS
instructions; the SPI busy expressions fail to evaluate; panel 7.11 has no stall-reason breakdown for gfx1250. Its analyze mode needs
python packages (dash, textual, plotext, pinned numpy / pandas) that may be missing from a ROCm image; install them into a private
directory and put it on `PYTHONPATH`.

**Reading L2 counters:** compare misses (and memory-side requests), not hit rates: a kernel that splits its requests into smaller ones
raises the hit rate without changing the misses.
