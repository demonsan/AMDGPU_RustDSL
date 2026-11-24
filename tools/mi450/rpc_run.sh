#!/usr/bin/env bash
# rocprofiler-compute (rocprof-compute) on node3 (MI450 / gfx1250), inside the pinned ROCm 10.2 docker image (the same image and rules as
# pmc_run.sh: its rocprof-compute 3.10.0 lives in /root/venv/rocm-venv and ships the gfx1250 SoC + analysis configs).
#
#   [RPC_OPTS="-k <kernel>"] rpc_run.sh <tag> <gpu> profile <app> [app args...]   (RPC_OPTS: extra profile options, e.g. a kernel filter)
#   rpc_run.sh <tag> <gpu> analyze [rocprof-compute analyze options...]          (no GPU, no lock: reads $RPC_ROOT/<tag>/workload)
#   rpc_run.sh <tag> <gpu> version                                              (no GPU)
#
# Rules (the user's, as pmc_run.sh): every profile run holds the WHOLE-NODE gpu-lock (no other job on any GPU while the counters are
# collected), hard timeouts inside and outside the container, the container is --rm --network none with only /data/user mounted, /dev/kfd +
# /dev/dri, the GPU passed explicitly (HIP_VISIBLE_DEVICES); NO SPM / streaming / thread trace / PC sampling / PME options (refused); PME
# is only CHECKED (read only, pmc_run.sh's tool), never armed: a block that needs PME reads 0 while rocprof-compute exits 0, so the
# state is recorded next to the workload (pme.txt). Output: $RPC_ROOT/<tag>/ (default /data/user/amdrustdsl/rpc), handed back to the
# calling user. --no-roof is always passed (the roofline micro-benchmarks are a separate, longer GPU job).
set -euo pipefail
IMAGE="<node-image>"
RPC_ROOT="${RPC_ROOT:-/data/user/amdrustdsl/rpc}"
PROFILE_TIMEOUT="${PROFILE_TIMEOUT:-900}"
RPC=/root/venv/rocm-venv/bin/rocprof-compute
[ "$#" -ge 3 ] || { sed -n '2,9p' "$0"; exit 2; }
TAG="$1"; GPU="$2"; WHAT="$3"; shift 3
case "$TAG" in *[!A-Za-z0-9._-]*|"") echo "rpc_run: bad tag '$TAG'"; exit 2;; esac
case "$GPU" in [0-9]|[0-9][0-9]) ;; *) echo "rpc_run: the GPU must be one physical id"; exit 2;; esac
if printf '%s\n' "$@" | grep -qiE 'spm|--pmc-stream|pme|pc[-_]sampl|--att|thread[-_]trace|roof-only'; then
  echo "rpc_run: REFUSED - SPM / streaming / thread-trace / PC sampling / PME / roofline options are not allowed"; exit 3
fi
OUT="$RPC_ROOT/$TAG"; mkdir -p "$OUT"
# the analyze-mode python dependencies (requirements.txt pins: numpy 1.26.4, pandas 2.2.3, dash, textual, ...) are not in the image:
# installed once with pip --target into $RPC_PYDEPS (outside the image, on /data/user) and put first on PYTHONPATH
RPC_PYDEPS="${RPC_PYDEPS:-/data/user/rpc_pydeps}"
DOCK=(docker run --rm --network none -v /data/user:/data/user -w "$OUT" -e PYTHONPATH="$RPC_PYDEPS" --entrypoint /bin/bash)
case "$WHAT" in
  version)
    timeout -s KILL 120 "${DOCK[@]}" "$IMAGE" -c "$RPC --version"; exit $? ;;
  analyze)
    timeout -s KILL 600 "${DOCK[@]}" "$IMAGE" -c "ulimit -f 2097152; timeout -s KILL 540 $RPC analyze -p $OUT/workload $*; r=\$?; chown -R $(id -u):$(id -g) $OUT; exit \$r"
    exit $? ;;
  profile) ;;
  *) echo "rpc_run: unknown mode '$WHAT'"; exit 2 ;;
esac
[ "$#" -ge 1 ] || { echo "rpc_run: no application"; exit 2; }
# profiles run only as SHORT runs (2026-11-24, the user's diagnosis: high-power kernels can trigger system-instability hangs, especially
# with PMC): the whole profile (all its passes) within 60 s, a cool-down, a small GPU-busy budget, stop after any anomaly (tools/mi450/pmc_guard.sh);
# select a block / set (RPC_OPTS="-b ..") to keep the pass count small
[ "$PROFILE_TIMEOUT" -gt 60 ] && { echo "rpc_run: PROFILE_TIMEOUT=$PROFILE_TIMEOUT capped to 60 s (short PMC runs only)"; PROFILE_TIMEOUT=60; }
bash "$(dirname "$0")/pmc_guard.sh" check "$RPC_ROOT" || { echo "rpc_run: (profile not run)"; exit 3; }
T_START=$(date +%s)
# the PME state of GPU $GPU (read only; the same tool and card mapping as pmc_run.sh)
PME_TOOL="${PMC_PME_TOOL:-/data/user/profiling-tool/scripts/pm_enable.sh}"
UMR_BIN="${UMR_BIN:-/data/user/umr-build/src/app/umr}"
if [ -z "${GPU_INSTANCE:-}" ]; then
  GPU_INSTANCE=$(for c in /sys/class/drm/card*/device/ip_discovery; do d=${c%/ip_discovery}; n=${d%/device}; echo "$(basename "$(readlink -f "$d")") ${n##*card}"; done 2>/dev/null | sort | sed -n "$((GPU + 1))p" | awk '{print $2}')
fi
export GPU_INSTANCE UMR_BIN
PME=unknown
if [ -f "$PME_TOOL" ] && [ -x "$UMR_BIN" ]; then
  vout=$(timeout 60 bash "$PME_TOOL" --check 2>&1) && vrc=0 || vrc=$?
  case $vrc in 0) PME=armed;; 1) PME=not-armed;; *) PME=unknown;; esac
  printf '%s\n%s\n' "pme=$PME (rc=$vrc)" "$vout" > "$OUT/pme.txt"
else
  echo "pme=unknown (no PME tool / umr)" > "$OUT/pme.txt"
fi
echo "rpc_run: tag=$TAG gpu=$GPU PME=$PME app: $*"
echo "$*" > "$OUT/request.txt"
# --no-roof cannot be combined with a block / set filter (those collect no roofline anyway)
NOROOF="--no-roof"; case " ${RPC_OPTS:-} " in *" -b "*|*" --block "*|*" --set "*) NOROOF="";; esac
# the whole node, exclusive; the container in the foreground; hard kills inside and outside
gpu-lock timeout -s KILL $((PROFILE_TIMEOUT + 60)) "${DOCK[@]}" \
  --device /dev/kfd --device /dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" -e PROBE_WATCHDOG_S="${PROBE_WATCHDOG_S:-20}" -e CHECK_ROWS -e CLUSTER -e STAMPS -e PERSIST -e BPRESHUF -e OUT_BF16 -e SCALE_SHUF \
  "$IMAGE" \
  -c "ulimit -f 2097152; timeout -s KILL $PROFILE_TIMEOUT $RPC profile -n $TAG $NOROOF -d $OUT/workload ${RPC_OPTS:-} -- $*; r=\$?; chown -R $(id -u):$(id -g) $OUT; exit \$r" 2>&1 | grep -vE '^\s*$' | tee "$OUT/profile_log.txt" | tail -n 40
rc=${PIPESTATUS[0]}
bash "$(dirname "$0")/pmc_guard.sh" done "$RPC_ROOT" $(( $(date +%s) - T_START )) $rc
du -sh "$OUT" | sed 's/^/rpc_run: output /'
exit $rc
