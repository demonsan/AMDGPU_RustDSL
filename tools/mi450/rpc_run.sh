#!/usr/bin/env bash
# rocprofiler-compute (rocprof-compute) on a GPU node (gfx1250), inside the node's docker image (MX_IMAGE; the same rules as pmc_run.sh).
# The rocprof-compute executable inside the image: RPC_BIN (default: rocprof-compute on the image's PATH).
#
#   [RPC_OPTS="-k <kernel>"] rpc_run.sh <tag> <gpu> profile <app> [app args...]   (RPC_OPTS: extra profile options, e.g. a kernel filter)
#   rpc_run.sh <tag> <gpu> analyze [rocprof-compute analyze options...]          (no GPU, no lock: reads $RPC_ROOT/<tag>/workload)
#   rpc_run.sh <tag> <gpu> version                                              (no GPU)
#
# Rules (as pmc_run.sh): every profile run holds the node's GPU lock for the whole node (no other job on any GPU while the counters are
# collected), hard timeouts inside and outside the container, the container is --rm --network none with only the node's mount (MX_MOUNT),
# /dev/kfd + /dev/dri, the GPU passed explicitly (HIP_VISIBLE_DEVICES); no streaming / thread trace / PC sampling / roofline-only options
# (refused). Output: $RPC_ROOT/<tag>/ (default $BASE/rpc), handed back to the calling user. --no-roof is always passed (the roofline
# micro-benchmarks are a separate, longer GPU job).
set -euo pipefail
IMAGE="${MX_IMAGE:?the node image (mi450-exec.ps1 exports MX_IMAGE from the node configuration)}"
MOUNT="${MX_MOUNT:?the node mount (MX_MOUNT)}"
LOCK="${MX_LOCK_CMD-}"; LOCK="${LOCK// -g \{gpu\}/}"; LOCK="${LOCK//\{gpu\}/}"
RPC_ROOT="${RPC_ROOT:-$BASE/rpc}"
PROFILE_TIMEOUT="${PROFILE_TIMEOUT:-900}"
RPC="${RPC_BIN:-rocprof-compute}"
[ "$#" -ge 3 ] || { sed -n '2,9p' "$0"; exit 2; }
TAG="$1"; GPU="$2"; WHAT="$3"; shift 3
case "$TAG" in *[!A-Za-z0-9._-]*|"") echo "rpc_run: bad tag '$TAG'"; exit 2;; esac
case "$GPU" in [0-9]|[0-9][0-9]) ;; *) echo "rpc_run: the GPU must be one physical id"; exit 2;; esac
if printf '%s\n' "$@" | grep -qiE -- '--pmc-stream|pc[-_]sampl|--att|thread[-_]trace|roof-only'; then
  echo "rpc_run: REFUSED - streaming / thread-trace / PC sampling / roofline options are not allowed"; exit 3
fi
OUT="$RPC_ROOT/$TAG"; mkdir -p "$OUT"
# the analyze-mode python dependencies (not in the image): installed once with pip --target into $RPC_PYDEPS (outside the image, under the
# node's work dir) and put first on PYTHONPATH
RPC_PYDEPS="${RPC_PYDEPS:-$BASE/rpc_pydeps}"
DOCK=(docker run --rm --network none -v "$MOUNT:$MOUNT" -w "$OUT" -e PYTHONPATH="$RPC_PYDEPS" --entrypoint /bin/bash)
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
[ "${MX_NOPMC:-0}" = 1 ] && { echo "rpc_run: REFUSED - PMC is not allowed on this node (node configuration: nopmc)"; exit 3; }
# profiles run only as SHORT runs (high-power kernels can trigger system-instability hangs, especially with PMC): the whole profile (all its
# passes) within 60 s, a cool-down, a small GPU-busy budget, stop after any anomaly (tools/mi450/pmc_guard.sh); select a block / set
# (RPC_OPTS="-b ..") to keep the pass count small
[ "$PROFILE_TIMEOUT" -gt 60 ] && { echo "rpc_run: PROFILE_TIMEOUT=$PROFILE_TIMEOUT capped to 60 s (short PMC runs only)"; PROFILE_TIMEOUT=60; }
bash "$(dirname "$0")/pmc_guard.sh" check "$RPC_ROOT" || { echo "rpc_run: (profile not run)"; exit 3; }
T_START=$(date +%s)
echo "rpc_run: tag=$TAG gpu=$GPU app: $*"
echo "$*" > "$OUT/request.txt"
# --no-roof cannot be combined with a block / set filter (those collect no roofline anyway)
NOROOF="--no-roof"; case " ${RPC_OPTS:-} " in *" -b "*|*" --block "*|*" --set "*) NOROOF="";; esac
# the whole node, exclusive; the container in the foreground; hard kills inside and outside
$LOCK timeout -s KILL $((PROFILE_TIMEOUT + 60)) "${DOCK[@]}" \
  --device /dev/kfd --device /dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" -e PROBE_WATCHDOG_S="${PROBE_WATCHDOG_S:-20}" -e CHECK_ROWS -e CLUSTER -e STAMPS -e PERSIST -e BPRESHUF -e OUT_BF16 -e SCALE_SHUF \
  "$IMAGE" \
  -c "ulimit -f 2097152; timeout -s KILL $PROFILE_TIMEOUT $RPC profile -n $TAG $NOROOF -d $OUT/workload ${RPC_OPTS:-} -- $*; r=\$?; chown -R $(id -u):$(id -g) $OUT; exit \$r" 2>&1 | grep -vE '^\s*$' | tee "$OUT/profile_log.txt" | tail -n 40
rc=${PIPESTATUS[0]}
bash "$(dirname "$0")/pmc_guard.sh" done "$RPC_ROOT" $(( $(date +%s) - T_START )) $rc
du -sh "$OUT" | sed 's/^/rpc_run: output /'
exit $rc
