#!/usr/bin/env bash
# PMC counter passes on a GPU node (gfx1250) - per-dispatch counters and kernel traces with rocprofv3 from the node's docker image
# (MX_IMAGE, exported by mi450-exec.ps1 from the local node configuration).
#
#   pmc_run.sh <tag> <gpu> "<COUNTER COUNTER ...>" <app> [app args...]     one counter pass
#   pmc_run.sh <tag> <gpu> trace <app> [app args...]                        kernel trace only
#   pmc_run.sh <tag> <gpu> list                                              the counters rocprofv3 offers on that GPU
#
# Rules: every run holds the node's GPU lock for the whole node (MX_LOCK_CMD without a GPU: no other job on any GPU during the capture),
# short hard timeouts, no streaming / thread-trace options (refused), the container is --rm with only the node's mount (MX_MOUNT), /dev/kfd +
# /dev/dri, and the GPU is passed explicitly (HIP_VISIBLE_DEVICES). The pass runs as the container's root; its output is handed back to the
# calling user (chown) before the container exits; it runs in the pass directory (rocprofv3 writes scratch into its cwd), so give the
# application absolute paths. Output: CSV under $PMC_ROOT/<tag>/<pass>/ (default $BASE/pmc).
set -euo pipefail
IMAGE="${MX_IMAGE:?the node image (mi450-exec.ps1 exports MX_IMAGE from the node configuration)}"
MOUNT="${MX_MOUNT:?the node mount (MX_MOUNT)}"
LOCK="${MX_LOCK_CMD-}"; LOCK="${LOCK// -g \{gpu\}/}"; LOCK="${LOCK//\{gpu\}/}"
PMC_ROOT="${PMC_ROOT:-$BASE/pmc}"
PASS_TIMEOUT="${PASS_TIMEOUT:-120}"
[ "$#" -ge 3 ] || { sed -n '2,12p' "$0"; exit 2; }
TAG="$1"; GPU="$2"; WHAT="$3"; shift 3
case "$TAG" in *[!A-Za-z0-9._-]*|"") echo "pmc_run: bad tag '$TAG'"; exit 2;; esac
case "$GPU" in [0-9]|[0-9][0-9]) ;; *) echo "pmc_run: the GPU must be one physical id"; exit 2;; esac
# no streaming, no thread trace: refuse any such option anywhere in the request
if printf '%s\n' "$WHAT" "$@" | grep -qiE -- '--pmc-stream|pc[-_]sampl|--att|thread[-_]trace'; then
  echo "pmc_run: REFUSED - streaming / thread-trace options are not allowed (counter passes and kernel traces only)"; exit 3
fi
OUT="$PMC_ROOT/$TAG"; mkdir -p "$OUT"
N=$( (ls -d "$OUT"/pass_* 2>/dev/null || true) | wc -l); P="$OUT/pass_$(printf %03d "$N")"; mkdir -p "$P"
case "$WHAT" in
  list)  PROF="/opt/rocm/bin/rocprofv3 --list-avail" ; APP="" ;;
  trace) PROF="/opt/rocm/bin/rocprofv3 --kernel-trace --stats --output-format csv -d $P -o run --" ; APP="$*" ;;
  *)     # one pass: the counters as given (rocprofv3 refuses a set the hardware cannot count in one pass)
         for c in $WHAT; do case "$c" in *[!A-Za-z0-9_:\[\]=.-]*) echo "pmc_run: bad counter '$c'"; exit 2;; esac; done
         PROF="/opt/rocm/bin/rocprofv3 --pmc $WHAT --output-format csv -d $P -o run --" ; APP="$*" ;;
esac
[ "$WHAT" = list ] || [ -n "$APP" ] || { echo "pmc_run: no application"; exit 2; }
# PMC passes run only as SHORT runs (high-power kernels can trigger system-instability hangs, especially with PMC): a pass timeout of at
# most 30 s, a cool-down between passes, a small GPU-busy budget, stop after any anomaly (tools/mi450/pmc_guard.sh)
# a `nopmc` node (MX_NOPMC=1): no counter pass and no counter listing; kernel traces (no counters) stay allowed
if [ "${MX_NOPMC:-0}" = 1 ] && [ "$WHAT" != trace ]; then echo "pmc_run: REFUSED - PMC is not allowed on this node (node configuration: nopmc)"; exit 3; fi
if [ "$WHAT" != list ]; then
  [ "$PASS_TIMEOUT" -gt 30 ] && { echo "pmc_run: PASS_TIMEOUT=$PASS_TIMEOUT capped to 30 s (short PMC runs only)"; PASS_TIMEOUT=30; }
  PMC_KIND=$([ "$WHAT" = trace ] && echo trace || echo counters) bash "$(dirname "$0")/pmc_guard.sh" check "$PMC_ROOT" || { echo "pmc_run: (pass not run)"; exit 3; }
fi
T_START=$(date +%s)
echo "pmc_run: tag=$TAG gpu=$GPU pass=$(basename "$P") what='$WHAT'"
echo "$WHAT | $APP" > "$P/request.txt"
# the whole node, exclusive; the container in the foreground (never -d); a hard kill inside AND outside
$LOCK timeout -s KILL $((PASS_TIMEOUT + 60)) docker run --rm --network none \
  --device /dev/kfd --device /dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" -e PROBE_WATCHDOG_S="${PROBE_WATCHDOG_S:-20}" -e CHECK_B -e CHECK_ROWS -e CLUSTER -e STAMPS -e PERSIST -e BPRESHUF -e OUT_BF16 -e SCALE_SHUF \
  -v "$MOUNT:$MOUNT" -w "$P" --entrypoint /bin/bash "$IMAGE" \
  -c "ulimit -f 2097152; timeout -s KILL $PASS_TIMEOUT $PROF $APP; r=\$?; chown -R $(id -u):$(id -g) $P; rm -rf $P/.rocprofv3; exit \$r" 2>&1 | grep -vE '^\s*$' | tee "$P/log.txt" | tail -n 40
rc=${PIPESTATUS[0]}
[ "$WHAT" != list ] && bash "$(dirname "$0")/pmc_guard.sh" done "$PMC_ROOT" $(( $(date +%s) - T_START )) $rc
du -sh "$P" | sed 's/^/pmc_run: output /'
ls "$P" | sed 's/^/  /' | head -20
exit $rc
