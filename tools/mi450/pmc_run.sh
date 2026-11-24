#!/usr/bin/env bash
# PMC counter passes on node3 (MI450 / gfx1250) - per-dispatch counters and kernel traces with rocprofv3 1.4.1 from the pinned ROCm 10.2
# docker image (the only working PMC stack on node3; the host's /opt/rocm-10.2.0a20261013 rocprofv3 1.4.2 is NOT used).
#
#   pmc_run.sh <tag> <gpu> "<COUNTER COUNTER ...>" <app> [app args...]     one counter pass
#   pmc_run.sh <tag> <gpu> trace <app> [app args...]                        kernel trace only
#   pmc_run.sh <tag> <gpu> list                                              the counters rocprofv3 offers on that GPU
#
# Rules (the user's): every run holds the WHOLE-NODE gpu-lock (no other job on any GPU during the capture), short hard timeouts, NO SPM
# (streaming / PME arming options are refused), the container is --rm with only /data/user mounted, /dev/kfd + /dev/dri, and the GPU is
# passed explicitly (HIP_VISIBLE_DEVICES). The image's ROCm lives under /root, so the pass runs as the container's root; its output is handed
# back to the calling user (chown) before the container exits; it runs in the pass directory (rocprofv3 writes scratch into its cwd), so
# give the application absolute paths. Output: CSV under $PMC_ROOT/<tag>/<pass>/ (default /data/user/amdrustdsl/pmc).
#
# PME (the performance-monitor enable that whole counter blocks need; without it they read exactly 0 while rocprofv3 exits 0): this
# script NEVER arms it (arming is persistent shared GPU state, the user's decision). Before every counter pass it CHECKS it on the host
# with the PME tool of the profiling-tool skill (`$PMC_PME_TOOL`, default /data/user/profiling-tool/scripts/pm_enable.sh; umr at /data/user/umr-build; the card of GPU <gpu>; `--check`: read
# only, exit 0 = 8/8 armed, 1 = reachable but not armed, 2 = cannot tell) and records the state in the pass (pme.txt, and the CSV's
# directory name is unchanged). PMC_REQUIRE_PME=1 refuses the pass unless the check says armed; without it a pass on an unarmed or
# unknown PME is run but marked, so a zero is never read as "no traffic" without that caveat.
set -euo pipefail
IMAGE="<node-image>"
PMC_ROOT="${PMC_ROOT:-/data/user/amdrustdsl/pmc}"
PASS_TIMEOUT="${PASS_TIMEOUT:-120}"
[ "$#" -ge 3 ] || { sed -n '2,12p' "$0"; exit 2; }
TAG="$1"; GPU="$2"; WHAT="$3"; shift 3
case "$TAG" in *[!A-Za-z0-9._-]*|"") echo "pmc_run: bad tag '$TAG'"; exit 2;; esac
case "$GPU" in [0-9]|[0-9][0-9]) ;; *) echo "pmc_run: the GPU must be one physical id"; exit 2;; esac
# no SPM, no streaming, no PME: refuse any such option anywhere in the request
if printf '%s\n' "$WHAT" "$@" | grep -qiE 'spm|--pmc-stream|pme|pc[-_]sampl|--att|thread[-_]trace'; then
  echo "pmc_run: REFUSED - SPM / streaming / thread-trace / PME options are not allowed (counter passes and kernel traces only)"; exit 3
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
# PMC passes run only as SHORT runs (2026-11-24, the user's diagnosis: high-power kernels can trigger system-instability hangs, especially
# with PMC): a pass timeout of at most 30 s, a cool-down between passes, a small GPU-busy budget, stop after any anomaly (tools/mi450/pmc_guard.sh)
if [ "$WHAT" != list ]; then
  [ "$PASS_TIMEOUT" -gt 30 ] && { echo "pmc_run: PASS_TIMEOUT=$PASS_TIMEOUT capped to 30 s (short PMC runs only)"; PASS_TIMEOUT=30; }
  bash "$(dirname "$0")/pmc_guard.sh" check "$PMC_ROOT" || { echo "pmc_run: (pass not run)"; exit 3; }
fi
T_START=$(date +%s)
echo "pmc_run: tag=$TAG gpu=$GPU pass=$(basename "$P") what='$WHAT'"
echo "$WHAT | $APP" > "$P/request.txt"
# the PME state (host side, read only; never armed here)
PME_TOOL="${PMC_PME_TOOL:-/data/user/profiling-tool/scripts/pm_enable.sh}"
UMR_BIN="${UMR_BIN:-/data/user/umr-build/src/app/umr}"
# the DRM card of physical GPU $GPU (the cards with an ip_discovery tree, in PCI order = the amd-smi / HIP order): the PME state is per GPU
if [ -z "${GPU_INSTANCE:-}" ]; then
  GPU_INSTANCE=$(for c in /sys/class/drm/card*/device/ip_discovery; do d=${c%/ip_discovery}; n=${d%/device}; echo "$(basename "$(readlink -f "$d")") ${n##*card}"; done 2>/dev/null | sort | sed -n "$((GPU + 1))p" | awk '{print $2}')
fi
export GPU_INSTANCE
PME=unknown
if [ "$WHAT" != list ] && [ "$WHAT" != trace ]; then
  # (the tool builds umr when it finds none - never from here: without an installed umr the state stays unknown)
  UMR_OK=""
  for u in "${UMR_BIN:-}" "$(command -v umr 2>/dev/null)" "$HOME/umr-build-host/src/app/umr"; do [ -n "$u" ] && [ -x "$u" ] && { UMR_OK="$u"; break; }; done
  if [ -f "$PME_TOOL" ] && [ -z "$UMR_OK" ]; then
    echo "pme=unknown (no umr installed; the PME tool would build one - install it with the skill first, or set UMR_BIN)" > "$P/pme.txt"
  elif [ -f "$PME_TOOL" ]; then
    export UMR_BIN="$UMR_OK"
    vout=$(timeout 60 bash "$PME_TOOL" --check 2>&1) && vrc=0 || vrc=$?
    case $vrc in 0) PME=armed;; 1) PME=not-armed;; *) PME=unknown;; esac
    printf '%s\n%s\n' "pme=$PME (rc=$vrc, $PME_TOOL --check)" "$vout" > "$P/pme.txt"
  else
    echo "pme=unknown (no PME tool at $PME_TOOL; set PMC_PME_TOOL)" > "$P/pme.txt"
  fi
  echo "pmc_run: PME $PME"
  if [ "${PMC_REQUIRE_PME:-0}" = 1 ] && [ "$PME" != armed ]; then
    echo "pmc_run: REFUSED - PMC_REQUIRE_PME=1 and PME is $PME (arming is the user's step: sudo <skill>/scripts/pm_enable.sh on the host)"; exit 5
  fi
fi
# the whole node, exclusive; the container in the foreground (never -d); a hard kill inside AND outside
gpu-lock timeout -s KILL $((PASS_TIMEOUT + 60)) docker run --rm --network none \
  --device /dev/kfd --device /dev/dri --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" -e PROBE_WATCHDOG_S="${PROBE_WATCHDOG_S:-20}" -e CHECK_B -e CHECK_ROWS -e CLUSTER -e STAMPS -e PERSIST -e BPRESHUF -e OUT_BF16 -e SCALE_SHUF \
  -v /data/user:/data/user -w "$P" --entrypoint /bin/bash "$IMAGE" \
  -c "ulimit -f 2097152; timeout -s KILL $PASS_TIMEOUT $PROF $APP; r=\$?; chown -R $(id -u):$(id -g) $P; rm -rf $P/.rocprofv3; exit \$r" 2>&1 | grep -vE '^\s*$' | tee "$P/log.txt" | tail -n 40
rc=${PIPESTATUS[0]}
[ "$WHAT" != list ] && bash "$(dirname "$0")/pmc_guard.sh" done "$PMC_ROOT" $(( $(date +%s) - T_START )) $rc
du -sh "$P" | sed 's/^/pmc_run: output /'
ls "$P" | sed 's/^/  /' | head -20
exit $rc
