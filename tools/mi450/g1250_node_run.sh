#!/usr/bin/env bash
# Node-side driver of the G1250 family harness (tools/mi450/g1250_run.py): emit the code objects, stage them into the reference ROCm container, build the
# launcher library, optionally warm the vendor JIT caches OUTSIDE the GPU lock, then run ONE short timed invocation under the lock.
#
#   g1250_node_run.sh emit  <dir> <kernel>...        amdc emit every kernel to <dir>/<kernel>.{s,co,json}     (CPU only, no lock)
#   g1250_node_run.sh stage <dir>                    copy the harness + code objects into the container, build libg1250_pylaunch.so (no lock)
#   g1250_node_run.sh warm  <family> [<case>]        `g1250_run.py <family> --warm-jit`: every vendor baseline (FlyDSL / Triton / HIP JIT) is built and called ONCE so its on-disk cache is filled; OUTSIDE the GPU
#                                                    lock, only while the lock is free (LOCK_FREE; a busy lock aborts), nothing of ours is launched and nothing is timed
#   g1250_node_run.sh run   <family> [<case>] [..]   one GPU run under $GPU_LOCK / $GPU_LOCK_FILE: timeout -s KILL 90 ... g1250_run.py <family> --case <case> --time [..]
#   g1250_node_run.sh clean                          remove the staged container directory
#
# Environment: SRC (repo checkout on the node), AMDC (compiler binary), CTR (container with ROCm + torch + the vendor library), GPU (index, default 0),
# STAGE (container directory, default /tmp/g1250-run), GPU_LOCK (optional lock wrapper command) or GPU_LOCK_FILE (optional flock path),
# G1250_FLY=1 enables the FlyDSL baselines of the indexer / mHC families, AITER_OP_TESTS = the vendor library's op_tests directory (its test
# modules provide the KV-cache packing helpers of the FlyDSL MQA baselines).
set -euo pipefail
CMD=${1:-}; shift || true
AMDC=${AMDC:-${CARGO_TARGET_DIR:-target}/release/amdc}
STAGE=${STAGE:-/tmp/g1250-run}
GPU=${GPU:-0}
run_locked() {
  if [ -n "${GPU_LOCK:-}" ]; then "$GPU_LOCK" "$@"
  elif [ -n "${GPU_LOCK_FILE:-}" ]; then flock -x "$GPU_LOCK_FILE" "$@"
  else "$@"; fi
}
: "${CTR:?set CTR to the container name}"
case "$CMD" in
  emit)
    D=$1; shift; mkdir -p "$D"
    for k in "$@"; do rm -f "$D/$k".s "$D/$k".co "$D/$k".json "$D/$k".log; done
    printf '%s\n' "$@" | xargs -P 8 -I{} sh -c "$AMDC emit {} --target gfx1250 --backend own --out $D/{}.s --co $D/{}.co --info $D/{}.json >$D/{}.log 2>&1 || { echo EMIT_FAIL {}; tail -5 $D/{}.log; rm -f $D/{}.s $D/{}.co $D/{}.json; exit 255; }" || exit 1
    ;;
  stage)
    D=$1
    ls "$D"/*.co >/dev/null 2>&1 || { echo "STAGE_FAIL: no .co files in $D" >&2; exit 1; }
    docker exec "$CTR" rm -rf "$STAGE/co"
    docker exec "$CTR" mkdir -p "$STAGE/co"
    docker cp "$SRC/tools/mi450/." "$CTR:$STAGE/" >/dev/null
    for h in "$SRC"/tests/gpu/g1250_*.h; do docker cp "$h" "$CTR:$STAGE/" >/dev/null; done
    (cd "$D" && tar cf - *.co *.json) | docker exec -i "$CTR" tar xf - -C "$STAGE/co"
    docker exec "$CTR" bash -lc "cd $STAGE && g++ -std=c++17 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I$STAGE g1250_pylaunch.cpp -L/opt/rocm/lib -lamdhip64 -o libg1250_pylaunch.so && echo LIB_OK"
    ;;
  warm)
    F=$1; C=${2:-all}; shift 2 || shift $#
    if [ -n "${GPU_LOCK_FILE:-}" ]; then
      ino=$(stat -c %i "$GPU_LOCK_FILE" 2>/dev/null || echo none)
      if [ "$ino" != none ] && grep -q ":$ino " /proc/locks; then echo "LOCK_BUSY: the GPU lock is held; not warming (retry when it is free)"; exit 3; fi
    fi
    docker exec -e HIP_VISIBLE_DEVICES=$GPU -e G1250_FLY=1 -e AITER_OP_TESTS="${AITER_OP_TESTS:-}" "$CTR" bash -lc "cd $STAGE && timeout -s KILL 1500 python3 g1250_run.py $STAGE $F --case $C --warm-jit $*"
    ;;
  run)
    F=$1; C=${2:-all}; shift 2 || shift $#
    run_locked timeout -s KILL 90 docker exec -e HIP_VISIBLE_DEVICES=$GPU -e G1250_FLY=${G1250_FLY:-0} -e AITER_OP_TESTS="${AITER_OP_TESTS:-}" -e G1250_QR="${G1250_QR:-}" -e G1250_ROT_R="${G1250_ROT_R:-}" -e G1250_KBF16="${G1250_KBF16:-1}" -e G1250_MQA_CHUNK="${G1250_MQA_CHUNK:-}" -e G1250_ZERO="${G1250_ZERO:-kernel}" -e G1250_VENDOR_ERR="${G1250_VENDOR_ERR:-}" -e G1250_NOZERO="${G1250_NOZERO:-}" -e G1250_NOREDUCE="${G1250_NOREDUCE:-}" -e G1250_SUFS="${G1250_SUFS:-}" -e G1250_MS="${G1250_MS:-}" -e G1250_N="${G1250_N:-}" -e G1250_DUAL="${G1250_DUAL:-}" -e G1250_KV="${G1250_KV:-}" -e G1250_MX="${G1250_MX:-}" -e G1250_PS="${G1250_PS:-}" -e G1250_ADD="${G1250_ADD:-}" "$CTR" bash -lc "cd $STAGE && timeout -s KILL 80 python3 g1250_run.py $STAGE $F --case $C --time $*"
    ;;
  clean)
    docker exec "$CTR" rm -rf "$STAGE"
    ;;
  *) echo "usage: $0 emit|stage|warm|run|clean ..." >&2; exit 2;;
esac
