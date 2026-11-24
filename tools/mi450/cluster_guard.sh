# cluster_guard.sh <app> [args...]: exit 3 (with a REFUSED line) when the run launches a CLUSTER kernel - a code object among the arguments
# whose metadata has `.cluster_workgroups` > 1 (or an assembly text with it), or CLUSTER=<x>,<y> in the environment with x * y > 1 - unless
# PMC_ALLOW_CLUSTER=1. Counter passes (rocprofv3 --pmc, rocprof-compute profile) on cluster / multicast kernels are suspended after the
# node2 incident of 2026-11-24 (a counter pass hung the device and the node was lost; docs/gfx1250-hang-rules.md). Kernel traces stay allowed.
[ "${PMC_ALLOW_CLUSTER:-0}" = 1 ] && exit 0
why=""
if [ -n "${CLUSTER:-}" ]; then
  cx=${CLUSTER%%,*}; cy=${CLUSTER#*,}; [ "$cx" = "$CLUSTER" ] && cy=1
  case "$cx$cy" in *[!0-9]*) why="CLUSTER=$CLUSTER";; *) [ $((cx * cy)) -gt 1 ] && why="CLUSTER=$CLUSTER";; esac
fi
for a in "$@"; do
  [ -n "$why" ] && break
  # the vendor persistent cluster GEMM (aiter `*_4x4_ps`: its cluster launch is set by its host, not by metadata)
  case "$a" in *4x4_ps*) why="$a: the vendor persistent cluster kernel"; break ;; esac
  [ -f "$a" ] || continue
  case "$a" in
    *.s) n=$(sed -nE 's/^[[:space:]]*\.cluster_workgroups:[[:space:]]*([0-9]+).*/\1/p' "$a" | awk 'BEGIN{m=0} {if ($1+0 > m) m = $1+0} END{print m}'); [ -n "$n" ] && [ "$n" -gt 1 ] && why="$a: .cluster_workgroups $n" ;;
    *.co|*.hsaco|*.o)
      n=$(python3 - "$a" <<'PY'
import sys
d = open(sys.argv[1], 'rb').read()
best = 0
k = b'.cluster_workgroups'
i = d.find(k)
while i >= 0:
    j = i + len(k)
    b = d[j] if j < len(d) else 0
    v = b if b < 0x80 else (d[j + 1] if b == 0xcc else (int.from_bytes(d[j + 1:j + 3], 'big') if b == 0xcd else (int.from_bytes(d[j + 1:j + 5], 'big') if b == 0xce else 0)))
    best = max(best, v)
    i = d.find(k, i + 1)
print(best)
PY
); [ -n "$n" ] && [ "$n" -gt 1 ] && why="$a: .cluster_workgroups $n" ;;
  esac
done
if [ -n "$why" ]; then
  echo "REFUSED - a counter pass on a cluster kernel ($why): suspended since the node2 incident of 2026-11-24 (docs/gfx1250-hang-rules.md); kernel traces only, or PMC_ALLOW_CLUSTER=1 for an approved isolation run"
  exit 3
fi
exit 0