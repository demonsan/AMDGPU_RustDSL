# cluster_guard.sh <app> [args...]: exit 3 (with a REFUSED line) when the run launches a CLUSTER kernel - a code object among the arguments
# whose metadata has `.cluster_workgroups` > 1 (or an assembly text with it), CLUSTER=<x>,<y> in the environment with x * y > 1, or the
# vendor ps cluster kernel. Counter passes (rocprofv3 --pmc, rocprof-compute profile) on cluster / multicast kernels are FORBIDDEN since the
# two node losses of 2026-11-24 (docs/gfx1250-hang-rules.md). Kernel traces stay allowed. There is NO environment override: only a flag file
# tools/mi450/.allow_cluster_pmc whose first line is TODAY's date (YYYY-MM-DD) and whose second line names the user who approved the run
# (`approved-by: <name>`), created by hand for one approved isolation run and deleted afterwards (never committed).
FLAG="$(dirname "$0")/.allow_cluster_pmc"
if [ -f "$FLAG" ] && [ "$(sed -n 1p "$FLAG" | tr -d '\r ')" = "$(date +%F)" ] && sed -n 2p "$FLAG" | grep -qE '^approved-by: *[A-Za-z]'; then
  echo "cluster_guard: an APPROVED counter pass ($(sed -n 2p "$FLAG" | tr -d '\r'), $(date +%F))"; exit 0
fi
# STANDING RULE (2026-11-24, the user's diagnosis: high-power kernels can trigger system-instability hangs, especially with PMC enabled):
# NO counter passes / profiles at all, on any node and any kernel, until further notice (the flag file above is the only exception)
echo "REFUSED - no PMC (counter passes / rocprof-compute profiles) on any node until further notice (2026-11-24: high-power kernels with PMC enabled can hang the system; docs/mi450-nodes.md section 7); kernel traces only"
exit 3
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
  echo "REFUSED - a counter pass on a cluster kernel ($why): forbidden since the node losses of 2026-11-24 (docs/gfx1250-hang-rules.md); kernel traces only (a user-approved run needs tools/mi450/.allow_cluster_pmc: today's date + approved-by)"
  exit 3
fi
exit 0