# pmc_guard.sh: the short-run limits of PMC passes (rocprofv3 counter passes, rocprof-compute profiles), for ANY kernel.
# The user's diagnosis (2026-11-24): high-power kernels can currently trigger system-instability hangs, especially with PMC enabled - so a
# PMC pass is allowed only as a SHORT run, like energy_ab's sustained runs (docs/mi450-nodes.md section 7):
#   * a hard wall-clock cap per pass (the caller caps its timeout at PMC_PASS_MAX_S = 30 s; the application must be a short run - a few
#     dispatches / a few launches, not a sustained loop);
#   * a cool-down of at least 10 s between passes (this script sleeps until 10 s have passed since the previous pass ended);
#   * a small total GPU-busy time: at most 60 s of pass wall time in any 15-minute window (a ledger next to the passes);
#   * stop after any anomaly: a pass that ended with a non-zero status (a kill, a hang, an error) leaves a marker that refuses every later
#     pass until a person has looked and removed it.
#   pmc_guard.sh check <root>                  before a pass: exit 0 = go (after the cool-down), 3 = refused
#   pmc_guard.sh done <root> <seconds> <rc>    after a pass: ledger entry; a non-zero rc writes the anomaly marker
set -u
MODE=$1; ROOT=$2
mkdir -p "$ROOT"
LEDGER="$ROOT/.pmc_ledger"; ANOM="$ROOT/.pmc_anomaly"
COOL=10; BUDGET=60; WINDOW=900
now=$(date +%s)
case "$MODE" in
  check)
    # a node configured `nopmc` (local node configuration -> MX_NOPMC=1 from mi450-exec.ps1): no counter pass / profile at all
    if [ "${MX_NOPMC:-0}" = 1 ] && [ "${PMC_KIND:-counters}" != trace ]; then
      echo "REFUSED - PMC is not allowed on this node (node configuration: nopmc)"
      exit 3
    fi
    if [ -f "$ANOM" ]; then
      echo "REFUSED - an earlier PMC pass ended abnormally ($(head -1 "$ANOM")): stop after any anomaly; a person checks the node and removes $ANOM"
      exit 3
    fi
    used=$(awk -v n=$now -v w=$WINDOW '$1 >= n - w {s += $2} END {printf "%d", s}' "$LEDGER" 2>/dev/null || echo 0)
    if [ "${used:-0}" -ge $BUDGET ]; then
      echo "REFUSED - PMC passes used ${used} s of GPU time in the last $((WINDOW / 60)) min (the limit is $BUDGET s): wait, and keep passes short"
      exit 3
    fi
    last=$(tail -1 "$LEDGER" 2>/dev/null | awk '{print $1 + $2}')
    if [ -n "$last" ] && [ $((now - last)) -lt $COOL ]; then
      w=$((COOL - (now - last))); echo "pmc_guard: cool-down ${w} s"; sleep $w
    fi
    exit 0 ;;
  done)
    secs=${3:-0}; rc=${4:-0}
    echo "$((now - secs)) $secs $rc" >> "$LEDGER"
    if [ "$rc" != 0 ]; then
      echo "$(date '+%F %T') pass ended with status $rc after ${secs} s" > "$ANOM"
      echo "pmc_guard: ANOMALY (status $rc): later PMC passes are refused until $ANOM is removed - stop and report"
    fi
    exit 0 ;;
  *) echo "usage: pmc_guard.sh check|done <root> [seconds rc]"; exit 2 ;;
esac
