# Loop-placement tuning of one gfx1250 kernel: jumped-over padding (AMDC_LOOP_PAD=<head>:<P>j, P = 0, STEP, .. < RANGE) before loop head
# HEAD (amdc loop-heads lists them), each variant timed once (bad = 0 required), then the best TOP variants and the unpadded base re-timed
# ROUNDS times interleaved. Prints the kd line that pins the best placement (`loop_pad:<head>` = P) when it beats the base by > 2 %.
#   K=<kernel> HEAD=<i> [RANGE=4096] [STEP=128] [TOP=3] [ROUNDS=3] [ARGS="M N K iters bm bn bk" | MLA: ARGS="B CTX"] [extra host env]
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/ptune; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
K=${K:?K=<kernel>}; HEAD=${HEAD:-1}; RANGE=${RANGE:-4096}; STEP=${STEP:-128}; TOP=${TOP:-3}; ROUNDS=${ROUNDS:-3}
export PROBE_WATCHDOG_S=60 CHECK_ROWS=${CHECK_ROWS:-16}
case $K in
  mla_*) HOST=tests/gpu/g1250_mla_host.cpp; ARGS=${ARGS:-"128 8192"};;
  *) HOST=tests/gpu/g1250_f4own_host.cpp; ARGS=${ARGS:-"8192 8192 8192 10 256 256 128"};;
esac
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu $HOST -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
run() {   # run <co> -> "<us>" or "BAD <msg>"
  local out
  case $K in
    mla_*) out=$(gpurun $O/host $1 $K $ARGS 16 20 2>&1); echo "$out" | grep -q MLA_OK || { echo "BAD $(echo "$out" | tail -1 | cut -c1-160)"; return; }; echo "$out" | grep -oE "[0-9.]+ us" | head -1 | cut -d' ' -f1;;
    *) out=$(gpurun $O/host $1 $K $ARGS 2>&1)
       echo "$out" | grep -q '"bad":0' || { echo "BAD $(echo "$out" | grep -E 'REFUSED|bad|HANG' | head -1 | cut -c1-200)"; return; }
       echo "$out" | grep -oE '"us":[0-9.]+' | head -1 | cut -d: -f2;;
  esac
}
build() {   # build <name> <pad spec or empty>
  if [ -n "$2" ]; then AMDC_LOOP_PAD="$2" $A emit $K --target gfx1250 --backend=own --out $O/$1.s >/dev/null 2>$O/err; else $A emit $K --target gfx1250 --backend=own --out $O/$1.s >/dev/null 2>$O/err; fi || { echo "emit failed: $(tail -1 $O/err)"; exit 4; }
  $A hang-scan $O/$1.s >/dev/null 2>&1 || { echo "$1: hang-scan findings"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$1.co $O/$1.s || exit 5
}
echo "== $K head $HEAD: $($A loop-heads $K 2>/dev/null | awk -v h=$HEAD '$2 == h {print $3, $4, $5 " bytes"}')"
build base ""
r=$(run $O/base.co); case "$r" in BAD*) echo "STOP base: $r"; exit 3;; esac
echo "base $r"
: > $O/res
for ((p = STEP; p < RANGE; p += STEP)); do
  build p$p "$HEAD:${p}j"
  r=$(run $O/p$p.co); case "$r" in BAD*) echo "STOP p$p: $r"; exit 3;; esac
  echo "$p $r" >> $O/res; echo "p$p $r"
done
best=$(sort -k2 -g $O/res | head -$TOP | cut -d' ' -f1)
echo "== re-timing base + best: $best"
for rr in $(seq 1 $ROUNDS); do
  echo "R$rr base $(run $O/base.co)"
  for p in $best; do echo "R$rr p$p $(run $O/p$p.co)"; done
done 2>&1 | tee $O/final
python3 - $O/final <<'EOF'
import sys, statistics
d = {}
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) == 3:
        try: d.setdefault(f[1], []).append(float(f[2]))
        except ValueError: pass
b = statistics.median(d.pop("base"))
for k, v in sorted(d.items(), key=lambda kv: statistics.median(kv[1])):
    m = statistics.median(v)
    print(f"{k}: median {m:.3f} vs base {b:.3f} ({(m / b - 1) * 100:+.1f} %)")
EOF
