# Placement study on kernel-opt's stamped diag kernels: AMDC_LOOP_PAD=1:P (bytes of s_nop before the role-B loop head; head 0 = role A).
# One cluster checked first per variant; then 4096^3 with stamps, interleaved, ROUNDS rounds; prints the stamp fields and the role-B
# loop-head address.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/place; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
export PROBE_WATCHDOG_S=60 CLUSTER=4,4 OUT_BF16=1 BPRESHUF=1 STAMPS=1 CHECK_ROWS=16
P=exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw128_
VARS=${VARS:-"diag:0 diagsel_svepi_stamps:0"}
for v in $VARS; do
  k=${v%%:*}; pb=${v#*:}; K=$P${k}; case $K in *_stamps) ;; *) K=${K}_stamps;; esac; n="${k}_b$pb"
  AMDC_LOOP_PAD="1:$pb" $A emit $K --target gfx1250 --backend=own --out $O/$n.s >/dev/null 2>$O/err || { echo "$n emit failed: $(tail -1 $O/err)"; exit 4; }
  $A hang-scan $O/$n.s >/dev/null 2>&1 || { echo "$n: hang-scan findings"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$n.co $O/$n.s || exit 5
  r1=$(gpurun $O/own_host $O/$n.co $K 1024 1024 2048 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG|REFUSED.*' | head -1)
  [ "$r1" = '"bad":0' ] || { echo "STOP $n one cluster: $r1"; exit 3; }
  hb=$(/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1250 $O/$n.co | python3 -c '
import re, sys
ins = []
for l in sys.stdin:
    m = re.search(r"//\s*([0-9A-Fa-f]{12}):\s*([0-9A-Fa-f]{8})", l)
    if m: ins.append((int(m.group(1), 16), int(m.group(2), 16), l.strip()))
heads = sorted({a + 4 + 4 * ((w & 0xffff) - (0x10000 if w & 0x8000 else 0)) for a, w, l in ins if re.match(r"s_c?branch", l) and ((w & 0xffff) & 0x8000)})
print(" ".join(f"{h:#x}(m4k={h%4096},m64={h%64})" for h in heads))')
  echo "$n heads: $hb"
done
for rr in $(seq 1 ${ROUNDS:-3}); do for v in $VARS; do
  k=${v%%:*}; pb=${v#*:}; K=$P${k}; case $K in *_stamps) ;; *) K=${K}_stamps;; esac; n="${k}_b$pb"
  out=$(gpurun $O/own_host $O/$n.co $K 4096 4096 4096 5 256 256 128 2>&1)
  echo "T$rr $n $(echo "$out" | grep -oE '"bad":[0-9]+|"us":[0-9.]+' | tr '\n' ' ') $(echo "$out" | grep -ioE '"(loop|prologue|epilogue|stamps?)[a-z_]*":[^,}]+' | tr '\n' ' ' | cut -c1-200)"
done; done
