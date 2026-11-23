# Loop placement sweep: AMDC_LOOP_PAD=1:PA,2:PB (bytes of s_nop 0 before the role-A / role-B K-loop heads; head 0 is the tile loop).
# Per variant: one cluster (bad = 0) first, then 8192^3 timing, two rounds interleaved with the unpadded base. Prints the loop-head
# addresses (llvm-objdump) mod 64 / 128 / 4096 and the bodies' 4 KB-page straddles.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/lpad; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang; OD=/opt/rocm/llvm/bin/llvm-objdump
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | grep error | head -3
K=${K:-gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1}
STEPS=${STEPS:-"4 8 12 16 32 48 64 96 128 192 256"}
VARS="0:0"; for p in $STEPS; do VARS="$VARS $p:0"; done; for p in $STEPS; do VARS="$VARS 0:$p"; done
export PROBE_WATCHDOG_S=60 CLUSTER=4,4 SCALE_SHUF=1 CHECK_ROWS=16
case $K in *bf16*) export OUT_BF16=1 BPRESHUF=1;; *) unset OUT_BF16 BPRESHUF;; esac
heads() {   # the back-edge targets with the body length (bytes) of the largest loop at each
  $OD -d --mcpu=gfx1250 $1 2>/dev/null | python3 -c '
import re, sys
ins = []
for l in sys.stdin:
    m = re.search(r"//\s*([0-9A-Fa-f]{12}):", l)
    if m: ins.append((int(m.group(1), 16), l.strip()))
back = {}
for a, l in ins:
    m = re.match(r"(s_cbranch_\w+|s_branch)\s+(\S+)", l)
    if not m: continue
    m2 = re.search(r"<\S*\+0x([0-9a-f]+)>", l)
    t = None
    if m2: t = ins[0][0] + int(m2.group(1), 16)
    if t is not None and t < a: back[t] = max(back.get(t, 0), a + 4 - t)
print(" ".join(f"{t:#x}[m64={t%64},m128={t%128},m4k={t%4096},len={n},pages={(t+n-1)//4096-t//4096+1}]" for t, n in sorted(back.items()) if n > 1000))
'
}
for v in $VARS; do
  pa=${v%%:*}; pb=${v#*:}; n="a${pa}_b${pb}"
  AMDC_LOOP_PAD="1:$pa,2:$pb" $A emit $K --target gfx1250 --backend=own --out $O/$n.s >/dev/null 2>$O/err || { echo "$n emit failed: $(tail -1 $O/err)"; exit 4; }
  $A hang-scan $O/$n.s >/dev/null 2>&1 || { echo "$n: hang-scan findings"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$n.co $O/$n.s || exit 5
  r1=$(gpurun $O/own_host $O/$n.co $K 1024 1024 2048 3 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|HANG|REFUSED.*' | head -1)
  [ "$r1" = '"bad":0' ] || { echo "STOP $n one cluster: $r1"; exit 3; }
  echo "$n heads: $(heads $O/$n.co)"
done
for rr in 1 2; do for v in $VARS; do
  pa=${v%%:*}; pb=${v#*:}; n="a${pa}_b${pb}"
  echo "T$rr $n $(gpurun $O/own_host $O/$n.co $K 8192 8192 8192 10 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|"us":[0-9.]+' | tr '\n' ' ')"
  echo "T$rr base $(gpurun $O/own_host $O/a0_b0.co $K 8192 8192 8192 10 256 256 128 2>&1 | grep -oE '"bad":[0-9]+|"us":[0-9.]+' | tr '\n' ' ')"
done; done
