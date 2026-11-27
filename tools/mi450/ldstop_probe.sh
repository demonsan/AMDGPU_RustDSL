# LDS-top probe ladder (tests/gpu/g1250_ldstop_host.cpp, probe_g1250_ldstop_c0..c3): does a tensor operation touching the top of the
# 320 KiB LDS work? ONE workgroup per launch, a 10 s watchdog, the variants strictly in order, STOP at the first non-zero rc:
#   c0 load, region ending 4 KiB below 327,680 | c1 load, 1 KiB below | c2 load, ending at 327,680 | c3 STORE from a region ending at 327,680
# (the `_vchunkd` epilogue pattern: tile = tensor = 256 x 16 bytes). Each variant: 1 launch, then 20 launches. Data checked bit-exactly.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the node's docker image)
cd "$SRC"; O=$W/ldstop; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_ldstop_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 6
for v in 0 1 2 3; do
  K=probe_g1250_ldstop_c$v
  $A emit $K --target gfx1250 --backend=own --out $O/c$v.s >/dev/null 2>$O/err$v || { echo "EMIT-FAIL $K: $(tail -2 $O/err$v)"; exit 4; }
  $A hang-scan $O/c$v.s >/dev/null 2>&1 || { echo "hang-scan findings $K"; exit 4; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/c$v.co $O/c$v.s || exit 5
done
export PROBE_WATCHDOG_S=10
for v in 0 1 2 3; do
  for n in 1 20; do
    r=$(gpurun $O/host $O/c$v.co probe_g1250_ldstop_c$v $n 2>&1 | tail -3); rc=$?
    echo "c$v launches=$n: $r"
    echo "$r" | grep -q '"ok":true' || { echo "STOP at c$v (launches=$n)"; exit 3; }
    sleep 10
  done
done
echo LDSTOP-PROBE-OK
