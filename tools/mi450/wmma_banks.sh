# Does the VGPR window (256-register window selected by `s_set_vgpr_msb`) of a scaled WMMA's operands matter, and what does a window
# switch cost? probe_g1250_wmma_loop's loop (32 scaled f4 WMMAs, 8 accumulators, 2 A x 4 B fragments): the windows are set only around
# the loop's WMMA run (the loop counter and the other VALU stay in window 0), the prologue copies v8..v223 of window 0 into windows
# 1..3 (same data everywhere), the epilogue reads the accumulators from the dst window. imm (decimal): src0 [1:0], src1 [3:2],
# src2 [5:4], dst [7:6]. Every variant declares 1024 VGPRs (same occupancy). `sw*`: the setting re-written before every WMMA.
# AMDC_WB_CHECK=1: one workgroup per variant with the result checksum only (variants with dst window == src2 window must agree).
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"; O=$W/wbanks; rm -rf $O; mkdir -p $O
[ -z "${IDLE_GPU:-}" ] && { echo NO-IDLE-GPU; exit 251; }
cargo build -q --release --bin amdc 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 tests/gpu/g1250_loop_host.cpp -o $O/host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 6
K=probe_g1250_wmma_loop
$A emit $K --target gfx1250 --backend=own --out $O/base.s >/dev/null 2>&1 || { echo EMIT-FAIL; exit 4; }
mk() {  # name imm(decimal) per_wmma
  awk -v imm="$2" -v per="$3" '
    BEGIN { dw = int(imm / 64) % 4 }
    /s_branch BB1$/ && !copied { for (k = 1; k < 4; k++) { print "    s_set_vgpr_msb " (k * 64); for (r = 8; r < 224; r++) print "    v_mov_b32_e32 v" r ", v" r } print "    s_set_vgpr_msb 0"; copied = 1 }
    /^BB1:/ { print; inloop = 1; run = 0; next }
    /^BB2:/ { print; print "    s_set_vgpr_msb " (dw * 4); xors = 0; inepi = 1; next }
    /^BB[0-9]+:/ { print; inloop = 0; next }
    inloop && /v_wmma/ { if (!run || per == 1) print "    s_set_vgpr_msb " imm; run = 1; print; next }
    inloop && run && /^    [sv]_/ { print "    s_set_vgpr_msb 0"; run = 0 }
    inepi && /v_xor_b32/ { print; xors++; if (xors == 8) { print "    s_set_vgpr_msb 0"; inepi = 0 } next }
    /\.amdhsa_next_free_vgpr/ { print "    .amdhsa_next_free_vgpr 1024"; next }
    /\.vgpr_count:/ { sub(/[0-9]+/, "1024") }
    { print }' $O/base.s > $O/$1.s
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$1.co $O/$1.s || { echo "ASM-FAIL $1"; exit 5; }
}
# (0,0,0,0) / ours (3,3,2,2) / vendor-like (3,2,0,0) / spread (1,2,3,3) / D != C window (0,1,2,3) / switch before every WMMA
mk b0000 0 0; mk b3322 175 0; mk b3200 11 0; mk b1233 249 0; mk b0123 228 0; mk sw3200 11 1; mk sw0000 0 1
if [ -n "${AMDC_WB_CHECK:-}" ]; then
  for v in b0000 b3322 b3200 b1233 b0000 b0123; do
    echo "$v: $(gpurun $O/host $O/$v.co $K 1 10 1 2>&1 | tail -1)"
  done
  exit 0
fi
r=$(gpurun $O/host $O/b0000.co $K 1 10 1 2>&1 | tail -1); echo "1 WG: $r"
echo "$r" | grep -q '"us"' || { echo STOP; exit 3; }
for rep in 1 2 3; do
  line=""
  for v in b0000 b3322 b3200 b1233 sw3200 sw0000; do
    line="$line $v=$(gpurun $O/host $O/$v.co $K 1024 2000 5 2>&1 | grep -oE '"us":[0-9.]+' | cut -d: -f2)"
  done
  echo "rep $rep:$line"
done
