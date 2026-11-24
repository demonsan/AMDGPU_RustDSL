# SQ_INST_CYCLES_VALU_WMMA / WAIT counters of the production window kernel with the WMMA orders 0 (A reused 7 of 8), 1 (2 x 2 blocks: alternating A / B reuse like the vendor) and 2, at 8192^3 (PME armed required: pmc_run.sh checks it).
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang; O=$W/pmcwo; rm -rf $O; mkdir -p $O
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" | head -3
P=exp_gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1_static_spread_split_mode2_msbg
for s in "" _ord1 _ord2; do k=$P$s; n=k${s:-_ord0}
  $A emit $k --target gfx1250 --backend=own --out $O/$n.s >/dev/null 2>&1 && $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$n.co $O/$n.s 2>/dev/null || { echo "EMIT-FAIL $n"; exit 4; }
done
H="/opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
mxbuild $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host 2>/dev/null || { echo HOST-BUILD-FAIL; exit 6; }
GPU=${PMC_GPU:-0}
for s in "" _ord1 _ord2; do k=$P$s; n=k${s:-_ord0}
  for set in "SQ_INST_CYCLES_VALU_WMMA SQ_INSTS_VEC32_VALU_WMMA SQ_WAIT_INST_ANY SQ_WAIT_ANY"; do
    PASS_TIMEOUT=120 bash tools/mi450/pmc_run.sh wo$n $GPU "$set" env CLUSTER=4,4 SCALE_SHUF=1 CHECK_ROWS=8 $O/own_host $O/$n.co $k 8192 8192 8192 3 256 256 128 > $O/last.txt 2>&1
    grep -qE '"bad":0' $O/last.txt || { echo "[$n] RUN-FAIL: $(grep -E 'bad|FAIL|HANG|rror|PME|pme' $O/last.txt | head -3 | cut -c1-240)"; continue; }
    L=$(ls -d /data/user/amdrustdsl/pmc/wo$n/pass_* | tail -1)
    python3 tools/mi450/pmc_sum.py $L gemm_g1250 | sed "s/^/[$n] /" | cut -c1-500
  done
done
echo DONE
