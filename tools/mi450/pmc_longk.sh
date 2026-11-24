# L2 / memory traffic per dispatch (pmc_run.sh) of the production bf16 PCC-S window kernel vs the vendor f4gemm at 8192^3 and 16384^2 x 8192 (the long-K / large-N gap):
# GL2C hit / miss / sectors, EA read requests by size, requests, waves and busy cycles; three short passes per run (GL2C takes at most four counters per pass).
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang; O=$W/pmclongk; rm -rf $O; mkdir -p $O
cargo build -q --release -j 64 --bin amdc 2>&1 | grep -E "^error" | head -3
K=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1_static_spread_split_mode2_msbg
KO=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1
for k in $K $KO; do
  $A emit $k --target gfx1250 --backend=own --out $O/$k.s >/dev/null 2>&1 && $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.co $O/$k.s 2>/dev/null || { echo "EMIT-FAIL $k"; exit 4; }
done
H="/opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib"
mxbuild $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host 2>/dev/null && mxbuild $H tests/gpu/g1250_f4gemm_host.cpp -o $O/vendor_host 2>/dev/null || { echo HOST-BUILD-FAIL; exit 6; }
VCO=$BASE/vendor/gfx1250/f4gemm/f4gemm_bf16_mxfp4_BpreShuffle_256x256_4x4_ps.co; VK=$(grep -a -o '_ZN[0-9A-Za-z_]*E' $VCO | head -1)
P1="GL2C_READ_SECTORS GL2C_WRITE_SECTORS GL2C_HIT GL2C_MISS"
P2="GL2C_EA_RDREQ GL2C_EA_RDREQ_32B GL2C_EA_RDREQ_64B GL2C_EA_WRREQ"
P3="GL2C_REQ SQ_WAVES GRBM_GUI_ACTIVE SQ_BUSY_CYCLES"
GPU=${PMC_GPU:-0}
pass() { tag=$1; filt=$2; shift 2
  for set in "$P1" "$P2" "$P3"; do
    PASS_TIMEOUT=120 bash tools/mi450/pmc_run.sh $tag $GPU "$set" "$@" > $O/last.txt 2>&1
    grep -qE '"bad":0' $O/last.txt || { echo "[$tag] RUN-FAIL: $(grep -E 'bad|FAIL|HANG|rror' $O/last.txt | head -2 | cut -c1-200)"; return; }
    L=$(ls -d /data/user/amdrustdsl/pmc/$tag/pass_* | tail -1)
    python3 tools/mi450/pmc_sum.py $L "$filt" | sed "s/^/[$tag] /" | cut -c1-700
  done; }
export CLUSTER=4,4 SCALE_SHUF=1
for sh in "8192 8192 8192" "16384 16384 8192"; do
  set -- $sh; t=$1
  pass ours_$t bf16_cw128 env CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=8 $O/own_host $O/$K.co $K $sh 3 256 256 128
  pass vendor_$t f4gemm env -u CLUSTER -u SCALE_SHUF $O/vendor_host $VCO $VK $sh 1 3 20000
done
echo DONE
