# regression + A/B of the promoted persistent-cluster kernel (PCC = ..._c4x4_lock_persist_carry) against the default (D) and the multicast kernel (M), with the clock of the stamped runs:
# paired alternating, 2 reps; PERSIST defaults to 256 (the host). Shapes: outputs divisible by 4 x 4 tiles, K a multiple of 1024 and >= 2048.
set -u
type mxbuild >/dev/null 2>&1 || mxbuild() { "$@"; }   # (mi450-exec defines it: HIP hosts are built inside the docker image on node3)
cd "$SRC"
O="$W/f4pcc"; rm -rf "$O"; mkdir -p "$O"
cargo build --release --bin amdc -j 64 2>&1 | grep -E "^error" | head -3
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
mxbuild /opt/rocm/bin/amdclang++ -x hip -O2 --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -I tests/gpu tests/gpu/g1250_f4own_host.cpp -o $O/own_host -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib || exit 6
echo "GPU: ${IDLE_GPU:-none}"
export PROBE_WATCHDOG_S=25 CHECK_ROWS=${CHECK_ROWS:-64}
B=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles
KS="${B}_c4x4_lock_persist_carry exp_${B}_c4x4_lock_persist_carry_dst"
for k in $KS; do
  $A emit $k --target gfx1250 --backend=own --out $O/$k.s > $O/$k.log 2>&1 || { echo "[$k] EMIT-FAIL"; tail -3 $O/$k.log | cut -c1-300; continue; }
  $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $O/$k.co $O/$k.s 2>/dev/null
done
run() { k=$1; sh=$2; unset CLUSTER EXPECT_CLUSTER PERSIST OUT_BF16 BPRESHUF; case $k in *_dst) export OUT_BF16=1 BPRESHUF=2;; *_bf16) export OUT_BF16=1 BPRESHUF=1;; esac
  case $k in *c4x4*) export CLUSTER=4,4;; esac
  [ -f $O/$k.co ] || return
  out=$(gpurun $O/own_host $O/$k.co $k $sh 256 256 128 2>&1 | grep -E '^\{"host"|HANG|REFUSED|FAIL|must' | head -1)
  echo "$k $sh: $(echo "$out" | sed -E 's/.*"bad":([0-9]+),"maxrel":([0-9.e+-]+),"us":([0-9.]+),"tflops":([0-9.]+).*/bad=\1 us=\3 tflops=\4/')"; }
for sh in ${SHAPES:-"2048 2048 2048 3" "4096 4096 4096 10" "8192 8192 8192 5"}; do
  echo "--- $sh"
  for r in 1 2; do for k in $KS; do run $k "$sh"; done; done
done
echo DONE