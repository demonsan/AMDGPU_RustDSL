set -u
cd "$SRC"
O="$W/rcbin"; mkdir -p $O/en
A="$CARGO_TARGET_DIR/release/amdc"; CL=/opt/rocm/llvm/bin/clang
cargo build --release --bin amdc -j 32 > $W/build.log 2>&1
H="-x hip -O2 -w --offload-arch=gfx1250 --rocm-path=/opt/rocm -std=c++17 -Itests/gpu -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib -pthread"
mxbuild /opt/rocm/bin/amdclang++ $H tests/gpu/g1250_f4own_host.cpp -o $O/own_host_d || { echo HOST-BUILD-FAIL; exit 6; }
echo "host built"
[ -n "${IDLE_GPU:-}" ] || { echo NO-IDLE-GPU; exit 7; }
PCC=gemm_g1250_tdm_stage_f4_256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry
KF=${PCC}_sshuf_row1_static_spread_split_mode2_msbg
KB=${PCC}_bf16_cw128_pad272_sshuf_row1_static_spread_split_mode2_msbg_sp3_wo2_sega
for k in $KF $KB; do $A emit $k --target gfx1250 --backend=own --out $O/en/$(echo $k | md5sum | cut -c1-6).s > /dev/null 2>&1 || exit 4; done
ass() { $CL -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -mcode-object-version=6 -o $2 $O/en/$(echo $1 | md5sum | cut -c1-6).s 2>/dev/null; }
ass $KF $O/en/kf.co; ass $KB $O/en/kb.co
echo "--- smoke 1: f32 kernel with OUT_BF16=1 (expect LAUNCH-REFUSED, exit 2):"
gpurun timeout 60 env PROBE_WATCHDOG_S=20 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=0 CHECK_ROWS=4 $O/own_host_d $O/en/kf.co $KF 1024 1024 2048 1 256 256 128 2>&1 | grep -E 'REFUSED|WARNING|"ok"' | head -3 | cut -c1-240; echo "rc=${PIPESTATUS[0]}"
echo "--- smoke 2: bf16 kernel with OUT_BF16 unset (expect LAUNCH-REFUSED, exit 2):"
gpurun timeout 60 env PROBE_WATCHDOG_S=20 CLUSTER=4,4 SCALE_SHUF=1 BPRESHUF=1 CHECK_ROWS=4 $O/own_host_d $O/en/kb.co $KB 1024 1024 2048 1 256 256 128 2>&1 | grep -E 'REFUSED|WARNING|"ok"' | head -3 | cut -c1-240; echo "rc=${PIPESTATUS[0]}"
echo "--- control: f32 kernel with OUT_BF16 unset (expect ok):"
gpurun timeout 60 env PROBE_WATCHDOG_S=20 CLUSTER=4,4 SCALE_SHUF=1 BPRESHUF=0 CHECK_ROWS=4 $O/own_host_d $O/en/kf.co $KF 1024 1024 2048 1 256 256 128 2>&1 | grep -E 'REFUSED|WARNING|"ok"' | head -3 | cut -c1-240
echo "--- control: bf16 kernel with OUT_BF16=1 (expect ok):"
gpurun timeout 60 env PROBE_WATCHDOG_S=20 CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1 CHECK_ROWS=4 $O/own_host_d $O/en/kb.co $KB 1024 1024 2048 1 256 256 128 2>&1 | grep -E 'REFUSED|WARNING|"ok"' | head -3 | cut -c1-240