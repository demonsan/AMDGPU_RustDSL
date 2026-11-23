# place_tune.sh over the shipped gfx1250 kernels (coarse: STEP 256 over 4 KB, the best 2 re-timed twice against the base). One line per
# kernel at the end: the best placement vs the base. Host environment per kernel family.
set -u
cd "$SRC"
P=gemm_g1250_tdm_stage_f4_
LIST=${LIST:-"
${P}256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_sshuf_row1|2|CLUSTER=4,4 SCALE_SHUF=1|8192 8192 8192 10 256 256 128
${P}256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry_bf16_cw128_diag_sshuf_row1|2|CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1|8192 8192 8192 10 256 256 128
${P}256x256_ks4_s2_epit_roles_c4x4_lock_persist_carry|2|CLUSTER=4,4|8192 8192 8192 10 256 256 128
${P}256x256_ks4_s2_epit_roles_c4x4_lock_sshuf_row1|1|CLUSTER=4,4 SCALE_SHUF=1|4096 4096 4096 10 256 256 128
${P}256x256_ks4_s2_epit_roles_c4x4_lock_bf16_cw64_sshuf_row1|1|CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=1|4096 4096 2048 10 256 256 128
${P}256x128_ks4_s2_epit_roles_c4x4_lock_sshuf_row1|1|CLUSTER=4,4 SCALE_SHUF=1|4096 2048 4096 10 256 128 128
${P}256x256_ks4_s2_epit_roles|1||3072 3072 2048 10 256 256 128
${P}128x128_ks4_s2_epit_roles|1||2048 2048 2048 10 128 128 128
${P}64x64_ks4_s2_epit_roles_bf16_e7|1|OUT_BF16=1|64 8192 2048 20 64 64 128
${P}64x32_ks4_s4_epit_roles_lazy_bf16_e7|1|OUT_BF16=1|64 8192 4096 20 64 32 128
mla_g1250_qh16_ws|0||128 8192
mla_g1250_qh16_ws2|0||128 8192
mla_g1250_qh16_ws4|0||128 8192
"}
: > $W/place_all.txt
echo "$LIST" | while IFS='|' read k h envs args; do
  [ -z "$k" ] && continue
  echo "######## $k head $h"
  out=$(env -u CLUSTER -u SCALE_SHUF -u OUT_BF16 -u BPRESHUF $envs K=$k HEAD=$h ARGS="$args" STEP=${STEP:-256} TOP=2 ROUNDS=2 bash tools/mi450/place_tune.sh 2>&1 | grep -vE "CCC_OVERRIDE|Adding argument|clang: warning")
  echo "$out" | tail -22
  echo "$k: $(echo "$out" | grep -E '^p[0-9]+: median|STOP|failed' | head -1)" >> $W/place_all.txt
done
echo "======== summary"
cat $W/place_all.txt
