# place_tune of the pre-tiled-A kernel, loop head 1
export CLUSTER=4,4 SCALE_SHUF=1 OUT_BF16=1 BPRESHUF=4 SKIP_NONE=1
export K=gemm_g1250_tdm_stage_f4_256x256_ks2_s4_epit_roles_c4x4_lock_bf16_cw128_persist_static_vloop_pre3_vchunk_vfour_mode2_msbg_sshuf_row1_vrow1_vsch HEAD=1
export ARGS="16384 16384 8192 10 256 256 128" RANGE=4096 STEP=256 TOP=3 ROUNDS=3
exec bash "$SRC/tools/mi450/place_tune.sh"
