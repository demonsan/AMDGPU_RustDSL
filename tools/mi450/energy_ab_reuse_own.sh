# payload wrapper: reuse hints on our kernels
export ENERGY_AB_CONF=tools/mi450/energy_ab_reuse_own.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
