# payload wrapper: energy_ab.sh with the tdmq config (mid)
export ENERGY_AB_CONF=tools/mi450/energy_ab_tdmq_mid.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
