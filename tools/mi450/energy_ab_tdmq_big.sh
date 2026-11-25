# payload wrapper: energy_ab.sh with the tdmq config (big)
export ENERGY_AB_CONF=tools/mi450/energy_ab_tdmq_big.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
