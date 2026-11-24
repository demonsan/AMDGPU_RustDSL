# payload wrapper: energy_ab.sh with the s_wait_alu-stripped accounting config
export ENERGY_AB_CONF=tools/mi450/energy_ab_noalu.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
