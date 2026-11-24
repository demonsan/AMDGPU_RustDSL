# payload wrapper: energy_ab.sh with the wo2-on-vloop config
export ENERGY_AB_CONF=tools/mi450/energy_ab_wo2.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
