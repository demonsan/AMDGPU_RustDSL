# payload wrapper: energy_ab.sh with the lean-vloop config
export ENERGY_AB_CONF=tools/mi450/energy_ab_vburst.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
