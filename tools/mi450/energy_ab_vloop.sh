# payload wrapper: energy_ab.sh with the vloop-family config
export ENERGY_AB_CONF=tools/mi450/energy_ab_vloop.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
