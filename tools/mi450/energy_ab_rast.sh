# payload wrapper: energy_ab.sh with the rast config
export ENERGY_AB_CONF=tools/mi450/energy_ab_rast.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
