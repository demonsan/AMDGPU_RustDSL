# payload wrapper: energy_ab.sh with the one-tile-per-CU config
export ENERGY_AB_CONF=tools/mi450/energy_ab_1tile.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
