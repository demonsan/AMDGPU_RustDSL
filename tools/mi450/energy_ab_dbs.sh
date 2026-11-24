# payload wrapper: energy_ab.sh with the de-burst / raster config
export ENERGY_AB_CONF=tools/mi450/energy_ab_dbs.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
