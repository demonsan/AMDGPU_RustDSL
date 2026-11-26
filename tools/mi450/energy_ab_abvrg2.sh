# payload wrapper: AB vrg session 2 + msb probe
export REPLICA_DIR=$(dirname "$W")/ko1/rep
export ENERGY_AB_CONF=tools/mi450/energy_ab_abvrg2.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
