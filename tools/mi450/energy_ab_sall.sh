# payload wrapper: S-ALL
export REPLICA_DIR=$(dirname "$W")/ko1/rep
export ENERGY_AB_CONF=tools/mi450/energy_ab_sall.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
