# payload wrapper: replica wait-class deletion attribution (accounting only)
export REPLICA_DIR=$(dirname "$W")/ko1/rep
export ENERGY_AB_CONF=tools/mi450/energy_ab_strip_rep.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
