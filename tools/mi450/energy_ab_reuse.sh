# payload wrapper: replica reuse mutants (the replica build directory is a sibling workspace tag of this one)
export REPLICA_DIR=$(dirname "$W")/ko1/rep
export ENERGY_AB_CONF=tools/mi450/energy_ab_reuse.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
