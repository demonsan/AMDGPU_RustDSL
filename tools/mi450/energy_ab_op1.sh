# payload wrapper: one tensor op per wave
export ENERGY_AB_CONF=tools/mi450/energy_ab_op1.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
