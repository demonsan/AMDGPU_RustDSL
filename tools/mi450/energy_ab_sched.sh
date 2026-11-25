# payload wrapper: scheduler fixes A/B
export ENERGY_AB_CONF=tools/mi450/energy_ab_sched.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
