# payload wrapper: energy_ab.sh with the small-K config
export ENERGY_AB_CONF=tools/mi450/energy_ab_smallk.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
