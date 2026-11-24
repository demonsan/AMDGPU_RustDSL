# payload wrapper: energy_ab.sh with the hreqb re-run config
export ENERGY_AB_CONF=tools/mi450/energy_ab_hreqfin.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
