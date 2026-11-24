# payload wrapper: energy_ab.sh with the half-row request config
export ENERGY_AB_CONF=tools/mi450/energy_ab_hreq.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
