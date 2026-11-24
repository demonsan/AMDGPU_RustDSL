# payload wrapper: energy_ab.sh with the ks2 4-slot config
export ENERGY_AB_CONF=tools/mi450/energy_ab_ks2s4.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
