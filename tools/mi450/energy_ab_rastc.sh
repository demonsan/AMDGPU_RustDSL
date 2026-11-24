# payload wrapper: energy_ab.sh with the vendor-order walk config
export ENERGY_AB_CONF=tools/mi450/energy_ab_rastc.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
