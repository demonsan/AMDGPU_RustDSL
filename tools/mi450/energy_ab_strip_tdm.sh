# payload wrapper: TDM traffic deletion (accounting only)
export ENERGY_AB_CONF=tools/mi450/energy_ab_strip_tdm.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
