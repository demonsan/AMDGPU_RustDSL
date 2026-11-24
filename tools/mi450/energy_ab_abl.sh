# payload wrapper: energy_ab.sh with the ablation config
export ENERGY_AB_CONF=tools/mi450/energy_ab_abl.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
