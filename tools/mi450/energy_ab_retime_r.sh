# payload wrapper: one-op-per-wave variants re-timed (random data), paired against vsch, the shipped kernel and the vendor
export ENERGY_AB_CONF=tools/mi450/energy_ab_retime_r.conf
exec bash "$SRC/tools/mi450/energy_ab.sh"
