cd /tmp/claude-0/s/740109407822/scratchpad/work/modeling
P=../../venv/bin/python
run(){ echo "START $* $(date +%T)"; $P -I exp.py "$@" > logs2/$2.$4.log 2>&1; echo "END $(date +%T)"; }
run --fs d_freq --model lgbm
run --fs a_raw --model lgbm
run --fs d_freq --model hgb
run --fs d_freq --model et
run --fs d_freq --model xgb
run --fs d_freq --model lr
run --fs c_dates --model lgbm
run --fs b_miss --model lgbm
run --fs d_freq --model rf
