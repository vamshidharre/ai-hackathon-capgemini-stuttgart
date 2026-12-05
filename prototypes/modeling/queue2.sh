cd /tmp/claude-0/s/740109407822/scratchpad/work/modeling
P=../../venv/bin/python
until grep -q "START --fs c_dates" queue.log; do sleep 2; done
pkill -f "bash queue.sh"; pkill -f "exp.py --fs c_dates"
echo "Q2 START $(date +%T)"
$P -I collapse.py none_default none_minhess1 none_maxdelta > logs2/collapse.log 2>&1; echo "collapse END $(date +%T)"
$P -I exp.py --fs d_freq --model lgbm --params '{"cw_power":0.5}' --tag d_freq__lgbm_cw05 > logs2/lgbm_cw05.log 2>&1; echo "cw05 END $(date +%T)"
$P -I optuna_lgbm.py 240 > logs2/optuna.log 2>&1; echo "optuna END $(date +%T)"
$P -I exp.py --fs c_dates --model lgbm > logs2/c_dates.lgbm.log 2>&1; echo "c END $(date +%T)"
$P -I exp.py --fs b_miss --model lgbm > logs2/b_miss.lgbm.log 2>&1; echo "b END $(date +%T)"
