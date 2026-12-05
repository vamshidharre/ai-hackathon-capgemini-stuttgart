cd /tmp/claude-0/s/740109407822/scratchpad/work/modeling
P=../../venv/bin/python
until grep -q "optuna END" queue2.log; do sleep 2; done
PRM=$($P -c "import json;d=json.load(open('runs/optuna_best.json'));p=d['params'];p['n_estimators']=int(d['best_iter']*1.15)+5;p['subsample_freq']=1;print(json.dumps(p))")
until grep -q "b END" queue2.log; do sleep 2; done
echo "Q3 START $(date +%T) $PRM"
$P -I exp.py --fs d_freq --model lgbm --params "$PRM" --tag d_freq__lgbm_optuna > logs2/lgbm_optuna.log 2>&1; echo "opt5 END $(date +%T)"
$P -I exp.py --fs d_freq --model lgbm --params '{"min_child_weight":1.0}' --tag d_freq__lgbm_mcw1 > logs2/lgbm_mcw1.log 2>&1; echo "mcw1 END $(date +%T)"
