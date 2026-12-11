#!/bin/bash
# Scene 3: E1 E4 E5 E8 (3 seeds), E6net (+ cross-fit folds) -> amortized params -> MuJoCo re-sims -> E7 (3 seeds); then eval, atlas, report.
source /venv/main/bin/activate; cd /workspace/scene3; mkdir -p logs runs results
until grep -q GENDONE gen.log; do sleep 30; done
q() { gpu=$1; shift; for js in "$@"; do k=${js%_*}; s=${js#*_}; python model2.py $k $s $gpu > logs/${k}_s${s}.log 2>&1; done; }
( python model2.py E6net 0 1 > logs/E6net.log 2>&1 & FOLD=0 python model2.py E6net 0 1 > logs/E6net_f0.log 2>&1 & FOLD=1 python model2.py E6net 0 1 > logs/E6net_f1.log 2>&1 & wait
  python amort2.py 1 > logs/amort.log 2>&1
  for s in train val test_mu_lo test_heavy test_g; do python sim2.py $s data/${s}_amort.npz phy data/${s}_sim_amort.npz; done > logs/sim_amort.log 2>&1
  python sim2.py test_id data/test_id_amort.npz phy data/test_id_sim_amort.npz interv >> logs/sim_amort.log 2>&1
  q 1 E7_0 & q 1 E7_1 & q 1 E7_2 & wait ) &
q 1 E1_0 E4_0 E5_0 E8_0 &
q 1 E1_1 E4_1 E5_1 E8_1 &
q 0 E1_2 E4_2 E5_2 E8_2 &
wait
python eval2.py 0 > logs/eval2.log 2>&1 & python atlas2.py 1 > logs/atlas2.log 2>&1 & wait
python report2.py > logs/report2.log 2>&1
touch logs/ALL3_DONE
