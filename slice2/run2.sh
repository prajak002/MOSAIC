#!/bin/bash
# slice-2 learned models.  E7 waits for E6net -> amortized params -> MuJoCo re-sims.
source /venv/main/bin/activate; cd /workspace/slice2; mkdir -p logs runs results
q() { gpu=$1; shift; for js in "$@"; do k=${js%_*}; s=${js#*_}; python model2.py $k $s $gpu > logs/${k}_s${s}.log 2>&1; done; }
( python model2.py E6net 0 1 > logs/E6net.log 2>&1 & FOLD=0 python model2.py E6net 0 1 > logs/E6net_f0.log 2>&1 & FOLD=1 python model2.py E6net 0 1 > logs/E6net_f1.log 2>&1 & wait
  python amort2.py 1 > logs/amort.log 2>&1
  for s in train val test_mu_lo test_heavy test_g; do python sim2.py $s data/${s}_amort.npz phy data/${s}_sim_amort.npz; done > logs/sim_amort.log 2>&1
  python sim2.py test_id data/test_id_amort.npz phy data/test_id_sim_amort.npz interv >> logs/sim_amort.log 2>&1
  touch logs/AMORT_DONE
  q 1 E7_0 & q 1 E7_1 & q 1 E7_2 & wait ) &
q 0 E1_0 E2_0 E3_0 E4_0 E5_0 E8_0 &
q 0 E1_1 E2_1 E3_1 E4_1 E5_1 E8_1 &
q 0 E1_2 E2_2 E3_2 E4_2 E5_2 E8_2 &
wait
touch logs/TRAIN_DONE
