#!/bin/bash
# Scene 3 after the l2x2 fix: amortized re-sims -> E7 x3 -> eval/atlas/report; identifiability for scene 3.
source /venv/main/bin/activate; cd /workspace/scene3; rm -f logs/ALL3_DONE
for s in train val test_mu_lo test_heavy test_g; do python sim2.py $s data/${s}_amort.npz phy data/${s}_sim_amort.npz; done > logs/sim_amort.log 2>&1
python sim2.py test_id data/test_id_amort.npz phy data/test_id_sim_amort.npz interv >> logs/sim_amort.log 2>&1
python model2.py E7 0 0 > logs/E7_s0.log 2>&1 & python model2.py E7 1 1 > logs/E7_s1.log 2>&1 & python model2.py E7 2 0 > logs/E7_s2.log 2>&1 & wait
python eval2.py 0 > logs/eval2.log 2>&1 & python atlas2.py 1 > logs/atlas2.log 2>&1 & wait
python report2.py > logs/report2.log 2>&1; touch logs/ALL3_DONE
cd /workspace/slice2; python fisher.py 3 300 > logs/fisher3.log 2>&1; python profile_lik.py 3 150 > logs/profile3.log 2>&1; touch logs/IDENT3_DONE
