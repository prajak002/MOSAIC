#!/bin/bash
# Experiment D: derivative-free baseline (CPU) + re-sims, then gradient checks (GPU 1).
source /venv/main/bin/activate; cd /workspace/slice2
until [ -f logs/REFINE_DONE ]; do sleep 30; done
for s in test_id:200 test_mu_lo:100 test_heavy:100 test_g:100; do sp=${s%:*}; n=${s#*:}; python dfo.py $sp $n
  for b in 11 44; do python sim2.py $sp data/${sp}_dfo$b.npz refined data/${sp}_sim_dfo$b.npz; done; done > logs/dfo.log 2>&1
touch logs/DFO_DONE
python gradcheck.py 1 24 40 > logs/gradcheck.log 2>&1
touch logs/GRADCHECK_DONE
