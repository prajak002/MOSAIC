#!/bin/bash
# E6 refinement on test subsets (200 ID, 100 per held-out split), then CPU MuJoCo re-simulation with refined params.
source /venv/main/bin/activate; cd /workspace/slice2
( XLA_PYTHON_CLIENT_MEM_FRACTION=.3 python mjx_refine.py test_id 200 0 > logs/refine_test_id.log 2>&1
  python sim2.py test_id data/test_id_refined.npz refined data/test_id_sim_refined.npz >> logs/refine_test_id.log 2>&1 ) &
( for s in test_mu_lo test_heavy test_g; do XLA_PYTHON_CLIENT_MEM_FRACTION=.25 python mjx_refine.py $s 100 1 > logs/refine_$s.log 2>&1
    python sim2.py $s data/${s}_refined.npz refined data/${s}_sim_refined.npz >> logs/refine_$s.log 2>&1; done ) &
wait; touch logs/REFINE_DONE
