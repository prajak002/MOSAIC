#!/bin/bash
source /venv/main/bin/activate; cd /workspace/slice2
until [ -f logs/ALL2_DONE ] && [ -f data/test_geo.npz ]; do sleep 60; done
python prep_extra.py 0 > logs/prep_extra.log 2>&1
python sim2.py test_geo data/test_geo_amort.npz phy data/test_geo_sim_amort.npz >> logs/prep_extra.log 2>&1
for sp in test_id test_mu_lo test_heavy test_g test_geo; do for t in true shuf; do python sim2.py $sp data/${sp}_$t.npz phy data/${sp}_sim_$t.npz; done; done >> logs/prep_extra.log 2>&1
python extra_bce.py 0 > logs/extra_bce.log 2>&1
touch logs/EXTRA_BCE_DONE
