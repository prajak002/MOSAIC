#!/bin/bash
# Full slice-1 pipeline once data/ exists.  Logs in logs/, model results in runs/.
source /venv/main/bin/activate; cd /workspace/mosaic; mkdir -p logs runs
python -c "from train import load; [load(s) for s in ('train','val','test_id','test_lo','test_hi')]; print('analytic cached')" > logs/anal.log 2>&1
(for s in test_id test_lo test_hi; do python sysid_exact.py data/$s.npz; done > logs/sysid.log 2>&1; echo SYSIDDONE >> logs/sysid.log) &
q() { gpu=$1; shift; for js in "$@"; do m=${js%_*}; s=${js#*_}; python train.py $m $s $gpu > logs/${m}_s${s}.log 2>&1; done; }
q 0 N2_0 M0_0 N4_1 &
q 0 H1_0 N3_1 N1_2 &
q 0 N1_0 M0_1 H1_2 &
q 1 N2_1 N3_0 N4_2 &
q 1 N2_2 N4_0 M0_2 &
q 1 H1_1 N1_1 N3_2 &
wait
python interp.py N1 0 > logs/interp_N1.log 2>&1
python interp.py N3 0 > logs/interp_N3.log 2>&1
python report.py > logs/report.log 2>&1
echo ALLDONE > logs/ALLDONE
