#!/bin/bash
# Waits for training (run2.sh queues + restarted E7) and refinement, then evaluates, builds the Atlas and the gate report.
source /venv/main/bin/activate; cd /workspace/slice2
until [ -f logs/TRAIN_DONE ] && [ -f logs/REFINE_DONE ] && [ -f logs/DFO_DONE ] && [ $(ls runs/E7_s*.pt 2>/dev/null | wc -l) -ge 3 ] && ! pgrep -f "model2.py E7" >/dev/null; do sleep 60; done
python eval2.py 0 > logs/eval2.log 2>&1 &
python atlas2.py 1 > logs/atlas2.log 2>&1 &
wait
python report2.py > logs/report2.log 2>&1
touch logs/ALL2_DONE
