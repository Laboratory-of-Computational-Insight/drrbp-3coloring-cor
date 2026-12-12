#!/bin/bash
# Timing calibration, run when no other experiment of ours is running (after cor_more2.sh).
#   setsid nohup bash experiments/scripts/cor_calib.sh > results/cor/calib_master.log 2>&1 &
# 1. TabuCol iterations/s per run with 1, 4, 8, 12, 16 concurrent runs (CPU baselines' load penalty).
# 2. The heuristic's time per graph re-measured with no other job of ours on the machine; GPU state logged.
set -u
# Run inside a Python environment with requirements.txt installed.
R=results/cor
until grep -q MORE2_DONE $R/more2_master.log 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) START calib tabucol"; uptime
python experiments/baselines/calibrate_tabucol.py --levels 1 4 8 12 16 --seconds 20 --repeats 2 \
  --out $R/calib_tabucol.jsonl
echo "$(date +%H:%M) START calib heuristic"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
for n in 1000 4000 16000; do
  sh experiments/scripts/retry.sh python experiments/variant_ladder.py --n $n --c 4.64 --n-inst 10 \
    --damping 0.5 --workers 4 --base-seed 10 --out $R/calib_system_n$n.jsonl
done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
echo "$(date +%H:%M) CALIB_DONE"
