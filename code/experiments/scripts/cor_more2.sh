#!/bin/bash
# Additional runs, part 3 (every command resumable).  Run from code/:
#   setsid nohup bash experiments/scripts/cor_more2.sh > results/cor/more2_master.log 2>&1 &
# GPU: the system with a larger budget at N = 8000/16000 (20 restarts, caps 1000/2000; K = 10/20 scored on
#      restart subsets); the system on flat graphs of higher density (is c = 5.5 a hard region or an artifact?).
# CPU (after cor_more.sh's CPU chain): TabuCol on the same flat graphs; HEA tuning on DEVELOPMENT graphs
#      (base seed 9, N = 2000, window densities); then the best HEA setting on the held-out graphs.
set -u
# Run inside a Python environment with requirements.txt installed.
C="2.0 3.35 4.0 4.4 4.5 4.6 4.64 4.69 4.8 5.0 6.0 10.0"
CHARD="4.4 4.5 4.6 4.64 4.69 4.8 5.0"
FLATHI="5.2 5.5 6.0 7.0 8.0 10.0"
R=results/cor
GPU="nice -n 10 sh experiments/scripts/retry.sh"

gpu_chain() {
  for n in 8000 16000; do
    echo "$(date +%H:%M) START budget n$n"
    $GPU python experiments/record_restarts.py --n $n --c $C --n-inst 30 --attempts 20 --chunk 20 \
      --checkpoints 1000 2000 --workers 4 --base-seed 10 --out $R/budget_n$n.jsonl
  done
  for n in 250 1000; do
    echo "$(date +%H:%M) START flat-high system n$n"
    $GPU python experiments/run_other.py --family flat --n $n --param $FLATHI --method system --workers 4 \
      --out $R/other_flat_system_n$n.jsonl
  done
  echo "$(date +%H:%M) GPU_DONE"
}

cpu_chain() {
  until grep -q CPU_DONE $R/more_cpu.log; do sleep 60; done
  for n in 250 1000; do
    echo "$(date +%H:%M) START flat-high tabucol n$n"
    nice -n 19 python experiments/run_other.py --family flat --n $n --param $FLATHI --method tabucol \
      --time-limit 60 --workers 12 --out $R/other_flat_tabucol_n$n.jsonl
  done
  for cfg in "1 10" "3 10" "10 10" "30 10" "100 10" "10 20" "10 5"; do
    set -- $cfg
    echo "$(date +%H:%M) START hea tune L=${1}n pop=$2"
    nice -n 19 python experiments/baselines/run_tabucol.py --solver hea --hea-L $1 --hea-pop $2 --n 2000 \
      --c 4.5 4.64 4.8 --n-inst 10 --time-limit 60 --workers 12 --base-seed 9 --out $R/heatune_L${1}_p$2.jsonl
  done
  best=$(python - <<'PY'
import glob, json, re, statistics
best = None
for f in sorted(glob.glob("results/cor/heatune_L*_p*.jsonl")):
    rr = [json.loads(l) for l in open(f)]
    ok = sum(r["success"] for r in rr)
    med = statistics.median([r["seconds"] if r["success"] else 1e9 for r in rr])
    L, p = re.search(r"L([\d.]+)_p(\d+)", f).groups()
    if best is None or (ok, -med) > best[0]:
        best = ((ok, -med), L, p)
print(best[1], best[2])
PY
)
  set -- $best
  echo "$(date +%H:%M) best HEA L=${1}n pop=$2"
  for n in 1000 2000 4000; do
    echo "$(date +%H:%M) START hea-best n$n"
    nice -n 19 python experiments/baselines/run_tabucol.py --solver hea --hea-L $1 --hea-pop $2 --n $n \
      --c $CHARD --n-inst 30 --time-limit 60 --workers 12 --base-seed 10 --out $R/heabest10_n$n.jsonl
  done
  echo "$(date +%H:%M) CPU_DONE"
}

gpu_chain > $R/more2_gpu.log 2>&1 &
cpu_chain > $R/more2_cpu.log 2>&1 &
wait
echo MORE2_DONE
