#!/bin/bash
# Additional runs, part 2 (every command resumable).  Run from code/:
#   setsid nohup bash experiments/scripts/cor_more.sh > results/cor/more_master.log 2>&1 &
# GPU chain: budget sweep (K, T), scaling to N = 8000/16000, the system on other graph families.
# CPU chain (after the parallel-TabuCol run): HEA on the planted graphs, TabuCol + HEA on the other
# families, TabuCol + HEA at N = 8000/16000.  One run per graph, 60 s on one core.
set -u
# Run inside a Python environment with requirements.txt installed.
C="2.0 3.35 4.0 4.4 4.5 4.6 4.64 4.69 4.8 5.0 6.0 10.0"
CHARD="4.4 4.5 4.6 4.64 4.69 4.8 5.0"
R=results/cor
FAM=("flat|3.5 4.0 4.2 4.4 4.6 4.8 5.0 5.5" "gnp|3.0 4.0 4.2 4.4 4.6" "reg|4 5")
GPU="nice -n 10 sh experiments/scripts/retry.sh"

gpu_chain() {
  for n in 1000 2000 4000; do          # budget: 20 restarts, caps 250..2000; smaller K scored on restart subsets
    echo "$(date +%H:%M) START budget n$n"
    $GPU python experiments/record_restarts.py --n $n --c $C --n-inst 30 --attempts 20 --chunk 20 \
      --checkpoints 250 500 1000 2000 --workers 4 --base-seed 10 --out $R/budget_n$n.jsonl
  done
  for n in 8000 16000; do              # scaling: the system itself
    echo "$(date +%H:%M) START scale n$n"
    $GPU python experiments/variant_ladder.py --n $n --c $C --n-inst 30 --damping 0.5 --workers 4 \
      --base-seed 10 --out $R/d0.5_rlad_n$n.jsonl
  done
  for f in "${FAM[@]}"; do
    fam=${f%%|*}; ps=${f#*|}
    for n in 1000 2000 4000; do
      echo "$(date +%H:%M) START other $fam system n$n"
      $GPU python experiments/run_other.py --family $fam --n $n --param $ps --method system --workers 4 \
        --out $R/other_${fam}_system_n$n.jsonl
    done
  done
  echo "$(date +%H:%M) GPU_DONE"
}

cpu_chain() {
  until grep -q PORTFOLIO_DONE $R/portfolio.log; do sleep 60; done
  for n in 1000 2000 4000; do
    echo "$(date +%H:%M) START hea planted n$n"
    nice -n 19 python experiments/baselines/run_tabucol.py --solver hea --n $n --c $C --n-inst 30 \
      --time-limit 60 --workers 12 --base-seed 10 --out $R/hea10_n$n.jsonl
  done
  for f in "${FAM[@]}"; do
    fam=${f%%|*}; ps=${f#*|}
    for n in 1000 2000 4000; do
      for m in tabucol hea; do
        echo "$(date +%H:%M) START other $fam $m n$n"
        nice -n 19 python experiments/run_other.py --family $fam --n $n --param $ps --method $m \
          --time-limit 60 --workers 12 --out $R/other_${fam}_${m}_n$n.jsonl
      done
    done
  done
  for n in 8000 16000; do
    for m in tabucol hea; do
      echo "$(date +%H:%M) START planted $m n$n"
      nice -n 19 python experiments/baselines/run_tabucol.py --solver $m --n $n --c $CHARD --n-inst 30 \
        --time-limit 60 --workers 12 --base-seed 10 --out $R/$( [ $m = hea ] && echo hea10 || echo tabu10 )_n$n.jsonl
    done
  done
  echo "$(date +%H:%M) CPU_DONE"
}

gpu_chain > $R/more_gpu.log 2>&1 &
cpu_chain > $R/more_cpu.log 2>&1 &
wait
echo MORE_DONE
