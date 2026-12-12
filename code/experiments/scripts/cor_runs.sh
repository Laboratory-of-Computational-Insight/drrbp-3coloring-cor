#!/bin/bash
# Baseline and component runs on the matched held-out subset (base seed 10, 12 densities x 5 sizes x 30 graphs).
# Run from code/:  bash experiments/scripts/cor_runs.sh      (every command is resumable)
set -u
# Run inside a Python environment with requirements.txt installed.
C="2.0 3.35 4.0 4.4 4.5 4.6 4.64 4.69 4.8 5.0 6.0 10.0"
R=results/cor; mkdir -p $R

tabu() {   # TabuCol, one 60 s run per graph on one core
  for n in "$@"; do
    nice -n 19 python experiments/baselines/run_tabucol.py --n $n --c $C --n-inst 30 --time-limit 60 \
      --workers 4 --base-seed 10 --out $R/tabu10_n$n.jsonl
  done
  echo "$(date +%H:%M) TABU_$1_DONE"
}
ladder() { # BP variants, paired with the system's random starts; repair P in {0,5} scored offline
  LAD="0.0001 0.0003 0.01 0.00003"
  for arm in "0.5|0" "0|0" "0|$LAD" "0.5|$LAD" "0.25|$LAD" "0.75|$LAD" "0.9|$LAD"; do
    d=${arm%%|*}; r=${arm#*|}; tag=d${d}_r$( [ "$r" = "0" ] && echo 0 || echo lad )
    for n in 250 500 1000 2000 4000; do
      echo "$(date +%H:%M) START $tag n$n"
      nice -n 10 sh experiments/scripts/retry.sh python experiments/variant_ladder.py --n $n --c $C --n-inst 30 \
        --damping $d --rho-values $r --workers 4 --base-seed 10 --out $R/${tag}_n$n.jsonl
    done
  done
  echo "$(date +%H:%M) LADDER_DONE"
}
tabu 4000 > $R/tabu_4000.log 2>&1 &
tabu 2000 > $R/tabu_2000.log 2>&1 &
tabu 250 500 1000 > $R/tabu_small.log 2>&1 &
ladder > $R/ladder.log 2>&1 &
wait
echo ALL_DONE
