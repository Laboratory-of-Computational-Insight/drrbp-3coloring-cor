#!/bin/bash
# Parallel TabuCol (16 runs x 10 s per graph) on the transition-window graphs, after cor_runs.sh finishes.
set -u
# Run inside a Python environment with requirements.txt installed.
until grep -q ALL_DONE results_cor_master.log; do sleep 120; done
W="4.4 4.5 4.6 4.64 4.69 4.8"; R=results/cor
for n in 1000 2000 4000; do
  nice -n 19 python experiments/baselines/run_tabucol_portfolio.py --n $n --c $W --runs 16 --time-limit 10 \
    --workers 16 --single $R/tabu10_n$n.jsonl --out $R/tabupf10_n$n.jsonl
done
echo "$(date +%H:%M) PORTFOLIO_DONE"
