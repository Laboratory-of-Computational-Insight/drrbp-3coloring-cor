#!/bin/bash
# The two development recordings used to choose the budget (never used for a reported result).
# Run from code/:   bash experiments/scripts/development.sh
set -u
R=results/development
mkdir -p $R

# 1. Base seed 8: 45 restarts per graph covering ordinary BP and eight rates (five restarts each), decodes at
#    six caps, repair sweeps counted up to 20.  experiments/budget_selection/select_budget.py scores every
#    candidate budget on these runs.
C="0.5 1.0 1.5 2.0 2.5 3.0 3.35 3.5 3.8 4.0 4.2 4.4 4.5 4.6 4.64 4.69 4.75 4.8 5.0 5.5 6.0 8.0 10.0 15.0 20.0 30.0"
for n in 1000 2000 4000 500 250; do
  nice -n 10 sh experiments/scripts/retry.sh python experiments/record_restarts.py --workers 6 --attempts 45 --chunk 45 \
    --rho-values 0 0.00003 0.0001 0.0003 0.001 0.003 0.01 0.03 0.1 --checkpoints 150 300 600 1000 2000 3000 \
    --max-passes 20 --base-seed 8 --n $n --c $C --n-inst 30 --out $R/lean_n$n.jsonl
done

# 2. Base seed 9: the cheapest budget under a looser rule (2% pooled, 90% per density) run directly.  It had too
#    few repair sweeps for the densest graphs, which is how the thresholds 1% / 95% were set.
ALL="0.5 1.0 1.5 2.0 2.5 3.0 3.35 3.5 3.8 4.0 4.1 4.2 $(python -c "print(' '.join(f'{4.30+0.02*k:.2f}' for k in range(31)))") 5.0 5.1 5.2 5.3 5.4 5.5 5.6 6.0 7.0 8.0 10.0 12.0 15.0 20.0 25.0 30.0"
for n in 250 500 1000 2000 4000; do
  nice -n 10 sh experiments/scripts/retry.sh python experiments/record_restarts.py --workers 6 --attempts 10 --chunk 10 \
    --rho-values 0.0001 0.0003 0.001 0.003 --checkpoints 600 --max-passes 3 --base-seed 9 \
    --n $n --c $ALL --n-inst 30 --out $R/held9_n$n.jsonl
done
