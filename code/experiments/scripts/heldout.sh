#!/bin/bash
# Every held-out result of the paper (graph set: base seed 10), as run on one RTX 3090 + 16 CPU cores.
# Run from code/:   KISSAT=/path/to/kissat bash experiments/scripts/heldout.sh
# Takes about 5 hours; Kissat at N=4000 is the longest part.  Every command is resumable.
set -u
R=results/heldout
KISSAT=${KISSAT:?set KISSAT to the kissat binary}
ALL="0.5 1.0 1.5 2.0 2.5 3.0 3.35 3.5 3.8 4.0 4.1 4.2 $(python -c "print(' '.join(f'{4.30+0.02*k:.2f}' for k in range(31)))") 5.0 5.1 5.2 5.3 5.4 5.5 5.6 6.0 7.0 8.0 10.0 12.0 15.0 20.0 25.0 30.0"
C="2.0 3.35 4.0 4.4 4.5 4.6 4.64 4.69 4.8 5.0 6.0 10.0"     # the densities run with every method

gpu() {
  # the system: rates 1e-4, 3e-4, 1e-2, 3e-5 (this order), K = 10, T = 1000, P = 5 (record_restarts.py defaults)
  for n in 250 500 1000 2000 4000; do
    echo "$(date +%H:%M) START held10_n$n"
    nice -n 10 sh experiments/scripts/retry.sh python experiments/record_restarts.py --workers 6 --attempts 10 --chunk 10 \
      --rho-values 0.0001 0.0003 0.01 0.00003 --checkpoints 1000 --max-passes 5 --base-seed 10 \
      --n $n --c $ALL --n-inst 30 --out $R/held10_n$n.jsonl
  done
  echo "$(date +%H:%M) HELD10_DONE"
  for n in 250 500 1000 2000 4000; do      # BP-guided decimation, after the system (same GPU); own log
    echo "$(date +%H:%M) START bpgd10_n$n"
    nice -n 10 python experiments/baselines/bp_decimation.py --n $n --c $C --n-inst 30 --attempts 10 --t0 3000 \
      --workers 4 --base-seed 10 --out $R/bpgd10_n$n.jsonl
  done >> $R/bpgd10.log 2>&1
  echo "$(date +%H:%M) BPGD10_DONE"
}
av() {
  for n in 250 500 1000 2000 4000; do
    nice -n 19 python experiments/baselines/run_antivoter.py --n $n --c $C --n-inst 30 --steps-mult 50000 --workers 3 \
      --base-seed 10 --out $R/av10_n$n.jsonl
  done
  echo "$(date +%H:%M) AV10_DONE"
}
sat() {
  for n in "$@"; do
    nice -n 19 python experiments/baselines/run_kissat.py --n $n --c $C --n-inst 30 --timeout 300 --workers 4 \
      --kissat $KISSAT --base-seed 10 --out $R/sat10_n$n.jsonl
  done
  echo "$(date +%H:%M) SAT10_$1_DONE"
}

mkdir -p $R
gpu > $R/held10.log 2>&1 &        # paper/build.py reads the per-density timings of the system from this log
av > $R/av10.log 2>&1 &
sat 250 500 1000 > $R/sat10_small.log 2>&1 &
sat 2000 > $R/sat10_2000.log 2>&1 &
sat 4000 > $R/sat10_4000.log 2>&1 &
wait
echo ALL_DONE
