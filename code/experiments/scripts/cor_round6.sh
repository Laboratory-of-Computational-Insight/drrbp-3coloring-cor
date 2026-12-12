#!/bin/bash
# Additional runs: CPU-only timing, antivoter, HEAD (resumable).  Run from code/:
#   setsid nohup bash experiments/scripts/cor_round6.sh > results/cor/r6_master.log 2>&1 &
# 1. The heuristic on CPU only (no GPU), 1 thread and 8 threads, alone on the machine: window densities,
#    5 graphs each (30 per size), N = 1000 ... 16000, same held-out graphs.
# 2. Antivoter (numba port, wall-clock recorded), step budget 500000 N, 4 workers (~0.92x single-run speed):
#    window + c = 5, 30 graphs each, N = 1000 ... 16000.  Steps at success let any smaller budget be scored.
# 3. HEAD (Moalic & Gondran 2018): tune TabuCol iterations per child on development graphs (base seed 9),
#    then the best on held-out graphs; 90 s cap at 8 workers (~60 s idle-equivalent).
set -u
# Run inside a Python environment with requirements.txt installed.
W="4.4 4.5 4.6 4.64 4.69 4.8"
CHARD="4.4 4.5 4.6 4.64 4.69 4.8 5.0"
R=results/cor
for t in 1 8; do
  for n in 1000 2000 4000 8000 16000; do
    echo "$(date +%H:%M) START cpu-system t$t n$n"
    OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t nice -n 19 python experiments/variant_ladder.py --n $n --c $W --n-inst 5 \
      --device cpu --workers 1 --damping 0.5 --base-seed 10 --out $R/cpusys_t${t}_n$n.jsonl
  done
done
for n in 1000 2000 4000 8000 16000; do
  echo "$(date +%H:%M) START antivoter n$n"
  nice -n 19 python experiments/baselines/run_antivoter.py --impl nb --n $n --c $CHARD --n-inst 30 \
    --steps-mult 500000 --base-seed 10 --workers 4 --out $R/avnb10_n$n.jsonl
done
RUN="nice -n 19 python experiments/baselines/run_tabucol.py --solver head"
for it in 1 3 10 30 100; do
  echo "$(date +%H:%M) START head tune $it"
  $RUN --head-iters $it --n 2000 --c 4.5 4.64 4.8 --n-inst 10 --time-limit 90 --workers 8 --base-seed 9 \
    --out $R/headtune_I$it.jsonl
done
best=$(python - <<'PY'
import glob, json, re, statistics
best = None
for f in sorted(glob.glob("results/cor/headtune_I*.jsonl")):
    rr = [json.loads(l) for l in open(f)]
    ok = sum(r["success"] for r in rr)
    med = statistics.median([r["seconds"] if r["success"] else 1e9 for r in rr])
    I = re.search(r"I([\d.]+)\.jsonl", f).group(1)
    print(f, ok, med, flush=True)
    if best is None or (ok, -med) > best[0]:
        best = ((ok, -med), I)
print(best[1])
PY
)
echo "$best"; I=$(echo "$best" | tail -1)
echo "$(date +%H:%M) best HEAD iters=${I}n"
for n in 1000 2000 4000 8000; do
  echo "$(date +%H:%M) START head n$n"
  $RUN --head-iters $I --n $n --c $CHARD --n-inst 30 --time-limit 90 --workers 8 --base-seed 10 \
    --out $R/head10_n$n.jsonl
done
echo "$(date +%H:%M) R6_DONE"
