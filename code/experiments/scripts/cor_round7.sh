#!/bin/bash
# Follow-up to cor_round6.sh.  1. HEAD tuning extended past the edge of the grid (100 n was best and
# largest): 300 n, 1000 n; if one beats 100 n on the development graphs, rerun held-out with it (head10b_*).
# 2. The heuristic on the GPU again on the window graphs, now recording graph-build time separately
#    (build_seconds), so solver-only time-to-solution can be compared with the baselines' (which exclude it).
set -u
# Run inside a Python environment with requirements.txt installed.
R=results/cor
until grep -q R6_DONE $R/r6_master.log 2>/dev/null; do sleep 60; done
W="4.4 4.5 4.6 4.64 4.69 4.8"
CHARD="4.4 4.5 4.6 4.64 4.69 4.8 5.0"
RUN="nice -n 19 python experiments/baselines/run_tabucol.py --solver head"
for it in 300 1000; do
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
if [ "$I" != "100" ]; then
  for n in 1000 2000 4000 8000; do
    echo "$(date +%H:%M) START head-b n$n"
    $RUN --head-iters $I --n $n --c $CHARD --n-inst 30 --time-limit 90 --workers 8 --base-seed 10 \
      --out $R/head10b_n$n.jsonl
  done
fi
for n in 1000 2000 4000 8000 16000; do
  echo "$(date +%H:%M) START gpu-timed n$n"
  nice -n 10 sh experiments/scripts/retry.sh python experiments/variant_ladder.py --n $n --c $W --n-inst 30 \
    --damping 0.5 --workers 4 --base-seed 10 --out $R/gputimed_n$n.jsonl
done
echo "$(date +%H:%M) R7_DONE"
