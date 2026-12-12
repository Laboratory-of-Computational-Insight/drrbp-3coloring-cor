#!/bin/bash
# Baselines re-run at an idle-equivalent budget.  calib_tabucol.jsonl: with 8 concurrent runs TabuCol does
# ~0.66x its alone-speed (12 runs: ~0.42x), so a 90 s cap at 8 workers ~= 60 s on an idle core.
#   setsid nohup bash experiments/scripts/cor_fair.sh > results/cor/fair_master.log 2>&1 &
# 1. HEA tuning extended past the edge of the grid (L = 100 was best and largest): L = 100, 300, 1000 (pop 10),
#    development graphs (base seed 9, N = 2000), same budget.  2. Best L on held-out N = 2000, 4000.
# 3. TabuCol, held-out N = 4000, 8000.  All at window densities + c = 5.
set -u
# Run inside a Python environment with requirements.txt installed.
CHARD="4.4 4.5 4.6 4.64 4.69 4.8 5.0"
R=results/cor
RUN="nice -n 19 python experiments/baselines/run_tabucol.py"
for L in 100 300 1000; do
  echo "$(date +%H:%M) START tune L$L"
  $RUN --solver hea --hea-L $L --hea-pop 10 --n 2000 --c 4.5 4.64 4.8 --n-inst 10 --time-limit 90 --workers 8 \
    --base-seed 9 --out $R/fairtune_L${L}.jsonl
done
best=$(python - <<'PY'
import glob, json, re, statistics
best = None
for f in sorted(glob.glob("results/cor/fairtune_L*.jsonl")):
    rr = [json.loads(l) for l in open(f)]
    ok = sum(r["success"] for r in rr)
    med = statistics.median([r["seconds"] if r["success"] else 1e9 for r in rr])
    L = re.search(r"L([\d.]+)\.jsonl", f).group(1)
    print(f, ok, med, flush=True)
    if best is None or (ok, -med) > best[0]:
        best = ((ok, -med), L)
print(best[1])
PY
)
echo "$best"; L=$(echo "$best" | tail -1)
echo "$(date +%H:%M) best L=$L"
for n in 2000 4000; do
  echo "$(date +%H:%M) START fair hea n$n"
  $RUN --solver hea --hea-L $L --hea-pop 10 --n $n --c $CHARD --n-inst 30 --time-limit 90 --workers 8 \
    --base-seed 10 --out $R/fairhea_n$n.jsonl
done
for n in 4000 8000; do
  echo "$(date +%H:%M) START fair tabucol n$n"
  $RUN --n $n --c $CHARD --n-inst 30 --time-limit 90 --workers 8 --base-seed 10 --out $R/fairtabu_n$n.jsonl
done
echo "$(date +%H:%M) FAIR_DONE"
