# Tight-capacity routing (paper Appendix F)

DRR-BP applied to AMP-R (Jeong, Jang and Choi, 2025) on multi-depot routing whose total vehicle
capacity barely exceeds total demand. `ROUTING_PAPER_PROTOCOL.md` records the method, test set and
metrics, frozen before the test run.

## Files
| file | role |
|---|---|
| `routing_hard_instances.py` | generates instances with the AMP-R generator and scales capacities to a target load |
| `routing_certify.py` | certifies each instance feasible with an exact multiple-knapsack model (OR-Tools CP-SAT) |
| `routing_common.py` | decoding, min-conflicts repair (V = total overload), cost polish |
| `routing_hard.py` | runs every pipeline on every instance (paired seeds per attempt index) |
| `routing_paper.py` | figures, table and the numbers quoted in Appendix F |
| `results/instances.jsonl` | the 720 certified test instances (seeds 100-129) |
| `results/test.jsonl.gz` | per-instance, per-attempt results |
| `results/routing_numbers.txt`, `results/tab_routing.tex` | output of `routing_paper.py` |

## Reproduce
Set up `code/transfer/routing` as described in its `README.md` (AMP-R code, LKH-3, `.venv`).
Install OR-Tools in a separate environment (`.venv_cpsat`), because it would upgrade AMP-R's numpy.
Run the following from `code/transfer/routing`:

```bash
T=tight_capacity
.venv/bin/python $T/routing_hard_instances.py $T/results/instances_raw.jsonl \
    --kinds 4 5 --n 40 80 --seeds 100 130 --tau 0.90 0.93 0.95 0.97 0.98 0.99
.venv_cpsat/bin/python $T/routing_certify.py $T/results/instances_raw.jsonl \
    $T/results/instances.jsonl --limit 60
.venv/bin/python $T/routing_hard.py $T/results/instances.jsonl $T/results/test.jsonl \
    --tau 0.90 0.93 0.95 0.97 0.98 0.99 --kinds 4 5 \
    --arms published:3 native100:10 native25:10 damp25:10 reinf25:10 ours25:10 \
    --decodings mc --sweeps 5 --rates 0.03 0.1 0.3 --polish --workers 10
.venv/bin/python $T/routing_paper.py $T/results/test.jsonl OUTDIR
```

To redraw the figures from the stored results, run `gunzip -k results/test.jsonl.gz` and then only
the last command. The test ran on an Intel Core i9-11900F (8 cores, 16 threads) with ten
single-thread processes at a time; timings depend on the machine and on concurrent load.
