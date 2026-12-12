# Routing transfer: protocol for the paper claim (FROZEN 2026-12-04, before any test-set run)

Claim to support: the DRR-BP recipe (damped, reinforced BP; decode each variable to its most likely value;
bounded min-conflicts repair; fixed restarts) is problem-independent.  Applied unchanged in its stages to the
message-passing solver AMP-R (Jeong, Jang, Choi 2025) for multi-depot vehicle routing with limited, capacitated
vehicles, it makes that solver reliable where routing is all-or-nothing: tight capacity.
Comparisons are against AMP-R and AMP-R variants only, as in Dan's protocol (user decision 2026-12-04); exact
solvers and general routing heuristics are discussed under Limitations.

## Development data (used to make choices; not reported as test evidence)
| run | instances | what it decided |
|---|---|---|
| routing_tight n40 (seeds 20-39) | types 4/5, n=40, tau 0.85-0.95 | feasibility rises with rate; Dan's rates too low |
| routing_tight n40 held-out (seeds 40-59) | same, rates 0.03/0.1/0.3 | rate portfolio 0.03/0.1/0.3 |
| routing_hard n80 (seeds 60-79) | n=80, tau 0.97/0.99, CP-SAT certified | AMP-R's own decoding fails at tight capacity |
| dan_bench (seeds 10-34) | Dan's loose benchmark | ours ties native + cleanup on loose instances |
| ablation_dev n80 (seeds 60-79) | tau 0.97/0.98 | ladder arms; polish step |
| mc_dev n80 (seeds 60-79) | tau 0.97/0.98 | general decode + min-conflicts repair (framework) vs capacity-aware decoder: framework chosen |
| OR-Tools (dev only) | tau 0.97/0.99 | not reported as a competitor (Limitations) |

## Frozen method (routing_hard.py, routing_common.py)
- BP: AMP-R messages; damping 0.5 (exponential, buffer 1); reinforcement rates cycle 0.03, 0.1, 0.3; T = 25 steps.
- Decode: each customer -> depot with the largest message log-odds (smallest index on ties); vehicle = the one
  BP routed it on at that depot, else that depot's vehicle with most room; cheapest position.
- Repair: min-conflicts, V = total overload, ties by travel-cost change, at most P = 5 sweeps.
- Restarts: K = 10.  Success = verified feasible plan.
- Cost (secondary): best repaired plan -> min(cleanup, guarded LKH polish + cleanup).

## Test set (seeds 100-129; generated + certified 2026-12-04 21:15, before the freeze run)
- AMP-R generator, types 4 (MDVRP-c-LV) and 5 (HMDVRP-c-LV), 4 depots x 2 vehicles.
- n = 40 and 80; tau = total demand / total capacity in {0.90, 0.93, 0.95, 0.97, 0.98, 0.99}.
- All 720 instances certified feasible by an exact multiple-knapsack model (OR-Tools CP-SAT).
- FFD-packable share recorded per cell.
- Output: analysis/routing_test/test.jsonl (launched 21:20 remote time, 10 workers).

## Arms (same seed per attempt index in every arm)
published (AMP-R as released: 100 buffered steps + its refinement/LKH decoding, raw), K = 3 (one attempt costs
~70 s at n=80, so 3 attempts take longer than 10 DRR-BP attempts) | native100 + framework decode/repair |
native25 | damping only | reinforcement only | DRR-BP; all K = 10.

## Metrics (fixed in routing_paper.py before results)
- instances with a feasible plan within the budget, per (n, tau), Wilson intervals;
- success per attempt; raw (before repair) vs repaired for DRR-BP;
- instances solved vs wall-clock time (restart amplification), n=80, tau >= 0.97;
- paired instance counts DRR-BP vs each arm (sign test); solved within the time of one published attempt;
- cost of the best plan where both feasible (secondary).
