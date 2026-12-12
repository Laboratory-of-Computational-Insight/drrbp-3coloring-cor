# Transfer to Steiner tree and vehicle routing (Section 6, Appendices E and F)

The coloring implementation is in `../fixed_budget_bp/`. This folder applies DRR-BP's stages to
two published message-passing solvers.

Third-party solvers and benchmark archives are not redistributed. Setup scripts fetch them from
their original sources and check pinned versions or checksums.

## Prize-collecting Steiner tree: [steiner/](steiner/)

DRR-BP applied to MSGSTEINER 1.3 (Biazzo et al., 2012) on the DIMACS implementation challenge
benchmarks.

```sh
cd code/transfer/steiner
python3 fetch_sources.py --accept-msgsteiner-terms   # read the MSGSTEINER license first
python3 prepare_full_suite.py                         # benchmark archives -> suite format
python3 build_linux.py                                # untouched and instrumented builds
```

| file | role |
|---|---|
| `FULL_CONVERGENCE_PROTOCOL.txt`, `full_convergence.py`, `full_*.sbatch` | the full-suite run (336 inputs, seeds 101 and 202) behind Tables E.19 and E.20 |
| `hits/` | hit-or-miss scoring and the confirmation run behind Tables 12 and E.21; see its README |
| `local_pilot.py`, `hard_benchmarks.py` | tree verifier and completion step, imported by the scripts above |
| `fetch_sources.py`, `prepare_full_suite.py`, `build_*.py`, `full_suite/manifest.json`, `sources/` | inputs, builds, archive checksums and dimensions |
| other protocols and `analyze_*`, `summarize_*`, `budget_sweep`, `find_large_gaps`, `export_tradeoffs`, `random_damping_matched` | earlier exploratory screens and their analyses |

The SLURM drivers keep the paths and node names of the original cluster run; adapt them before
rerunning. `paper/steiner_summary.py` rebuilds Tables E.19 and E.20 from
`hits/results/explore_offline_filled.jsonl.gz` and checks them against the tables in the paper.

## Vehicle routing: [routing/](routing/)

DRR-BP applied to AMP-R (Jeong, Jang and Choi, 2025) on multi-depot routing with total capacity
barely above demand. Setup is in [routing/README.md](routing/README.md); the experiment, its
frozen protocol and its results (Figure 2, Table F.22, Figure F.3) are in
[routing/tight_capacity/](routing/tight_capacity/).
