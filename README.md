# Damping, reinforcement and repair for fixed-budget belief propagation in combinatorial search

Code, data and results for the paper by Elad Shoham, Havana Rika and Dan Vilenchik
(submitted to *Computers & Operations Research*). The manuscript is in [paper/main.pdf](paper/main.pdf).

DRR-BP runs damped, reinforced belief propagation from several random starts, decodes each
variable to its most likely value and repairs the few remaining conflicts with a short greedy
pass. The paper studies it on planted 3-colorable graphs and transfers its stages to published
message-passing solvers for prize-collecting Steiner tree and vehicle routing.

## Install

Python 3.11 with PyTorch 2.3.1 (CUDA for the GPU runs), Numba 0.60, NumPy 1.26 and SciPy 1.13:

```sh
pip install -r requirements.txt
```

The Steiner and routing experiments have their own setup; see [code/transfer/](code/transfer/).

## Color one graph

```sh
cd code
python experiments/color_one_graph.py --n 2000 --c 4.69 --index 0 --base-seed 10
```

This builds held-out graph 0 at $N=2000$, $c=4.69$ and colors it with the paper's fixed budget.
`python tests/test_capped.py` (CPU, seconds) and `python tests/test_reproduces_heldout.py` check
the implementation.

## Layout

| path | contents |
|---|---|
| `code/fixed_budget_bp/` | DRR-BP: planted graph generation (`graphs.py`), batched BP with damping and reinforcement (`bp.py`), greedy repair (`repair.py`), the fixed-budget pipeline (`system.py`) |
| `code/experiments/` | drivers for every coloring experiment (below) |
| `code/experiments/baselines/` | TabuCol, parallel TabuCol, HEA, HEAD, antivoter (Python and Numba), Kissat driver, BP-guided decimation |
| `code/experiments/scripts/` | the shell scripts that ran each experiment, with the exact arguments |
| `code/results/` | raw per-graph results (JSON lines) behind every coloring table |
| `code/transfer/` | Steiner tree and vehicle-routing experiments, with their results |
| `paper/` | LaTeX source, figures and the script that checks the Steiner tables |

Appendix D of the paper gives every seed. Graphs are regenerated from seeds and are not stored.

## Where each result comes from

All coloring paths are relative to `code/`; `R = results/cor`.

| paper | experiment | driver | records |
|---|---|---|---|
| Tables 10, 11, B.17 | held-out sweep, 9,000 graphs | `scripts/heldout.sh` → `experiments/record_restarts.py` | `results/heldout/held10_*` |
| Table 8 | budget study | `experiments/record_restarts.py` | `R/budget_*`; development grids in `results/development/` |
| Tables 3, 4 | component study, damping strength | `experiments/variant_ladder.py` | `R/d*_r*_*`, summary `experiments/cor_summary.py` |
| Fig. 1, Tables 2, 5, 6, 7 | DRR-BP against the baselines on the matched set | `experiments/baselines/run_tabucol.py` (`--solver` for HEA, HEAD), `run_tabucol_portfolio.py`, `run_antivoter.py`, `run_kissat.py`, `bp_decimation.py`; CPU and GPU timing via `variant_ladder.py` | `R/tabu*`, `R/hea*`, `R/head*`, `R/fair*`, `R/av*`, `R/cpusys_*`, `R/gputimed_*`, `R/more*`; Kissat, antivoter and decimation on the full sweep in `results/heldout/` |
| Table 9 | other graph families | `experiments/run_other.py`, `experiments/other_graphs.py` | `R/other_*` |
| Table C.18 | TabuCol throughput under load | `experiments/baselines/calibrate_tabucol.py` | `R/calib_*` |
| Appendix checks | failure counts, CPU cutoffs | `experiments/review_diagnostics.py` (reads stored records only) | `R/` |
| Tables 12, E.19–E.21 | Steiner tree | [code/transfer/steiner/](code/transfer/steiner/) | `code/transfer/steiner/hits/results/` |
| Fig. 2, Table F.22, Fig. F.3 | vehicle routing | [code/transfer/routing/tight_capacity/](code/transfer/routing/tight_capacity/) | `code/transfer/routing/tight_capacity/results/` |

The run scripts were written for the original machine (one RTX 3090, 16 CPU cores) and are
resumable; run them from `code/`.

## Build the paper

```sh
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
