# Vehicle routing: setup

DRR-BP applied to AMP-R (Jeong, Jang and Choi, 2025), the published message-passing solver for
multi-depot vehicle routing. The experiment of the paper (Appendix F) is in
[tight_capacity/](tight_capacity/); this folder holds the shared AMP-R interface and setup.

AMP-R carries its own noncommercial license and is not redistributed here. `setup_vendor.py`
clones the authors' repositories at pinned commits into `vendor/` and never modifies them.

## Setup

Python 3.12:

```sh
cd code/transfer/routing
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_vendor.py     # AMP-R and TAS_AMP at pinned commits
.venv/bin/python smoke.py            # native parity and feasibility checks
```

The LKH executable shipped with AMP-R is macOS ARM64; on Linux, compile LKH-3 and place the
binary at `build/LKH`. Gurobi is imported by AMP-R's shared utilities but is not invoked.

## Files

| file | role |
|---|---|
| `transfer.py` | instance generation through AMP-R, damping and reinforcement hooks, an independent feasibility and cost verifier, a tiny exact solver for checks |
| `route_cleanup.py` | bounded feasible relocation, swap and 2-opt cleanup used for the cost polish |
| `smoke.py` | checks that the unmodified AMP-R path reproduces the native solver and that verified costs respect exact bounds |
| `setup_vendor.py` | fetches the authors' code at pinned commits |
| `tight_capacity/` | the paper's experiment: instances, runs, results and figures |
