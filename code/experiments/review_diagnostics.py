"""Read-only checks on stored results cited in the appendix; launches no solvers.

Run from any directory: python experiments/review_diagnostics.py
"""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "cor"


def window_records(name):
    with (RESULTS / name).open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    return [r for r in records if 4.4 - 1e-8 <= r["c"] <= 4.8 + 1e-8]


def main():
    for gamma in ("0.5", "0.75"):
        records = window_records(f"d{gamma}_rlad_n4000.jsonl")
        assert len(records) == 180
        failed = [r for r in records if not any(0 <= p <= 5 for p in r["passes"])]
        print(json.dumps({
            "damping": gamma, "graphs": len(records), "failures": len(failed),
            "minimum_raw_conflicts_on_failed_graphs": [min(r["raw_conf"]) for r in failed],
            "minimum_repaired_conflicts_on_failed_graphs": [min(r["rep_conf"]) for r in failed],
        }))
    # Fixed scalar cutoffs are the rounded median CPU DRR-BP times in the paper.
    for n, cutoff in ((1000, 4.2), (2000, 8.4), (4000, 16.8),
                      (8000, 39.6), (16000, 85.1)):
        records = window_records(f"avnb10_n{n}.jsonl")
        assert len(records) == 180
        successes = sum(r["success"] and r["seconds"] <= cutoff for r in records)
        print(json.dumps({"n": n, "cpu_cutoff_seconds": cutoff,
                          "antivoter_successes": successes, "graphs": len(records)}))


if __name__ == "__main__":
    main()
