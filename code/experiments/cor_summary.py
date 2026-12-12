"""Summaries of results/cor: BP component study (variant ladder) and TabuCol vs the system at equal time.

  python experiments/cor_summary.py [results/cor]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results/cor"
SIZES = [250, 500, 1000, 2000, 4000]
BIG = [8000, 16000]
WIN = lambda c: 4.3 <= c <= 4.9
ARMS = [("d0_r0", "vanilla BP"), ("d0.5_r0", "+ damping"), ("d0_rlad", "+ reinforcement"),
        ("d0.25_rlad", "damp 0.25 + reinf."), ("d0.5_rlad", "damp 0.5 + reinf. (system)"),
        ("d0.75_rlad", "damp 0.75 + reinf."), ("d0.9_rlad", "damp 0.9 + reinf.")]


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def ladder():
    print("BP component study: % graphs colored [no repair | P=5 repair];  best-restart conflict fraction "
          "of the decode (mean over graphs, %)")
    sys_rec = {}
    for tag, name in ARMS:
        rows = []
        for n in SIZES + (BIG if tag == "d0.5_rlad" else []):
            recs = load(f"{R}/{tag}_n{n}.jsonl")
            if not recs:
                continue
            if tag == "d0.5_rlad":
                sys_rec.update({(r["n"], r["c"], r["i"]): r for r in recs})
            cell = []
            for band in (True, False):
                rr = [r for r in recs if WIN(r["c"]) == band]
                if not rr:
                    cell.append("     -      ")
                    continue
                p0 = np.mean([any(k == 0 for k in r["passes"]) for r in rr]) * 100
                p5 = np.mean([any(0 <= k <= 5 for k in r["passes"]) for r in rr]) * 100
                cf = np.mean([min(r["raw_conf"]) / max(r["m"], 1) for r in rr]) * 100
                cell.append(f"{p0:5.1f}|{p5:5.1f} {cf:5.2f}% ({len(rr)})")
            rows.append(f"  N={n:<5} window {cell[0]:<26} outside {cell[1]}")
        print(f"{name}")
        print("\n".join(rows))
    return sys_rec


def tabu(sys_rec, prefix="tabu10", name="TabuCol"):
    print(f"\n{name} (one core, one run, 60 s cap) vs the system (GPU, 10 restarts) on the same graphs")
    print(f"  % colored: system | {name} within system's time | 10x | 60 s;  median s to color: system, {name}")
    for n in SIZES + BIG:
        recs = load(f"{R}/{prefix}_n{n}.jsonl")
        for band in (True, False):
            rr = [r for r in recs if WIN(r["c"]) == band]
            if not rr:
                continue
            s_ok, t1, t10, t60, s_t, t_t = [], [], [], [], [], []
            for r in rr:
                s = sys_rec.get((r["n"], r["c"], r["i"]))
                if s is None:
                    continue
                ok = any(0 <= k <= 5 for k in s["passes"])
                s_ok.append(ok)
                if ok:
                    s_t.append(s["seconds"])
                tt = r["seconds"] if r["success"] else np.inf
                t1.append(tt <= s["seconds"]); t10.append(tt <= 10 * s["seconds"]); t60.append(r["success"])
                if r["success"]:
                    t_t.append(r["seconds"])
            if not s_ok:
                print(f"  N={n:<5} {'window' if band else 'outside'}: {len(rr)} TabuCol graphs, system arm not yet run")
                continue
            pc = lambda x: 100 * np.mean(x)
            med = lambda x: f"{np.median(x):.3g}" if x else "-"
            print(f"  N={n:<5} {'window ' if band else 'outside'} ({len(s_ok):3d} graphs): "
                  f"{pc(s_ok):5.1f} | {pc(t1):5.1f} | {pc(t10):5.1f} | {pc(t60):5.1f}   "
                  f"median s {med(s_t)} vs {med(t_t)}")
    print(f"  per-density {name} colored within 60 s:")
    for n in SIZES + BIG:
        recs = load(f"{R}/{prefix}_n{n}.jsonl")
        if not recs:
            continue
        by = defaultdict(list)
        for r in recs:
            by[r["c"]].append(r["success"])
        print(f"   N={n:<5} " + "  ".join(f"{c:g}:{sum(v)}/{len(v)}" for c, v in sorted(by.items())))


def portfolio():
    print("\nParallel TabuCol (16 runs x 10 s, one per core), transition-window graphs colored:")
    for n in SIZES:
        recs = load(f"{R}/tabupf10_n{n}.jsonl")
        if not recs:
            continue
        by = defaultdict(list)
        for r in recs:
            by[r["c"]].append(r["success"])
        tot = sum(sum(v) for v in by.values()), sum(len(v) for v in by.values())
        print(f"   N={n:<5} " + "  ".join(f"{c:g}:{sum(v)}/{len(v)}" for c, v in sorted(by.items()))
              + f"   total {tot[0]}/{tot[1]}")


def heatune():
    fs = sorted(glob.glob(f"{R}/heatune_L*_p*.jsonl"))
    if not fs:
        return
    print("\nHEA tuning (development graphs, base seed 9, N=2000, c in 4.5/4.64/4.8, 10 each, 60 s): colored, median s")
    for f in fs:
        rr = load(f)
        ok = [r["seconds"] for r in rr if r["success"]]
        print(f"   {os.path.basename(f):<26} {len(ok)}/{len(rr)}   {np.median(ok) if ok else float('nan'):.3g}")


def scaling():
    print("\nSystem wall-clock per graph (median s: total incl. graph build | BP on GPU), window graphs")
    for n in SIZES + BIG:
        rr = [r for r in load(f"{R}/d0.5_rlad_n{n}.jsonl") if WIN(r["c"])]
        if rr:
            print(f"   N={n:<6} {np.median([r['seconds'] for r in rr]):6.2f} | {np.median([r['bp_seconds'] for r in rr]):6.2f}"
                  f"   max BP iters used (median) {np.median([max(r['iters']) for r in rr]):.0f}")


def budget():
    print("\nBudget: % colored (P=5) using the first K of 20 restarts and cap T (one 20-restart run per graph)")
    for n in SIZES + BIG:
        recs = load(f"{R}/budget_n{n}.jsonl")
        if not recs:
            continue
        Ts = recs[0]["checkpoints"]
        for band in (True, False):
            rr = [r for r in recs if WIN(r["c"]) == band]
            print(f"   N={n:<5} {'window ' if band else 'outside'}   " + "  ".join(f"T={T:<5}" for T in Ts))
            for K in (1, 5, 10, 20):
                cells = [100 * np.mean([any(0 <= k <= 5 for k in r["passes"][str(T)][:K]) for r in rr]) for T in Ts]
                print(f"        K={K:<3}          " + "  ".join(f"{x:6.1f} " for x in cells))


def other():
    print("\nOther graph families: graphs colored (of 30) by system | TabuCol 60 s | HEA 60 s  [any]")
    for fam in ("flat", "gnp", "reg"):
        for n in SIZES:
            if fam != "flat" and n == 250:
                continue
            res = {m: {(r["c"], r["i"]): r["success"] for r in load(f"{R}/other_{fam}_{m}_n{n}.jsonl")}
                   for m in ("system", "tabucol", "hea")}
            if not res["system"]:
                continue
            ps = sorted({c for c, _ in res["system"]})
            cells = []
            for c in ps:
                cnt = [sum(v for (cc, _), v in res[m].items() if cc == c) if any(cc == c for cc, _ in res[m]) else None
                       for m in ("system", "tabucol", "hea")]
                keys = {k for m in res for k in res[m] if k[0] == c}
                anyc = sum(any(res[m].get(k, False) for m in res) for k in keys)
                cells.append(f"{c:g}: " + "|".join("-" if x is None else str(x) for x in cnt) + f" [{anyc}]")
            print(f"   {fam:<4} N={n:<5} " + "   ".join(cells))


if __name__ == "__main__":
    sys_rec = ladder()
    tabu(sys_rec)
    tabu(sys_rec, "hea10", "HEA")
    heatune()
    tabu(sys_rec, "heabest10", "HEA (tuned)")
    portfolio()
    scaling()
    budget()
    other()
