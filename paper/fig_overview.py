"""Overview figure: window success vs N, and time to coloring vs N.
Numbers copied from tab:baselines, tab:scaling and tab:time of the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Serif",
                     "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42})
NS = [250, 500, 1000, 2000, 4000, 8000, 16000]
N4 = [1000, 2000, 4000, 8000, 16000]

succ = [
    ("DRR-BP (ours), fixed budget", NS, [97.8, 97.2, 98.9, 97.8, 98.9, 93.9, 93.3], dict(color="k", marker="o", lw=2.2)),
    ("antivoter, CPU at GPU DRR-BP time", N4, [92.8, 55.0, 11.7, 0, 0], dict(color="tab:purple", marker="v")),
    ("antivoter, up to $500000N$ steps (no time cap)", N4, [100, 99.4, 100, 98.3, 96.1], dict(color="tab:purple", marker="v", ls="--", mfc="white")),
    ("TabuCol, 60 s", NS, [100, 99.4, 80.6, 22.8, 1.7, 0, 0], dict(color="tab:blue", marker="s")),
    ("parallel TabuCol, 16$\\times$10 s", [1000, 2000, 4000], [94.4, 21.1, 0], dict(color="tab:cyan", marker="s", mfc="white")),
    ("HEA (tuned), 60 s", [1000, 2000, 4000], [75.0, 28.9, 4.4], dict(color="tab:orange", marker="^")),
    ("HEAD, 60 s", [1000, 2000, 4000, 8000], [91.7, 40.0, 10.6, 0], dict(color="tab:red", marker="D")),
    ("Kissat, 300 s", [250, 500, 1000, 2000, 4000], [100, 100, 67.8, 25.0, 6.7], dict(color="tab:green", marker="x")),
]

tim = [
    ("DRR-BP (ours), GPU (solver)", N4, [0.28, 0.30, 0.35, 0.57, 1.04], dict(color="k", marker="o", lw=2.2)),
    ("DRR-BP, CPU, 1 thread (30 graphs/size)", N4, [4.2, 8.4, 16.8, 39.6, 85.1], dict(color="k", marker="o", ls="--", mfc="white")),
    ("antivoter, median", N4, [0.05, 0.26, 1.11, 4.72, 13.9], dict(color="tab:purple", marker="v")),
    ("antivoter, 90% colored", N4, [0.24, 1.36, 5.68, 24.6, 144], dict(color="tab:purple", marker="v", ls="--", mfc="white")),
    ("TabuCol, median", [1000, 2000, 4000], [3.41, 9.88, 29.9], dict(color="tab:blue", marker="s")),
    ("HEAD, median", [1000, 2000, 4000], [1.05, 11.9, 38.2], dict(color="tab:red", marker="D")),
]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.4))
for lab, x, y, kw in succ:
    a.plot(x, y, label=lab, ms=4, **kw)
a.set_xscale("log"); a.set_xticks(NS); a.set_xticklabels(["250", "500", "1k", "2k", "4k", "8k", "16k"])
a.set_xlabel("vertices $N$"); a.set_ylabel("window graphs colored (%)")
a.set_ylim(-3, 103); a.grid(alpha=0.3)
a.set_title("(a) success, $4.4\\leq c\\leq 4.8$")
a.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)

for lab, x, y, kw in tim:
    if lab.startswith(("TabuCol", "HEAD")):
        b.plot(x, y, label=lab, ms=4, **{**kw, "ls": ":", "mfc": "white"})
        # The N=1000 median has >50% success; later medians are censored.
        b.plot(x[:1], y[:1], ms=4, **kw)
    else:
        b.plot(x, y, label=lab, ms=4, **kw)
b.axhline(60, color="gray", lw=0.8, ls=":")
b.text(1050, 70, "60 s (local-search budget)", fontsize=6.5, color="gray")
b.set_xscale("log"); b.set_yscale("log")
b.set_xticks(N4); b.set_xticklabels(["1k", "2k", "4k", "8k", "16k"])
b.set_xlabel("vertices $N$"); b.set_ylabel("seconds per graph")
b.grid(alpha=0.3, which="both")
b.set_title("(b) time to a coloring")
b.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
fig.tight_layout()
fig.savefig("fig_overview.pdf", bbox_inches="tight")
