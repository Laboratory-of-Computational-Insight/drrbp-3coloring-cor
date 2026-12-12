"""Figures, table and headline numbers for the routing appendix, from routing_hard.py output.

Pipelines (each attempt: BP, then decoding, then repair; success = verified feasible plan):
  published   AMP-R as released: 100 buffered BP steps, its own refinement/LKH decoding, no repair
  native100   the same BP, framework decoding + min-conflicts repair
  native25    25 buffered steps,              framework decoding + repair
  damp25      25 damped steps,                framework decoding + repair
  reinf25     25 buffered reinforced steps,   framework decoding + repair
  ours25      DRR-BP: 25 damped reinforced steps, framework decoding + repair
Usage: python routing_paper.py RESULTS.jsonl OUTDIR
Writes OUTDIR/fig_routing_success.pdf, fig_routing_time.pdf, tab_routing.tex, routing_numbers.txt.
"""
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

PIPE = {'published': ('published', 'amp', 'raw'), 'native100': ('native100', 'mc', 'repaired'),
        'native25': ('native25', 'mc', 'repaired'), 'damp25': ('damp25', 'mc', 'repaired'),
        'reinf25': ('reinf25', 'mc', 'repaired'), 'ours25': ('ours25', 'mc', 'repaired')}
LABEL = {'published': 'AMP-R as published', 'native100': 'native 100', 'native25': 'native 25',
         'damp25': 'damping only', 'reinf25': 'reinforcement only', 'ours25': 'DRR-BP'}
# Categorical slots in fixed order (validated reference palette); markers give a second, print-safe encoding.
STYLE = {'ours25': ('#2a78d6', 'o', 2.4), 'published': ('#eb6834', 's', 1.6), 'native100': ('#1baf7a', '^', 1.3),
         'native25': ('#eda100', 'v', 1.3), 'damp25': ('#e87ba4', 'D', 1.3), 'reinf25': ('#008300', 'P', 1.3)}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def attempts(r, key):
    """[(seconds, success)] for the pipeline in attempt order; [] if the arm was not run."""
    arm, dec, stage = PIPE[key]
    out = []
    for x in r['arms'].get(arm, []):
        y = x.get(dec)
        if y is None:
            out.append((x['bp_s'], False))
        else:
            out.append((x['bp_s'] + y['decode_s'] + (y['repair_s'] if stage == 'repaired' else 0.),
                        y[stage] is not None))
    return out


def time_to_success(att):
    t = 0.
    for sec, ok in att:
        t += sec
        if ok:
            return t
    return math.inf


def wilson(k, n, z=1.96):
    if n == 0:
        return (0., 0.)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0., c - h), min(1., c + h)


def final_cost(r, key):
    arm, dec, _ = PIPE[key]
    c = r['cleaned'].get(f'{arm}/{dec}', {})
    xs = [v for v in (c.get('cost'), c.get('polished_cost')) if v]
    return min(xs) if xs else None


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return 1. if n == 0 else min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def style_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    recs = [r for r in map(json.loads, open(sys.argv[1])) if 'arms' in r]
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    keys = [k for k in PIPE if any(PIPE[k][0] in r['arms'] for r in recs)]
    cells = defaultdict(list)
    for r in recs:
        cells[(r['n'], r['tau'])].append(r)
    ns = sorted({n for n, _ in cells})
    taus = sorted({t for _, t in cells})
    lines = []

    # ---- success within the fixed budget, per size and load
    succ = {}
    for (n, tau), rs in cells.items():
        for k in keys:
            att = [attempts(r, k) for r in rs]
            att = [a for a in att if a]
            succ[n, tau, k] = (sum(any(ok for _, ok in a) for a in att), len(att),
                               sum(ok for a in att for _, ok in a), sum(len(a) for a in att),
                               st.mean(s for a in att for s, _ in a) if att else math.nan,
                               max((len(a) for a in att), default=0))
    fig, axes = plt.subplots(1, len(ns), figsize=(6.0, 2.8), sharey=True)
    axes = [axes] if len(ns) == 1 else axes
    for ax, n in zip(axes, ns):
        style_axes(ax)
        for k in keys:
            col, mk, lw = STYLE[k]
            ys = [100 * succ[n, t, k][0] / succ[n, t, k][1] for t in taus]
            ax.plot([100 * t for t in taus], ys, color=col, marker=mk, markersize=4, linewidth=lw,
                    label=LABEL[k], zorder=3 if k == 'ours25' else 2)
        ax.set_title(f'{n} customers', fontsize=9, color=INK)
        ax.set_xlabel('load: total demand / total capacity (%)', fontsize=8, color=INK)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel('instances with a feasible plan (%)', fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(out, 'fig_routing_success.pdf'))
    plt.close(fig)

    # ---- restart amplification: share solved vs wall-clock time, at the hardest loads
    hard = [t for t in taus if t >= 0.97] or taus[-2:]
    big = max(ns)
    fig, axes = plt.subplots(1, len(hard), figsize=(6.0, 2.7), sharey=True)
    axes = [axes] if len(hard) == 1 else axes
    for ax, tau in zip(axes, hard):
        style_axes(ax)
        rs = cells[big, tau]
        tmax = 0.
        for k in keys:
            tts = sorted(time_to_success(attempts(r, k)) for r in rs if attempts(r, k))
            fin = [t for t in tts if t < math.inf]
            total = max(sum(s for s, _ in attempts(r, k)) for r in rs if attempts(r, k))
            tmax = max(tmax, total)
            xs, ys = [0.1], [0.]
            for i, t in enumerate(fin, 1):
                xs += [t, t]
                ys += [ys[-1], 100 * i / len(tts)]
            xs.append(total)
            ys.append(ys[-1])
            col, mk, lw = STYLE[k]
            ax.plot(xs, ys, color=col, linewidth=lw, label=LABEL[k], zorder=3 if k == 'ours25' else 2)
        ax.set_xscale('log')
        ax.set_xlim(1, tmax * 1.05)
        ax.set_title(f'{big} customers, load {round(100 * tau)}%', fontsize=9, color=INK)
        ax.set_xlabel('seconds (log scale)', fontsize=8, color=INK)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel('instances solved so far (%)', fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(out, 'fig_routing_time.pdf'))
    plt.close(fig)

    # ---- table: per size and load
    abl = [k for k in ('native100', 'native25', 'damp25', 'reinf25') if k in keys]
    head = (r'$n$ & load & \multicolumn{2}{c}{AMP-R as published} & \multicolumn{3}{c}{DRR-BP} & '
            + r'\multicolumn{%d}{c}{ablations, solved} \\' % len(abl))
    sub = (r' & (\%) & per att. & solved & raw per att. & per att. & solved & '
           + ' & '.join({'native100': 'native 100', 'native25': 'native 25', 'damp25': 'damping',
                         'reinf25': 'reinf.'}[k] for k in abl) + r' \\')
    rows = []
    for n in ns:
        for t in taus:
            rs = cells[n, t]
            pub = succ.get((n, t, 'published'))
            ours = succ[n, t, 'ours25']
            raw = [ok for r in rs for x in r['arms']['ours25'] for ok in [x['mc']['raw'] is not None]]
            cell = [str(n), f'{round(100 * t)}',
                    f'{100 * pub[2] / pub[3]:.0f}' if pub else '--', f'{pub[0]}/{pub[1]}' if pub else '--',
                    f'{100 * st.mean(raw):.0f}', f'{100 * ours[2] / ours[3]:.0f}', f'{ours[0]}/{ours[1]}']
            cell += [f'{succ[n, t, k][0]}' for k in abl]
            rows.append(' & '.join(cell) + r' \\')
        rows.append(r'\addlinespace')
    with open(os.path.join(out, 'tab_routing.tex'), 'w') as f:
        f.write('\\begin{tabular}{@{}rr' + 'rr' + 'rrr' + 'r' * len(abl) + '@{}}\n\\toprule\n' + head + '\n'
                + r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-%d}' % (7 + len(abl)) + '\n' + sub
                + '\n\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\n\\end{tabular}\n')

    # ---- headline numbers
    for k in keys:
        att_s = [s for r in recs for s, _ in attempts(r, k)]
        lines.append(f'{k:10s} mean s/attempt {st.mean(att_s):6.2f}  (n=80: '
                     f'{st.mean(s for r in recs if r["n"] == 80 for s, _ in attempts(r, k)):6.2f}, n=40: '
                     f'{st.mean(s for r in recs if r["n"] == 40 for s, _ in attempts(r, k)) if any(r["n"] == 40 for r in recs) else math.nan:6.2f})'
                     f'  attempts {max(len(attempts(r, k)) for r in recs)}')
    for n in ns:
        for t in taus:
            parts = []
            for k in keys:
                s, m, a, A, sec, K = succ[n, t, k]
                lo, hi = wilson(s, m)
                parts.append(f'{k} {s}/{m} [{100 * lo:.0f},{100 * hi:.0f}] att {a}/{A}')
            lines.append(f'n={n} tau={t}: ' + '; '.join(parts))
    for other in ('published', 'native100', 'damp25', 'native25', 'reinf25'):
        if other not in keys:
            continue
        w = l = 0
        for r in recs:
            a = any(ok for _, ok in attempts(r, 'ours25'))
            b = any(ok for _, ok in attempts(r, other))
            w += a and not b
            l += b and not a
        gaps = [100 * (final_cost(r, 'ours25') - final_cost(r, other)) / final_cost(r, other)
                for r in recs if final_cost(r, 'ours25') and final_cost(r, other)]
        cw, cl = sum(g < -1e-9 for g in gaps), sum(g > 1e-9 for g in gaps)
        lines.append(f'DRR-BP vs {other}: solved only by DRR-BP {w}, only by {other} {l} (sign p={sign_p(w, l):.2g}); '
                     f'cost where both feasible ({len(gaps)} inst): median {st.median(gaps) if gaps else math.nan:+.2f}%, '
                     f'cheaper {cw}, dearer {cl} (sign p={sign_p(cw, cl):.2g})')
    # equal time: DRR-BP within the time of the first published attempt
    if 'published' in keys:
        for n in ns:
            for t in taus:
                rs = cells[n, t]
                b = [time_to_success(attempts(r, 'ours25')) <= attempts(r, 'published')[0][0] for r in rs]
                pb = [attempts(r, 'published')[0][1] for r in rs]
                lines.append(f'n={n} tau={t}: within the time of ONE published attempt: DRR-BP solves {sum(b)}/{len(rs)}, '
                             f'published {sum(pb)}/{len(rs)}')
    open(os.path.join(out, 'routing_numbers.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
