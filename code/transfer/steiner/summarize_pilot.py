"""Instance-paired descriptive summaries of the first local PCST screen."""
import json
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parent


def summarize(records, arm, baseline_arm='one_long'):
    differences, wins, ties, losses = [], 0, 0, 0
    baseline_valid = candidate_valid = both_invalid = 0
    for record in records:
        baseline = record['arms'][baseline_arm]['objective']
        candidate = record['arms'][arm]['objective']
        baseline_valid += baseline is not None
        candidate_valid += candidate is not None
        if baseline is None and candidate is None:
            both_invalid += 1
            ties += 1
            continue
        if baseline is None:
            wins += 1
            continue
        if candidate is None:
            losses += 1
            continue
        delta = (candidate - baseline) / max(abs(baseline), 1e-9)
        differences.append(delta * 100)
        if abs(delta) <= 1e-7:
            ties += 1
        elif delta < 0:
            wins += 1
        else:
            losses += 1
    rng = random.Random(71625)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000)) if differences else []
    return {'instances': len(records), 'wins_ties_losses': [wins, ties, losses],
            'valid_baseline': baseline_valid, 'valid_candidate': candidate_valid,
            'both_invalid': both_invalid, 'objective_comparison_pairs': len(differences),
            'mean_objective_change_percent': statistics.mean(differences) if differences else None,
            'median_objective_change_percent': statistics.median(differences) if differences else None,
            'descriptive_bootstrap_mean_95_interval': [means[49], means[1949]] if means else None,
            'median_seconds_candidate': statistics.median(r['arms'][arm]['seconds'] for r in records),
            'median_seconds_baseline': statistics.median(r['arms'][baseline_arm]['seconds'] for r in records)}


def main():
    records = [json.loads(line) for line in (ROOT / 'results/heldout.jsonl').read_text().splitlines()]
    assert len(records) == 66 and len({r['id'] for r in records}) == 66
    assert all(a['updates'] == 1000 for r in records for a in r['arms'].values())
    results = {}
    for group in ('all', 'synthetic', 'KP'):
        subset = records if group == 'all' else [r for r in records if r['family'] == group]
        results[group] = {arm: summarize(subset, arm) for arm in ('native_early_stop', 'four_same_rate', 'four_rate_portfolio')}
        results[group]['portfolio_vs_four_same_rate'] = summarize(subset, 'four_rate_portfolio', 'four_same_rate')
    report = {'note': 'Lower objective is better. Root/depth fixed across arms; no added damping/repair. Wins prefer feasibility then objective; objective changes use only pairs valid in both arms, with separate validity counts.',
              'selected_rate': json.loads((ROOT / 'results/selected-rate.json').read_text()),
              'comparisons': results}
    (ROOT / 'results/pilot-summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
