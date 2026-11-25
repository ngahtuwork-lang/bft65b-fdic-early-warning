from pathlib import Path
import pandas as pd
from p5_matched_validation import NAMES, CAP, score_folds
from supervisory_policy_vi import KEYS, load_window, cost_gate, grid
from threadpoolctl import threadpool_limits

def validation_cost_sensitivity(work, winner):
    """Evaluate the selected candidate on development folds at alternative review-cost ratios."""
    key = next(key for key, name in NAMES.items() if name == winner)
    with threadpool_limits(limits=1):
        scores = score_folds(Path(work), key).reset_index()
    _, outcomes = load_window(Path(work), scores.REPDTE.min(), scores.REPDTE.max())
    block = scores.merge(outcomes, on=KEYS + ['label'], validate='one_to_one')
    if len(block) != len(scores):
        raise ValueError('Validation outcomes did not match all scored reports.')
    results = []
    for ratio in (1000, 3000, 10000, 30000, 100000):
        cutoff = cost_gate(block, winner, CAP, ratio)
        row = grid(block, [winner], [CAP], cutoff)
        results.append(row.assign(ratio_usd=ratio, cutoff=cutoff))
    return pd.concat(results, ignore_index=True)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    import json
    from policy_artifacts import policy_directory
    winner = json.loads((policy_directory(args.work)/'lock.json').read_text())['rule']['model']
    table = validation_cost_sensitivity(args.work, winner)
    if args.output:
        table.to_csv(args.output, index=False)
    print(table[['ratio_usd','cutoff','reviews','caught','caught90','precision']].to_string(index=False))
