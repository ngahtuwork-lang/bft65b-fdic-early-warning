"""Compare alarm thresholds forward in time on locked development predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from supervisory_policy_vi import ec_train_cut
from development_evaluate import availability, hits, metrics, shortlist
from development_fit import KEY, P, PROTOCOL, digest, guard


DELAY = 45
LEAD = 90
RATIO = 10_000
CASE_WEIGHTS = (10, 50, 100, 500)
MODEL = P['benchmark_policy_model']


def threshold(queue, min_lead, ratio, exposure_limit):
    # The helper's "timely" column is the event credited by the objective.
    credit = queue.label.eq(1) & queue.lead.ge(min_lead)
    return ec_train_cut(queue.assign(timely=credit), MODEL, ratio, exposure_limit)[0]


def compare(inputs, output):
    names = ('oof', 'failure_events', 'exits', 'resolution_cost')
    paths = [inputs / f'{name}.parquet' for name in names]
    audit = json.loads((inputs / 'audit.json').read_text())
    if audit['protocol_sha256'] != digest(PROTOCOL):
        raise ValueError('Development fold protocol has changed')
    guard(paths)
    for name, path in zip(names[1:], paths[1:]):
        if audit['manifest'][name]['sha256'] != digest(path):
            raise ValueError(f'Changed development extract: {name}')
    scores = pd.read_parquet(paths[0], columns=KEY+['label', 'fold', MODEL])
    if scores.duplicated(KEY).any() or not np.isfinite(scores[MODEL]).all():
        raise ValueError('Invalid development scores')
    for fold, (_, start, end) in enumerate(P['folds']):
        dates = scores.loc[scores.fold.eq(fold), 'REPDTE']
        if dates.min()!=start or dates.max()!=end or not dates.between(start,end).all():
            raise ValueError(f'Scores outside development fold {fold}')
    if len(scores)!=audit['rows'] or not scores.fold.isin(range(len(P['folds']))).all():
        raise ValueError('Unexpected development prediction rows')
    scores = scores.merge(pd.read_parquet(paths[1]), on='CERT', how='left', validate='m:1')
    scores = scores.merge(pd.read_parquet(paths[2]), on='CERT', how='left', validate='m:1')
    scores['report_on'] = pd.to_datetime(scores.REPDTE)
    expected = scores.failed_on.gt(scores.report_on) & scores.failed_on.le(
        scores.report_on+pd.DateOffset(years=1))
    if not expected.eq(scores.label.eq(1)).all():
        raise ValueError('Development labels disagree with event dates')
    scores = availability(scores, DELAY)
    costs = pd.read_parquet(paths[3]).set_index('CERT')
    # Use FDIC revised loss estimates only for the monetary scenarios.
    scores['loss_usd'] = scores.CERT.map(costs.COST.where(costs.COST.gt(0))) * 1000
    initial = scores.loc[scores.fold.eq(0)&scores.label.eq(1)].drop_duplicates('CERT')
    exposure_limit = initial.loss_usd.quantile(.95)
    assert np.isfinite(exposure_limit)

    rows = []
    for fold in range(1,len(P['folds'])):
        prior = scores.loc[scores.fold.lt(fold)]
        current = scores.loc[scores.fold.eq(fold)]
        matured = prior.report_on.max() + pd.DateOffset(years=1)
        assert matured < current.report_on.min()
        earlier_queue = shortlist(prior, MODEL, P['cap'])
        queue = shortlist(current, MODEL, P['cap'])
        rules = {
            'Cap only': None,
            'Any detection (USD scenario)': threshold(earlier_queue,0,RATIO,exposure_limit),
            '90-day detection (USD scenario)': threshold(earlier_queue,LEAD,RATIO,exposure_limit),
        }
        unit_loss = earlier_queue.assign(loss_usd=1.)
        for weight in CASE_WEIGHTS:
            # One missed early case costs as much as weight reviews, regardless of bank size.
            rules[f'90-day detection ({weight} reviews per case)'] = threshold(unit_loss,LEAD,1/weight,1.)
        eligible = current.loc[current.eligible]
        ap = average_precision_score(eligible.label,eligible[MODEL])
        cap_early = hits(queue).loc[lambda s: s.ge(LEAD)].index
        case_loss = current.loc[current.label.eq(1)].drop_duplicates('CERT').set_index('CERT').loss_usd
        for policy, cut in rules.items():
            alerts = queue if cut is None else queue.loc[queue[MODEL].ge(cut)]
            early = hits(alerts).loc[lambda s: s.ge(LEAD)].index
            assert early.isin(cap_early).all()
            forgone = case_loss.reindex(cap_early.difference(early))
            rows.append(dict(fold=fold,policy=policy,cutoff=cut,ap=ap,
                             tuning_label_end=matured.date(),assessment_start=current.report_on.min().date(),
                             **metrics(current,alerts),forgone_early_known_loss=int(forgone.notna().sum()),
                             forgone_early_exposure_usd=forgone.sum(min_count=1)))
    table = pd.DataFrame(rows)
    assert table.groupby('fold').ap.nunique().eq(1).all()
    table.to_csv(output,index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    compare(args.inputs,args.output)
