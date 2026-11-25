"""Run supplementary checks on dated development extracts and saved validation scores."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from development_evaluate import availability, metrics, shortlist
from development_fit import KEY, P, PROTOCOL, digest, guard
from supervision_features import polars_features
from supervision_models import model_config
from supervisory_policy_vi import MODELS
from temporal_upgrade import UP_EXPANDED


def texas_proxy(frame):
    """Monotone bounded rank score. Missing components leave the score undefined."""
    stocks = frame[['NCLNLS', 'ORE', 'LNATRES']]
    valid = stocks.ge(0).all(axis=1) & np.isfinite(stocks).all(axis=1) & np.isfinite(frame.EQ)
    burden = frame.NCLNLS + frame.ORE
    buffer = frame.EQ + frame.LNATRES
    risk = burden.div((burden + buffer).where(valid & buffer.gt(0)))
    return risk.mask(valid & buffer.le(0), 1.0)


def capital_regimes(fin):
    rows = []
    for era, block in fin.groupby(np.where(fin.REPDTE.lt('19900101'), '1984-1989', '1990-2005')):
        for field in ['RBCRWAJ', 'RBC1AAJ']:
            value = block[field]
            zero = value.eq(0)
            rows.append(dict(era=era, field=field, reports=len(block), missing=value.isna().sum(),
                             zero=zero.sum(), zero_pct=100 * zero.mean(),
                             zero_positive_equity=(zero & block.EQ.gt(0)).sum(),
                             zero_negative_equity=(zero & block.EQ.lt(0)).sum()))
    return pd.DataFrame(rows)


def masked_scores(inputs):
    """Sensitivity only: mask the constant zero risk-capital series before 1990."""
    panel = polars_features(inputs, P['last_report']).collect().to_pandas()
    mask = panel.REPDTE.lt('19900101') & panel.total_risk_capital.eq(0)
    panel.loc[mask, 'total_risk_capital'] = np.nan
    blocks = []
    for fold, (end, start, stop) in enumerate(P['folds']):
        train = panel.loc[panel.REPDTE.le(end)]
        valid = panel.loc[panel.REPDTE.between(start,stop)]
        assert pd.Timestamp(end) + pd.DateOffset(years=1) < pd.Timestamp(start)
        estimator = model_config(MODELS[2])[0]
        with threadpool_limits(limits=3):
            estimator.fit(train[UP_EXPANDED], train.label)
            scores = estimator.predict_proba(valid[UP_EXPANDED])[:,1]
        blocks.append(valid[KEY].assign(fold=fold, HGB40_masked=scores))
    return pd.concat(blocks, ignore_index=True)


def benchmark(fin, scratch):
    # Distinct physical shards. Only this two-column aggregation is replicated.
    single = pl.from_pandas(fin[['REPDTE', 'ASSET']])
    base = single.group_by('REPDTE').agg(pl.len().cast(pl.Int64).alias('n'), pl.col('ASSET').sum()).sort('REPDTE')
    shards = []
    for i in range(8):
        path = scratch / f'part-{i}.parquet'
        single.write_parquet(path, compression='snappy')
        shards.append(path)
    def aggregate(scale):
        return (pl.scan_parquet(shards[:scale]).group_by('REPDTE')
                .agg(pl.len().cast(pl.Int64).alias('n'), pl.col('ASSET').sum()).sort('REPDTE').collect())
    times = {k: [] for k in (1, 2, 4, 8)}
    for k in times:
        aggregate(k)
    for order in [(1, 2, 4, 8), (8, 4, 2, 1), (2, 8, 1, 4)]:
        for k in order:
            start = perf_counter()
            result = aggregate(k)
            times[k].append(perf_counter() - start)
            assert result['REPDTE'].equals(base['REPDTE'])
            np.testing.assert_array_equal(result['n'], base['n'] * k)
            np.testing.assert_allclose(result['ASSET'], base['ASSET'] * k, rtol=1e-12, atol=0)
    return pd.DataFrame([dict(scale=k, rows=len(fin)*k, trials=len(t), median_s=median(t),
                              min_s=min(t), max_s=max(t), polars=pl.__version__,
                              threads=pl.thread_pool_size()) for k,t in times.items()])


def run(inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    names = ['financials', 'oof', 'failure_events', 'exits']
    paths = {n: inputs/(n+'.parquet') for n in names}
    audit = json.loads((inputs/'audit.json').read_text())
    if audit['protocol_sha256'] != digest(PROTOCOL):
        raise ValueError('Unexpected development protocol')
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        guard([*paths.values(), *(scratch/f'part-{i}.parquet' for i in range(8))])
        for name in ('financials', 'failure_events', 'exits'):
            if digest(paths[name]) != audit['manifest'][name]['sha256']:
                raise ValueError(f'Development extract changed: {name}')
        fin = pd.read_parquet(paths['financials'], columns=KEY+['NCLNLS','ORE','EQ','LNATRES','ASSET','RBC1AAJ','RBCRWAJ'])
        assert fin.REPDTE.max() == P['last_report'] and not fin.duplicated(KEY).any()
        scales = benchmark(fin, scratch)
    regimes = capital_regimes(fin)
    fin['proxy'] = texas_proxy(fin)
    oof = pd.read_parquet(paths['oof'], columns=KEY+['fold','label','HGB40'])
    x = oof.merge(fin[KEY+['proxy']], on=KEY, how='left', validate='1:1', indicator=True)
    assert x._merge.eq('both').all() and len(x) == audit['rows']
    x = x.merge(masked_scores(inputs), on=KEY+['fold'], how='left', validate='1:1')
    for name, date in [('failure_events','failed_on'), ('exits','exit_on')]:
        dim = pd.read_parquet(paths[name])
        assert dim[date].max() <= pd.Timestamp(P['last_outcome'])
        x = x.merge(dim, on='CERT', how='left', validate='m:1')
    x['report_on'] = pd.to_datetime(x.REPDTE)
    assert x.label.eq(x.failed_on.gt(x.report_on) & x.failed_on.le(x.report_on + pd.DateOffset(years=1))).all()
    x = availability(x, 45)
    x['imputed'] = x.proxy.isna()
    for fold, (end, start, stop) in enumerate(P['folds']):
        index = x.fold.eq(fold)
        assert x.loc[index,'REPDTE'].between(start,stop).all()
        fill = fin.loc[fin.REPDTE.le(end),'proxy'].median()
        assert np.isfinite(fill)
        x.loc[index,'proxy'] = x.loc[index,'proxy'].fillna(fill)
    rows = []
    for group, block in [('all', x), *x.groupby('fold', sort=True)]:
        for model in ['proxy','HGB40','HGB40_masked']:
            eligible = block.loc[block.eligible]
            assert np.isfinite(eligible[model]).all()
            m = metrics(block, shortlist(block,model,P['cap']))
            rows.append(dict(group=group, model=model, ap=average_precision_score(eligible.label,eligible[model]),
                             proxy_imputed=int(eligible.imputed.sum()), **m))
    regimes.to_csv(out/'capital_regimes.csv', index=False)
    scales.to_csv(out/'aggregation_scale.csv', index=False)
    pd.DataFrame(rows).to_csv(out/'distress_baseline.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.inputs, args.out)
