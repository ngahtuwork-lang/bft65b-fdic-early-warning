"""Point-in-time FDIC features and equivalent Polars and pandas pipelines."""
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from pipeline import FEATURES, mark_timing, at_risk, join_exact_year_lag
from temporal_upgrade import UP_RAW, UP_LEVELS, UP_LAGS, UP_EXPANDED

KEYS = ['CERT', 'REPDTE']
ROLLING = {
    'roa_mean_4q': ('roa', 'mean'),
    'roa_std_4q': ('roa', 'std'),
    'nim_mean_4q': ('nim', 'mean'),
    'nim_std_4q': ('nim', 'std'),
    'capital_min_4q': ('capital', 'min'),
    'liquidity_min_4q': ('liquidity', 'min'),
    'noncurrent_slope_4q': ('noncurrent', 'slope'),
    'roa_negative_count_4q': ('roa', 'negative_count'),
}
ALL_FEATURES = [*UP_EXPANDED, *ROLLING]
RAW_COLUMNS = list(dict.fromkeys([*KEYS, 'ASSET', 'EQ', 'DEP', 'CHBAL', 'SC', 'LNLSGR',
                                 'NCLNLS', 'LNATRES', 'ROA', *UP_LEVELS.values(),
                                 *(c for pair in UP_RAW.values() for c in pair)]))


def _polars_base(work, end):
    def ratio(top, bottom, extra=True):
        return pl.when((bottom > 0) & extra).then(top / bottom)

    asset, loans, dep = pl.col('ASSET'), pl.col('LNLSGR'), pl.col('DEP')
    panel = (pl.scan_parquet(work / 'financials.parquet').select(RAW_COLUMNS)
             .filter(pl.col('REPDTE') <= end)
             .with_columns(pl.col('REPDTE').str.strptime(pl.Date, '%Y%m%d').alias('report_on'))
             .join(pl.scan_parquet(work / 'failure_events.parquet')
                   .select('CERT', pl.col('failed_on').cast(pl.Date)), on='CERT', how='left', validate='m:1')
             .join(pl.scan_parquet(work / 'exits.parquet')
                   .select('CERT', pl.col('exit_on').cast(pl.Date)), on='CERT', how='left', validate='m:1'))
    panel = at_risk(mark_timing(panel))
    base = join_exact_year_lag(panel, panel).select(
        *KEYS, 'quarter_id', 'label', asset.log().alias('log_assets'),
        ratio(pl.col('EQ'), asset).alias('capital'), ratio(dep, asset).alias('deposits'),
        ratio(pl.col('CHBAL') + pl.col('SC'), asset).alias('liquidity'),
        ratio(loans, asset).alias('loans'), ratio(pl.col('NCLNLS'), loans).alias('noncurrent'),
        ratio(pl.col('LNATRES'), loans).alias('reserves'), pl.col('ROA').alias('roa'),
        (ratio(asset, pl.col('old_assets')) - 1).alias('growth_assets'),
        (ratio(dep, pl.col('old_deposits')) - 1).alias('growth_deposits'),
        *[ratio(pl.col(a), pl.col(b), True if a == 'LNLSNET' else pl.col(a) >= 0).alias(c)
          for c, (a, b) in UP_RAW.items()],
        *[pl.col(a).alias(c) for c, a in UP_LEVELS.items()])
    return base.with_columns((pl.col('capital') * pl.col('brokered_share')).alias('capital_brokered_interaction'))


def polars_features(work, end='20250630'):
    base = _polars_base(work, end)
    history = ['roa', 'nim', 'capital', 'liquidity', 'noncurrent']
    joined = base
    for lag in (1, 2, 3, 4):
        columns = UP_LAGS if lag in (1, 4) else history
        prior = base.select('CERT', (pl.col('quarter_id') + lag).alias('quarter_id'),
                            *[pl.col(c).alias(f'{c}_lag{lag}') for c in columns])
        joined = joined.join(prior, on=['CERT', 'quarter_id'], how='left', validate='m:1')
    rolling = []
    for name, (field, operation) in ROLLING.items():
        values = [pl.col(field), *(pl.col(f'{field}_lag{lag}') for lag in (1, 2, 3))]
        full = pl.all_horizontal(*(v.is_finite().fill_null(False) for v in values))
        sequence = pl.concat_list(values).list
        if operation == 'slope':
            statistic = sum(x * v for x, v in zip((1.5, .5, -.5, -1.5), values)) / 5
        elif operation == 'negative_count':
            statistic = sum((v < 0).cast(pl.Float64) for v in values)
        elif operation == 'std':
            statistic = sequence.std(ddof=0)
        else:
            statistic = getattr(sequence, operation)()
        rolling.append(pl.when(full).then(statistic).alias(name))
    joined = joined.with_columns(
        *[(pl.col(c) - pl.col(f'{c}_lag{lag}')).alias(f'{c}_change_{lag}q')
          for lag in (1, 4) for c in UP_LAGS], *rolling)
    return (joined.select(*KEYS, 'label',
                          *[pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c in ALL_FEATURES])
            .sort(['REPDTE', 'CERT']))


def pandas_features(work, end='20250630'):
    panel = pd.read_parquet(work / 'financials.parquet', columns=RAW_COLUMNS,
                            filters=[('REPDTE', '<=', end)])
    for source, date in [('failure_events', 'failed_on'), ('exits', 'exit_on')]:
        dim = pd.read_parquet(work / f'{source}.parquet', columns=['CERT', date])
        panel = panel.merge(dim, how='left', on='CERT', validate='many_to_one')
    report = pd.to_datetime(panel.REPDTE, format='%Y%m%d')
    valid = ~(panel.failed_on.le(report) | panel.exit_on.lt(report))
    panel = panel.loc[valid].copy()
    report = report.loc[valid]
    panel['quarter_id'] = (report.dt.year * 4 + report.dt.quarter).astype('int32')
    panel['label'] = panel.failed_on.le(report + pd.DateOffset(years=1)).astype('int8')
    base = panel.set_index(['CERT', 'quarter_id']).sort_index()

    def divide(a, b):
        return a / b.where(b.gt(0))

    def lag(series, quarters):
        cert, q = series.index.levels
        index = series.index.set_levels(q + quarters, level='quarter_id')
        return pd.Series(series.to_numpy(), index=index).reindex(base.index)

    x = base[['REPDTE', 'label']].copy()
    x['log_assets'] = np.log(base.ASSET)
    x['capital'] = divide(base.EQ, base.ASSET)
    x['deposits'] = divide(base.DEP, base.ASSET)
    x['liquidity'] = divide(base.CHBAL + base.SC, base.ASSET)
    x['loans'] = divide(base.LNLSGR, base.ASSET)
    x['noncurrent'] = divide(base.NCLNLS, base.LNLSGR)
    x['reserves'] = divide(base.LNATRES, base.LNLSGR)
    x['roa'] = base.ROA
    for output, source in [('growth_assets', 'ASSET'), ('growth_deposits', 'DEP')]:
        x[output] = divide(base[source], lag(base[source], 4)) - 1
    for output, (a, b) in UP_RAW.items():
        x[output] = divide(base[a] if a == 'LNLSNET' else base[a].where(base[a].ge(0)), base[b])
    for output, source in UP_LEVELS.items():
        x[output] = base[source]
    x['capital_brokered_interaction'] = x.capital * x.brokered_share
    for quarters in (1, 4):
        for field in UP_LAGS:
            x[f'{field}_change_{quarters}q'] = x[field] - lag(x[field], quarters)
    histories = {field: np.column_stack([x[field], *(lag(x[field], q) for q in (1, 2, 3))])
                 for field, _ in set(ROLLING.values())}
    for name, (field, operation) in ROLLING.items():
        values = histories[field]
        full = np.isfinite(values).all(axis=1)
        window = values[full]
        result = np.full(len(x), np.nan)
        if operation == 'slope':
            result[full] = (window * [1.5, .5, -.5, -1.5]).sum(axis=1) / 5
        elif operation == 'negative_count':
            result[full] = (window < 0).sum(axis=1)
        else:
            result[full] = getattr(window, operation)(axis=1)
        x[name] = result
    x[ALL_FEATURES] = x[ALL_FEATURES].replace([np.inf, -np.inf], np.nan)
    return (x.reset_index(level='CERT')[KEYS + ['label', *ALL_FEATURES]]
            .sort_values(['REPDTE', 'CERT'], ignore_index=True))


def verify_features(work, frame):
    reference_features = pd.read_parquet(work / 'model_features.parquet',
                               filters=[('REPDTE', '<=', frame.REPDTE.max())])
    reference_features = reference_features.sort_values(['REPDTE', 'CERT'], ignore_index=True)
    pd.testing.assert_frame_equal(frame[KEYS + ['label', *FEATURES]], reference_features,
                                  check_dtype=False, rtol=1e-10, atol=1e-12)
    assert not frame.duplicated(KEYS).any()
    assert not np.isinf(frame[ALL_FEATURES].to_numpy()).any()


def write_features(work, path):
    frame = polars_features(work).collect().to_pandas()
    verify_features(work, frame)
    temporary = path.with_suffix('.tmp')
    frame.to_parquet(temporary, index=False, compression='snappy')
    temporary.replace(path)
    return frame
