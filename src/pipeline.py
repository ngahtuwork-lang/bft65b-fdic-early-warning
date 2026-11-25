"""Shared panel features and benchmark aggregations."""
import json

import pandas as pd
import polars as pl

NUM = 'ASSET DEP DEPDOM EQ BRO CHBAL SC LNLSGR LNLSNET LNRE LNCI LNCON LNATRES NCLNLS P3ASSET P9ASSET NAASSET NTLNLS ORE NETINC INTINC EINTEXP NONII NONIX ELNATR ROA ROE NIMY RBC1AAJ RBCRWAJ'.split()
FEATURES = 'log_assets capital deposits liquidity loans noncurrent reserves roa growth_assets growth_deposits'.split()
SEED = 65


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False), encoding='utf-8')


def aggregate_polars(path):
    return (pl.scan_parquet(path).filter((pl.col('REPDTE') >= '20000101') & (pl.col('ASSET') > 0))
            .group_by('REPDTE').agg(pl.len().alias('n'), pl.col('ASSET').sum().alias('assets'),
                                    (pl.col('EQ') / pl.col('ASSET')).mean().alias('capital')).sort('REPDTE'))


def aggregate_pandas(path):
    frame = pd.read_parquet(path, columns=['REPDTE','ASSET','EQ'])
    frame = frame.loc[(frame.REPDTE >= '20000101') & (frame.ASSET > 0)].copy()
    frame['capital'] = frame.EQ / frame.ASSET
    return frame.groupby('REPDTE', as_index=False).agg(n=('ASSET','size'), assets=('ASSET','sum'), capital=('capital','mean'))


def mark_timing(panel):
    return panel.with_columns(
        (pl.col('failed_on') <= pl.col('report_on')).fill_null(False).alias('after_failure'),
        (pl.col('exit_on') < pl.col('report_on')).fill_null(False).alias('after_structural_exit'),
        pl.col('report_on').dt.offset_by('1y').alias('horizon'),
        (pl.col('report_on').dt.year().cast(pl.Int32)*4+pl.col('report_on').dt.quarter()).alias('quarter_id'))


def at_risk(panel):
    return panel.filter(~pl.col('after_failure') & ~pl.col('after_structural_exit')).with_columns(
        ((pl.col('failed_on') > pl.col('report_on')) & (pl.col('failed_on') <= pl.col('horizon'))).fill_null(False).cast(pl.Int8).alias('label'),
        pl.when(pl.col('failed_on').is_not_null()).then(pl.lit('failure'))
          .when(pl.col('exit_on').is_not_null()).then(pl.lit('other_structural_exit'))
          .otherwise(pl.lit('no_observed_exit')).alias('exit_audit'))


def join_exact_year_lag(panel, eligible):
    lag = panel.select('CERT',(pl.col('quarter_id')+4).alias('quarter_id'),pl.col('ASSET').alias('old_assets'),pl.col('DEP').alias('old_deposits'))
    return eligible.join(lag,on=['CERT','quarter_id'],how='left')


def features(work, evidence):
    panel = pl.scan_parquet(work / 'bank_quarter_panel.parquet')
    exits = json.loads((evidence / 'panel.json').read_text(encoding='utf-8'))
    eligible = panel.filter(pl.col('REPDTE') <= '20250630')
    def ratio(numerator, denominator):
        return pl.when(denominator > 0).then(numerator / denominator)
    asset, loans = pl.col('ASSET'), pl.col('LNLSGR')
    frame = join_exact_year_lag(panel, eligible).select(
        'CERT','REPDTE','label', asset.log().alias('log_assets'), ratio(pl.col('EQ'),asset).alias('capital'),
        ratio(pl.col('DEP'),asset).alias('deposits'), ratio(pl.col('CHBAL')+pl.col('SC'),asset).alias('liquidity'),
        ratio(loans,asset).alias('loans'),ratio(pl.col('NCLNLS'),loans).alias('noncurrent'),
        ratio(pl.col('LNATRES'),loans).alias('reserves'),pl.col('ROA').alias('roa'),
        (ratio(asset,pl.col('old_assets'))-1).alias('growth_assets'),
        (ratio(pl.col('DEP'),pl.col('old_deposits'))-1).alias('growth_deposits'))
    frame.sink_parquet(work / 'model_features.parquet',compression='snappy')
    feature_scan = pl.scan_parquet(work/'model_features.parquet')
    feature_audit = feature_scan.select(
        pl.len().alias('rows'), pl.struct('CERT','REPDTE').n_unique().alias('keys'),
        pl.col('label').null_count().alias('missing_labels'),
        pl.any_horizontal(pl.col(FEATURES).is_infinite()).sum().alias('infinite_rows'),
    ).collect().row(0, named=True)
    assert feature_scan.collect_schema().names() == ['CERT','REPDTE','label',*FEATURES]
    assert feature_audit['keys'] == feature_audit['rows'] and not feature_audit['missing_labels'] and not feature_audit['infinite_rows']
    exits['eligible_rows'] = feature_audit['rows']
    exits['feature_audit'] = feature_audit
    exits['feature_missing'] = feature_scan.select(pl.col(FEATURES).null_count()).collect().row(0,named=True)
    write_json(evidence / 'panel.json',exits)
    return exits
