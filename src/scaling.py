"""Equivalent local benchmark workloads with a common projected input."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd
import polars as pl
import psutil

from pipeline import aggregate_pandas, aggregate_polars, write_json


SCALES = ((25, 43), (50, 85), (100, 170))
JOIN_COLUMNS = ['CERT', 'REPDTE', 'ASSET', 'EQ']
GROUP_KEYS = ['REPDTE', 'BKCLASS']
OUTPUT = [*GROUP_KEYS, 'n', 'assets', 'capital']


def measure(query, repeats=3):
    query()  # Untimed warm-up. No explicit result caching.
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        value = query()
        timings.append(perf_counter() - start)
    return value, {'runs_s': timings, 'median_s': median(timings)}


def compare(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-10, atol=1e-12)


def benchmark_inputs(raw, work):
    source = pl.scan_parquet(work / 'financials.parquet')
    quarters = source.select('REPDTE').unique().sort('REPDTE').collect().to_series().to_list()
    assert len(quarters) == SCALES[-1][1]
    dim = work / 'bench_institutions.parquet'
    classes = (pl.read_parquet(raw / 'institutions.parquet', columns=['CERT', 'BKCLASS'])
               .with_columns(pl.col('BKCLASS').str.strip_chars().replace('', None)))
    assert not classes['CERT'].is_duplicated().any()
    classes.write_parquet(dim, compression='snappy')
    subsets = {}
    for scale, n_quarters in SCALES:
        subset = work / f'bench_financials_{scale}.parquet'
        source.filter(pl.col('REPDTE') <= quarters[n_quarters - 1]).select(JOIN_COLUMNS).sink_parquet(
            subset, compression='snappy')
        subsets[scale] = (subset, n_quarters, quarters[n_quarters - 1])
    return dim, subsets


def join_pandas(path, dim):
    values = pd.read_parquet(path, columns=JOIN_COLUMNS)
    values = values.loc[values.ASSET.gt(0)].merge(pd.read_parquet(dim), on='CERT', how='left')
    values['BKCLASS'] = values.BKCLASS.fillna('UNKNOWN')
    values['capital'] = values.EQ / values.ASSET
    return values.groupby(GROUP_KEYS, as_index=False).agg(n=('ASSET', 'size'), assets=('ASSET', 'sum'),
                                                         capital=('capital', 'mean'))[OUTPUT]


def join_polars(path, dim):
    return (pl.scan_parquet(path).filter(pl.col('ASSET') > 0)
            .join(pl.scan_parquet(dim), on='CERT', how='left')
            .with_columns(pl.col('BKCLASS').fill_null('UNKNOWN'))
            .group_by(GROUP_KEYS).agg(pl.len().alias('n'), pl.col('ASSET').sum().alias('assets'),
                                       (pl.col('EQ') / pl.col('ASSET')).mean().alias('capital'))
            .sort(GROUP_KEYS).select(OUTPUT))


def local_benchmarks(work, evidence, dim, subsets):
    path = work / 'financials.parquet'
    pd_result, pd_time = measure(lambda: aggregate_pandas(path))
    pl_result, pl_time = measure(lambda: aggregate_polars(path).collect(engine='streaming').to_pandas())
    compare(pd_result, pl_result)
    pl_result.to_parquet(evidence / 'quarter_aggregates.parquet', index=False)
    result = {
        'aggregate': {'groups': len(pl_result), 'pandas': pd_time, 'polars': pl_time},
        'join': {}, 'polars_threads': pl.thread_pool_size(), 'ram_gib': psutil.virtual_memory().total / 2**30,
    }
    for scale, (subset, n_quarters, last_q) in subsets.items():
        pd_result, pd_time = measure(lambda: join_pandas(subset, dim))
        pl_result, pl_time = measure(lambda: join_polars(subset, dim).collect(engine='streaming').to_pandas())
        compare(pd_result, pl_result)
        pl_result.to_parquet(evidence / f'join_aggregates_{scale}.parquet', index=False)
        result['join'][str(scale)] = {
            'quarters': n_quarters, 'last_quarter': last_q, 'input_rows': pl.scan_parquet(subset).select(pl.len()).collect().item(),
            'groups': len(pl_result), 'pandas': pd_time, 'polars': pl_time,
        }
    (evidence / 'polars_join_plan.txt').write_text(join_polars(subsets[100][0], dim).explain(), encoding='utf-8')
    (evidence / 'polars_plan.txt').write_text(aggregate_polars(path).explain(), encoding='utf-8')
    write_json(evidence / 'local_benchmarks.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    print(local_benchmarks(args.work, args.evidence, *benchmark_inputs(args.raw, args.work)))
