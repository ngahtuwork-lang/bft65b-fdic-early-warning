"""Paired fresh-process timings for reading and building the same exact quarterly lag."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import polars as pl
import psutil

from development_fit import P


def measure(path, method, end):
    start = perf_counter()
    fields = ['CERT', 'REPDTE', 'EQ', 'ASSET']
    scan = pl.scan_parquet(path)
    source = scan.select(fields) if method == 'projected' else scan
    # Keep row filtering identical; vary only which columns cross materialization.
    query = source.filter(pl.col('REPDTE') <= end)
    frame = query.collect().select(fields)
    date = pl.col('REPDTE').str.to_date('%Y%m%d')
    base = frame.select('CERT', (date.dt.year()*4 + date.dt.quarter().cast(pl.Int32)).alias('q'),
                        pl.when(pl.col('ASSET') > 0).then(pl.col('EQ') / pl.col('ASSET')).alias('capital'))
    prior = base.select('CERT', (pl.col('q')+1).alias('q'), pl.col('capital').alias('previous'))
    result = base.join(prior, on=['CERT','q'], how='left', validate='1:1').sort(['CERT','q'])
    seconds = perf_counter()-start
    peak = getattr(psutil.Process().memory_info(), 'peak_wset', None)
    return dict(method=method, end=end, rows=len(result), seconds=seconds,
                peak_mib=peak / 2**20 if peak else None, threads=pl.thread_pool_size(),
                polars=pl.__version__, platform=platform.platform(), plan=query.explain(),
                digest=hashlib.sha256(result.hash_rows(seed=65).to_numpy().tobytes()).hexdigest())


def run(path, output):
    rows = []
    for end in (P['folds'][1][0], P['last_report']):
        for trial in range(4):
            order = ['projected','wide'] if trial % 2 == 0 else ['wide','projected']
            for position, method in enumerate(order):
                args = [sys.executable, __file__, str(path), '--method', method, '--end', end]
                row = json.loads(subprocess.check_output(args, text=True))
                rows.append(dict(trial=trial+1, position=position+1, **row))
        if len({row['digest'] for row in rows if row['end']==end}) != 1:
            raise ValueError('Lag output differs between runs')
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('financials', type=Path)
    parser.add_argument('--method', choices=['projected','wide'])
    parser.add_argument('--end')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.method:
        print(json.dumps(measure(args.financials, args.method, args.end)))
    else:
        run(args.financials, args.output)

