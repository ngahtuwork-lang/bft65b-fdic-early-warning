"""Benchmark the feature pipeline in isolated processes, with output parity."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
import psutil

from supervision_features import RAW_COLUMNS, polars_features, pandas_features


BENCHMARK_ENDS = ('19940630', '20050630', '20250630')


def worker(engine, work, end, destination):
    initial_rss = psutil.Process().memory_info().rss
    start = perf_counter()
    if engine == 'Polars':
        frame = polars_features(work, end).collect()
        frame.write_parquet(destination, compression='snappy')
        rows = frame.height
    else:
        frame = pandas_features(work, end)
        frame.to_parquet(destination, index=False, compression='snappy')
        rows = len(frame)
    elapsed = perf_counter() - start
    memory = psutil.Process().memory_info()
    peak = getattr(memory, 'peak_wset', None)
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    print(json.dumps(dict(seconds=elapsed, rows=rows, peak_rss_mib=peak / 2**20,
                          initial_rss_mib=initial_rss / 2**20)), flush=True)


def assert_parity(a, b):
    from polars.testing import assert_frame_equal
    assert_frame_equal(pl.read_parquet(a), pl.read_parquet(b), check_dtypes=False,
                       rel_tol=1e-10, abs_tol=1e-12)


def compare_scans(raw, work, output):
    paths = sorted((raw / 'financials').glob('REPDTE=*.parquet'))
    chosen = [path for path in paths if path.stem.removeprefix('REPDTE=').startswith('2025')]
    columns = ['CERT', 'REPDTE', 'ASSET', 'EQ']

    def scan(selected):
        return pl.concat([pl.scan_parquet(path).select(
            pl.col('CERT').cast(pl.Int64), pl.col('REPDTE').cast(pl.String),
            pl.col('ASSET', 'EQ').cast(pl.Float64)) for path in selected])

    queries = {
        'Danh sách toàn bộ tệp': scan(paths).filter(pl.col('REPDTE').str.starts_with('2025')),
        'Chỉ liệt kê 4 tệp năm 2025': scan(chosen).filter(pl.col('REPDTE').str.starts_with('2025')),
    }
    from polars.testing import assert_frame_equal
    assert_frame_equal(*(q.collect().sort(columns[:2]) for q in queries.values()))
    records = []
    for label, query in queries.items():
        for repetition in range(5):
            start = perf_counter()
            rows = query.collect().height
            records.append(dict(experiment='Tệp theo quý', variant=label, repetition=repetition + 1,
                                seconds=perf_counter() - start, rows=rows,
                                files=len(chosen) if label.startswith('Chỉ') else len(paths)))
    scan = pl.scan_parquet(work / 'financials.parquet')
    predicate = pl.col('REPDTE').is_between(pl.lit('20250101'), pl.lit('20251231'))
    projected = scan.filter(predicate).select(columns)
    experiments = {
        'Chọn cột': {'Tất cả cột rồi chọn': lambda: scan.filter(predicate).collect().select(columns),
                     'Chỉ đọc 4 cột': lambda: projected.collect()},
        'Lọc sớm': {'Lọc sau khi đọc': lambda: scan.select(columns).collect().filter(predicate),
                    'Lọc ở truy vấn đọc': lambda: projected.collect()},
    }
    for experiment, strategies in experiments.items():
        assert_frame_equal(*(f().sort(columns[:2]) for f in strategies.values()))
        for repetition in range(5):
            sequence = list(strategies) if repetition % 2 == 0 else list(reversed(strategies))
            for variant in sequence:
                start = perf_counter()
                rows = strategies[variant]().height
                records.append(dict(experiment=experiment, variant=variant, repetition=repetition + 1,
                                    seconds=perf_counter() - start, rows=rows, files=1))
    pd.DataFrame(records).to_csv(output / 'scan_trials.csv', index=False)
    (output / 'scan_plan.txt').write_text(projected.explain(optimized=True), encoding='utf-8')
    (output / 'feature_plan.txt').write_text(polars_features(work).explain(optimized=True), encoding='utf-8')


def run_benchmark(raw, work, output):
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(POLARS_MAX_THREADS='4', ARROW_NUM_THREADS='4', OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUTF8='1')
    data = []
    for end in BENCHMARK_ENDS:
        first_outputs = {}
        for run in range(3):
            order = ['Polars', 'Pandas'] if run % 2 == 0 else ['Pandas', 'Polars']
            for engine in order:
                path = output / f'bench_{end}_{engine}.parquet'
                process = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), engine, str(work), end, str(path)],
                    env=env, capture_output=True, text=True, encoding='utf-8')
                if process.returncode:
                    raise RuntimeError(process.stdout + process.stderr)
                stats = json.loads(process.stdout)
                data.append(dict(end=end, engine=engine, trial=run + 1, **stats))
                if not run:
                    first_outputs[engine] = path
            if not run:
                assert_parity(first_outputs['Polars'], first_outputs['Pandas'])
                print(f'Feature parity | {end} | {stats["rows"]:,} rows', flush=True)
        for path in first_outputs.values():
            path.unlink()
    trials = pd.DataFrame(data)
    trials.to_csv(output / 'benchmark_trials.csv', index=False)
    (trials.groupby(['end', 'engine', 'rows'], as_index=False)
     .agg(median_seconds=('seconds','median'), min_seconds=('seconds','min'),
          max_seconds=('seconds','max'), median_peak_mib=('peak_rss_mib','median'),
          baseline_mib=('initial_rss_mib','median'))
     .to_csv(output / 'benchmark_summary.csv', index=False))
    compare_scans(raw, work, output)
    return record_benchmark_config(output)


def record_benchmark_config(output):
    config = dict(python=sys.version.split()[0], platform=platform.platform(), pandas=pd.__version__,
                  polars=pl.__version__, logical_cpus=os.cpu_count(), ram_gib=psutil.virtual_memory().total / 2**30,
                  columns_read=len(RAW_COLUMNS), trials=3,
                  polars_threads=4, cache='OS file cache left intact; engines alternate')
    (output / 'benchmark_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=['Pandas', 'Polars'])
    parser.add_argument('work', type=Path)
    parser.add_argument('end')
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    worker(args.engine, args.work, args.end, args.destination)
