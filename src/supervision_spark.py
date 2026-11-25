"""Independently check Spark SQL parity for the 48-feature FDIC table."""
import contextlib
import json
import os
import sys
import tempfile
from time import perf_counter

import polars as pl

from supervision_features import ALL_FEATURES, KEYS, RAW_COLUMNS, ROLLING
from temporal_upgrade import UP_RAW, UP_LEVELS, UP_LAGS


def spark_features(spark, work, output):
    from pyspark.sql import Window, functions as F

    def read(path):
        return spark.read.parquet(path.resolve().as_uri())

    # Normalize dimension dates for Spark 3.5's Parquet reader.
    dims = []
    for table, field in [('failure_events', 'failed_on'), ('exits', 'exit_on')]:
        path = output / f'spark_{table}.parquet'
        pl.read_parquet(work / f'{table}.parquet').select('CERT', pl.col(field).cast(pl.Date)).write_parquet(path)
        dims.append(read(path))
    panel = (read(work / 'financials.parquet').select(*RAW_COLUMNS)
             .where(F.col('REPDTE') <= '20250630')
             .withColumn('report_on', F.to_date('REPDTE', 'yyyyMMdd'))
             .join(dims[0], 'CERT', 'left').join(dims[1], 'CERT', 'left')
             .where((F.col('failed_on').isNull() | (F.col('failed_on') > F.col('report_on')))
                    & (F.col('exit_on').isNull() | (F.col('exit_on') >= F.col('report_on'))))
             .withColumn('q', F.year('report_on') * 4 + F.quarter('report_on'))
             .withColumn('label', F.coalesce(F.col('failed_on') <= F.add_months('report_on', 12),
                                             F.lit(False)).cast('byte')))

    def ratio(top, bottom, restriction=True):
        return F.when((bottom > 0) & (F.lit(True) if restriction is True else restriction), top / bottom)

    bank = Window.partitionBy('CERT').orderBy('q')

    def prior(field, quarters):
        return F.max(field).over(bank.rangeBetween(-quarters, -quarters))

    def finite(c):
        return c.isNotNull() & ~F.isnan(c) & (F.abs(c) != float('inf'))

    asset, dep, loan = F.col('ASSET'), F.col('DEP'), F.col('LNLSGR')
    base = panel.select(*KEYS, 'q', 'label', F.log(asset).alias('log_assets'),
        ratio(F.col('EQ'), asset).alias('capital'), ratio(dep, asset).alias('deposits'),
        ratio(F.col('CHBAL') + F.col('SC'), asset).alias('liquidity'), ratio(loan, asset).alias('loans'),
        ratio(F.col('NCLNLS'), loan).alias('noncurrent'), ratio(F.col('LNATRES'), loan).alias('reserves'),
        F.col('ROA').alias('roa'), (ratio(asset, prior('ASSET', 4)) - 1).alias('growth_assets'),
        (ratio(dep, prior('DEP', 4)) - 1).alias('growth_deposits'),
        *[ratio(F.col(a), F.col(b), True if a == 'LNLSNET' else F.col(a) >= 0).alias(c)
          for c, (a,b) in UP_RAW.items()],
        *[F.col(a).alias(c) for c, a in UP_LEVELS.items()])
    base = base.withColumn('capital_brokered_interaction', F.col('capital') * F.col('brokered_share'))
    window = bank.rangeBetween(-3, 0)
    rolling = []
    for name, (field, operation) in ROLLING.items():
        value = F.when(finite(F.col(field)), F.col(field))
        if operation == 'slope':
            statistic = sum(F.lit(w) * v for w, v in zip((1.5, .5, -.5, -1.5),
                [F.col(field), *(prior(field, i) for i in (1,2,3))])) / 5
        elif operation == 'negative_count':
            statistic = F.sum((value < 0).cast('double')).over(window)
        else:
            statistic = {'mean': F.avg, 'std': F.stddev_pop, 'min': F.min}[operation](value).over(window)
        rolling.append(F.when(F.count(value).over(window) == 4, statistic).alias(name))
    wide = base.select('*',
        *[(F.col(field) - prior(field, lag)).alias(f'{field}_change_{lag}q')
          for lag in (1, 4) for field in UP_LAGS], *rolling)
    return wide.select(*KEYS, 'label', *[F.when(finite(F.col(c)), F.col(c)).alias(c) for c in ALL_FEATURES])


def run_spark_parity(work, output):
    from functools import reduce
    from pyspark.sql import SparkSession, functions as F

    os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
    scratch = output / 'spark-local'
    scratch.mkdir(exist_ok=True)
    os.environ.setdefault('SPARK_LOCAL_DIRS', str(scratch.resolve()))
    print('Starting local Spark session', flush=True)
    start = perf_counter()
    original_temp = tempfile.tempdir
    tempfile.tempdir = str(scratch.resolve())
    try:
        spark = (SparkSession.builder.master('local[2]').appName('FDIC Feature Parity')
                 .config('spark.ui.enabled','false').config('spark.sql.shuffle.partitions','8')
                 .config('spark.driver.memory','3g').config('spark.ui.showConsoleProgress','false')
                 .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1')
                 .config('spark.driver.extraJavaOptions', f'-Djava.io.tmpdir="{scratch.resolve()}"')
                 .getOrCreate())
    finally:
        tempfile.tempdir = original_temp
    startup = perf_counter() - start
    spark.sparkContext.setLogLevel('ERROR')
    try:
        print(f'Spark started in {startup:.2f}s', flush=True)
        actual = spark_features(spark, work, output)
        expected = spark.read.parquet((output / 'features.parquet').resolve().as_uri())
        with (output / 'spark_feature_plan.txt').open('w', encoding='utf-8') as plan:
            with contextlib.redirect_stdout(plan):
                actual.explain(mode='formatted')
        from pyspark import StorageLevel
        start = perf_counter()
        actual.persist(StorageLevel.DISK_ONLY)
        actual.count()  # Populate the cache for the complete feature frame.
        feature_seconds = perf_counter() - start
        matched = (actual.withColumn('a_present', F.lit(1)).alias('a')
                   .join(expected.withColumn('b_present', F.lit(1)).alias('b'), KEYS, 'full_outer'))
        checks = [F.col('a_present').isNull(), F.col('b_present').isNull(),
                  ~F.col('a.label').eqNullSafe(F.col('b.label'))]
        for field in ALL_FEATURES:
            a, b = F.col(f'a.{field}'), F.col(f'b.{field}')
            checks.append(~(a.eqNullSafe(b) | F.coalesce(
                F.abs(a - b) <= 1e-12 + 1e-10 * F.abs(b), F.lit(False))))
        start = perf_counter()
        result = matched.agg(F.count('*').alias('rows'),
                             F.sum(reduce(lambda a, b: a | b, checks).cast('long')).alias('mismatches')).first().asDict()
        result.update(seconds=perf_counter() - start, feature_seconds=feature_seconds,
                      startup_s=startup, features=len(ALL_FEATURES),
                      spark=spark.version, master=spark.sparkContext.master,
                      java=spark.sparkContext._jvm.java.lang.System.getProperty('java.version'))
        assert result['rows'] == expected.count() and result['mismatches'] == 0, result
        (output / 'spark_parity.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f'Spark parity: {result}', flush=True)
        return result
    finally:
        spark.stop()


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description='Run local Spark feature parity.')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_spark_parity(args.work, args.output)
