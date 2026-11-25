"""Validate local Spark SQL parity and demonstrate MLlib on development data."""
import argparse
import contextlib
import os
import shutil
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from pipeline import write_json
from scaling import GROUP_KEYS, JOIN_COLUMNS, OUTPUT, SCALES, compare, measure


def check_spark_features(spark, work):
    """Rebuild eligibility, labels and all ten features independently in Spark."""
    import polars as pl
    from functools import reduce
    from pyspark.sql import functions as F

    def read(name):
        return spark.read.parquet((work / name).resolve().as_uri())

    # Spark 3.5 accepts Parquet DATE; pandas source timestamps may use nanoseconds.
    for source, column in [('failure_events', 'failed_on'), ('exits', 'exit_on')]:
        (pl.read_parquet(work / f'{source}.parquet').select('CERT', pl.col(column).cast(pl.Date))
         .write_parquet(work / f'spark_{source}.parquet'))
    panel = (read('financials.parquet').withColumn('report_on', F.to_date('REPDTE', 'yyyyMMdd'))
             .join(read('spark_failure_events.parquet'), 'CERT', 'left')
             .join(read('spark_exits.parquet'), 'CERT', 'left'))
    panel = (panel.where((F.col('failed_on').isNull() | (F.col('failed_on') > F.col('report_on')))
                        & (F.col('exit_on').isNull() | (F.col('exit_on') >= F.col('report_on'))))
             .withColumn('quarter_id', F.year('report_on') * 4 + F.quarter('report_on'))
             .withColumn('label', F.coalesce(F.col('failed_on') <= F.add_months('report_on', 12), F.lit(False)).cast('byte')))
    lag = panel.select('CERT', (F.col('quarter_id') + 4).alias('quarter_id'),
                       F.col('ASSET').alias('old_assets'), F.col('DEP').alias('old_deposits'))
    frame = panel.where(F.col('REPDTE') <= '20250630').join(lag, ['CERT', 'quarter_id'], 'left')

    def ratio(top, bottom):
        return F.when(bottom > 0, top / bottom)

    asset, loans = F.col('ASSET'), F.col('LNLSGR')
    built = frame.select('CERT', 'REPDTE', 'label', F.log(asset).alias('log_assets'),
        ratio(F.col('EQ'), asset).alias('capital'), ratio(F.col('DEP'), asset).alias('deposits'),
        ratio(F.col('CHBAL') + F.col('SC'), asset).alias('liquidity'), ratio(loans, asset).alias('loans'),
        ratio(F.col('NCLNLS'), loans).alias('noncurrent'), ratio(F.col('LNATRES'), loans).alias('reserves'),
        F.col('ROA').alias('roa'), (ratio(asset, F.col('old_assets')) - 1).alias('growth_assets'),
        (ratio(F.col('DEP'), F.col('old_deposits')) - 1).alias('growth_deposits'))
    actual = built.withColumn('_present_actual', F.lit(1)).alias('a')
    expected = read('model_features.parquet').withColumn('_present_expected', F.lit(1)).alias('b')
    matched = actual.join(expected, ['CERT', 'REPDTE'], 'full_outer')
    bad = [F.col('_present_actual').isNull(), F.col('_present_expected').isNull(),
           ~F.col('a.label').eqNullSafe(F.col('b.label'))]
    for column in built.columns[3:]:
        a, b = F.col(f'a.{column}'), F.col(f'b.{column}')
        equal = a.eqNullSafe(b) | F.coalesce(F.abs(a - b) <= 1e-12 + 1e-10 * F.abs(b), F.lit(False))
        bad.append(~equal)
    stats = matched.agg(F.count('*').alias('rows'),
                        F.sum(F.when(reduce(lambda a, b: a | b, bad), 1).otherwise(0)).alias('mismatched_rows')).first().asDict()
    assert stats['rows'] == expected.count() and stats['mismatched_rows'] == 0, stats
    stats.update(features=10, relative_tolerance=1e-10, absolute_tolerance=1e-12)
    return stats


def run_spark(work, evidence, dim, subsets):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import Imputer, VectorAssembler
    from pyspark.sql import SparkSession, functions as F

    if not (os.environ.get('JAVA_HOME') or shutil.which('java')):
        raise RuntimeError('Install Java and set JAVA_HOME or put java on PATH before starting the kernel.')
    os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
    scratch = work / 'spark-local'
    scratch.mkdir(exist_ok=True)
    os.environ.setdefault('SPARK_LOCAL_DIRS', str(scratch.resolve()))

    start = perf_counter()
    spark = (SparkSession.builder.master('local[2]').appName('BFT65B FDIC')
             .config('spark.ui.enabled', 'false').config('spark.sql.shuffle.partitions', '4')
             .config('spark.ui.showConsoleProgress', 'false')
             .config('spark.driver.bindAddress', '127.0.0.1').getOrCreate())
    startup = perf_counter() - start
    spark.sparkContext.setLogLevel('ERROR')

    def read(path):
        return spark.read.parquet(path.resolve().as_uri())

    def summarise(frame, keys):
        return (frame.groupBy(*keys).agg(F.count('*').alias('n'), F.sum('ASSET').alias('assets'),
                                        F.avg(F.col('EQ') / F.col('ASSET')).alias('capital')).orderBy(*keys))

    def aggregate():
        frame = read(work / 'financials.parquet').where((F.col('REPDTE') >= '20000101') & (F.col('ASSET') > 0))
        return summarise(frame, ['REPDTE'])

    def join_query(path):
        frame = read(path).select(*JOIN_COLUMNS).where(F.col('ASSET') > 0)
        joined = frame.join(read(dim), 'CERT', 'left').fillna('UNKNOWN', subset=['BKCLASS'])
        return summarise(joined, GROUP_KEYS).select(*OUTPUT)

    def reference(name):
        return pd.read_parquet(evidence / name)

    def save_plan(name, query):
        with (evidence / name).open('w', encoding='utf-8') as output, contextlib.redirect_stdout(output):
            query.explain(mode='formatted')

    def collect(query):
        return query.toPandas(), query

    try:
        result = {'spark': spark.version, 'master': spark.sparkContext.master,
                  'java': spark.sparkContext._jvm.java.lang.System.getProperty('java.version'),
                  'startup_s': startup, 'join': {}}
        (data, query), result['aggregate'] = measure(lambda: collect(aggregate()))
        compare(data, reference('quarter_aggregates.parquet'))
        result['aggregate']['groups'] = len(data)
        save_plan('spark_plan.txt', query)
        for scale, (path, _, _) in subsets.items():
            (data, query), timing = measure(lambda: collect(join_query(path)))
            compare(data, reference(f'join_aggregates_{scale}.parquet'))
            result['join'][str(scale)] = {**timing, 'groups': len(data)}
            if scale == 100:
                save_plan('spark_join_plan.txt', query)

        result['feature_parity'] = check_spark_features(spark, work)
        columns = ['capital', 'roa', 'log_assets']
        imputed = [name + '_imputed' for name in columns]
        frame = read(work / 'model_features.parquet').select('REPDTE', 'label', *columns)
        train = frame.where(F.col('REPDTE') <= '20001231')
        val = frame.where(F.col('REPDTE').between('20020331', '20051231'))
        estimator = Pipeline(stages=[Imputer(inputCols=columns, outputCols=imputed, strategy='median'),
                    VectorAssembler(inputCols=imputed, outputCol='features'),
                    LogisticRegression(maxIter=20, regParam=.1)])
        start = perf_counter()
        fitted = estimator.fit(train)
        predictions = fitted.transform(val)
        pr = BinaryClassificationEvaluator(metricName='areaUnderPR').evaluate(predictions)
        roc = BinaryClassificationEvaluator(metricName='areaUnderROC').evaluate(predictions)
        elapsed = perf_counter() - start
        result['mllib'] = {'features': columns, 'train_rows': train.count(), 'validation_rows': val.count(),
                           'area_under_pr': pr, 'area_under_roc': roc, 'fit_and_score_s': elapsed}
        write_json(evidence / 'spark.json', result)
        return result
    finally:
        spark.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    subsets = {scale: (args.work / f'bench_financials_{scale}.parquet', n, None) for scale, n in SCALES}
    print(run_spark(args.work, args.evidence, args.work / 'bench_institutions.parquet', subsets))
