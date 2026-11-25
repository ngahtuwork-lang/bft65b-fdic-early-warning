"""Capture local Spark stage metrics for an exact-quarter lag over the development extract."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from pyspark.sql import SparkSession, Window, functions as F


def profile(path, output):
    os.environ.setdefault('SPARK_LOCAL_IP','127.0.0.1')
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        spark=(SparkSession.builder.master('local[2]').appName('Development capital lag')
               .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1')
               .config('spark.local.dir',scratch).config('spark.ui.enabled','true')
               .config('spark.sql.shuffle.partitions','8').config('spark.ui.showConsoleProgress','false')
               .getOrCreate())
        try:
            data=spark.read.parquet(path.resolve().as_uri())
            date=F.to_date('REPDTE','yyyyMMdd')
            base=data.select('CERT',(4*F.year(date)+F.quarter(date)).alias('q'),
                             F.when(F.col('ASSET')>0,F.col('EQ')/F.col('ASSET')).alias('capital'))
            prior=Window.partitionBy('CERT').orderBy('q').rangeBetween(-1,-1)
            result=base.select(F.max('capital').over(prior).alias('previous')).agg(
                         F.count('*').alias('rows'),F.count('previous').alias('available'),
                         F.sum('previous').alias('sum_lag')).first().asDict()
            sc=spark.sparkContext
            url=f'{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages?status=complete'
            with build_opener(ProxyHandler({})).open(url,timeout=15) as response:
                stages=json.load(response)
            fields=['stageId','attemptId','numCompleteTasks','executorRunTime','shuffleReadBytes',
                    'shuffleWriteBytes','memoryBytesSpilled','diskBytesSpilled']
            result['stages']=[{k:s[k] for k in fields} for s in stages]
            if not result['stages'] or not any(s['shuffleWriteBytes'] for s in stages):
                raise RuntimeError('No completed shuffle stage was observed')
            result.update(spark=spark.version,master=sc.master)
            output.write_text(json.dumps(result,indent=2))
        finally:
            spark.stop()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('financials',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    profile(args.financials,args.output)

