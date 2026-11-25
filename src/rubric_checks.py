"""Matched storage and full-feature scaling checks; forward validation of alert costs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
import polars as pl
import psutil
from development_fit import P, KEY, ALL_FEATURES, polars_features
from development_evaluate import availability, shortlist, metrics


def storage(inputs, dest):
    frame = pl.read_parquet(inputs/'financials.parquet').sort(['REPDTE','CERT'])
    target = frame['REPDTE'].max()
    expected = frame.filter(pl.col('REPDTE')==target)['ASSET'].sum()
    rows = []
    with TemporaryDirectory() as tmp:
        for codec in ['snappy','zstd']:
            for layout in ['single','quarter']:
                groups = [frame] if layout=='single' else frame.partition_by('REPDTE', maintain_order=True)
                paths = []
                for i, group in enumerate(groups):
                    path = Path(tmp)/f'{codec}-{layout}-{i}.parquet'
                    group.write_parquet(path,compression=codec,row_group_size=65536)
                    paths.append(path)
                query = pl.scan_parquet(paths[-1]).filter(pl.col('REPDTE')==target).select(pl.col('ASSET').sum())
                times = []
                for trial in range(6):
                    start = perf_counter()
                    result = query.collect().item()
                    times.append(perf_counter()-start)
                    np.testing.assert_allclose(result,expected)
                rows.append(dict(codec=codec,layout=layout,rows=len(frame),files=len(paths),
                                 mib=sum(p.stat().st_size for p in paths)/2**20,
                                 median_ms=1000*np.median(times[1:])))
    pd.DataFrame(rows).to_csv(dest/'layout_trials.csv',index=False)


def feature_job(path):
    start=perf_counter()
    panel=polars_features(path,P['last_report']).collect()
    seconds=perf_counter()-start
    peak=psutil.Process().memory_info().peak_wset/2**20 if sys.platform=='win32' else None
    # Replicas inherit the same financial histories. Recover original keys for parity.
    checks=panel.with_columns((pl.col('CERT')%1000000).alias('CERT')).select(KEY+ALL_FEATURES+['label']).hash_rows(seed=65)
    return dict(rows=len(panel),seconds=seconds,peak_mib=peak,hash_sum=int(checks.sum()))


def scaling(inputs,dest):
    rows=[]
    with TemporaryDirectory() as tmp:
        for scale in (1,2):
            folder=Path(tmp)
            for name in ['financials','failure_events','exits']:
                data=pl.read_parquet(inputs/(name+'.parquet'))
                assert data['CERT'].min()>=0 and data['CERT'].max()<1000000
                pl.concat([data.with_columns((pl.col('CERT').cast(pl.Int64)+i*1000000).alias('CERT')) for i in range(scale)]).write_parquet(folder/(name+'.parquet'))
            for trial in range(3):
                stdout=subprocess.check_output([sys.executable,__file__,'worker',str(folder.resolve())],text=True)
                row=json.loads(stdout.strip())
                if rows:
                    assert row['rows']==scale*rows[0]['rows'] and row['hash_sum']==(scale*rows[0]['hash_sum'])%2**64
                rows.append(dict(scale=scale,trial=trial+1,**row))
    pd.DataFrame(rows).to_csv(dest/'full_scale.csv',index=False)


def forward(inputs,dest):
    x=pd.read_parquet(inputs/'oof.parquet',columns=KEY+['fold','label','HGB40'])
    for name in ['failure_events','exits']:
        x=x.merge(pd.read_parquet(inputs/(name+'.parquet')),on='CERT',how='left',validate='m:1')
    x['report_on']=pd.to_datetime(x.REPDTE)
    x=availability(x,45)
    rows=[]
    for fold in (1,2,3):
        prior=x[x.fold<fold]
        now=x[x.fold==fold]
        assert prior.report_on.max()+pd.DateOffset(years=1)<now.report_on.min()
        prior_queue=shortlist(prior,'HGB40',.03)
        current_queue=shortlist(now,'HGB40',.03)
        options=[]
        for q in np.linspace(0,.95,20):
            cut=float(prior_queue.HGB40.quantile(q)) if q else -1.
            m=metrics(prior,prior_queue[prior_queue.HGB40>=cut])
            options.append((cut,m['fp'],m['early90']))
        for weight in (10,50,100,500):
            # The constant total number of early opportunities cancels across cutoffs.
            cut,_,_=min(options,key=lambda a:(a[1]-weight*a[2],a[0]))
            m=metrics(now,current_queue[current_queue.HGB40>=cut])
            rows.append(dict(fold=fold,false_alerts_per_missed_early_case=weight,cutoff=cut,**m))
    pd.DataFrame(rows).to_csv(dest/'forward_costs.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['all','worker'])
    parser.add_argument('inputs',type=Path)
    parser.add_argument('dest',type=Path,nargs='?')
    args=parser.parse_args()
    if args.mode=='worker':
        print(json.dumps(feature_job(args.inputs)))
    else:
        args.dest.mkdir(parents=True,exist_ok=True)
        storage(args.inputs,args.dest)
        forward(args.inputs,args.dest)
        scaling(args.inputs,args.dest)
