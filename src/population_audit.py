"""Reconcile development panel membership and assess the evidence for filing dates."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from development_fit import KEY, P


def run(inputs, output):
    path=inputs/'financials.parquet'
    x=pd.read_parquet(path, columns=KEY)
    assert not x.duplicated(KEY).any() and x.REPDTE.max()==P['last_report']
    schema=set(pq.read_schema(path).names)
    # Schema-level coverage for the locked extract. Re-audit if the input format changes.
    if schema.intersection({'published_at','submitted_at','as_filed_version'}):
        raise ValueError('New timing metadata is present. Verify its semantics before reporting coverage.')
    coverage=x[x.REPDTE.ge('20010331')].groupby('REPDTE').size().rename('reports').reset_index()
    coverage['publication_time_verified']=0
    coverage['original_values_verified']=0
    coverage['reports_using_delay_assumption']=coverage.reports
    coverage.to_csv(output/'filing_coverage.csv',index=False)
    for stem in ('failure_events','exits'):
        x=x.merge(pd.read_parquet(inputs/(stem+'.parquet')),on='CERT',how='left',validate='m:1')
    report=pd.to_datetime(x.REPDTE)
    horizon=report+pd.DateOffset(years=1)
    decision=report+pd.Timedelta(days=45)
    past_failure=x.failed_on.le(report)
    past_exit=x.exit_on.lt(report)
    panel=~(past_failure|past_exit)
    eligible=panel & ~(x.failed_on.le(decision)|x.exit_on.le(decision))
    label=x.failed_on.gt(report)&x.failed_on.le(horizon)
    terminal=x.exit_on.le(horizon)
    matured=horizon.le(pd.Timestamp(P['last_outcome']))
    stages={'raw development reports':np.ones(len(x),dtype=bool),'at risk at report date':panel,
            'eligible on assumed decision date':eligible,'eligible with complete outcome window':eligible&matured}
    categories=np.select([~panel,~eligible,~matured,label,terminal],
                         ['excluded at report date','exited by decision','incomplete outcome window',
                          'eligible: observed failure','eligible: other recorded exit within horizon'],
                         default='eligible: no recorded exit within horizon')
    totals=[]
    for name, mask in [*stages.items(), *[(k,categories==k) for k in sorted(set(categories)|{'incomplete outcome window'})]]:
        totals.append(dict(table='stage' if name in stages else 'exclusive',category=name,
                           reports=int(mask.sum()),banks=x.loc[mask,'CERT'].nunique()))
    assert sum(r['reports'] for r in totals if r['table']=='exclusive')==len(x)
    pd.DataFrame(totals).to_csv(output/'cohort_flow.csv',index=False)
    examples=[]
    for name, mask in [('failure within horizon',eligible & label),
                       ('OCC-confirmed merger (1998-ML-02-0044)',x.CERT.eq(27486)&terminal&panel),
                       ('failure on report date',x.failed_on.eq(report)),
                       ('exit or failure on decision date',panel & (x.exit_on.eq(decision)|x.failed_on.eq(decision)))]:
        records=x.loc[mask].sort_values(['REPDTE','CERT'])
        if records.empty:
            continue
        idx=records.index[-1]
        examples.append(dict(example=name,**x.loc[idx].to_dict(),decision=decision[idx].date(),
                             eligible=bool(eligible[idx]),positive=bool(label[idx])))
    pd.DataFrame(examples).to_csv(output/'cohort_examples.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.inputs,args.output)

