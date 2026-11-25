"""Compare selected features to reconstructions made at four development cutoffs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import polars as pl
from development_fit import P, KEY, ALL_FEATURES, polars_features


def verify(inputs):
    dates=[start for _,start,_ in P['folds']]
    full=polars_features(inputs,P['last_report']).collect().to_pandas()
    checks=[]
    for q in dates:
        end=pd.Timestamp(q)
        with TemporaryDirectory(dir=inputs) as temp:
            subset=Path(temp)
            for stem,field,cut in [('financials','REPDTE',q),('failure_events','failed_on',end),('exits','exit_on',end)]:
                rows=pd.read_parquet(inputs/(stem+'.parquet'),filters=[(field,'<=',cut)])
                rows.to_parquet(subset/(stem+'.parquet'), index=False)
            rebuilt=polars_features(subset,q).collect().to_pandas()
        cols=KEY+ALL_FEATURES
        actual=rebuilt[cols].sort_values(KEY).reset_index(drop=True)
        expected=full.loc[full.REPDTE.le(q),cols].sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected,check_exact=True)
        checks.append(dict(quarter=q,quarters=actual.REPDTE.nunique(),rows=len(actual),features=len(ALL_FEATURES),mismatched_rows=0))
    return pd.DataFrame(checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    verify(args.inputs).to_csv(args.output,index=False)
