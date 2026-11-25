"""Prepare dated extracts, then fit controlled candidates in a separate process."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pipeline import FEATURES
from supervision_features import RAW_COLUMNS, ALL_FEATURES, polars_features
from supervisory_policy_vi import MODELS, fit, predict
from supervision_models import model_config
from temporal_upgrade import UP_EXPANDED

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'evidence/development_protocol.json'
P = json.loads(PROTOCOL.read_text(encoding='utf-8-sig'))
KEY = ['CERT', 'REPDTE']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(work, dest):
    if dest.exists() and any(dest.iterdir()):
        raise ValueError('Choose an empty development extract directory.')
    dest.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp(P['last_outcome'])
    manifest = {}
    for stem, fields, key, stop in [
        ('financials', RAW_COLUMNS, 'REPDTE', P['last_report']),
        ('failure_events', ['CERT','failed_on'], 'failed_on', end),
        ('exits', ['CERT','exit_on'], 'exit_on', end),
        ('failure_events', ['CERT','failed_on','COST'], 'failed_on', end)]:
        data = pd.read_parquet(work/(stem+'.parquet'), columns=fields, filters=[(key,'<=',stop)])
        assert data[key].max() <= stop
        name = 'resolution_cost' if 'COST' in fields else stem
        path = dest/(name+'.parquet')
        data.to_parquet(path,index=False)
        manifest[name] = dict(rows=len(data),first=str(data[key].min()),last=str(data[key].max()),sha256=digest(path))
    manifest['protocol_sha256'] = digest(PROTOCOL)
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))


def guard(paths):
    """Deny Python data-file reads except explicitly named inputs; native scans use fixed extract paths."""
    allowed = {p.resolve() for p in paths}
    seen = set()
    def audit(event, args):
        if event != 'open' or not isinstance(args[0],str):
            return
        p = Path(args[0])
        if p.suffix.lower() not in {'.parquet','.csv','.pdf','.joblib','.ipynb','.zip'}:
            return
        if isinstance(args[1],str) and any(m in args[1] for m in 'wax'):
            return
        if p.resolve() not in allowed:
            raise PermissionError(p.name)
        seen.add(p.name)
    sys.addaudithook(audit)
    try:
        open('excluded_input.parquet','rb')
    except PermissionError:
        return seen
    raise AssertionError('Holdout access probe unexpectedly succeeded')


def selected_training(frame, end):
    return frame.loc[frame.REPDTE.le(end)]


def score(dest):
    names = ['financials','failure_events','exits']
    manifest=json.loads((dest/'manifest.json').read_text())
    assert manifest['protocol_sha256']==digest(PROTOCOL)
    paths=[dest/(n+'.parquet') for n in names]
    seen=guard(paths)
    for n,p in zip(names,paths):
        assert digest(p)==manifest[n]['sha256']
    x=polars_features(dest,P['last_report']).collect().to_pandas()
    assert x.REPDTE.max()==P['last_report'] and not x.duplicated(KEY).any()
    outputs=[]
    for fold,(end,start,stop) in enumerate(P['folds']):
        assert pd.Timestamp(end)+pd.DateOffset(years=1)<pd.Timestamp(start)
        t=selected_training(x,end)
        v=x.loc[x.REPDTE.between(start,stop)]
        block=v[KEY+['label']].assign(fold=fold)
        for name in P['primary']+P['secondary']:
            print('Fit',fold,name,flush=True)
            if name in ['HGB10','HGB40','HGB48']:
                cols={'HGB10':FEATURES,'HGB40':UP_EXPANDED,'HGB48':ALL_FEATURES}[name]
                model=model_config(MODELS[2])[0]
                model.fit(t[cols],t.label)
                block[name]=model.predict_proba(v[cols])[:,1]
            else:
                key={'Capital':MODELS[0],'Logistic4':MODELS[1],'HGB48-tuned':MODELS[3],'HGB-L1':MODELS[4]}[name]
                block[name]=predict(fit(key,t),v)
        outputs.append(block)
    out=pd.concat(outputs,ignore_index=True)
    assert np.isfinite(out[P['primary']+P['secondary']]).all().all()
    out.to_parquet(dest/'oof.parquet',index=False)
    summary=dict(folds=P['folds'],input_files=sorted(seen),holdout_probe='denied',outcome_cost_in_fit=False,
                 protocol_sha256=digest(PROTOCOL), rows=len(out),manifest=manifest)
    (dest/'audit.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('step',choices=['prepare','fit'])
    a.add_argument('dest',type=Path)
    a.add_argument('--work',type=Path)
    args=a.parse_args()
    if args.step=='prepare':
        prepare(args.work,args.dest)
    else:
        with threadpool_limits(limits=3):
            score(args.dest)
