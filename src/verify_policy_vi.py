"""Read-only temporal checks and acquisition recovery on disposable copies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import ast
import json
import shutil
import joblib
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from supervision_features import polars_features
from supervision_models import UP_FOLDS
from supervisory_policy_vi import KEYS, predict


def verify_history(work, export):
    model=joblib.load(export)['model']
    fields=model.get('fields',['capital'])
    scan=pl.scan_parquet
    dates={q for end,start,stop in UP_FOLDS for q in (end,start,stop)}
    rows=[]
    for quarter in sorted(dates):
        end=pd.Timestamp(quarter)
        lo=(end-pd.DateOffset(years=2)).strftime('%Y%m%d')
        def truncated(path,*args,**kwargs):
            x=scan(path,*args,**kwargs)
            if Path(path).stem=='financials':
                return x.filter(pl.col('REPDTE').is_between(pl.lit(lo),pl.lit(quarter)))
            col={'failure_events':'failed_on','exits':'exit_on'}.get(Path(path).stem)
            return x.filter(pl.col(col).cast(pl.Date)<=pl.lit(end.date())) if col else x
        with patch.object(pl,'scan_parquet',truncated):
            x=polars_features(work,quarter).filter(pl.col('REPDTE')==quarter).select(KEYS+fields).collect().to_pandas()
        old=pd.read_parquet(work/'supervision/features.parquet',columns=KEYS+fields,filters=[('REPDTE','==',quarter)])
        x,old=[f.sort_values(KEYS).reset_index(drop=True) for f in (x,old)]
        pd.testing.assert_frame_equal(x,old,check_exact=True,check_dtype=False)
        np.testing.assert_array_equal(predict(model,x),predict(model,old))
        rows.append(dict(quarter=quarter,reports=len(x),features=len(fields),score_mismatches=0))
    return pd.DataFrame(rows)


def recovery(raw, downloader):
    import pyarrow.parquet as parquet
    from concurrent.futures import ThreadPoolExecutor, as_completed
    cells=json.loads(downloader.read_text(encoding='utf8'))['cells']
    node=next(node for c in cells if c['cell_type']=='code' and 'def download_financials' in ''.join(c['source'])
              for node in ast.parse(''.join(c['source'])).body if getattr(node,'name','')=='download_financials')
    qs=sorted(json.loads((raw/'manifest_financials.json').read_text()))[-3:]
    rows=[]
    with TemporaryDirectory() as d:
        dest=Path(d); (dest/'financials').mkdir()
        manifest=json.loads((raw/'manifest_financials.json').read_text())
        for q in qs:
            if q!=qs[1]:
                shutil.copyfile(raw/'financials'/f'REPDTE={q}.parquet',dest/'financials'/f'REPDTE={q}.parquet')
        (dest/'financials'/f'REPDTE={qs[2]}.parquet').write_bytes(b'incomplete')
        (dest/'manifest_financials.json').write_text(json.dumps({q:manifest[q] for q in qs}))
        fetched=[]
        def fixture(endpoint,fields,filters):
            q=filters.split(':')[-1]; fetched.append(q)
            frame=pq.ParquetFile(raw/'financials'/f'REPDTE={q}.parquet').read().to_pandas()
            return frame,manifest[q]['api_total']
        env=dict(Path=Path,parquet=parquet,json=json,ThreadPoolExecutor=ThreadPoolExecutor,
                 as_completed=as_completed,fetch_all=fixture,FIN_FIELDS=pq.ParquetFile(raw/'financials'/f'REPDTE={qs[0]}.parquet').schema_arrow.names)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<download_financials>','exec'),env)
        env['download_financials'](dest,qs)
        assert sorted(fetched)==qs[1:]
        for q,status in zip(qs,['Nguyên vẹn','Thiếu tệp','Tệp hỏng']):
            a,b=[pq.ParquetFile(p/'financials'/f'REPDTE={q}.parquet').read().to_pandas() for p in (raw,dest)]
            pd.testing.assert_frame_equal(a,b)
            rows.append(dict(quarter=q,state=status,fetched=q in fetched,rows=len(b)))
        fetched.clear()
        env['download_financials'](dest,qs)
        assert not fetched
    return pd.DataFrame(rows)
