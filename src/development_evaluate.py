"""Development diagnostics. Thresholds use only matured labels from prior windows."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from development_fit import KEY, P, guard, digest

# US BLS CPI-U, US city average, all items, annual means, 1982-84=100 (Table S18).
CPI = dict(zip(range(1987,2007),[113.6,118.3,124.0,130.7,136.2,140.3,144.5,148.2,
    152.4,156.9,160.5,163.0,166.6,172.2,177.1,179.9,184.0,188.9,195.3,201.6]))


def availability(x, delay):
    decision = x.report_on + pd.Timedelta(days=delay)
    return x.assign(eligible=~(x.failed_on.le(decision)|x.exit_on.le(decision)),
                    lead=(x.failed_on-decision).dt.days)


def shortlist(x, model, cap):
    v=x.loc[x.eligible].sort_values(['REPDTE',model,'CERT'],ascending=[True,False,True])
    g=v.groupby('REPDTE',sort=False)
    size=g['CERT'].transform('size')
    return v.loc[g.cumcount()<np.ceil(cap*size)]


def hits(alerts):
    return alerts.loc[alerts.label.eq(1)].groupby('CERT').lead.max()


def metrics(x,alerts):
    lead=hits(alerts)
    v=x.loc[x.eligible]
    tp=int(alerts.label.sum())
    fp=len(alerts)-tp
    fn=int(v.label.sum())-tp
    tn=len(v)-tp-fp-fn
    cases=x.loc[x.label.eq(1),'CERT'].nunique()
    return dict(events=cases, unreachable=cases-v.loc[v.label.eq(1),'CERT'].nunique(),
                eligible=len(v),reviews=len(alerts),caught=len(lead),early90=int(lead.ge(90).sum()),
                reachable90=v.loc[v.label.eq(1)&v.lead.ge(90),'CERT'].nunique(),
                tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/len(alerts) if len(alerts) else None,
                recall=tp/(tp+fn) if tp+fn else None,accuracy=(tp+tn)/len(v),
                peak=int(alerts.groupby('REPDTE').size().max()) if len(alerts) else 0)


def review_hours(a, window, new, repeat):
    ordered=a.sort_values(['fold','CERT','REPDTE']).copy()
    q=ordered.report_on.dt.year*4+ordered.report_on.dt.quarter
    gap=q.groupby([ordered.fold,ordered.CERT]).diff()
    recurring=gap.le(window)
    h=pd.Series(np.where(recurring,repeat,new),index=ordered.index)
    starts=ordered.fold.map({i:pd.Timestamp(start).to_period('Q').ordinal for i,(_,start,_) in enumerate(P['folds'])})
    cold=ordered.report_on.dt.to_period('Q').astype(int).sub(starts).lt(window)&~recurring
    return dict(new=int((~recurring).sum()),repeat=int(recurring.sum()),boundary_new=int(cold.sum()),hours=h.sum(),
                false_hours=h.loc[ordered.label.eq(0)].sum(),peak_hours=h.groupby(ordered.REPDTE).sum().max())


def earlier_cut(pool,model):
    limits=[]
    for days,fraction in zip([0,90],P['sequential_min_fraction']):
        peaks=pool.loc[pool.label.eq(1)&pool.lead.ge(days)].groupby('CERT')[model].max().sort_values(ascending=False)
        if len(peaks):
            limits.append(peaks.iloc[math.ceil(len(peaks)*fraction)-1])
    return min(limits) if limits else -np.inf


def run(inputs, out):
    out.mkdir(parents=True,exist_ok=True)
    paths=[inputs/(n+'.parquet') for n in ['oof','failure_events','exits','resolution_cost']]
    seen=guard(paths)
    audit=json.loads((inputs/'audit.json').read_text())
    if audit['protocol_sha256']!=digest(Path(__file__).resolve().parents[1]/'evidence/development_protocol.json'):
        raise ValueError('OOF protocol mismatch.')
    for path in paths[1:3]:
        if digest(path)!=audit['manifest'][path.stem]['sha256']:
            raise ValueError('Extract changed since fitting.')
    x=pd.read_parquet(paths[0]).merge(pd.read_parquet(paths[1]),on='CERT',how='left',validate='m:1')
    x=x.merge(pd.read_parquet(paths[2]),on='CERT',how='left',validate='m:1')
    x['report_on']=pd.to_datetime(x.REPDTE)
    actual=x.failed_on.gt(x.report_on)&x.failed_on.le(x.report_on+pd.DateOffset(years=1))
    assert actual.eq(x.label.eq(1)).all() and x.REPDTE.max()==P['last_report']
    x=availability(x,45)
    rows=[]; pairs=[]; lagrows=[]; gates=[]; workload=[]; economics=[]; staffing=[]
    model=P['benchmark_policy_model']
    for group in ['all']+[f'fold{i}' for i in range(4)]+[f'omit{i}' for i in range(4)]:
        b=x if group=='all' else x.loc[x.fold.eq(int(group[-1])) if group.startswith('fold') else x.fold.ne(int(group[-1]))]
        leads={}
        for m in P['primary']+P['secondary']:
            a=shortlist(b,m,P['cap'])
            v=b.loc[b.eligible]
            rows.append(dict(group=group,model=m,ap=average_precision_score(v.label,v[m]),**metrics(b,a)))
            leads[m]=hits(a)
            if group=='all':
                for cap in P['budgets']:
                    queue=shortlist(b,m,cap) if cap!=P['cap'] else a
                    for window in P['repeat_quarters']:
                        staffing.append(dict(model=m,cap=cap,memory=window,reviews=len(queue),
                            **review_hours(queue,window,8,2)))
        for left,right in [('HGB10','HGB40'),('HGB40','HGB48')]:
            l,r=leads[left],leads[right]; joint=pd.concat([l,r],axis=1,join='inner'); delta=joint.iloc[:,1]-joint.iloc[:,0]
            union=l.index.union(r.index)
            pairs.append(dict(group=group,left=left,right=right,left_only=len(l.index.difference(r.index)),
                right_only=len(r.index.difference(l.index)),both=len(joint),neither=b.loc[b.label.eq(1),'CERT'].nunique()-len(union),
                left_earlier=int(delta.lt(0).sum()),right_earlier=int(delta.gt(0).sum()),same=int(delta.eq(0).sum())))
    for delay in P['lags']:
        b=availability(x,delay)
        for cap in P['budgets']:
            a=shortlist(b,model,cap)
            lagrows.append(dict(delay=delay,cap=cap,**metrics(b,a),
                **{f'lead{d}':int(hits(a).ge(d).sum()) for d in P['leads']}))
    policies={}
    for fold in range(1,4):
        prior=x.loc[x.fold.lt(fold)]
        now=x.loc[x.fold.eq(fold)]
        assert prior.report_on.max()+pd.DateOffset(years=1)<now.report_on.min()
        cutoff=earlier_cut(shortlist(prior,model,P['cap']),model)
        a=shortlist(now,model,P['cap'])
        for policy,alerts in [('Cap',a),('Gate',a.loc[a[model].ge(cutoff)])]:
            policies[fold,policy]=alerts
            gates.append(dict(fold=fold,policy=policy,cutoff=cutoff if policy=='Gate' else None,**metrics(now,alerts)))
            for window in P['repeat_quarters']:
                for new,rep in P['hours_new_repeat']:
                    workload.append(dict(fold=fold,policy=policy,memory=window,h_new=new,h_repeat=rep,
                                         **review_hours(alerts,window,new,rep)))
    # All alert lists and sequential cutoffs are fixed before the revised cost file is opened.
    assert digest(paths[3])==audit['manifest']['resolution_cost']['sha256']
    costs=pd.read_parquet(paths[3]).set_index('CERT')
    positive=costs.COST.where(costs.COST.ge(0))
    costs['usd2024']=positive*1000*313.689/costs.failed_on.dt.year.map(CPI)
    for fold in range(1,4):
        prior_ids=x.loc[x.fold.lt(fold)&x.label.eq(1),'CERT'].unique()
        winsor=costs.usd2024.reindex(prior_ids).quantile(.95)
        pop=x.loc[x.fold.eq(fold)&x.label.eq(1),'CERT'].unique()
        known=int(costs.usd2024.reindex(pop).notna().sum())
        A,B=policies[fold,'Gate'],policies[fold,'Cap']
        la,lb=hits(A),hits(B)
        ia,ib=la[la>=90].index,lb[lb>=90].index
        added,lost=ib.difference(ia),ia.difference(ib)
        for clip,upper in [('uncapped',np.inf),('prior_p95',winsor)]:
            values=costs.usd2024.clip(upper=upper)
            delta=values.reindex(added).sum()-values.reindex(lost).sum()
            for w in P['repeat_quarters']:
                for new,rep in P['hours_new_repeat']:
                    ah=review_hours(A,w,new,rep); bh=review_hours(B,w,new,rep)
                    for wage in P['hourly_wages']:
                        extra=wage*(bh['hours']-ah['hours'])
                        economics.append(dict(fold=fold,comparison='Cap minus Gate',clip=clip,memory=w,h_new=new,h_repeat=rep,wage=wage,
                            cases=len(pop),known_cost=known,added_timely=len(added),lost_timely=len(lost),
                            unknown_changed=int(values.reindex(added.union(lost)).isna().sum()),
                            delta_exposure_2024=delta,delta_labor_2024=extra,
                            break_even_fraction=extra/delta if delta>0 and extra>=0 else None,
                            cap_labor=bh['hours']*wage,gate_labor=ah['hours']*wage,
                            cap_false_labor=bh['false_hours']*wage,gate_false_labor=ah['false_hours']*wage))
    for n,records in [('models',rows),('pairs',pairs),('availability',lagrows),('gates',gates),
                      ('hours',workload),('economics',economics),('capacity',staffing)]:
        pd.DataFrame(records).to_csv(out/(n+'.csv'),index=False)
    (out/'access.json').write_text(json.dumps(dict(inputs=sorted(seen),probe='denied',
        cost_opened_after_all_thresholds=True,oof_sha256=digest(paths[0])),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    run(a.inputs,a.output)
