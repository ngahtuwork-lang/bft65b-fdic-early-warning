"""Assess paired weight and intercept changes using earlier matured predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from development_fit import P, ROOT
from development_evaluate import shortlist, earlier_cut, hits

FLOOR = 0.19342030013758676
MODELS = ["balanced", "unit"]


def sigfit(p, y):
    assert p.between(0,1,inclusive="neither").all()
    fit = LogisticRegression(C=1e6).fit(logit(p.to_numpy()).reshape(-1,1),y)
    return fit.intercept_[0],fit.coef_[0,0]


def intercept(z, y):
    return brentq(lambda a: expit(a+z).mean()-y.mean(), -80.,80.)


def assess_scope(g, names, period, scope):
    # Cluster bootstrap conditional on the fitted models and fixed review lists.
    cluster = g.groupby("CERT")
    totals = cluster[["label",*names]].sum().to_numpy()
    sizes = cluster.size().to_numpy()
    rng = np.random.default_rng(65)
    draws = []
    for _ in range(500):
        cnt = np.bincount(rng.integers(len(sizes),size=len(sizes)),minlength=len(sizes))
        draws.append((cnt @ totals)/(cnt @ sizes))
    draws = np.array(draws)
    observed_ci = np.quantile(draws[:,0],[.025,.975])
    rows = []
    for j, name in enumerate(names,1):
        y,p = g.label,g[name]
        delta = np.quantile(draws[:,j]-draws[:,0],[.025,.975])
        offset = intercept(logit(p),y) if y.nunique()==2 else np.nan
        slope = sigfit(p,y)[1] if p.nunique()>1 and y.nunique()==2 else np.nan
        rows.append(dict(period=period,scope=scope,method=name,n=len(y),observed=int(y.sum()),expected=p.sum(),
            ratio=p.sum()/y.sum() if y.sum() else np.nan,mean=p.mean(),rate=y.mean(),
            observed_lo=observed_ci[0],observed_hi=observed_ci[1],bias_lo=delta[0],bias_hi=delta[1],
            calibration_intercept=offset,calibration_slope=slope,
            brier=brier_score_loss(y,p),logloss=log_loss(y,p,labels=[0,1])))
    return rows


def run(inputs):
    x = pd.read_parquet(inputs/"weight_scores.parquet")
    assert x.REPDTE.max()==P["last_report"] and not x.duplicated(["CERT","REPDTE"]).any()
    x["q"] = x.report_on.dt.to_period("Q")
    prob, audit, policies = [], [], []
    for k, (_,start,stop) in enumerate(P["folds"][1:],1):
        period = start[:4]+"-"+stop[:4]
        tr = x.loc[x.fold.between(0,k-1)]
        v = x.loc[x.fold.eq(k)].copy()
        assert v.REPDTE.between(start,stop).all()
        assert tr.report_on.max()+pd.DateOffset(years=1)<v.report_on.min()
        v["prior_rate"] = tr.label.mean()
        names = ["prior_rate"]
        queues = {}
        for col in MODELS:
            alpha,beta = sigfit(tr[col],tr.label)
            assert beta>0
            v[col+"_sig"] = expit(alpha+beta*logit(v[col]))
            v[col+"_8q"] = v[col+"_sig"].copy()
            for q, current in v.groupby("q"):
                decision = current.report_on.min()+pd.Timedelta(days=45)
                last = q-4
                recent = x.loc[x.q.between(last-7,last)]
                assert recent.report_on.max()+pd.DateOffset(years=1)<decision
                assert (last+1).end_time.normalize()+pd.DateOffset(years=1)>decision
                complete = recent.q.nunique()==8 and recent.label.nunique()==2
                a = intercept(beta*logit(recent[col]),recent.label) if complete else alpha
                v.loc[current.index,col+"_8q"] = expit(a+beta*logit(current[col]))
                audit.append(dict(period=period,decision=decision.date(),quarter=str(q),model=col,
                    first=str(last-7),last=str(last),quarters=recent.q.nunique(),positives=int(recent.label.sum()),
                    intercept=a,initial_intercept=alpha,slope=beta,fallback=not complete))
            names.extend([col,col+"_sig",col+"_8q"])
            queue = shortlist(v,col,P["cap"])
            for n in (col+"_sig",col+"_8q"):
                assert queue.index.equals(shortlist(v,n,P["cap"]).index)
            queues[col] = queue.index
            earlier = shortlist(tr,col,P["cap"])
            floor = earlier_cut(earlier,col)
            for policy, alerts in [("Cap",queue),("Prior coverage floor",queue.loc[queue[col]>=floor])]:
                lead = hits(alerts)
                policies.append(dict(period=period,model=col,policy=policy,threshold=floor if policy!="Cap" else np.nan,
                    reviews=len(alerts),caught=len(lead),early=int(lead.ge(90).sum()),precision=alerts.label.mean(),
                    recall=alerts.label.sum()/v.label.sum(),fp=int(alerts.label.eq(0).sum()),
                    peak=int(alerts.groupby("q").size().max()),ap=average_precision_score(v.label,v[col]),
                    pooled_8q_ap=average_precision_score(v.label,v[col+"_8q"])))
        common = v.loc[queues["balanced"]]
        for scope,group in [("All eligible",v),("Balanced top 3%",common),
                            ("Frozen balanced gate",common.loc[common.balanced>=FLOOR]),("Unit top 3%",v.loc[queues["unit"]])]:
            prob.extend(assess_scope(group,names,period,scope))
        print(period,flush=True)
    dest=ROOT/"evidence/development"
    for name,rows in [("weight_calibration",prob),("intercept_history",audit),("weight_queues",policies)]:
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args().inputs)
