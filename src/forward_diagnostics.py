"""Forward validation of calibration and boosting duration on matured development scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from development_evaluate import hits, shortlist
from development_fit import KEY, P, ROOT

ROUNDS = (30, 60, 90)
CAP = P["cap"]


def queue_metrics(frame, rounds):
    column = f"score{rounds}"
    queue = shortlist(frame, column, CAP)
    lead = hits(queue)
    return dict(rounds=rounds, reviews=len(queue), caught=len(lead), early90=int(lead.ge(90).sum()),
                ap=average_precision_score(frame.label, frame[column]),
                precision=queue.label.mean(), fp=int(queue.label.eq(0).sum()),
                peak=int(queue.groupby("REPDTE").size().max())), lead


def evaluate(inputs):
    path = inputs / "round_scores.parquet"
    frame = pd.read_parquet(path)
    assert frame.fold.nunique() == len(P["folds"]) and not frame.duplicated(KEY).any()
    for fold, (_, start, stop) in enumerate(P["folds"]):
        subset = frame.loc[frame.fold.eq(fold)]
        assert subset.REPDTE.between(start, stop).all() and subset.eligible.all()
    assert frame.report_on.eq(pd.to_datetime(frame.REPDTE)).all()
    assert frame.REPDTE.max() <= P["last_report"]
    oof = pd.read_parquet(inputs / "oof.parquet", columns=KEY + ["label","HGB40"]).set_index(KEY)
    original = oof.loc[pd.MultiIndex.from_frame(frame[KEY])]
    np.testing.assert_array_equal(original.label, frame.label)
    np.testing.assert_allclose(original.HGB40, frame.score90, atol=1e-9, rtol=0)
    probabilities, bands, selections, candidates, changes = [], [], [], [], []
    for fold in range(1, len(P["folds"])):
        prior = frame.loc[frame.fold.lt(fold)]
        current = frame.loc[frame.fold.eq(fold)].copy()
        assert prior.report_on.max() + pd.DateOffset(years=1) < current.report_on.min()
        period = current.REPDTE.min()[:4] + "-" + current.REPDTE.max()[:4]
        # Learn sigmoid on the raw margin (log odds of the HGB score).
        def margin(scores):
            assert scores.between(0, 1, inclusive="neither").all()
            return logit(scores.to_numpy()).reshape(-1, 1)
        calibrator = LogisticRegression(C=1e6, solver="lbfgs").fit(margin(prior.score90), prior.label)
        assert calibrator.coef_[0,0] > 0
        current["sigmoid"] = calibrator.predict_proba(margin(current.score90))[:,1]
        current["past_rate"] = prior.label.mean()
        top = shortlist(current, "score90", CAP).index
        assert top.equals(shortlist(current, "sigmoid", CAP).index)
        np.testing.assert_allclose(average_precision_score(current.label,current.score90),
                                   average_precision_score(current.label,current.sigmoid), atol=1e-12)
        for scope, group in [("All eligible",current),("Quarterly top 3%",current.loc[top])]:
            for method in ["score90","sigmoid","past_rate"]:
                pred = group[method]
                probabilities.append(dict(period=period,scope=scope,method=method,n=len(group),
                    positives=int(group.label.sum()), observed=group.label.mean(), predicted=pred.mean(),
                    brier=brier_score_loss(group.label,pred),logloss=log_loss(group.label,pred,labels=[0,1])))
                if method != "past_rate":
                    intervals = pd.cut(pred,[0,.001,.005,.01,.02,.05,.1,.2,.4,.6,.8,1], include_lowest=True)
                    for interval, bucket in group.groupby(intervals,observed=True):
                        bands.append(dict(period=period,scope=scope,method=method,band=str(interval),n=len(bucket),
                            positives=int(bucket.label.sum()),predicted=bucket[method].mean(),observed=bucket.label.mean()))
        ranks = pd.DataFrame([queue_metrics(prior,r)[0] for r in ROUNDS])
        ranks = ranks.sort_values(["caught","early90","ap","rounds"],ascending=[False,False,False,True])
        chosen = int(ranks.iloc[0].rounds)
        candidates.extend(ranks.assign(assessment=period).to_dict("records"))
        baseline, fixed_lead = queue_metrics(current,90)
        adaptive, chosen_lead = queue_metrics(current,chosen)
        assert adaptive["reviews"] == baseline["reviews"]
        for policy, row in [("Fixed 90",baseline),("Earlier-window choice",adaptive)]:
            selections.append(dict(period=period,policy=policy,**row))
        for outcome, old, new in [("Detected",fixed_lead,chosen_lead),
                                  ("Early",fixed_lead[fixed_lead>=90],chosen_lead[chosen_lead>=90])]:
            for change, certs in [("Gained",new.index.difference(old.index)),("Lost",old.index.difference(new.index))]:
                changes.extend(dict(period=period,outcome=outcome,change=change,CERT=int(cert)) for cert in certs)
    dest = ROOT / "evidence/development"
    for name, rows in [("forward_calibration",probabilities),("forward_reliability",bands),
                       ("forward_rounds",selections),("prior_rounds",candidates)]:
        pd.DataFrame(rows).to_csv(dest / f"{name}.csv",index=False)
    pd.DataFrame(changes,columns=["period","outcome","change","CERT"]).to_csv(dest/"forward_case_changes.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    evaluate(parser.parse_args().inputs)
