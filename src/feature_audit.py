"""Development-only checks on outcome maturity, learned transforms and economic groups."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from development_fit import KEY, P, polars_features, digest, selected_training
from development_evaluate import availability, metrics, shortlist
from supervision_models import model_config
from supervisory_policy_vi import MODELS
from temporal_upgrade import UP_EXPANDED

# Interactions belong to each economic mechanism that uses their inputs.
GROUPS = {
    'capital': ('capital', 'tier1_leverage', 'total_risk_capital'),
    'funding and liquidity': ('deposits', 'liquidity', 'growth_deposits', 'brokered_share',
                              'domestic_deposit_share','cash_to_assets','securities_to_assets',
                              'capital_brokered_interaction'),
    'credit quality and portfolio': ('loans','net_loans_to_assets','real_estate_share',
                         'commercial_loan_share','consumer_loan_share','noncurrent','reserves',
                         'repossessed_to_assets','past_due_30_89_to_assets','past_due_90_to_assets',
                         'nonaccrual_to_assets'),
    'profitability': ('roa','nim'),
}


def fit_selector(frame, end, control):
    train = selected_training(frame, end)
    model, fields, _ = model_config(MODELS[4])
    model.fit(train[fields], train.label)
    return (train[KEY], model.named_steps['simpleimputer'].statistics_,
            model.named_steps['selectfrommodel'].get_support(),
            model.predict_proba(control[fields])[:, 1])


def run(inputs, output):
    import json
    manifest = json.loads((inputs/'manifest.json').read_text())
    for name in ['financials','failure_events','exits']:
        if digest(inputs/(name+'.parquet')) != manifest[name]['sha256']:
            raise ValueError('Changed development input: '+name)
    x = polars_features(inputs, P['last_report']).collect().to_pandas()
    oof = pd.read_parquet(inputs/'oof.parquet',columns=KEY+['label','fold','HGB40'])
    assert x.REPDTE.max() == P['last_report'] and not x.duplicated(KEY).any()
    maturity = []
    comparisons = []
    for i,(end,start,stop) in enumerate(P['folds']):
        print('Development fold', i+1, flush=True)
        train = selected_training(x,end)
        v = x.loc[x.REPDTE.between(start,stop)]
        fit_on = pd.Timestamp(start)
        before_fit = x.loc[x.REPDTE.lt(start)]
        horizons = pd.to_datetime(before_fit.REPDTE)+pd.DateOffset(years=1)
        immature = horizons.ge(fit_on)
        assert not before_fit.loc[immature,'REPDTE'].le(end).any()
        maturity.append(dict(fold=i+1,conservative_fit_boundary=fit_on.date(),last_train=end,
                 latest_train_label_end=(pd.Timestamp(train.REPDTE.max())+pd.DateOffset(years=1)).date(),
                 train_rows=len(train), prior_rows_immature=int(immature.sum()),
                 immature_rows_used=0, extra_embargo_rows=int((~immature & before_fit.REPDTE.gt(end)).sum())))
        if i==0:
            development = x.loc[x.REPDTE.le(stop)].copy()
            control = v.iloc[::23].copy()
            reference = fit_selector(development,end,control)
            alter = development.REPDTE.ge(start) & ~development.index.isin(control.index)
            development.loc[alter,'capital'] = np.nan
            development.loc[alter,'roa'] = 1e6
            development.loc[alter,'label'] = 1-development.loc[alter,'label']
            changed = fit_selector(development,end,control)
            pd.testing.assert_frame_equal(reference[0],changed[0])
            for a,b in zip(reference[1:],changed[1:]):
                np.testing.assert_array_equal(a,b)
            pd.DataFrame([dict(fold=1,changed_validation_rows=int(alter.sum()),control_rows=len(control),
                               imputer_statistics=len(reference[1]),selected_columns=int(reference[2].sum()),
                               max_score_difference=float(abs(reference[-1]-changed[-1]).max()))]).to_csv(
                                   output/'future_mutation.csv',index=False)
        scores = v[KEY+['label']].merge(oof.loc[oof.fold.eq(i)],on=KEY+['label'],validate='1:1')
        assert len(scores)==len(v)
        scores = scores.merge(pd.read_parquet(inputs/'exits.parquet'),on='CERT',how='left',validate='m:1')
        scores = scores.merge(pd.read_parquet(inputs/'failure_events.parquet'),on='CERT',how='left',validate='m:1')
        scores = availability(scores.assign(report_on=pd.to_datetime(scores.REPDTE)),45)
        for group,prefixes in [('full',()),*GROUPS.items()]:
            dropped = [f for f in UP_EXPANDED if any(f==p or f.startswith(p+'_') for p in prefixes)]
            if group=='full':
                scores['score']=scores.HGB40
            else:
                fields=[f for f in UP_EXPANDED if f not in dropped]
                model,_,_=model_config(MODELS[2])
                model.fit(train[fields],train.label)
                prediction = v[KEY].assign(pred=model.predict_proba(v[fields])[:,1])
                scores['score']=scores[KEY].merge(prediction,on=KEY,validate='1:1').pred.to_numpy()
            eligible=scores.loc[scores.eligible]
            m=metrics(scores,shortlist(scores,'score',P['cap']))
            comparisons.append(dict(fold=i+1,omitted_group=group,dropped=', '.join(dropped),
                           ap=average_precision_score(eligible.label,eligible.score),
                           reviews=m['reviews'],caught=m['caught'],early90=m['early90']))
    pd.DataFrame(maturity).to_csv(output/'label_maturity.csv', index=False)
    result=pd.DataFrame(comparisons)
    for field in ['ap','early90','caught','reviews']:
        result['delta_'+field]=result[field]-result.fold.map(result[result.omitted_group.eq('full')].set_index('fold')[field])
    assert result.delta_reviews.eq(0).all()
    result.to_csv(output/'group_ablation.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.inputs,args.output)

