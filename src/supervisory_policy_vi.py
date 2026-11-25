"""Choose a four-quarter policy on development inputs, then evaluate the frozen rule."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from supervision_models import fit_candidate, UP_FOLDS

RATIOS = ['capital', 'noncurrent', 'roa', 'liquidity']
MODELS = ['Vốn thấp', 'Logistic 4', 'HGB · 40 biến', 'HGB · 48 biến, tinh chỉnh', 'HGB · chọn biến L1']
BUDGETS = (.0025, .005, .01, .02, .03, .05)
KEYS = ['CERT', 'REPDTE']
PRIORITY = ['caught', 'caught90', 'ap', 'reviews']


def attach_outcomes(predictions, events, exits):
    if predictions.duplicated(['CERT', 'REPDTE']).any():
        raise ValueError('Duplicate bank-quarter predictions.')
    frame = predictions.merge(events, on='CERT', how='left', validate='many_to_one')
    frame = frame.merge(exits, on='CERT', how='left', validate='many_to_one')
    report_on = pd.to_datetime(frame['REPDTE'], format='%Y%m%d')
    failure = frame['failed_on']
    expected = failure.gt(report_on) & failure.le(report_on + pd.DateOffset(years=1))
    if not np.array_equal(expected.to_numpy(), frame['label'].eq(1).to_numpy()):
        raise ValueError('Stored labels disagree with the FDIC event dates.')
    decision_on = report_on + pd.Timedelta(days=45)
    frame['eligible'] = ~failure.le(decision_on) & ~frame['exit_on'].le(decision_on)
    frame['lead_days'] = (failure - decision_on).dt.days
    frame['timely'] = expected & frame['eligible'] & frame['lead_days'].ge(90)
    frame['loss_usd'] = frame['COST'].where(frame['COST'].gt(0)) * 1000
    if frame.loc[expected, 'failed_on'].isna().any():
        raise ValueError('Missing event dates for positive labels.')
    return frame


def ec_train_cut(block, model, review_ratio, cap):
    """Select threshold using earlier OOF only. Charge every reviewed report."""
    review_counts = block.loc[block.eligible, model].value_counts().rename('review')
    # Across separate windows, bank-failure dates can be attributed to each window.
    eligible = block.loc[block.timely, ['fold', 'CERT', model, 'loss_usd']]
    timely = eligible.groupby(['fold', 'CERT']).agg(score=(model, 'max'), loss=('loss_usd', 'first'))
    captured = timely.assign(loss=timely.loss.clip(upper=cap)).groupby('score').loss.sum().rename('gain')
    totals = pd.concat([review_counts, captured], axis=1).fillna(0).sort_index(ascending=False).cumsum()
    utility = totals.gain - review_ratio * totals.review
    if utility.empty or utility.max() <= 0:
        return float(np.nextafter(1., 2.)), 0.
    threshold = utility.idxmax()
    return float(threshold), float(utility.loc[threshold])


def fit(name, train):
    if name == MODELS[0]:
        return dict(name=name, median=train.capital.median())
    if name == MODELS[1]:
        x = train[RATIOS]
        lo, hi = x.quantile(.01), x.quantile(.99)
        estimator = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                  LogisticRegression(max_iter=500, random_state=65))
        estimator.fit(x.clip(lo, hi, axis=1), train.label)
        return dict(name=name, estimator=estimator, fields=RATIOS, lo=lo, hi=hi)
    estimator, fields, _ = fit_candidate(name, train)
    return dict(name=name, estimator=estimator, fields=fields)


def predict(bundle, frame):
    if bundle['name'] == MODELS[0]:
        return -frame.capital.fillna(bundle['median']).to_numpy()
    x = frame[bundle['fields']]
    if 'lo' in bundle:
        x = x.clip(bundle['lo'], bundle['hi'], axis=1)
    return bundle['estimator'].predict_proba(x)[:, 1]


def load_window(work, start, end):
    filters = [('REPDTE', '>=', start), ('REPDTE', '<=', end)]
    x = pd.read_parquet(work/'supervision/features.parquet', filters=filters)
    impact = pd.read_parquet(work/'bank_quarter_panel.parquet', columns=KEYS+['DEP'], filters=filters)
    latest_label = pd.Timestamp(end) + pd.DateOffset(years=1)
    events = pd.read_parquet(work/'failure_events.parquet', columns=['CERT','failed_on','COST'],
                          filters=[('failed_on','<=',latest_label)])
    exits = pd.read_parquet(work/'exits.parquet', columns=['CERT','exit_on'],
                        filters=[('exit_on','<=',latest_label)])
    outcome = attach_outcomes(x[KEYS+['label']], events, exits)
    return x, outcome.merge(impact,on=KEYS,validate='one_to_one')


def grid(block, names, budgets=BUDGETS, cut=None):
    records = []
    v = block.loc[block.eligible]
    cases = block[block.label.eq(1)].sort_values('REPDTE').drop_duplicates('CERT',keep='last')
    positives = int(v.label.sum())
    for name in names:
        ranked = v.sort_values(['REPDTE',name,'CERT'], ascending=[True,False,True]).copy()
        q = ranked.groupby('REPDTE')
        order = q.cumcount()
        size = q.label.transform('size')
        counts = q.label.agg(['size','sum'])
        ap = average_precision_score(v.label, v[name]) if positives else np.nan
        for budget in budgets:
            mask = order < np.ceil(size * budget)
            if cut is not None:
                mask &= ranked[name].ge(cut)
            alerts = ranked.loc[mask]
            hit = alerts.loc[alerts.label.eq(1)]
            lead = hit.groupby('CERT').lead_days.max()
            captured = cases.CERT.isin(lead.index)
            tp, reviews = len(hit), len(alerts)
            fp, fn = reviews-tp, positives-tp
            tn = len(v)-positives-fp
            nq = alerts.groupby('REPDTE').size().reindex(counts.index,fill_value=0)
            records.append(dict(model=name,budget=budget,reviews=reviews,tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/reviews if reviews else np.nan,recall=tp/positives if positives else np.nan,
                accuracy=(tp+tn)/len(v),ap=ap,caught=len(lead),events=len(cases),caught90=int(lead.ge(90).sum()),
                peak=int(nq.max()), ceiling=np.minimum(nq,counts['sum']).sum()/reviews if reviews else np.nan,
                lead_median=lead.median(),dep_coverage=cases.loc[captured,'DEP'].sum()/cases.DEP.sum(),
                loss_coverage=cases.loc[captured,'loss_usd'].sum()/cases.loss_usd.sum() if cases.loss_usd.sum() else np.nan,
                known_cases=cases.loss_usd.notna().sum(),loss_captured=cases.loc[captured,'loss_usd'].sum()))
    return pd.DataFrame(records)


def cost_gate(scores, name, budget, ratio):
    seed = scores.loc[scores.fold.eq(scores.fold.min()) & scores.label.eq(1)].drop_duplicates('CERT')
    cap = seed.loss_usd.quantile(.95)
    v = scores.loc[scores.eligible].sort_values(['REPDTE',name,'CERT'],ascending=[True,False,True])
    grouped = v.groupby('REPDTE')
    pool = v.loc[grouped.cumcount() < np.ceil(grouped.label.transform('size')*budget)].copy()
    pool['timely'] = pool.label.eq(1)
    return float(ec_train_cut(pool,name,ratio,cap)[0])
