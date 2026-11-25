"""Fit six fixed candidates on the same four development folds."""
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from supervision_models import model_config
from supervisory_policy_vi import attach_outcomes, KEYS, MODELS, RATIOS, UP_FOLDS, PRIORITY, fit, predict, grid, cost_gate


NAMES = dict(zip([*MODELS[:2], 'HGB current', *MODELS[2:]],
                 ['Low capital', 'Logistic (4)', 'HGB (10)', 'HGB (40)', 'HGB (48, tuned)', 'HGB (L1)']))
CAP = .03


def score_folds(work, name):
    fields = (['capital'] if name == MODELS[0] else
              RATIOS if name == MODELS[1] else model_config(name)[1])
    reports = pd.read_parquet(work/'supervision/features.parquet', columns=KEYS+['label']+fields,
                              filters=[('REPDTE', '<=', UP_FOLDS[-1][2])])
    blocks = []
    with threadpool_limits(limits=1):
        for fold, (end, start, stop) in enumerate(UP_FOLDS):
            if pd.Timestamp(end) + pd.DateOffset(years=1) >= pd.Timestamp(start):
                raise ValueError('Training outcomes extend into validation.')
            train = reports.loc[reports.REPDTE.le(end)]
            valid = reports.loc[reports.REPDTE.between(start, stop)]
            model = fit(name, train)
            block = valid[KEYS+['label']].assign(fold=fold)
            block[NAMES[name]] = predict(model, valid)
            blocks.append(block)
    return pd.concat(blocks, ignore_index=True).set_index(KEYS+['label', 'fold'], verify_integrity=True)


def run(work, workers=4):
    work = Path(work)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        outputs = Parallel(n_jobs=workers)(delayed(score_folds)(work, name) for name in NAMES)
    for result in outputs[1:]:
        pd.testing.assert_index_equal(outputs[0].index, result.index)
    scores = pd.concat(outputs, axis=1).reset_index()
    last_report = UP_FOLDS[-1][2]
    maturity = pd.Timestamp(last_report) + pd.DateOffset(years=1)
    events = pd.read_parquet(work/'failure_events.parquet', columns=['CERT','failed_on','COST'],
                             filters=[('failed_on','<=',maturity)])
    exits = pd.read_parquet(work/'exits.parquet', columns=['CERT','exit_on'],
                            filters=[('exit_on','<=',maturity)])
    deposits = pd.read_parquet(work/'bank_quarter_panel.parquet', columns=KEYS+['DEP'],
                               filters=[('REPDTE','<=',last_report)])
    block = attach_outcomes(scores, events, exits).merge(deposits,on=KEYS,how='left',
                                                         validate='one_to_one',indicator=True)
    if not block['_merge'].eq('both').all():
        raise ValueError('Missing panel keys in validation.')
    names = list(NAMES.values())
    ranking = grid(block,names,[CAP]).sort_values(PRIORITY+['model'],
                    ascending=[False,False,False,True,True]).reset_index(drop=True)
    winner = ranking.model.iloc[0]
    cutoff = cost_gate(block,winner,CAP,10000)
    gated = grid(block,[winner],[CAP],cutoff)
    folds = pd.concat([grid(group,names,[CAP]).assign(fold=f)
                       for f,group in block.groupby('fold')],ignore_index=True)
    rule = dict(model=winner, cap=CAP, cost_scenario_usd=10000, score_cutoff=cutoff,
                priority=PRIORITY, folds=list(UP_FOLDS), outcome_through=str(maturity.date()))
    return ranking, folds, gated, rule
