"""Model configurations used in the matched development comparison."""
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import FEATURES, SEED
from supervision_features import ALL_FEATURES
from temporal_upgrade import UP_EXPANDED, UP_FOLDS

EXPERIMENTS = {
    'HGB · 40 biến': (UP_EXPANDED, None, 'balanced', False),
    'HGB current': (FEATURES, None, None, False),
    'HGB · chọn biến L1': (ALL_FEATURES, None, 'balanced', True),
    'HGB · 48 biến, tinh chỉnh': (ALL_FEATURES, None, 'balanced', False),
}


def model_config(name):
    columns, years, weight, select = EXPERIMENTS[name]
    estimator = make_pipeline(
        SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
        HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=15, min_samples_leaf=75,
            l2_regularization=1, class_weight=weight, early_stopping=False, random_state=65),
    )
    if name.endswith('tinh chỉnh'):
        estimator.set_params(histgradientboostingclassifier__max_leaf_nodes=31,
                             histgradientboostingclassifier__learning_rate=.05,
                             histgradientboostingclassifier__max_iter=120)
    if select:
        estimator.set_params(simpleimputer__add_indicator=False)
        estimator.steps[1:1] = [('standardscaler', StandardScaler()), ('selectfrommodel',
            SelectFromModel(LogisticRegression(C=.002, l1_ratio=1, solver='liblinear', max_iter=350,
                                               class_weight={0: 1, 1: 12}, random_state=SEED),
                            threshold=1e-8))]
    return estimator, columns, years


def fit_candidate(name, train):
    estimator, columns, years = model_config(name)
    if years:
        first_year = int(train.REPDTE.max()[:4]) - years + 1
        train = train.loc[train.REPDTE.ge(f'{first_year}0101')]
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        estimator.fit(train[columns], train.label)
    selector = estimator.named_steps.get('selectfrommodel')
    retained = list(np.asarray(columns)[selector.get_support()]) if selector else list(columns)
    return estimator, columns, dict(train_rows=len(train), first=train.REPDTE.min(),
        last=train.REPDTE.max(), train_positive=int(train.label.sum()), features=retained,
        warnings=[str(w.message) for w in messages if w.category.__name__ != 'FutureWarning'])
