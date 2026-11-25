"""Development-only complexity and probability diagnostics for the frozen HGB40."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from development_fit import KEY, MODELS, P, PROTOCOL, ROOT, UP_EXPANDED, digest, guard, model_config, polars_features
from development_evaluate import availability
import json


def run(inputs, predictions=None):
    files = {n: inputs / (n + ".parquet") for n in ("financials", "failure_events", "exits", "oof")}
    manifest = json.loads((inputs / "manifest.json").read_text())
    assert digest(PROTOCOL) == manifest["protocol_sha256"]
    guard(files.values())
    for name in ("financials", "exits", "failure_events"):
        assert digest(files[name]) == manifest[name]["sha256"]
    panel = polars_features(inputs, P["last_report"]).collect().to_pandas()
    assert panel.REPDTE.max() == P["last_report"] and not panel.duplicated(KEY).any()
    panel["report_on"] = pd.to_datetime(panel.REPDTE)
    for name, column in [("failure_events", "failed_on"), ("exits", "exit_on")]:
        if column not in panel:
            panel = panel.merge(pd.read_parquet(files[name])[["CERT", column]], how="left", validate="many_to_one")
    panel = availability(panel, 45)
    saved = pd.read_parquet(files["oof"]).set_index(KEY)
    curves, bins, blocks = [], [], []
    for end, start, stop in P["folds"]:
        assert pd.Timestamp(end) + pd.DateOffset(years=1) < pd.Timestamp(start)
        train = panel.loc[panel.REPDTE.le(end)]
        valid = panel.loc[panel.REPDTE.between(start, stop) & panel.eligible]
        period = start[:4] + "-" + stop[:4]
        if predictions is not None:
            block = valid[KEY + ['report_on', 'eligible', 'lead', 'label']].copy()
            block['fold'] = len(blocks)
            blocks.append(block)
        pipe = model_config(MODELS[2])[0]
        prep, model = pipe[:-1], pipe.steps[-1][1]
        reference_iter = model.max_iter
        assert reference_iter == 90 and not model.early_stopping
        X = prep.fit_transform(train[UP_EXPANDED], train.label)
        V = prep.transform(valid[UP_EXPANDED])
        mask = train.eligible.to_numpy()
        T = X[mask]
        yt, yv = train.label[mask], valid.label
        prior = yt.mean()
        for rounds in [30, 60, 90, 150]:
            model.set_params(warm_start=True, max_iter=rounds).fit(X, train.label)
            pv = model.predict_proba(V)[:, 1]
            if predictions is not None and rounds <= 90:
                block[f'score{rounds}'] = pv
            row = dict(period=period, rounds=rounds, train_rate=prior, valid_rate=yv.mean(),
                       train_ap=average_precision_score(yt, model.predict_proba(T)[:, 1]),
                       valid_ap=average_precision_score(yv, pv))
            curves.append(row)
            if rounds == reference_iter:
                expected = saved.loc[pd.MultiIndex.from_frame(valid[KEY]), "HGB40"]
                np.testing.assert_allclose(pv, expected, atol=1e-9, rtol=0)
                for metric, fn in [("brier", brier_score_loss), ("logloss", log_loss)]:
                    row[metric] = fn(yv, pv)
                    row[metric + "_prior"] = fn(yv, np.full(len(yv), prior))
                scored = pd.DataFrame({"score": pv, "label": yv.to_numpy()})
                bands = pd.cut(pv, [0,.01,.05,.1,.2,.4,.6,.8,1], include_lowest=True)
                grouped = scored.groupby(bands, observed=True).agg(n=("score","size"), positives=("label","sum"),
                                  predicted=("score","mean"), observed=("label","mean")).reset_index(drop=True)
                bins.append(grouped.assign(period=period))
        print(period, flush=True)
    dest = ROOT / "evidence/development"
    pd.DataFrame(curves).to_csv(dest / "complexity.csv", index=False)
    if predictions is not None:
        pd.concat(blocks, ignore_index=True).to_parquet(predictions, index=False)
    pd.concat(bins).to_csv(dest / "reliability.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--predictions", type=Path, help="Optional local development-only scores for forward validation")
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.inputs, args.predictions)
