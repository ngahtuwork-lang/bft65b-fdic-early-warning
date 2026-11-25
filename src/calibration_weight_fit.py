"""Build a continuous out-of-sample development score history for calibration updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from development_fit import KEY, MODELS, P, PROTOCOL, UP_EXPANDED, digest, guard, model_config, polars_features
from development_evaluate import availability


def build(inputs):
    paths = {n: inputs / f"{n}.parquet" for n in ("financials", "failure_events", "exits", "round_scores")}
    guard(paths.values())
    manifest = json.loads((inputs / "manifest.json").read_text())
    assert manifest["protocol_sha256"] == digest(PROTOCOL)
    for n in ("financials", "failure_events", "exits"):
        assert manifest[n]["sha256"] == digest(paths[n])
    x = polars_features(inputs, P["last_report"]).collect().to_pandas()
    assert x.REPDTE.max() == P["last_report"] and not x.duplicated(KEY).any()
    x["report_on"] = pd.to_datetime(x.REPDTE)
    for n, c in [("failure_events","failed_on"),("exits","exit_on")]:
        if c not in x:
            x = x.merge(pd.read_parquet(paths[n])[["CERT",c]], how="left", validate="m:1")
    x = availability(x,45)
    saved = pd.read_parquet(paths["round_scores"]).set_index(KEY)
    blocks = []
    for k,(end,start,stop) in enumerate(P["folds"]):
        assert pd.Timestamp(end) + pd.DateOffset(years=1) < pd.Timestamp(start)
        tr = x.loc[x.REPDTE.le(end)]
        v = x.loc[x.eligible & x.REPDTE.ge(start)]
        if k+1 < len(P["folds"]):
            v = v.loc[v.REPDTE.lt(P["folds"][k+1][1])]
        block = v[KEY+["report_on","eligible","lead","label"]].copy()
        block["fold"] = np.where(v.REPDTE.le(stop), k, -1)
        for col, weight in [("balanced","balanced"),("unit",None)]:
            model = model_config(MODELS[2])[0]
            model.set_params(histgradientboostingclassifier__class_weight=weight)
            model.fit(tr[UP_EXPANDED],tr.label)
            block[col] = model.predict_proba(v[UP_EXPANDED])[:,1]
        valid = block.loc[block.fold.eq(k)].set_index(KEY)
        np.testing.assert_allclose(valid.balanced,saved.loc[valid.index,"score90"],atol=1e-9,rtol=0)
        blocks.append(block)
        print("Completed paired fits",k,flush=True)
    all_scores = pd.concat(blocks,ignore_index=True)
    assert not all_scores.duplicated(KEY).any()
    dates = all_scores.report_on.dt.to_period("Q").unique()
    assert len(dates) == max(dates).ordinal-min(dates).ordinal+1
    all_scores.to_parquet(inputs/"weight_scores.parquet",index=False)


if __name__ == "__main__":
    a=argparse.ArgumentParser()
    a.add_argument("inputs",type=Path)
    with threadpool_limits(limits=3):
        build(a.parse_args().inputs)
