"""Table S7 (x05): other model forms.

  X_mix    two-stage soft mixture: an XGBoost classifier for P(D50 >= 2 mm) and one XGBoost regressor per
           bed type (fitted on the sand rows / the gravel rows), combined in log2 space as
           P * gravel + (1 - P) * sand - a mixture of experts (Jacobs et al. 1991) whose gate is the
           sand-gravel boundary (Lamb & Venditti 2016).  The classifier is tuned on log loss, the two
           regressors on RMSE within their bed type, all inside each outer fold (x01.tune, 30 trials).
  X_mix_T  the same with kNNDM inner folds.
  X_rf     random forest (scikit-learn, 500 trees; max_features x min_samples_leaf grid scored on KGE with
           random inner folds, 200 trees while tuning).

Scored like every variant (x01): random, 5-degree block and kNNDM designs, paired against B0 and E0.
Products: output/cv/{oof,params,scores}_<variant>.{parquet,csv}   QC: output/qc/x05_<variant>.json
Run:  python analyses/alternatives/x05_models.py [variant ...]
"""

from __future__ import annotations

import sys
import time

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

from global_d50 import cv as x01  # noqa: E402  (the CV designs and scoring of m11)

RF_GRID = [(mf, leaf) for mf in (0.33, 0.6, 1.0) for leaf in (1, 5, 10)]
RF_TREES, RF_TREES_TUNING = 500, 200


def fit_mixture(fit: pd.DataFrame, hold: pd.DataFrame, features, spec: dict, network_latlon: np.ndarray):
    dhold = xgb.DMatrix(hold[features], missing=np.nan)
    folds = x01.inner_folds(fit, spec["tuning"], network_latlon)
    params, rounds, score = x01.tune(fit, features, "logloss", "none", folds, target="is_gravel",
                                     extra={"objective": "binary:logistic"})
    gate = xgb.train(params, xgb.DMatrix(fit[features], label=fit["is_gravel"], missing=np.nan), num_boost_round=rounds)
    p = gate.predict(dhold)
    records = [{"part": "gate", "n_part": len(fit), "rounds": rounds, "inner_score": score, **params}]
    expert = {}
    for bed in ("sand", "gravel"):
        sub = fit[fit["bed"] == bed].reset_index(drop=True)
        params, rounds, score = x01.tune(sub, features, "rmse", "none", x01.inner_folds(sub, spec["tuning"], network_latlon))
        booster = xgb.train(params, xgb.DMatrix(sub[features], label=sub["y"], missing=np.nan), num_boost_round=rounds)
        expert[bed] = booster.predict(dhold)
        records.append({"part": bed, "n_part": len(sub), "rounds": rounds, "inner_score": score, **params})
    return p * expert["gravel"] + (1 - p) * expert["sand"], records


def fit_rf(fit: pd.DataFrame, hold: pd.DataFrame, features, spec: dict, network_latlon: np.ndarray):
    folds = x01.inner_folds(fit, "random", network_latlon)
    X, y = fit[features].to_numpy(dtype=float), fit["y"].to_numpy()

    def forest(trees: int, mf: float, leaf: int) -> RandomForestRegressor:
        return RandomForestRegressor(trees, max_features=mf, min_samples_leaf=leaf, n_jobs=x01.NTHREAD,
                                     random_state=x01.SEED)

    best = (-np.inf, None, None)
    for mf, leaf in RF_GRID:
        predicted = np.empty(len(fit))
        for f in np.unique(folds):
            predicted[folds == f] = forest(RF_TREES_TUNING, mf, leaf).fit(X[folds != f], y[folds != f]).predict(X[folds == f])
        score = x01.tuning_score("kge", fit, predicted)
        if score > best[0]:
            best = (score, mf, leaf)
    score, mf, leaf = best
    model = forest(RF_TREES, mf, leaf).fit(X, y)
    return model.predict(hold[features].to_numpy(dtype=float)), {"inner_score": score, "max_features": mf, "min_samples_leaf": leaf}


VARIANTS = {
    "X_mix": {"fit": fit_mixture, "tuning": "random"},
    "X_mix_T": {"fit": fit_mixture, "tuning": "knndm"},
    "X_rf": {"fit": fit_rf},
}


def main() -> None:
    names = sys.argv[1:] or list(VARIANTS)
    model = x01.TrainedModel.load(x01.E0_MODEL)
    train = x01.training_frame(model.features)
    folds = pd.read_parquet(x01.OUT / "folds.parquet")
    assert (folds["HYRIV_ID"].to_numpy() == train["HYRIV_ID"].to_numpy()).all()
    network = x01.network_sample_latlon(x01.network_points())
    for name in names:
        start = time.time()
        frame, params = x01.run_variant(VARIANTS[name], train, folds, model.features, network)
        print(f"[x05] {name}: {time.time() - start:.0f} s", flush=True)
        x01.save_variant("x05", name, frame, params, folds)


if __name__ == "__main__":
    main()
