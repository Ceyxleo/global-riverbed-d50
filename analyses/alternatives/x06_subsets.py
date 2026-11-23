"""Table S7 (x06): the 8, 10, 12 and 15 most important predictors instead of all 19.

The predictors are ranked by the final model's mean |SHAP| over the trees it uses (159); each subset is
tuned and scored like the baseline B0 (KGE, no weights, random inner folds, 30 trials) under the kNNDM
design only, and compared with B0 (x04) on the same folds.

Products: output/cv/{oof,params,scores}_S<k>.{parquet,csv}   QC: output/qc/x06_S<k>.json
Run:  python analyses/alternatives/x06_subsets.py      (after x04's B0; about 5 minutes)
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb

from global_d50 import cv as x01  # the CV designs and scoring of m11

SUBSET_SIZES = (8, 10, 12, 15)
B0_SPEC = {"metric": "kge", "weights": "none", "tuning": "random"}


def shap_kept_trees(model) -> np.ndarray:
    """Mean |SHAP| per predictor over the trees the model actually uses, scaled to mean 1."""

    matrix = xgb.DMatrix(model.X_train[model.features], missing=np.nan)
    contributions = model.booster.predict(matrix, pred_contribs=True,
                                          iteration_range=(0, model.best_iteration + 1))[:, :-1]
    weights = np.abs(contributions).mean(axis=0)
    return weights / weights.sum() * len(weights)


def main() -> None:
    start = time.time()
    model = x01.TrainedModel.load(x01.E0_MODEL)
    train = x01.training_frame(model.features)
    folds = pd.read_parquet(x01.OUT / "folds.parquet")
    assert (folds["HYRIV_ID"].to_numpy() == train["HYRIV_ID"].to_numpy()).all()
    features = list(model.features)
    ranked = [features[i] for i in np.argsort(-shap_kept_trees(model))]
    network_latlon = x01.network_sample_latlon(x01.network_points())
    for k in SUBSET_SIZES:
        frame, params = x01.run_variant(B0_SPEC, train, folds, ranked[:k], network_latlon, designs=("knndm",))
        x01.save_variant("x06", f"S{k}", frame, params, folds)
        print(f"[x06] S{k}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
