"""Table S7 (x04): tuning criterion, sample weights and tuning folds.

The training loss stays XGBoost's squared error on log2(D50 um); what changes is how a model is tuned
and stopped, and how much each observation counts in the loss.  Every variant is tuned inside each
outer fold (x01.run_variant, 30 TPE trials) and scored under the random, 5-degree block and kNNDM designs:

  B0          KGE, no weights, random inner folds - the in-protocol baseline (E0 retuned the same way)
  B0_t100     B0 with 100 trials, kNNDM design only - is 30 trials enough?
  B0_s43/44   B0 with other seeds (TPE sampler, xgboost, inner folds) - how much tuning noise alone moves the scores
  M_rmse      RMSE instead of KGE
  M_rkge      mean of the CONUS and outside-CONUS KGE
  W_nse       weights 1 / variance of the reach's region (NSE*, Kratzert et al. 2019)
  W_grp       the four region x bed-type groups weigh the same in total (Idrissi et al. 2022)
  T_kge       KGE, tuned on kNNDM folds rebuilt inside each outer fitting part
  T_rmse      RMSE, kNNDM tuning
  T_rmse_grp  RMSE, kNNDM tuning, group weights

Products: output/cv/{oof,params,scores}_<variant>.{parquet,csv}
QC:       output/qc/x04_<variant>.json (paired differences vs B0 and E0, cluster bootstrap)
Run:  python analyses/alternatives/x04_objective.py [variant ...]
"""

from __future__ import annotations

import sys
import time

import pandas as pd  # noqa: E402

from global_d50 import cv as x01  # noqa: E402  (the CV designs and scoring of m11)

VARIANTS = {
    "B0": {"metric": "kge", "weights": "none", "tuning": "random"},
    "B0_t100": {"metric": "kge", "weights": "none", "tuning": "random", "trials": 100, "designs": ("knndm",)},
    "B0_s43": {"metric": "kge", "weights": "none", "tuning": "random", "seed": 43},
    "B0_s44": {"metric": "kge", "weights": "none", "tuning": "random", "seed": 44},
    "M_rmse": {"metric": "rmse", "weights": "none", "tuning": "random"},
    "M_rkge": {"metric": "rkge", "weights": "none", "tuning": "random"},
    "W_nse": {"metric": "kge", "weights": "nse", "tuning": "random"},
    "W_grp": {"metric": "kge", "weights": "group", "tuning": "random"},
    "T_kge": {"metric": "kge", "weights": "none", "tuning": "knndm"},
    "T_rmse": {"metric": "rmse", "weights": "none", "tuning": "knndm"},
    "T_rmse_grp": {"metric": "rmse", "weights": "group", "tuning": "knndm"},
}


def main() -> None:
    names = sys.argv[1:] or list(VARIANTS)
    model = x01.TrainedModel.load(x01.E0_MODEL)
    train = x01.training_frame(model.features)
    folds = pd.read_parquet(x01.OUT / "folds.parquet")
    assert (folds["HYRIV_ID"].to_numpy() == train["HYRIV_ID"].to_numpy()).all()
    network = x01.network_sample_latlon(x01.network_points())
    for name in names:
        spec = VARIANTS[name]
        start = time.time()
        frame, params = x01.run_variant(spec, train, folds, model.features, network, spec.get("designs", x01.DESIGNS))
        print(f"[x04] {name}: {time.time() - start:.0f} s", flush=True)
        x01.save_variant("x04", name, frame, params, folds)


if __name__ == "__main__":
    main()
