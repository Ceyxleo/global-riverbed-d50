"""Table S6: fit / early-stopping / out-of-fold CV / evaluation scores of the models tuned in six search spaces.

For each ``model/model_kge_*_E*.pkl`` of the data root (analyses/tuning_spaces.sh): tuned parameters and trees,
then KGE, r, R2, MASE, typical error (2^median|dlog2|) and median bias for all / CONUS / global on the
training reaches (1,568), the testing reaches of early stopping (673), 5-fold out-of-fold CV on all 2,241
training and testing reaches (refitted with the model's parameters and tree count, KFold(shuffle, seed 42) as
m10 does) and the evaluation reaches (961), plus the gaps, the evaluation bootstrap interval and the paired
dKGE vs E0.  The rule for choosing a space uses the per-fold CV KGE only (evaluation reaches unused): the
highest mean, then within one SE of it the shallowest trees and the largest min_child_weight.
E0 (the wide space) must be the final model bit for bit; FINAL_MODEL points at it.

Product: output/model/overfit_table.csv   QC: printed
Run:  FINAL_MODEL=<main data root>/model/model_kge_200_200.pkl python analyses/overfit_table.py
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.model_selection import KFold

from global_d50.evaluation import bootstrap, paired_bootstrap, scores, split_frames
from global_d50.modeling import (
    MODEL_DIR, PICKLE_DIR, PREDICT_SET, TEST_SET, REGION_CONUS, SEED, TrainedModel, log2_target, observation_context, training_rows,
)

REFERENCE = Path(os.environ["FINAL_MODEL"])
PARAMS = ("max_depth", "min_child_weight", "eta", "subsample", "colsample_bytree", "lambda", "alpha", "gamma", "max_delta_step")
REGIONS = {"all": None, "conus": True, "global": False}


def metrics(frame: pd.DataFrame, split: str) -> dict[str, float]:
    out = {}
    for region, conus in REGIONS.items():
        part = frame if conus is None else frame[(frame["region"] == REGION_CONUS) == conus]
        s = scores(part["observed"], part["predicted"])
        s["bias"] = float(np.median(part["predicted"] - part["observed"]))
        out |= {f"{k}_{split}_{region}": v for k, v in s.items()}
    return out


def out_of_fold(model: TrainedModel) -> tuple[pd.DataFrame, list[float]]:
    train = training_rows(model.features).merge(observation_context(), on="HYRIV_ID", how="left")
    X, y = train[model.features], log2_target(train)
    predicted, fold_kge = np.empty(len(train)), []
    for fit_idx, hold_idx in KFold(5, shuffle=True, random_state=SEED).split(X):
        booster = xgb.train(model.best_params, xgb.DMatrix(X.iloc[fit_idx], label=y.iloc[fit_idx], missing=np.nan),
                            num_boost_round=model.best_iteration + 1)
        predicted[hold_idx] = booster.predict(xgb.DMatrix(X.iloc[hold_idx], missing=np.nan))
        fold_kge.append(scores(y.iloc[hold_idx], predicted[hold_idx])["KGE"])
    return pd.DataFrame({"observed": y.to_numpy(), "predicted": predicted, "region": train["region"]}), fold_kge


paths = sorted(PICKLE_DIR.glob("model_kge_*_E*.pkl"), key=lambda p: int(re.search(r"_E(\d+)", p.name).group(1)))
rows, test_pred = [], {}
for path in paths:
    model = TrainedModel.load(path)
    tag = re.search(r"_(E\d+\w*)\.pkl$", path.name).group(1)
    frames = split_frames(model)
    oof, fold_kge = out_of_fold(model)
    test = frames["held-out validation"]
    test_pred[tag] = test["predicted"].to_numpy()
    row = {"model": tag, "space": model.space, "n_tree": model.n_tree, "trees": model.best_iteration + 1}
    row |= {p: model.best_params[p] for p in PARAMS}
    for split, frame in (("fit", frames["train"]), ("es", frames["inner test"]), ("cv", oof), ("test", test)):
        row |= metrics(frame, split)
    row["cv_fold_kge_mean"], row["cv_fold_kge_se"] = np.mean(fold_kge), np.std(fold_kge, ddof=1) / np.sqrt(5)
    row["test_kge_lo"], row["test_kge_hi"] = bootstrap(test["observed"], test["predicted"])["KGE"]
    d = paired_bootstrap(test["observed"], next(iter(test_pred.values())), test["predicted"])["KGE"]
    row["dkge_vs_E0"], row["dkge_vs_E0_lo"], row["dkge_vs_E0_hi"] = d
    for region in ("all", "conus"):
        row[f"gap_fit_test_{region}"] = row[f"KGE_fit_{region}"] - row[f"KGE_test_{region}"]
        row[f"gap_cv_test_{region}"] = row[f"KGE_cv_{region}"] - row[f"KGE_test_{region}"]
    rows.append(row)
    print(f"[overfit] {tag}: CV fold KGE {row['cv_fold_kge_mean']:.3f} +- {row['cv_fold_kge_se']:.3f}", flush=True)

table = pd.DataFrame(rows)
table.to_csv(MODEL_DIR / "overfit_table.csv", index=False)

# --- the pre-declared selection rule (CV only) --------------------------------------------
best = table.loc[table["cv_fold_kge_mean"].idxmax()]
eligible = table[table["cv_fold_kge_mean"] >= best["cv_fold_kge_mean"] - best["cv_fold_kge_se"]]
picked = eligible.sort_values(["max_depth", "min_child_weight"], ascending=[True, False]).iloc[0]

# --- E0 must be the current final model, bit for bit ------------------------------------
e0, reference = TrainedModel.load(paths[0]), TrainedModel.load(REFERENCE)
obs = pd.concat([training_rows(e0.features), pd.read_parquet(TEST_SET)])
network = next(pq.ParquetFile(PREDICT_SET).iter_batches(columns=e0.features, batch_size=250_000)).to_pandas()
dpred = max(np.abs(e0.predict(x) - reference.predict(x)).max() for x in (obs, network))
same_raw = bytes(e0.booster.save_raw()) == bytes(reference.booster.save_raw())

print("=== overfit comparison (KGE; fit / CV / testing, all | CONUS) ===")
for r in table.itertuples():
    print(f"{r.model:16s} depth {r.max_depth:2d} mcw {r.min_child_weight:6.2f} trees {r.trees:4d} | "
          f"{r.KGE_fit_all:.3f} / {r.KGE_cv_all:.3f} / {r.KGE_test_all:.3f} [{r.test_kge_lo:.3f}, {r.test_kge_hi:.3f}] | "
          f"{r.KGE_fit_conus:.3f} / {r.KGE_cv_conus:.3f} / {r.KGE_test_conus:.3f} | "
          f"CV folds {r.cv_fold_kge_mean:.3f}+-{r.cv_fold_kge_se:.3f} | dKGE vs E0 {r.dkge_vs_E0:+.3f} "
          f"[{r.dkge_vs_E0_lo:+.3f}, {r.dkge_vs_E0_hi:+.3f}]")
print(f"best mean CV KGE: {best['model']} {best['cv_fold_kge_mean']:.3f} (SE {best['cv_fold_kge_se']:.3f}); "
      f"within 1 SE: {', '.join(eligible['model'])}")
print(f"selection rule picks: {picked['model']} (space {picked['space']})")
print(f"E0 vs current model: max |dpred| = {dpred:.3g} on {len(obs):,} observations + {len(network):,} network reaches; "
      f"identical booster bytes: {same_raw}")
print(f"product: {MODEL_DIR / 'overfit_table.csv'}")
