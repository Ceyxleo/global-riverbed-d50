"""Model step 08 - how much does the model lean on each predictor?

Refit the model once per predictor with that predictor removed, reusing the tuned
hyper-parameters, and see how far the score falls.  A predictor whose removal changes nothing
is redundant; one whose removal hurts is doing real work.

Faithful to the notebook: the refits use 100 boosting rounds (not the tuned model's tree
budget) and the same 70/30 split, so the runs differ only by the missing column.  The
notebook's plot compares against a hard-coded baseline of 0.8699; here the baseline is the
full-predictor refit under identical settings, computed below.

Product: output/model/loo_sensitivity.csv   (per removed predictor: KGE train/test and change)
QC:      output/qc/m08.json + printed ranking

Run:  python scripts/m08_sensitivity.py [--n-tree 100]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from global_d50.modeling import (
    LOO_SENSITIVITY,
    MODEL_DIR,
    TRAIN_SET,
    TrainedModel,
    best_model_path,
    kge_2009,
    load_design,
    log2_target,
    mase,
    metric_setup,
)
from global_d50.util import report_qc

EARLY_STOPPING_ROUNDS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="model pickle (default: best held-out KGE in m06)")
    parser.add_argument("--n-tree", type=int, default=100, help="boosting rounds per refit (notebook: 100)")
    return parser.parse_args()


def refit(features: list[str], data: pd.DataFrame, model: TrainedModel, n_tree: int) -> dict[str, float]:
    feval, _, maximize, _ = metric_setup(model.metric)
    X, y = data[features], log2_target(data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=model.seed)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    booster = xgb.train(
        model.best_params,
        dtrain,
        num_boost_round=n_tree,
        evals=[(dtrain, "train"), (dtest, "test")],
        custom_metric=feval,
        maximize=maximize,
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=EARLY_STOPPING_ROUNDS, metric_name=model.metric, maximize=maximize
            )
        ],
        verbose_eval=False,
    )
    trees = (0, booster.best_iteration + 1)
    predicted_train = booster.predict(dtrain, iteration_range=trees)
    predicted_test = booster.predict(dtest, iteration_range=trees)
    return {
        "kge_train": kge_2009(y_train, predicted_train),
        "kge_test": kge_2009(y_test, predicted_test),
        "mase_train": mase(y_train, predicted_train),
        "mase_test": mase(y_test, predicted_test),
        "trees_used": booster.best_iteration + 1,
    }


def main() -> None:
    args = parse_args()
    path = args.model or best_model_path()
    model = TrainedModel.load(path)

    data = load_design(TRAIN_SET, model.features).dropna(subset=["D50"]).reset_index(drop=True)

    baseline = refit(list(model.features), data, model, args.n_tree)
    rows = [{"removed": "(none - all predictors)", **baseline, "kge_test_change": 0.0}]
    for feature in tqdm(model.features, desc="leave one out", unit="predictor"):
        kept = [name for name in model.features if name != feature]
        result = refit(kept, data, model, args.n_tree)
        rows.append(
            {"removed": feature, **result, "kge_test_change": result["kge_test"] - baseline["kge_test"]}
        )

    report = pd.DataFrame(rows)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(LOO_SENSITIVITY, index=False)

    ranked = report[report["removed"] != "(none - all predictors)"].sort_values("kge_test_change")
    lines: list[tuple[str, object]] = [
        ("model", path.name),
        ("refits", f"{len(model.features)} + 1 baseline, {args.n_tree} rounds each"),
        ("baseline KGE train / test", f"{baseline['kge_train']:.3f} / {baseline['kge_test']:.3f}"),
        ("largest drop when removed", f"{ranked.iloc[0]['removed']} ({ranked.iloc[0]['kge_test_change']:+.3f})"),
        ("smallest effect", f"{ranked.iloc[-1]['removed']} ({ranked.iloc[-1]['kge_test_change']:+.3f})"),
    ]
    for row in ranked.itertuples():
        lines.append((f"  without {row.removed}", f"KGE test {row.kge_test:.3f} ({row.kge_test_change:+.3f})"))
    lines.append(("product", LOO_SENSITIVITY.relative_to(MODEL_DIR.parents[1]).as_posix()))
    report_qc("m08", "leave-one-predictor-out sensitivity", lines)


if __name__ == "__main__":
    main()
