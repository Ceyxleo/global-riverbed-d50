"""Model step 05 - tune and train the XGBoost model on log2(D50).

Reproduces the notebook's ``XGBModelPipeline``: take m03's train set (70% of the
observations) restricted to the predictors m04 chose, split it 70/30 again, tune on the inner
train split with optuna + 5-fold CV, then fit with early stopping watched on the inner test
split.  The 30% m01 held out is never touched here - m06 uses it as the independent check.

So the observations end up split 49% fit / 21% early stopping / 30% validation.  The inner
test scores are therefore optimistic (early stopping saw them); the validation number is the
one to report.

Both objectives search the *same* hyper-parameter box (``--space wide``), so that comparing
``--metric kge`` with ``--metric mase`` compares objectives and not search spaces.  The
notebook's narrower box is still available as ``--space conservative``.

Product: model/model_<metric>_<n_tree>_<trials>.pkl   (booster + split + settings)
QC:      output/qc/m05_<metric>_<n_tree>_<trials>.json + printed scores

Run:  python scripts/m05_train.py
      python scripts/m05_train.py --metric mase --n-tree 600 --trials 500 --n-jobs 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import optuna
import xgboost as xgb
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split

from global_d50.modeling import (
    SEARCH_SPACES,
    SEED,
    TrainedModel,
    design_columns,
    kge_2009,
    log2_target,
    mase,
    metric_setup,
    model_path,
    selected_features,
    suggest_params,
    training_rows,
)
from global_d50.util import report_qc

CV_FOLDS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=("kge", "mase"), default="kge", help="objective to tune and stop on")
    parser.add_argument("--space", choices=tuple(SEARCH_SPACES), default="wide", help="hyper-parameter ranges")
    parser.add_argument("--n-tree", type=int, default=200, help="maximum boosting rounds (paper: 200)")
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=50,
        help="rounds without improvement before a fit stops; a fixed number on purpose - "
        "scaling it with --n-tree would confound 'bigger budget' with 'different stopping rule'",
    )
    parser.add_argument("--trials", type=int, default=200, help="optuna trials (paper: 200)")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="parallel optuna trials; >1 is faster but no longer exactly reproducible",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--features", nargs="*", help="override m04's predictor list")
    parser.add_argument(
        "--all-design",
        action="store_true",
        help="train on every column m03 wrote, skipping m04 entirely (to compare against it)",
    )
    parser.add_argument("--tag", help="label appended to the model file name, for side experiments")
    parser.add_argument("--selection", type=Path, help="m04 product to take the predictors from")
    parser.add_argument(
        "--rows",
        choices=("all", "conus", "global"),
        default="all",
        help="fit on all observations, only CONUS (USGS/USACE), or only the ones outside CONUS",
    )
    parser.add_argument("--drop", nargs="*", default=[], help="predictors to leave out of the run")
    parser.add_argument(
        "--drop-source",
        nargs="*",
        default=[],
        help="observation sources to leave out of the fit (e.g. usace)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    feval, score, maximize, direction = metric_setup(args.metric)

    features = args.features or (
        design_columns() if args.all_design else selected_features(args.selection)
    )
    if args.drop:
        missing = [name for name in args.drop if name not in features]
        if missing:
            raise SystemExit(f"--drop names that are not in the predictor list: {missing}")
        features = [name for name in features if name not in args.drop]

    train = training_rows(features, args.rows, args.drop_source)
    X, y = train[features], log2_target(train)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=args.seed)

    dtrain = xgb.DMatrix(X_train, label=y_train)

    def stopping() -> list[xgb.callback.TrainingCallback]:
        # a fresh callback per fit: EarlyStopping keeps its history in the object, and a reused
        # instance never records a best iteration on the next booster (xgb.cv then crashes)
        return [
            xgb.callback.EarlyStopping(
                rounds=args.early_stopping, metric_name=args.metric, maximize=maximize
            )
        ]

    def objective(trial) -> float:
        history = xgb.cv(
            suggest_params(trial, args.space),
            dtrain,
            num_boost_round=args.n_tree,
            seed=args.seed,
            nfold=CV_FOLDS,
            maximize=maximize,
            custom_metric=feval,
            callbacks=stopping(),
            verbose_eval=False,
        )
        trial.set_user_attr("n_estimators", len(history))
        return float(history.iloc[-1][f"test-{args.metric}-mean"])

    def announce(study: optuna.Study, _trial) -> None:
        if len(study.trials) % 25 == 0:
            print(f"  {len(study.trials)}/{args.trials} trials, best {args.metric} {study.best_value:.4f}", flush=True)

    study = optuna.create_study(direction=direction, sampler=TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.trials, n_jobs=args.n_jobs, callbacks=[announce])

    best_params = dict(study.best_trial.params)
    best_params.update(booster="gbtree", disable_default_eval_metric=1)
    booster = xgb.train(
        best_params,
        dtrain,
        num_boost_round=args.n_tree,
        evals=[(dtrain, "train"), (xgb.DMatrix(X_test, label=y_test), "test")],
        custom_metric=feval,
        maximize=maximize,
        callbacks=stopping(),
        verbose_eval=False,
    )

    model = TrainedModel(
        metric=args.metric,
        space=args.space,
        n_tree=args.n_tree,
        trials=args.trials,
        seed=args.seed,
        features=list(features),
        best_params=best_params,
        cv_n_estimators=int(study.best_trial.user_attrs["n_estimators"]),
        best_iteration=int(booster.best_iteration),
        booster=booster,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        rows=args.rows,
        drop_sources=tuple(args.drop_source),
        selection=(
            "--features on the command line"
            if args.features
            else "m03 design matrix (no selection)" if args.all_design
            else (args.selection.name if args.selection else "m04 default")
        ),
    )
    predicted_train, predicted_test = model.predict(X_train), model.predict(X_test)
    model.scores = {
        "kge_train": kge_2009(y_train, predicted_train),
        "kge_test": kge_2009(y_test, predicted_test),
        "mase_train": mase(y_train, predicted_train),
        "mase_test": mase(y_test, predicted_test),
    }

    path = model_path(args.metric, args.n_tree, args.trials, args.tag)
    model.save(path)

    step = f"m05_{args.metric}_{args.n_tree}_{args.trials}{'_' + args.tag if args.tag else ''}"
    lines: list[tuple[str, object]] = [
        ("predictors", f"{len(features)}: {', '.join(features)}"),
        (
            "observations with a D50",
            f"{len(train):,} ({args.rows}"
            + (f", without {', '.join(args.drop_source)}" if args.drop_source else "")
            + ")",
        ),
        ("  inner train (fitted)", len(X_train)),
        ("  inner test (early stopping)", len(X_test)),
        ("objective / search space", f"{args.metric} / {args.space}"),
        ("optuna trials", f"{args.trials} (n_jobs={args.n_jobs}{', not reproducible' if args.n_jobs > 1 else ''})"),
        ("early stopping", f"{args.early_stopping} rounds without improvement"),
        (f"best CV {args.metric}", f"{study.best_value:.4f}"),
        ("trees: CV suggested / early stopping used", f"{model.cv_n_estimators} / {model.best_iteration + 1} of {args.n_tree}"),
        ("KGE inner train / inner test", f"{model.scores['kge_train']:.3f} / {model.scores['kge_test']:.3f}"),
        ("MASE inner train / inner test", f"{model.scores['mase_train']:.3f} / {model.scores['mase_test']:.3f}"),
        ("r inner test", f"{np.corrcoef(y_test, predicted_test)[0, 1]:.3f}"),
        ("best parameters", ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in best_params.items())),
        ("predictors left out", ", ".join(args.drop) if args.drop else "none"),
        ("product", path.relative_to(path.parents[1]).as_posix()),
    ]
    report_qc(step, "tuned XGBoost model on log2(D50)", lines)


if __name__ == "__main__":
    main()
