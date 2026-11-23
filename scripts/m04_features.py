"""Model step 04 - choose the predictors: SHAP-vs-noise selection, then a representativeness check.

Two filters, in one step because they are one decision.

**Feature selection** is the notebook's idea: add a column of pure noise, tune and fit XGBoost,
rank the predictors by mean |SHAP|, throw away everything the noise beats, and repeat until the
noise has been the least important predictor ``--patience`` rounds in a row.  If noise is last,
nothing left is merely decorative.  Each round re-tunes from scratch (optuna, TPE, 5-fold CV,
early stopping), which is what makes this the expensive step of the chain.  Once the noise
column is last, nothing gets dropped and everything downstream is seeded identically, so the
final rounds repeat the same numbers - that is the rule working, not a stuck loop.

**The representativeness check** asks whether the training reaches even cover the network the
model is about to be applied to.  Per column it compares the 5/25/50/75/95th percentiles over
the train reaches with the same percentiles over all 8.5M reaches, as a relative difference
``2|q_network - q_train| / (q_network + q_train)``, and vetoes columns whose five differences
average above ``--rep-limit``: predicting there means extrapolating into a range the training
data never covers.  Zeros are excluded along with missing values, because XGBoost handles
sparse columns on its own.  m03's one-hot class columns are compared on prevalence instead -
percentiles of a 0/1 column say nothing, whereas "this lithology covers 30% of the train
reaches and 8% of the network" is exactly the mismatch worth catching.

Default (the paper): selection only, with KGE as the objective, on every column m03 wrote except the 18
attributes of RiverATLAS's "anthropogenic influences" category (population, urban extent, night lights,
roads, human footprint, GDP, HDI; Sect. 2.2 of the paper), which leaves 175 candidates.
``--include-anthropogenic`` keeps them (193 candidates), as in the comparison model of Sect. 4.3.
The representativeness check is kept as an option but is off, because it judges the wrong thing:
a mismatch between the sampled and the global distribution of an attribute says that predictions
in the unsampled range are unsupported - a statement about reaches, which m10's area of
applicability makes directly - not that the attribute is uninformative.  The ratio is also
undefined for attributes that go negative (see below).  The order stays a flag:

``--repcheck none``    selection only (default, the paper)
``--repcheck after``   select on all of m03, then veto - the QC block shows what the check took
``--repcheck before``  check first, select only among the survivors (the notebook's order)

``--rep-values transformed`` compares m02's standardized columns instead of the physical ones.
Two things change and neither is subtle: a standardized column is centred on zero, so
``q_network + q_train`` collapses towards zero at the median and flips sign below it - the ratio
explodes or comes out negative - and the "drop the zeros" rule stops doing anything, because a
raw zero becomes some non-zero constant after the transform.  The QC block reports how many
columns end up with a negative difference, which is the number to look at before trusting
anything else in that mode.  Four predictors (mean annual temperature, the climate moisture
index) legitimately go negative even on raw values and pass the limit by being negative; those
are counted too rather than hidden.

Products: output/model/selected_features.json  (final predictors, the rounds, what was vetoed)
          output/model/rep_check.csv           (per column: the five differences and the verdict)
QC:       output/qc/m04.json + printed rounds and vetoes

Run:  python scripts/m04_features.py
      python scripts/m04_features.py --metric mase --tag mase
      python scripts/m04_features.py --repcheck before --rep-values transformed
      python scripts/m04_features.py --trials 50 --n-tree 100    # quicker
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import optuna
import pandas as pd
import pyarrow.parquet as pq
import shap
import xgboost as xgb
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer
from tqdm import tqdm

from global_d50.modeling import (
    SEARCH_SPACES,
    ALL_RAW,
    ALL_TRANS,
    MODEL_DIR,
    PREDICTOR_SETS,
    PREDICT_SET,
    SEED,
    STATUS_ALL,
    TRAIN_SET,
    is_anthropogenic,
    design_columns,
    predictor_names,
    indicator_columns,
    kge_2009,
    load_design,
    log2_target,
    mase,
    metric_setup,
    rep_check_path,
    selection_path,
    suggest_params,
)
from global_d50.util import report_qc

RANDOM_COLUMN = "rand"
CV_FOLDS = 5
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
QUANTILE_NAMES = ("5th", "25th", "50th", "75th", "95th")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=("kge", "mase"), default="kge", help="objective the selection tunes on")
    parser.add_argument(
        "--candidates",
        choices=tuple(PREDICTOR_SETS),
        default=STATUS_ALL,
        help="restrict the candidates to one of the two attributes_info_all.csv rules; "
        "no_classes keeps only the 193 columns the notebook's rule flags, status_all keeps "
        "everything m03 wrote (default). Only meaningful when m01 ran with --predictors status_all",
    )
    parser.add_argument(
        "--repcheck",
        choices=("after", "before", "none"),
        default="none",
        help="no representativeness check (default, the paper - m10's area of applicability "
        "replaces it), check the selected predictors afterwards, or check the candidates before",
    )
    parser.add_argument(
        "--rep-values",
        choices=("raw", "transformed"),
        default="raw",
        help="compare the physical values (default) or m02's standardized ones - see the docstring",
    )
    parser.add_argument("--rep-limit", type=float, default=1.0, help="keep columns whose average difference is <= this")
    parser.add_argument("--space", choices=tuple(SEARCH_SPACES), default="wide", help="hyper-parameter ranges")
    parser.add_argument("--trials", type=int, default=100, help="optuna trials per selection round")
    parser.add_argument("--n-tree", type=int, default=200, help="boosting rounds per fit")
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=50,
        help="rounds without improvement before a fit stops; a fixed number on purpose - "
        "scaling it with --n-tree would confound 'bigger budget' with 'different stopping rule'",
    )
    parser.add_argument("--patience", type=int, default=3, help="rounds the noise must stay least important")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tag", help="label appended to the product names, for side experiments")
    parser.add_argument("--include-anthropogenic", action="store_true",
                        help="keep the 18 anthropogenic candidates (the comparison model of Sect. 4.3)")
    return parser.parse_args()


# --- representativeness -------------------------------------------------------


def quantiles(values: np.ndarray) -> np.ndarray:
    """Percentiles of the informative values only: missing and exact zeros are dropped."""

    usable = values[np.isfinite(values) & (values != 0)]
    if not usable.size:
        return np.full(len(QUANTILES), np.nan)
    return np.quantile(usable, QUANTILES)


def column_values(name: str, label: str, source) -> np.ndarray:
    """One predictor for the rows with this label, read a column at a time (8.5M rows)."""

    table = pq.read_table(source, columns=[name], filters=[("label", "==", label)])
    return table.column(0).to_numpy(zero_copy_only=False).astype("float64")


def quantile_rows(columns: list[str], source) -> list[dict[str, object]]:
    """Train-vs-network relative difference at five percentiles, per continuous predictor."""

    rows = []
    for name in tqdm(columns, desc="rep check", unit="col"):
        train_q = quantiles(column_values(name, "train", source))
        network_q = quantiles(column_values(name, "predict", source))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = 2 * np.abs(network_q - train_q) / (network_q + train_q)
        rows.append({"feature": name, **dict(zip(QUANTILE_NAMES, ratio)), "average": float(np.mean(ratio))})
    return rows


def prevalence_rows(columns: list[str]) -> list[dict[str, object]]:
    """Relative difference in how often each class occurs, train reaches vs whole network."""

    if not columns:
        return []
    train = pq.read_table(TRAIN_SET, columns=columns).to_pandas().mean()
    network = pq.read_table(PREDICT_SET, columns=columns).to_pandas().mean()
    rows = []
    for name in columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = 2 * abs(network[name] - train[name]) / (network[name] + train[name])
        rows.append(
            {
                "feature": name,
                **{quantile: np.nan for quantile in QUANTILE_NAMES},
                "average": float(ratio),
                "train_share": float(train[name]),
                "network_share": float(network[name]),
            }
        )
    return rows


def representativeness(columns: list[str], args: argparse.Namespace) -> pd.DataFrame:
    """The per-column verdict table; also written out as ``rep_check.csv``."""

    indicators = [name for name in indicator_columns() if name in columns]
    continuous = [name for name in columns if name not in indicators]
    source = ALL_RAW if args.rep_values == "raw" else ALL_TRANS

    report = pd.DataFrame(quantile_rows(continuous, source) + prevalence_rows(indicators))
    report["keep"] = report["average"] <= args.rep_limit
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(rep_check_path(args.tag), index=False)
    return report


# --- feature selection --------------------------------------------------------


def noise_column(n_rows: int, seed: int) -> np.ndarray:
    """Uniform noise put through the same transform as the real predictors."""

    np.random.seed(seed)
    values = np.random.rand(n_rows, 1)
    return PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(values).ravel()


def stopping(metric: str, maximize: bool, rounds: int) -> list[xgb.callback.TrainingCallback]:
    # a fresh callback per fit: EarlyStopping keeps its history in the object, and a reused
    # instance never records a best iteration on the next booster (xgb.cv then crashes)
    return [xgb.callback.EarlyStopping(rounds=rounds, metric_name=metric, maximize=maximize)]


def tune(X: pd.DataFrame, y: pd.Series, args: argparse.Namespace) -> dict[str, object]:
    feval, _, maximize, direction = metric_setup(args.metric)
    dtrain = xgb.DMatrix(X, label=y)

    def objective(trial) -> float:
        history = xgb.cv(
            suggest_params(trial, args.space),
            dtrain,
            num_boost_round=args.n_tree,
            seed=args.seed,
            nfold=CV_FOLDS,
            maximize=maximize,
            custom_metric=feval,
            callbacks=stopping(args.metric, maximize, args.early_stopping),
            verbose_eval=False,
        )
        trial.set_user_attr("n_estimators", len(history))
        return float(history.iloc[-1][f"test-{args.metric}-mean"])

    study = optuna.create_study(direction=direction, sampler=TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)
    params = dict(study.best_trial.params)
    params.update(booster="gbtree", disable_default_eval_metric=1)
    return params


def fit(params: dict[str, object], X_train, y_train, X_test, y_test, args) -> xgb.Booster:
    feval, _, maximize, _ = metric_setup(args.metric)
    return xgb.train(
        params,
        xgb.DMatrix(X_train, label=y_train),
        num_boost_round=args.n_tree,
        evals=[(xgb.DMatrix(X_train, label=y_train), "train"), (xgb.DMatrix(X_test, label=y_test), "test")],
        custom_metric=feval,
        maximize=maximize,
        callbacks=stopping(args.metric, maximize, args.early_stopping),
        verbose_eval=False,
    )


def select(candidates: list[str], args: argparse.Namespace) -> tuple[list[str], list[dict], bool]:
    """Drop everything the noise column beats, until the noise is last ``--patience`` times."""

    train = load_design(TRAIN_SET, candidates)
    X = train[candidates].copy()
    y = log2_target(train)
    X[RANDOM_COLUMN] = noise_column(len(X), args.seed)

    rounds: list[dict[str, object]] = []
    consecutive = 0
    stopped_on_ties = False
    while consecutive < args.patience:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=args.seed)
        params = tune(X_train, y_train, args)
        model = fit(params, X_train, y_train, X_test, y_test, args)
        best_range = (0, model.best_iteration + 1)
        predicted_train = model.predict(xgb.DMatrix(X_train), iteration_range=best_range)
        predicted_test = model.predict(xgb.DMatrix(X_test), iteration_range=best_range)

        importance = pd.Series(
            np.abs(shap.TreeExplainer(model).shap_values(X_train)).mean(axis=0), index=X_train.columns
        ).sort_values()
        least_important_is_noise = importance.index[0] == RANDOM_COLUMN
        consecutive = consecutive + 1 if least_important_is_noise else 0
        to_drop = importance[importance < importance[RANDOM_COLUMN]].index.tolist()

        rounds.append(
            {
                "round": len(rounds) + 1,
                "n_features": int(X.shape[1] - 1),
                "trees_used": int(model.best_iteration + 1),
                "kge_train": kge_2009(y_train, predicted_train),
                "kge_test": kge_2009(y_test, predicted_test),
                "mase_train": mase(y_train, predicted_train),
                "mase_test": mase(y_test, predicted_test),
                "noise_rank": int(importance.index.get_loc(RANDOM_COLUMN)) + 1,
                "noise_is_least_important": bool(least_important_is_noise),
                "consecutive": int(consecutive),
                "dropped": to_drop,
                "shap_mean": {name: float(value) for name, value in importance.items()},
                "best_params": params,
            }
        )
        print(
            f"round {rounds[-1]['round']}: {rounds[-1]['n_features']} predictors, "
            f"{args.metric} train {rounds[-1][f'{args.metric}_train']:.3f} / "
            f"test {rounds[-1][f'{args.metric}_test']:.3f}, "
            f"noise ranked {rounds[-1]['noise_rank']}/{len(importance)} "
            f"({consecutive}/{args.patience} consecutive), dropping {len(to_drop)}",
            flush=True,
        )
        if not to_drop and not least_important_is_noise:
            # Only reachable when importances tie exactly, which in practice means several
            # predictors (including the noise) were never split on and all sit at 0.  Nothing
            # can be dropped and the round would repeat forever, so stop and say so.
            stopped_on_ties = True
            print(
                f"  {int((importance == 0).sum())} predictors tie at zero importance, noise among "
                "them: nothing can be dropped. Raise --trials / --n-tree so the model actually "
                "uses its predictors.",
                flush=True,
            )
            break
        X = X.drop(columns=to_drop)

    return [name for name in X.columns if name != RANDOM_COLUMN], rounds, stopped_on_ties


# --- the step -----------------------------------------------------------------


def rep_lines(report: pd.DataFrame, args: argparse.Namespace, stage: str) -> list[tuple[str, object]]:
    kept = report[report["keep"]]
    dropped = report[~report["keep"]].sort_values("average", ascending=False)
    unusable = report[~np.isfinite(report["average"])]
    negative = report[report["average"] < 0]
    lines: list[tuple[str, object]] = [
        (f"representativeness check ({stage})", f"{len(report)} columns, {args.rep_values} values"),
        (f"  vetoed: average difference > {args.rep_limit}", len(dropped)),
        ("    of those, not computable (all-zero percentile)", len(unusable)),
        ("  passed despite a negative difference (percentiles straddle zero)", len(negative)),
        *[(f"    {row.feature}", f"average difference {row.average:.3f}") for row in negative.itertuples()],
        ("  columns passed", len(kept)),
        (
            "  average difference: median / max of the survivors",
            f"{kept['average'].median():.3f} / {kept['average'].max():.3f}" if len(kept) else "nothing passed",
        ),
    ]
    for row in dropped.head(15).itertuples():
        lines.append((f"    vetoed {row.feature}", f"average difference {row.average:.2f}"))
    if len(dropped) > 15:
        lines.append((f"    {len(dropped) - 15} more vetoed columns", "see rep_check.csv"))
    return lines


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    written = design_columns()
    anthropogenic = [name for name in written if is_anthropogenic(name)]
    if not args.include_anthropogenic:  # the paper's candidate pool: same order, anthropogenic columns removed
        written = [name for name in written if not is_anthropogenic(name)]
    if args.candidates == STATUS_ALL:
        design = written
    else:
        allowed = set(predictor_names(args.candidates))
        design = [name for name in written if name in allowed]
    lines: list[tuple[str, object]] = [
        ("columns m03 wrote", len(written)),
        ("anthropogenic candidates " + ("kept" if args.include_anthropogenic else "excluded"), len(anthropogenic)),
        (
            "candidate rule",
            f"{args.candidates} (attributes_info_all.csv '{PREDICTOR_SETS[args.candidates]}' == 1): "
            f"{len(design)} of them",
        ),
        (
            "order",
            {
                "after": "feature selection first, representativeness check on the winners",
                "before": "representativeness check first, selection among the survivors",
                "none": "feature selection only, no representativeness check",
            }[args.repcheck],
        ),
    ]

    before_report = representativeness(design, args) if args.repcheck == "before" else None
    candidates = before_report.loc[before_report["keep"], "feature"].tolist() if before_report is not None else design
    if before_report is not None:
        lines += rep_lines(before_report, args, "before selection")

    selected, rounds, stopped_on_ties = select(candidates, args)

    after_report = representativeness(selected, args) if args.repcheck == "after" else None
    if after_report is not None:
        vetoed = after_report.loc[~after_report["keep"], "feature"].tolist()
        final = [name for name in selected if name not in set(vetoed)]
    else:
        vetoed, final = [], selected

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    product = selection_path(args.tag)
    product.write_text(
        json.dumps(
            {
                "metric": args.metric,
                "repcheck": args.repcheck,
                "rep_values": args.rep_values,
                "rep_limit": args.rep_limit,
                "space": args.space,
                "trials": args.trials,
                "n_tree": args.n_tree,
                "early_stopping": args.early_stopping,
                "candidates": args.candidates,
                "patience": args.patience,
                "seed": args.seed,
                "n_candidates": len(candidates),
                "stopped_on_ties": stopped_on_ties,
                "selected": final,
                "selected_before_repcheck": selected,
                "vetoed_by_repcheck": vetoed,
                "rounds": rounds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    last = rounds[-1]
    lines += [
        ("feature selection", f"{len(candidates)} candidates, objective {args.metric}"),
        (
            "  tuning per round",
            f"{args.trials} optuna trials, {CV_FOLDS}-fold CV, up to {args.n_tree} trees, "
            f"early stopping after {args.early_stopping}",
        ),
        ("  rounds", len(rounds)),
        *([("  WARNING", "stopped on tied zero importances - nothing was selected away")] if stopped_on_ties else []),
        *[
            (
                f"    round {record['round']}",
                f"{record['n_features']} predictors -> dropped {len(record['dropped'])}, "
                f"noise ranked {record['noise_rank']}",
            )
            for record in rounds
        ],
        ("  final round KGE train / test", f"{last['kge_train']:.3f} / {last['kge_test']:.3f}"),
        ("  final round MASE train / test", f"{last['mase_train']:.3f} / {last['mase_test']:.3f}"),
        ("  predictors selected", len(selected)),
    ]
    if after_report is not None:
        lines += rep_lines(after_report, args, "on the selected predictors")
        lines.append(("  selected but vetoed", ", ".join(vetoed) if vetoed else "none"))
    lines += [
        ("predictors in the product", f"{len(final)}: {', '.join(final)}"),
        ("product", product.relative_to(MODEL_DIR.parents[1]).as_posix()),
    ]
    if args.repcheck != "none":
        lines.append(("representativeness table", rep_check_path(args.tag).relative_to(MODEL_DIR.parents[1]).as_posix()))
    report_qc(
        f"m04{'_' + args.tag if args.tag else ''}",
        "predictors: SHAP-vs-noise selection + representativeness check",
        lines,
    )


if __name__ == "__main__":
    main()
