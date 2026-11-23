"""Model step 06 - score every trained model, including on the data nobody trained on.

For each pickle in ``model/`` this reports the three numbers the notebook prints: the inner
train split, the inner test split (which early stopping watched, so it flatters the model) and
the 30% of observations m01 held out and no training step has seen.  That last column is the
honest one and is what picks the best model.

The held-out KGE also gets a 95% bootstrap interval (1,000 resamples of the 961 observations,
seed 42).  On this dataset that interval is about 0.07 wide for a single model, which is the
yardstick any comparison between models has to clear - the tree-budget sweep, for one, moves
KGE by 0.007 and so does not.

``--out`` writes the table somewhere other than metrics.csv, so a side experiment can be scored
without displacing the main model from the table the later steps read.

Product: output/model/metrics.csv   (one row per model, KGE / MASE / r on all three splits)
QC:      output/qc/m06.json + printed table

Run:  python scripts/m06_evaluate.py
      python scripts/m06_evaluate.py model/model_kge_*_200.pkl --out output/model/treesweep.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from global_d50.modeling import (
    METRICS_TABLE,
    MODEL_DIR,
    PICKLE_DIR,
    TEST_SET,
    TrainedModel,
    kge_2009,
    load_design,
    log2_target,
    mase,
)
from global_d50.util import report_qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", type=Path, help="model pickles (default: all of model/*.pkl)")
    parser.add_argument("--out", type=Path, default=METRICS_TABLE, help="where to write the table")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples for the KGE interval")
    return parser.parse_args()


def scores(prefix: str, observed, predicted) -> dict[str, float]:
    return {
        f"kge_{prefix}": kge_2009(observed, predicted),
        f"mase_{prefix}": mase(observed, predicted),
        f"r_{prefix}": float(np.corrcoef(observed, predicted)[0, 1]),
    }


def kge_interval(observed: np.ndarray, predicted: np.ndarray, resamples: int) -> tuple[float, float]:
    """95% bootstrap interval of held-out KGE; one fixed set of resamples for every model."""

    rows = np.random.default_rng(42).integers(0, len(observed), size=(resamples, len(observed)))
    values = [kge_2009(observed[i], predicted[i]) for i in rows]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    args = parse_args()
    paths = args.models or sorted(PICKLE_DIR.glob("model_*.pkl"))
    if not paths:
        raise FileNotFoundError(f"no model pickles in {PICKLE_DIR} - run scripts/m05_train.py first")

    validation = load_design(TEST_SET).dropna(subset=["D50"]).reset_index(drop=True)
    y_val = log2_target(validation)

    rows = []
    for path in paths:
        model = TrainedModel.load(path)
        row = {
            "model": path.name,
            "metric": model.metric,
            "rows": getattr(model, "rows", "all"),
            "selection": getattr(model, "selection", "unknown"),
            "space": model.space,
            "n_tree": model.n_tree,
            "trials": model.trials,
            "trees_used": model.best_iteration + 1,
            "n_features": len(model.features),
        }
        row |= scores("train", model.y_train, model.predict(model.X_train))
        row |= scores("test", model.y_test, model.predict(model.X_test))
        predicted_val = model.predict(validation)
        row |= scores("val", y_val, predicted_val)
        row["kge_val_lo"], row["kge_val_hi"] = kge_interval(y_val.to_numpy(), predicted_val, args.resamples)
        rows.append(row)

    metrics = pd.DataFrame(rows).sort_values("kge_val", ascending=False).reset_index(drop=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out, index=False)

    best = metrics.iloc[0]
    lines: list[tuple[str, object]] = [
        ("models scored", len(metrics)),
        ("validation observations (never trained on)", len(validation)),
        ("best model by held-out KGE", best["model"]),
        ("  KGE inner train / inner test / validation", f"{best['kge_train']:.3f} / {best['kge_test']:.3f} / {best['kge_val']:.3f}"),
        ("  MASE inner train / inner test / validation", f"{best['mase_train']:.3f} / {best['mase_test']:.3f} / {best['mase_val']:.3f}"),
        ("  r validation", f"{best['r_val']:.3f}"),
        ("  KGE validation, 95% bootstrap interval", f"{best['kge_val_lo']:.3f} - {best['kge_val_hi']:.3f}"),
        ("  predictors / trees used", f"{best['n_features']} / {best['trees_used']}"),
    ]
    for row in metrics.itertuples():
        lines.append(
            (
                f"  {row.model}",
                f"KGE val {row.kge_val:.3f} (inner test {row.kge_test:.3f}), MASE val {row.mase_val:.3f}",
            )
        )
    lines.append(("product", args.out.resolve().relative_to(MODEL_DIR.parents[1]).as_posix()))
    step = "m06" if args.out.resolve() == METRICS_TABLE.resolve() else f"m06_{args.out.stem}"
    report_qc(step, "model scores on train / inner test / held-out validation", lines)

    print()
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
