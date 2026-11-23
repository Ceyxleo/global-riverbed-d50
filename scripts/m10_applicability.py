"""Model step 10 - area of applicability: which of the 8.5M predictions can be believed.

The model is fitted on 2,241 reaches and applied to 8,477,883.  This step says, per reach,
whether that is interpolation or extrapolation, using the dissimilarity index of Meyer &
Pebesma (2021): the distance to the nearest training reach in predictor space - standardised
on the training reaches and weighted by each predictor's mean |SHAP| - divided by the mean
distance between the training reaches themselves.

The threshold is not chosen.  It is the outlier-removed maximum DI that the training reaches
reach among themselves across cross-validation folds, i.e. the largest dissimilarity the model
demonstrably handled during validation.  Beyond it, the cross-validated accuracy is a claim
about data the model never saw anything like.

Nothing here changes a prediction: m09's map stays as it is.  This adds the layer that says
where to believe it, plus an error profile that puts a number on the rest - the same |log2|
error measured against DI on the cross-validation folds and on the held-out observations, so
the two curves can be compared.

Products: output/applicability.parquet    (HYRIV_ID, DI, inside_aoa - joins to m09's product)
          output/model/error_profile.csv  (error vs DI band, cross-validated and held-out)
QC:       output/qc/m10.json + printed profile

Run:  python scripts/m10_applicability.py
      python scripts/m10_applicability.py --model model/model_kge_300_300_x.pkl --tag x
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.model_selection import KFold

from global_d50.modeling import (
    MODEL_DIR,
    PREDICT_SET,
    SEED,
    TEST_SET,
    TRAIN_SET,
    TrainedModel,
    best_model_path,
    kge_2009,
    load_design,
    log2_target,
    mase,
    megabytes,
)
from global_d50.util import OUTPUT, report_qc

DI_BANDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, np.inf)
CV_FOLDS = 5
MIN_ROWS_FOR_METRICS = 30  # below this a KGE/MASE on the subset means nothing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="model pickle (default: best held-out KGE in m06)")
    parser.add_argument("--batch-rows", type=int, default=250_000, help="reaches per batch")
    parser.add_argument("--folds", type=int, default=CV_FOLDS, help="folds used to calibrate the threshold")
    parser.add_argument("--tag", help="label appended to the product names, for side experiments")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def shap_weights(model: TrainedModel) -> np.ndarray:
    """Mean |SHAP| per predictor, normalised to average 1 - Meyer & Pebesma's weighting."""

    matrix = xgb.DMatrix(model.X_train[model.features], missing=np.nan)
    contributions = model.booster.predict(matrix, pred_contribs=True)[:, :-1]  # last column is the bias
    weights = np.abs(contributions).mean(axis=0)
    return weights / weights.sum() * len(weights) if weights.sum() else np.ones(len(weights))


class Space:
    """Predictor space as the DI sees it: train-standardised, SHAP-weighted, NaN as the mean."""

    def __init__(self, reference: pd.DataFrame, features: list[str], weights: np.ndarray):
        values = reference[features].to_numpy(dtype="float64")
        self.features = features
        self.mean = np.nanmean(values, axis=0)
        scale = np.nanstd(values, axis=0)
        self.scale = np.where(scale == 0, 1.0, scale)
        self.weights = np.sqrt(weights)
        self.reference = self.project(reference)
        self.reference_sq = (self.reference**2).sum(axis=1)

    def project(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.features].to_numpy(dtype="float64")
        values = np.where(np.isfinite(values), values, self.mean)
        return ((values - self.mean) / self.scale * self.weights).astype("float32")

    def nearest(self, query: np.ndarray, reference=None, reference_sq=None, chunk: int = 20_000) -> np.ndarray:
        """Distance to the closest reference point, via ||q||^2 + ||r||^2 - 2q.r (BLAS)."""

        reference = self.reference if reference is None else reference
        reference_sq = self.reference_sq if reference_sq is None else reference_sq
        out = np.empty(len(query), dtype="float64")
        for start in range(0, len(query), chunk):
            block = query[start : start + chunk]
            squared = (block**2).sum(axis=1)[:, None] + reference_sq[None, :] - 2.0 * (block @ reference.T)
            out[start : start + len(block)] = np.sqrt(np.maximum(squared.min(axis=1), 0.0))
        return out

    def mean_pairwise(self) -> float:
        squared = (
            self.reference_sq[:, None] + self.reference_sq[None, :] - 2.0 * (self.reference @ self.reference.T)
        )
        upper = np.sqrt(np.maximum(squared, 0.0))[np.triu_indices(len(self.reference), 1)]
        return float(upper.mean())


def upper_whisker(values: np.ndarray) -> float:
    """The largest value that is not an outlier - what CAST calls the outlier-removed maximum."""

    q25, q75 = np.percentile(values, [25, 75])
    fence = q75 + 1.5 * (q75 - q25)
    inside = values[values <= fence]
    return float(inside.max()) if inside.size else float(values.max())


def cross_validated(model: TrainedModel, space: Space, design: pd.DataFrame, args) -> tuple[np.ndarray, np.ndarray]:
    """Per training reach: its DI to the folds it was held out of, and the error made there."""

    X, y = design[model.features], log2_target(design)
    projected = space.project(design)
    di = np.empty(len(design))
    error = np.empty(len(design))
    folds = KFold(args.folds, shuffle=True, random_state=args.seed).split(projected)
    for fit_idx, hold_idx in folds:
        fitted = xgb.train(
            model.best_params,
            xgb.DMatrix(X.iloc[fit_idx], label=y.iloc[fit_idx], missing=np.nan),
            num_boost_round=model.best_iteration + 1,
        )
        predicted = fitted.predict(xgb.DMatrix(X.iloc[hold_idx], missing=np.nan))
        error[hold_idx] = np.abs(predicted - y.iloc[hold_idx].to_numpy())
        reference = projected[fit_idx]
        di[hold_idx] = space.nearest(projected[hold_idx], reference, (reference**2).sum(axis=1))
    return di, error


def band_label(low: float, high: float) -> str:
    return f"{low:.2f}-{high:.2f}" if np.isfinite(high) else f">{low:.2f}"


def main() -> None:
    args = parse_args()
    path = args.model or best_model_path()
    model = TrainedModel.load(path)

    train = load_design(TRAIN_SET, model.features).dropna(subset=["D50"]).reset_index(drop=True)
    test = load_design(TEST_SET, model.features).dropna(subset=["D50"]).reset_index(drop=True)

    space = Space(train, model.features, shap_weights(model))
    d_bar = space.mean_pairwise()

    di_cv, error_cv = cross_validated(model, space, train, args)
    di_cv /= d_bar
    threshold = upper_whisker(di_cv)

    di_test = space.nearest(space.project(test)) / d_bar
    y_test = log2_target(test).to_numpy()
    predicted_test = model.predict(test)
    error_test = np.abs(predicted_test - y_test)

    # --- the whole network, one streaming pass -------------------------------------
    product = OUTPUT / f"applicability{'_' + args.tag if args.tag else ''}.parquet"
    schema = pa.schema([("HYRIV_ID", pa.int64()), ("DI", pa.float32()), ("inside_aoa", pa.bool_())])
    counts = np.zeros(len(DI_BANDS) - 1, dtype="int64")
    n_rows, n_inside = 0, 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(product, schema, compression="zstd") as writer:
        for batch in pq.ParquetFile(PREDICT_SET).iter_batches(
            columns=["HYRIV_ID", *model.features], batch_size=args.batch_rows
        ):
            frame = batch.to_pandas()
            di = space.nearest(space.project(frame)) / d_bar
            inside = di <= threshold
            writer.write_table(
                pa.Table.from_pydict(
                    {
                        "HYRIV_ID": frame["HYRIV_ID"].to_numpy(dtype="int64"),
                        "DI": di.astype("float32"),
                        "inside_aoa": inside,
                    },
                    schema=schema,
                )
            )
            counts += np.histogram(di, bins=DI_BANDS)[0]
            n_inside += int(inside.sum())
            n_rows += len(frame)

    # --- error profile --------------------------------------------------------------
    rows = []
    for i, (low, high) in enumerate(zip(DI_BANDS[:-1], DI_BANDS[1:])):
        in_cv = (di_cv >= low) & (di_cv < high)
        in_test = (di_test >= low) & (di_test < high)
        rows.append(
            {
                "di_band": band_label(low, high),
                "n_cv": int(in_cv.sum()),
                "cv_abs_log2_error": error_cv[in_cv].mean() if in_cv.any() else np.nan,
                "cv_error_factor": 2 ** error_cv[in_cv].mean() if in_cv.any() else np.nan,
                "n_heldout": int(in_test.sum()),
                "heldout_abs_log2_error": error_test[in_test].mean() if in_test.any() else np.nan,
                "heldout_error_factor": 2 ** error_test[in_test].mean() if in_test.any() else np.nan,
                "network_reaches": int(counts[i]),
                "network_pct": 100 * counts[i] / n_rows,
            }
        )
    profile = pd.DataFrame(rows)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    profile_path = MODEL_DIR / f"error_profile{'_' + args.tag if args.tag else ''}.csv"
    profile.to_csv(profile_path, index=False)

    def scores(mask: np.ndarray) -> str:
        if mask.sum() < MIN_ROWS_FOR_METRICS:
            return f"{int(mask.sum())} observations - too few to score"
        return (
            f"n={int(mask.sum())}, KGE {kge_2009(y_test[mask], predicted_test[mask]):.3f}, "
            f"MASE {mase(y_test[mask], predicted_test[mask]):.3f}, "
            f"error x{2 ** error_test[mask].mean():.2f}"
        )

    inside_test = di_test <= threshold
    lines: list[tuple[str, object]] = [
        ("model", path.name),
        ("predictors (SHAP-weighted in the DI)", len(model.features)),
        ("training reaches the DI measures against", len(train)),
        ("mean distance between training reaches", f"{d_bar:.3f} (the DI's unit)"),
        (f"AOA threshold from {args.folds}-fold CV", f"DI <= {threshold:.3f} (outlier-removed max of the CV DI)"),
        ("  CV DI: median / max", f"{np.median(di_cv):.3f} / {di_cv.max():.3f}"),
        ("network reaches", f"{n_rows:,}"),
        ("  inside the area of applicability", f"{n_inside:,} ({100 * n_inside / n_rows:.1f}%)"),
        ("  outside", f"{n_rows - n_inside:,} ({100 * (n_rows - n_inside) / n_rows:.1f}%)"),
        ("held-out observations inside the AOA", scores(inside_test)),
        ("held-out observations outside the AOA", scores(~inside_test)),
        ("held-out DI vs |error| correlation", f"{np.corrcoef(di_test, error_test)[0, 1]:.3f}"),
        ("error profile", "DI band: CV factor / held-out factor / share of the network"),
    ]
    for row in profile.itertuples():
        cv = f"x{row.cv_error_factor:.2f}" if np.isfinite(row.cv_error_factor) else "no CV data"
        held = f"x{row.heldout_error_factor:.2f}" if np.isfinite(row.heldout_error_factor) else "none"
        lines.append(
            (f"  DI {row.di_band}", f"{cv} (n={row.n_cv}) / {held} (n={row.n_heldout}) / {row.network_pct:.1f}%")
        )
    lines += [
        ("product", f"{product.relative_to(OUTPUT.parent).as_posix()} ({megabytes(product)})"),
        ("error profile table", profile_path.relative_to(MODEL_DIR.parents[1]).as_posix()),
    ]
    report_qc(f"m10{'_' + args.tag if args.tag else ''}", "area of applicability of the global D50 map", lines)


if __name__ == "__main__":
    main()
