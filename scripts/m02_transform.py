"""Model step 02 - Yeo-Johnson power transform + standardization of every predictor.

The notebook fits one ``PowerTransformer(method='yeo-johnson', standardize=True)`` on all
rows of the raw table - train, test *and* the whole 8.5M-reach network - and uses the result
for the correlation grouping and for training.

Deviation: fitted one column at a time instead of on the full 8.5M x 144 matrix at once.
scikit-learn optimizes lambda per feature independently, so this is the same fit (checked:
lambdas identical to a joint fit to 1e-10) but it needs ~70 MB instead of ~10 GB.

Missing values (m01 turns RiverATLAS's -999 into NaN) need no special handling here:
``PowerTransformer`` fits lambda and the scaler on the finite values only and passes NaN
through, so the QC lines below report how much of each column was no-data.

Products: work/model_all_trans.parquet         (same shape/layout as m01, transformed)
          output/model/transform_params.csv    (lambda, mean, std and skewness per predictor)
QC:       output/qc/m02.json + printed counts

Run:  python scripts/m02_transform.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
from sklearn.preprocessing import PowerTransformer
from tqdm import tqdm

from global_d50.modeling import ALL_RAW, ALL_TRANS, METADATA, MODEL_DIR, megabytes
from global_d50.util import report_qc

PARAMS_TABLE = MODEL_DIR / "transform_params.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-rows", type=int, default=250_000, help="rows per write batch")
    return parser.parse_args()


def fit_columns(features: list[str]) -> tuple[dict[str, PowerTransformer], pd.DataFrame]:
    """Fit one transformer per predictor on all rows of that column."""

    transformers: dict[str, PowerTransformer] = {}
    rows = []
    for name in tqdm(features, desc="fit yeo-johnson", unit="col"):
        column = pq.read_table(ALL_RAW, columns=[name]).column(0).to_numpy(zero_copy_only=False)
        column = column.astype("float64").reshape(-1, 1)
        transformer = PowerTransformer(method="yeo-johnson", standardize=True).fit(column)
        transformers[name] = transformer
        transformed = transformer.transform(column).ravel()
        rows.append(
            {
                "feature": name,
                "lambda": float(transformer.lambdas_[0]),
                "mean": float(transformer._scaler.mean_[0]),
                "std": float(transformer._scaler.scale_[0]),
                "n_missing": int(np.isnan(column).sum()),
                "skew_before": float(stats.skew(column.ravel(), nan_policy="omit")),
                "skew_after": float(stats.skew(transformed, nan_policy="omit")),
            }
        )
    return transformers, pd.DataFrame(rows)


def main() -> None:
    args = parse_args()

    schema = pq.ParquetFile(ALL_RAW).schema_arrow
    features = [name for name in schema.names if name not in METADATA]

    transformers, params = fit_columns(features)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    params.to_csv(PARAMS_TABLE, index=False)

    n_rows = 0
    sums = pd.Series(0.0, index=features)
    squares = pd.Series(0.0, index=features)
    counts = pd.Series(0, index=features)
    with pq.ParquetWriter(ALL_TRANS, schema, compression="zstd") as writer:
        batches = pq.ParquetFile(ALL_RAW).iter_batches(batch_size=args.batch_rows)
        for batch in tqdm(batches, desc="transform + write", unit="batch"):
            frame = batch.to_pandas()
            block = {}
            for name in features:
                values = frame[name].to_numpy(dtype="float64").reshape(-1, 1)
                block[name] = transformers[name].transform(values).ravel()
                finite = np.isfinite(block[name])
                sums[name] += float(np.nansum(block[name][finite]))
                squares[name] += float(np.nansum(block[name][finite] ** 2))
                counts[name] += int(finite.sum())
                block[name] = block[name].astype("float32")
            for name in METADATA:
                block[name] = frame[name].to_numpy()
            writer.write_table(pa.Table.from_pydict(block, schema=schema))
            n_rows += len(frame)

    # the transform standardizes each column, so every written column should come out with
    # mean 0 / std 1 - this checks the streamed application, not just the fit
    mean = sums / counts
    std = np.sqrt(squares / counts - mean**2)

    lines: list[tuple[str, object]] = [
        ("predictors transformed", len(features)),
        ("rows written", n_rows),
        ("lambda: min / median / max", f"{params['lambda'].min():.3f} / {params['lambda'].median():.3f} / {params['lambda'].max():.3f}"),
        ("mean |skewness| before -> after", f"{params['skew_before'].abs().mean():.2f} -> {params['skew_after'].abs().mean():.2f}"),
        ("predictors with missing values", int((params["n_missing"] > 0).sum())),
        ("  missing cells in total", int(params["n_missing"].sum())),
        ("check: largest |mean| of a written column", f"{mean.abs().max():.2e}"),
        ("check: largest |std - 1| of a written column", f"{(std - 1).abs().max():.2e}"),
        ("product", f"{ALL_TRANS.relative_to(ALL_TRANS.parents[1]).as_posix()} ({megabytes(ALL_TRANS)})"),
        ("transform parameters", PARAMS_TABLE.relative_to(MODEL_DIR.parents[1]).as_posix()),
    ]
    report_qc("m02", "Yeo-Johnson transform of all predictors", lines)


if __name__ == "__main__":
    main()
