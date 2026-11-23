"""Model step 09 - predict D50 for every river reach on Earth.

Applies the chosen model to m03's prediction design matrix (all 8,477,883 HydroRIVERS
reaches).  The model predicts log2(D50 in micrometres), so the product carries both the raw
prediction and ``2**`` of it in micrometres and millimetres - the notebook's comment
"IT WILL BE IN MICROMETERS!!!!" is the one unit trap in this chain.

Product: output/predicted_D50_global.parquet   (HYRIV_ID, log2_D50, d50_um, d50_mm)
QC:      output/qc/m09.json + printed distribution

Run:  python scripts/m09_predict.py            # best model from m06's metrics
      python scripts/m09_predict.py --model model/model_kge_300_300.pkl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from global_d50.modeling import (
    PREDICTED_D50,
    PREDICT_SET,
    TrainedModel,
    best_model_path,
    megabytes,
)
from global_d50.util import OUTPUT, report_qc

QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="model pickle (default: best held-out KGE in m06)")
    parser.add_argument("--batch-rows", type=int, default=500_000, help="reaches per batch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.model or best_model_path()
    model = TrainedModel.load(path)

    schema = pa.schema(
        [
            ("HYRIV_ID", pa.int64()),
            ("log2_D50", pa.float32()),
            ("d50_um", pa.float32()),
            ("d50_mm", pa.float32()),
        ]
    )
    source = pq.ParquetFile(PREDICT_SET)
    n_rows = 0
    log2_values: list[np.ndarray] = []

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(PREDICTED_D50, schema, compression="zstd") as writer:
        for batch in source.iter_batches(columns=["HYRIV_ID", *model.features], batch_size=args.batch_rows):
            frame = batch.to_pandas()
            log2_d50 = model.predict(frame).astype("float32")
            micrometres = np.exp2(log2_d50, dtype="float32")
            writer.write_table(
                pa.Table.from_pydict(
                    {
                        "HYRIV_ID": frame["HYRIV_ID"].to_numpy(dtype="int64"),
                        "log2_D50": log2_d50,
                        "d50_um": micrometres,
                        "d50_mm": (micrometres / 1000.0).astype("float32"),
                    },
                    schema=schema,
                )
            )
            log2_values.append(log2_d50)
            n_rows += len(frame)

    predicted = np.concatenate(log2_values)
    micrometres = np.exp2(predicted)
    quantiles = np.quantile(micrometres, QUANTILES)

    # boosted trees sum many leaf values, so they can predict outside the observed range; the
    # network is also mostly small steep streams, which the observations barely cover
    observed = np.concatenate([model.y_train.to_numpy(), model.y_test.to_numpy()])
    low, high = observed.min(), observed.max()
    below, above = int((predicted < low).sum()), int((predicted > high).sum())

    lines: list[tuple[str, object]] = [
        ("model", path.name),
        ("  predictors", f"{len(model.features)}: {', '.join(model.features)}"),
        ("reaches predicted", n_rows),
        ("d50 micrometres: 5th / 25th / 50th / 75th / 95th", " / ".join(f"{value:,.0f}" for value in quantiles)),
        ("d50 micrometres: min / max", f"{micrometres.min():,.1f} / {micrometres.max():,.0f}"),
        ("d50 millimetres: median", f"{quantiles[2] / 1000:,.3f}"),
        ("observed d50 the model was fitted on (median, mm)", f"{2 ** np.median(model.y_train) / 1000:,.3f}"),
        ("observed d50 range, mm", f"{2 ** low / 1000:,.3f} - {2 ** high / 1000:,.1f}"),
        ("  reaches predicted below that range", f"{below:,} ({100 * below / n_rows:.2f}%)"),
        ("  reaches predicted above that range", f"{above:,} ({100 * above / n_rows:.2f}%)"),
        ("non-finite predictions", int((~np.isfinite(predicted)).sum())),
        ("product", f"{PREDICTED_D50.relative_to(OUTPUT.parent).as_posix()} ({megabytes(PREDICTED_D50)})"),
    ]
    report_qc("m09", "predicted D50 for the whole river network", lines)


if __name__ == "__main__":
    main()
