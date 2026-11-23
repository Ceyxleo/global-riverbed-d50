"""Model step 03 - write the train / test / predict design matrices.

Every predictor goes through as itself; this step only reshapes m02's one big table into the
three matrices the later steps read.  XGBoost does not need decorrelated inputs, so nothing is
collapsed: keeping the real column names means m04 judges each predictor in its own physical
units and m07's SHAP values name an actual RiverATLAS attribute.

Deviation from the notebook, on purpose: the notebook merges any two predictors correlating at
|r| >= 0.8 into their *sum* (``sca_clg`` and friends).  That is dropped here.  The sum is
sign-blind, so an anti-correlated pair partly cancels itself - silt+sand is the example in this
dataset, and summing them destroys the sand/silt contrast grain size actually depends on - and a
merged group is judged downstream as one column, so one bad member takes the whole group with it.

``--categorical`` adds the class columns the notebook's "no classes no months" rule throws away
- lithology above all, which is about as physical a control on grain size as RiverATLAS carries.
They enter as one-hot indicators and deliberately skip m02: a Yeo-Johnson transform of a class
code is meaningless, so they are read straight from RiverATLAS here.  Only classes covering more
than ``--min-prevalence`` of the train reaches are kept, which is m01's sparsity rule again.
On by default (``auto`` = the ten ``*_cl_cmj`` columns), because that is what the paper used;
``--categorical`` with no names turns it off.

Products: output/model/train.parquet, output/model/test.parquet   (design matrix, labelled)
          work/model_predict.parquet                              (design matrix, 8.5M reaches)
          output/model/design_columns.json                        (what the matrix holds)
QC:       output/qc/m03.json + printed counts

Run:  python scripts/m03_design.py
      python scripts/m03_design.py --categorical lit_cl_cmj clz_cl_cmj
      python scripts/m03_design.py --categorical            # no class columns
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from global_d50.modeling import (
    ALL_TRANS,
    DESIGN_JSON,
    METADATA,
    MODEL_DIR,
    NOMINAL_EXTRAS,
    PREDICT_SET,
    SENTINEL,
    RIVERATLAS,
    TEST_SET,
    TRAIN_SET,
    megabytes,
)
from global_d50.util import WORK, report_qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-rows", type=int, default=250_000, help="rows per write batch")
    parser.add_argument(
        "--categorical",
        nargs="*",
        default=["auto"],
        help="RiverATLAS class columns to add as one-hot indicators; 'auto' (default, the paper) "
        "means the ten *_cl_cmj columns that 'status all' adds; pass --categorical with no "
        "names to add none",
    )
    parser.add_argument(
        "--min-prevalence",
        type=float,
        default=0.05,
        help="a class becomes a column only if it covers this share of the train reaches",
    )
    return parser.parse_args()


def class_codes(columns: list[str]) -> pd.DataFrame:
    """The class code of every reach in RiverATLAS, indexed by HYRIV_ID."""

    table = pq.read_table(RIVERATLAS, columns=["HYRIV_ID", *columns]).to_pandas()
    return table.set_index("HYRIV_ID")


def one_hot(codes: pd.DataFrame, hyriv_ids, kept: dict[str, list[int]]) -> dict[str, object]:
    """Indicator columns for the classes m03 decided to keep, in a fixed order."""

    rows = codes.reindex(hyriv_ids)
    out = {}
    for column, classes in kept.items():
        values = rows[column].to_numpy()
        for code in classes:
            out[f"{column}_c{code}"] = (values == code).astype("float32")
    return out


def design_frame(frame: pd.DataFrame, predictors: list[str], indicators: dict[str, object]) -> pd.DataFrame:
    """The predictors as they are, plus any one-hot columns, plus the three metadata columns."""

    out = frame[predictors].astype("float32").reset_index(drop=True)
    for name, values in indicators.items():
        out[name] = values
    for name in METADATA:
        out[name] = frame[name].to_numpy()
    return out


def main() -> None:
    args = parse_args()
    if args.categorical == ["auto"]:
        args.categorical = list(NOMINAL_EXTRAS)

    source = pq.ParquetFile(ALL_TRANS)
    predictors = [name for name in source.schema_arrow.names if name not in METADATA]

    train_rows = pq.read_table(ALL_TRANS, filters=[("label", "==", "train")]).to_pandas()

    # class columns: keep the classes that are common enough among the train reaches
    codes = class_codes(args.categorical) if args.categorical else None
    kept_classes: dict[str, list[int]] = {}
    dropped_classes = 0
    nodata_classes = 0
    if codes is not None:
        train_codes = codes.reindex(train_rows["HYRIV_ID"].to_numpy())
        for column in args.categorical:
            share = train_codes[column].value_counts(normalize=True)
            common = [int(code) for code in share[share > args.min_prevalence].index]
            # -999 is the no-data code, not a class: an indicator for it would be an
            # "attribute is missing here" flag wearing a wetland/lithology label
            kept_classes[column] = sorted(code for code in common if code != SENTINEL)
            nodata_classes += len(common) - len(kept_classes[column])
            dropped_classes += int((share <= args.min_prevalence).sum())

    indicator_names = [f"{c}_c{code}" for c, classes in kept_classes.items() for code in classes]
    design = predictors + indicator_names
    schema = pa.schema(
        [(name, pa.float32()) for name in design]
        + [("label", pa.string()), ("HYRIV_ID", pa.int64()), ("D50", pa.float64())]
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for label, path in (("train", TRAIN_SET), ("test", TEST_SET)):
        rows = (
            train_rows
            if label == "train"
            else pq.read_table(ALL_TRANS, filters=[("label", "==", label)]).to_pandas()
        )
        indicators = one_hot(codes, rows["HYRIV_ID"].to_numpy(), kept_classes) if codes is not None else {}
        table = design_frame(rows, predictors, indicators)
        pq.write_table(pa.Table.from_pandas(table, schema=schema, preserve_index=False), path)
        counts[label] = len(table)

    counts["predict"] = 0
    with pq.ParquetWriter(PREDICT_SET, schema, compression="zstd") as writer:
        for batch in source.iter_batches(columns=[*METADATA, *predictors], batch_size=args.batch_rows):
            frame = batch.to_pandas()
            frame = frame[frame["label"] == "predict"]
            if not len(frame):
                continue
            indicators = (
                one_hot(codes, frame["HYRIV_ID"].to_numpy(), kept_classes) if codes is not None else {}
            )
            table = design_frame(frame, predictors, indicators)
            writer.write_table(pa.Table.from_pandas(table, schema=schema, preserve_index=False))
            counts["predict"] += len(table)

    DESIGN_JSON.write_text(
        json.dumps(
            {
                "predictors": predictors,
                "categorical": kept_classes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    train_design = pq.read_table(TRAIN_SET).to_pandas()
    lines: list[tuple[str, object]] = [
        ("predictors in (m02)", len(predictors)),
        ("correlated predictors merged", "no - each predictor stays itself"),
        ("columns in the design matrix", len(design)),
    ]
    if kept_classes:
        lines.append(("class columns added as one-hot", len(indicator_names)))
        for column, classes in kept_classes.items():
            lines.append(
                (f"  {column}", f"classes {', '.join(map(str, classes))} kept" if classes else "no class common enough")
            )
        lines.append((f"  classes below {args.min_prevalence:.0%} of the train reaches", dropped_classes))
        lines.append(("  common enough but the -999 no-data code, so not a class", nodata_classes))
    lines += [
        ("train rows", counts["train"]),
        ("test rows", counts["test"]),
        ("predict rows (whole network)", counts["predict"]),
        ("train cells missing", int(train_design[design].isna().sum().sum())),
        ("  train columns with any missing", int(train_design[design].isna().any().sum())),
        (
            "products",
            f"{TRAIN_SET.relative_to(MODEL_DIR.parents[1]).as_posix()}, "
            f"{TEST_SET.relative_to(MODEL_DIR.parents[1]).as_posix()}",
        ),
        ("prediction design matrix", f"{PREDICT_SET.relative_to(WORK.parent).as_posix()} ({megabytes(PREDICT_SET)})"),
        ("column definition", DESIGN_JSON.relative_to(MODEL_DIR.parents[1]).as_posix()),
    ]
    report_qc("m03", "design matrix: every predictor as itself", lines)


if __name__ == "__main__":
    main()
