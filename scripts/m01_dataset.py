"""Model step 01 - the raw modeling table: observed reaches + the whole river network.

Reproduces the "Data preparation" cell of ``Global_D50.ipynb``: take the RiverATLAS columns
that hold one value per reach, attach the observed D50 (converted to micrometres, which is
what the notebook models), split the observations 70/30, drop predictors that carry almost
nothing in the train split, and stack everything into one table where ``label`` says
whether a row is ``train``, ``test`` or ``predict`` (``predict`` = all 8.5M reaches, the
inference set).

Deviations from the notebook: this is a float32 parquet instead of a 3.7 GB tab-separated
text file (same numbers, ~10x smaller, and later steps can read single columns); and
RiverATLAS's ``-999`` no-data code becomes NaN before anything else happens, so the sparsity
rule below counts "zero or missing" rather than the notebook's "zero" alone.

``-999`` is the only no-data code these columns use: scanned over all 8,477,883 reaches, no
value sits below it, and the ``-99`` that turns up in ele_mt_* / tmp_dc_* / cmi_ix_* is a real
measurement (-415 m at the Dead Sea, -9.9 C in tenths of a degree), so it stays.  The QC block
counts how many ``-999`` cells were found per predictor and confirms none survive into the
product.

``--predictors`` picks which of the two flag columns in ``attributes_info_all.csv`` decides what
may be a predictor at all: ``status_all`` (206, the default and the paper's setting) or
``no_classes`` (193, the notebook's "no classes no months" - the same list minus ORD_STRA /
ORD_FLOW / ENDORHEIC and ten ``*_cl_cmj`` majority-class columns).  The ten class columns are nominal codes, so they are held back here and
enter in m03 as one-hot indicators; the three ordinal ones travel with the rest.  Because 193 is a
strict subset of 206 and every rule below is per column, one ``status_all`` pass produces a design
matrix that contains the ``no_classes`` one exactly - which is how m04 can compare the two without
rebuilding anything.

Products: work/model_all_raw.parquet        (predictors + label/HYRIV_ID/D50, all rows)
          output/model/observations.csv     (one row per observation: split, country, source)
QC:       output/qc/m01.json + printed counts, including the train/test share per country

Run:  python scripts/m01_dataset.py
      python scripts/m01_dataset.py --predictors no_classes   # the notebook's 193
      python scripts/m01_dataset.py --stratify-country   # even split per country
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from global_d50.modeling import (
    ALL_RAW,
    METADATA,
    MODEL_DIR,
    NOMINAL_EXTRAS,
    OBSERVATIONS,
    PREDICTOR_SETS,
    SENTINEL,
    SPARSE_FRACTION_LIMIT,
    STATUS_ALL,
    country_group,
    iter_riveratlas,
    mask_sentinels,
    megabytes,
    predictor_names,
)
from global_d50.util import report_qc

OBSERVATION_TABLE = MODEL_DIR / "observations.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictors",
        choices=tuple(PREDICTOR_SETS),
        default=STATUS_ALL,
        help="which flag column in attributes_info_all.csv decides what may be a predictor: "
        "status_all (default, the paper) = 'status all' (206); "
        "no_classes = 'no classes no months' (193, the notebook's rule), "
        "status_all = 'status all' (206, adds ORD_STRA/ORD_FLOW/ENDORHEIC and ten class columns; "
        "the class columns are left to m03's one-hot)",
    )
    parser.add_argument("--test-size", type=float, default=0.3, help="held-out share (notebook: 0.3)")
    parser.add_argument("--seed", type=int, default=42, help="train_test_split random_state")
    parser.add_argument(
        "--stratify-country",
        action="store_true",
        help="stratify the split by country instead of splitting purely at random; "
        "countries with a single observation go to train",
    )
    parser.add_argument("--batch-rows", type=int, default=250_000, help="RiverATLAS rows per batch")
    return parser.parse_args()


def split_observations(
    merged: pd.DataFrame, *, test_size: float, seed: int, stratify_country: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Notebook behaviour by default: one plain random split of the observation rows."""

    if not stratify_country:
        return train_test_split(merged, test_size=test_size, random_state=seed)

    groups = country_group(merged)
    sizes = groups.map(groups.value_counts())
    alone, rest = merged[sizes < 2], merged[sizes >= 2]
    train, test = train_test_split(
        rest, test_size=test_size, random_state=seed, stratify=country_group(rest)
    )
    return pd.concat([train, alone]), test


def observed_attributes(features: list[str], hyriv_ids: set[int], batch_rows: int) -> pd.DataFrame:
    """RiverATLAS rows of the observed reaches (one streaming pass over the network)."""

    found = [
        rows
        for batch in iter_riveratlas(["HYRIV_ID", *features], batch_rows)
        if len(rows := batch[batch["HYRIV_ID"].isin(hyriv_ids)])
    ]
    return pd.concat(found, ignore_index=True)


def sentinels_left(frame: pd.DataFrame, features: list[str]) -> int:
    """Cells still holding -999 after the masking - the check that the product is clean."""

    return int(
        sum((frame[name].to_numpy(dtype="float32", na_value=np.nan) == SENTINEL).sum() for name in features)
    )


def as_table(frame: pd.DataFrame, features: list[str], label: str, schema: pa.Schema) -> pa.Table:
    block = {name: frame[name].to_numpy(dtype="float32", na_value=np.nan) for name in features}
    block["label"] = np.full(len(frame), label, dtype=object)
    block["HYRIV_ID"] = frame["HYRIV_ID"].to_numpy(dtype="int64")
    block["D50"] = (
        frame["D50"].to_numpy(dtype="float64")
        if "D50" in frame
        else np.full(len(frame), np.nan, dtype="float64")
    )
    return pa.Table.from_pydict(block, schema=schema)


def country_split_lines(train: pd.DataFrame, test: pd.DataFrame) -> list[tuple[str, object]]:
    """Per-country train/test balance - the point is to see how far from 30% each one lands."""

    table = pd.DataFrame(
        {
            "n_train": country_group(train).value_counts(),
            "n_test": country_group(test).value_counts(),
        }
    ).fillna(0).astype(int)
    table["n"] = table["n_train"] + table["n_test"]
    table["test_pct"] = 100 * table["n_test"] / table["n"]
    table = table.sort_values("n", ascending=False)

    lines: list[tuple[str, object]] = [
        (f"  {row.Index} (n={row.n})", f"{row.n_train} train / {row.n_test} test = {row.test_pct:.1f}% test")
        for row in table[table["n"] >= 10].itertuples()
    ]
    small = table[table["n"] < 10]
    if len(small):
        lines.append(
            (
                f"  {len(small)} more countries with n<10",
                f"{int(small['n'].sum())} observations, {int(small['n_test'].sum())} of them test "
                "(too few points for a 70/30 split)",
            )
        )
    return lines


def main() -> None:
    args = parse_args()

    flagged = predictor_names(args.predictors)
    # nominal class codes never go through the power transform; m03 one-hots them instead
    deferred = [name for name in flagged if name in NOMINAL_EXTRAS]
    features = [name for name in flagged if name not in NOMINAL_EXTRAS]
    observations = pd.read_csv(OBSERVATIONS)
    # the notebook models D50 in micrometres: log2 of it stays positive, which keeps both
    # KGE's mean ratio and MASE's geometric mean well defined
    observations["D50"] = observations["d50_mm"] * 1000.0

    attributes = observed_attributes(features, set(observations["HYRIV_ID"]), args.batch_rows)
    merged = attributes.merge(observations, on="HYRIV_ID", how="right")
    sentinels = mask_sentinels(merged, features)

    train_df, test_df = split_observations(
        merged, test_size=args.test_size, seed=args.seed, stratify_country=args.stratify_country
    )

    block = train_df[features]
    sparse_fraction = ((block == 0) | block.isna()).sum() / len(train_df)
    keep = [name for name in features if sparse_fraction[name] < SPARSE_FRACTION_LIMIT]
    dropped = [name for name in features if sparse_fraction[name] >= SPARSE_FRACTION_LIMIT]

    schema = pa.schema(
        [(name, pa.float32()) for name in keep]
        + [("label", pa.string()), ("HYRIV_ID", pa.int64()), ("D50", pa.float64())]
    )
    ALL_RAW.parent.mkdir(parents=True, exist_ok=True)
    n_predict = 0
    left = sentinels_left(train_df, keep) + sentinels_left(test_df, keep)
    with pq.ParquetWriter(ALL_RAW, schema, compression="zstd") as writer:
        writer.write_table(as_table(train_df, keep, "train", schema))
        writer.write_table(as_table(test_df, keep, "test", schema))
        for batch in iter_riveratlas(["HYRIV_ID", *keep], args.batch_rows):
            sentinels = sentinels.add(mask_sentinels(batch, keep), fill_value=0)
            left += sentinels_left(batch, keep)
            writer.write_table(as_table(batch, keep, "predict", schema))
            n_predict += len(batch)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    side = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")])
    side["country_group"] = country_group(side)
    side[
        ["HYRIV_ID", "latitude", "longitude", "d50_mm", "D50", "country", "country_group", "source", "split"]
    ].sort_values("HYRIV_ID").to_csv(OBSERVATION_TABLE, index=False)

    hit = sentinels[sentinels > 0].sort_values(ascending=False).astype(int)
    lines: list[tuple[str, object]] = [
        ("observations (s07 product)", len(observations)),
        ("  not found in RiverATLAS", len(observations) - len(attributes)),
        (
            "predictor set",
            f"{args.predictors} (attributes_info_all.csv '{PREDICTOR_SETS[args.predictors]}' == 1): "
            f"{len(flagged)} columns",
        ),
        ("  class columns left to m03's one-hot", f"{len(deferred)}: {', '.join(deferred)}" if deferred else "none"),
        ("predictors carried into the transform", len(features)),
        (f"  dropped: >={SPARSE_FRACTION_LIMIT:.0%} zero or missing in the train split", len(dropped)),
        ("predictors kept", len(keep)),
        ("predictors holding the -999 no-data code (now NaN)", len(hit)),
        *[(f"  {name}", f"{count:,} cells ({100 * count / (len(train_df) + len(test_df) + n_predict):.2f}%)")
          for name, count in hit.items()],
        ("  -999 cells left in the product", f"{left:,}" + ("" if left else " (checked, none)")),
        ("train rows", len(train_df)),
        ("test rows (held out for m07)", len(test_df)),
        ("split", "stratified by country" if args.stratify_country else f"random, seed {args.seed}"),
        *country_split_lines(train_df, test_df),
        ("network rows labelled predict", n_predict),
        ("rows in product", len(train_df) + len(test_df) + n_predict),
        ("columns in product", len(keep) + len(METADATA)),
        ("D50 range (micrometres)", f"{observations['D50'].min():,.1f} - {observations['D50'].max():,.1f}"),
        ("log2(D50) range", f"{np.log2(observations['D50']).min():.3f} - {np.log2(observations['D50']).max():.3f}"),
        ("product", f"{ALL_RAW.relative_to(ALL_RAW.parents[1]).as_posix()} ({megabytes(ALL_RAW)})"),
        ("observation table", OBSERVATION_TABLE.relative_to(MODEL_DIR.parents[1]).as_posix()),
    ]
    report_qc("m01", "raw modeling table (observations + whole network)", lines)

    print("\ndropped predictors:", ", ".join(dropped))


if __name__ == "__main__":
    main()
