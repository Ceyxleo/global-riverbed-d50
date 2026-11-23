"""Step 06 - global (outside-CONUS) D50 already matched to HydroRIVERS.

The global observations were matched to HydroRIVERS by hand (QGIS), so this step
only standardizes the curated table ``input/global_d50_after_merged.csv`` — the
merge of the two global collections, one row per HYRIV_ID — and copies it into
``output/`` next to the pipeline's own products.

Products: output/global_d50_after_merged.csv   (verbatim copy of the curated input)
          output/D50_global_HydroATLAS.csv     (HYRIV_ID, lat/lon, d50_mm, country, source)
QC:       output/qc/s06.json + printed counts

Run:  python scripts/s06_global.py
"""

from __future__ import annotations

import shutil

import pandas as pd

from global_d50.util import INPUT, OUTPUT, report_qc

SOURCE = INPUT / "global_d50_after_merged.csv"
BEFORE_SOURCE = INPUT / "global_d50_before_merged.csv"
COPY = OUTPUT / "global_d50_after_merged.csv"
PRODUCT = OUTPUT / "D50_global_HydroATLAS.csv"


def main() -> None:
    raw = pd.read_csv(SOURCE)
    n_raw = len(raw)

    data = raw.dropna(subset=["HYRIV_ID", "d50_mm", "latitude", "longitude"]).copy()
    n_incomplete = n_raw - len(data)
    data["HYRIV_ID"] = data["HYRIV_ID"].astype("int64")

    # one row per reach: average D50 if the curated file ever repeats a HYRIV_ID
    n_before_group = len(data)
    hydroatlas = (
        data.groupby("HYRIV_ID", as_index=False)
        .agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            d50_mm=("d50_mm", "mean"),
            country=("country", "first"),
            source=("source", "first"),
            n_observations=("d50_mm", "size"),
        )
        .sort_values("HYRIV_ID")
        .reset_index(drop=True)
    )
    hydroatlas["label"] = "global"

    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, COPY)
    hydroatlas.to_csv(PRODUCT, index=False)

    lines: list[tuple[str, object]] = [
        ("curated global observations (input)", n_raw),
        ("  dropped: missing HYRIV_ID / D50 / coordinates", n_incomplete),
        ("observations kept", n_before_group),
        ("  merged away (several observations on one reach)", n_before_group - len(hydroatlas)),
        ("GLOBAL HYRIV_IDs (product)", len(hydroatlas)),
        ("countries represented", int(hydroatlas["country"].nunique())),
        ("literature sources represented", int(hydroatlas["source"].nunique())),
    ]
    if BEFORE_SOURCE.is_file():
        lines.insert(0, ("global observations before matching (reference)", len(pd.read_csv(BEFORE_SOURCE))))
    lines += [
        ("copy of curated input", COPY.relative_to(OUTPUT.parent).as_posix()),
        ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
    ]
    report_qc("s06", "global (outside-CONUS) D50 on HydroRIVERS", lines)


if __name__ == "__main__":
    main()
