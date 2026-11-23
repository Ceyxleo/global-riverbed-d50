"""Step 07 - final table: CONUS + global D50 on HydroRIVERS.

Concatenates the CONUS result (s05) and the global result (s06) into the single
HydroRIVERS-keyed table the study uses.

Columns: HYRIV_ID, latitude, longitude, d50_mm, country, source
  * CONUS rows carry ``usgs`` / ``usace`` in both country and source;
  * global rows carry the real country and the literature reference.
Coordinates are where the D50 was measured (mean of the observations that fell on
that reach), not the reach centroid.

Product:  output/D50_ALL_HydroATLAS.csv
QC:       output/qc/s07.json + printed counts by source

Run:  python scripts/s07_merge_all.py
"""

from __future__ import annotations

import pandas as pd

from global_d50.util import OUTPUT, report_qc

USA_SRC = OUTPUT / "D50_USA_HydroATLAS.csv"
GLOBAL_SRC = OUTPUT / "D50_global_HydroATLAS.csv"
PRODUCT = OUTPUT / "D50_ALL_HydroATLAS.csv"

COLUMNS = ["HYRIV_ID", "latitude", "longitude", "d50_mm", "country", "source"]


def main() -> None:
    usa = pd.read_csv(USA_SRC)
    glob = pd.read_csv(GLOBAL_SRC)

    conus = pd.DataFrame(
        {
            "HYRIV_ID": usa["HYRIV_ID"].astype("int64"),
            "latitude": usa["latitude"],
            "longitude": usa["longitude"],
            "d50_mm": usa["d50_mm"],
            "country": usa["label"],   # usgs / usace, as requested
            "source": usa["label"],
        }
    )
    world = pd.DataFrame(
        {
            "HYRIV_ID": glob["HYRIV_ID"].astype("int64"),
            "latitude": glob["latitude"],
            "longitude": glob["longitude"],
            "d50_mm": glob["d50_mm"],
            "country": glob["country"],
            "source": glob["source"],
        }
    )

    all_data = pd.concat([conus, world], ignore_index=True)[COLUMNS]

    # a reach should appear once; CONUS wins if the two ever collide
    overlap = int(all_data["HYRIV_ID"].duplicated().sum())
    all_data = all_data.drop_duplicates(subset="HYRIV_ID", keep="first").reset_index(drop=True)

    PRODUCT.parent.mkdir(parents=True, exist_ok=True)
    all_data.to_csv(PRODUCT, index=False)

    n_usgs = int(all_data["source"].eq("usgs").sum())
    n_usace = int(all_data["source"].eq("usace").sum())
    n_global = len(all_data) - n_usgs - n_usace
    report_qc(
        "s07",
        "final merged D50 on HydroRIVERS",
        [
            ("CONUS reaches from s05", len(usa)),
            ("global reaches from s06", len(glob)),
            ("  dropped: HYRIV_ID already covered by CONUS", overlap),
            ("TOTAL REACHES (final product)", len(all_data)),
            ("  usgs", n_usgs),
            ("  usace", n_usace),
            ("  global", n_global),
            ("countries represented (global rows)", int(world["country"].nunique())),
            ("columns", ", ".join(COLUMNS)),
            ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
        ],
    )


if __name__ == "__main__":
    main()
