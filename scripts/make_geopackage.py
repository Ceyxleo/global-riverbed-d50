"""Join the predictions of the data record to the HydroRIVERS geometry, as a GeoPackage for GIS software.

The data record gives D50, DI and the applicability level per HYRIV_ID only: HydroRIVERS v1.0 is under the
HydroSHEDS licence, which does not allow redistributing its geometry under CC BY 4.0.  Download HydroRIVERS
v1.0 ("HydroRIVERS_v10.gdb.zip", https://www.hydrosheds.org/products/hydrorivers), unzip it, and run

  python scripts/make_geopackage.py D50_predictions.parquet /path/to/HydroRIVERS_v10.gdb  [--out D50.gpkg]

The GeoPackage has one layer, "global_d50": every HydroRIVERS reach (EPSG:4326) with HYRIV_ID, ORD_STRA
and the columns of D50_predictions.parquet.  About 10 minutes and 2.5 GB.  --max-rows writes a test file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyogrio

CHUNK = 500_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="D50_predictions.parquet of the data record")
    parser.add_argument("gdb", type=Path, help="the unzipped HydroRIVERS_v10.gdb folder")
    parser.add_argument("--layer", default="HydroRIVERS_v10")
    parser.add_argument("--out", type=Path, default=Path("D50_predictions.gpkg"))
    parser.add_argument("--max-rows", type=int, help="stop after this many reaches (for a quick test)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; remove it first")
    values = pd.read_parquet(args.predictions).set_index("HYRIV_ID")
    total = pyogrio.read_info(args.gdb, layer=args.layer)["features"]
    if args.max_rows:
        total = min(total, args.max_rows)
    written = 0
    for start in range(0, total, CHUNK):
        frame = pyogrio.read_dataframe(args.gdb, layer=args.layer, columns=["HYRIV_ID", "ORD_STRA"],
                                       skip_features=start, max_features=min(CHUNK, total - start))
        frame = frame.join(values, on="HYRIV_ID")
        pyogrio.write_dataframe(frame, args.out, layer="global_d50", driver="GPKG", append=written > 0)
        written += len(frame)
        print(f"{written:,} / {total:,} reaches", flush=True)

    info = pyogrio.read_info(args.out, layer="global_d50")
    missing = pyogrio.read_dataframe(args.out, layer="global_d50", columns=["d50_mm"], read_geometry=False)
    assert info["features"] == written, (info["features"], written)
    print(f"wrote {args.out}: {info['features']:,} reaches, {info['crs']}, fields {', '.join(info['fields'])}; "
          f"{int(missing['d50_mm'].isna().sum()):,} without a prediction")


if __name__ == "__main__":
    main()
