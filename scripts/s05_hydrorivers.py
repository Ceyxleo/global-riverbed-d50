"""Step 05 - match NHDPlus flowlines to HydroRIVERS / RiverATLAS (notebook 02).

Notebook thresholds, kept verbatim:
  * drop NHDPlus flowlines with TotDASqKM < 10 km2
  * for each NHDPlus line, search HydroRIVERS candidates within 2,000 m
  * buffer each candidate by 300 m; overlap = (NHD length inside buffer) / NHD length
  * keep the highest-overlap candidate that reaches >= 30%
  * if several COMIDs map to one HYRIV_ID, prefer those with NHD/HR upstream-area
    ratio in 0.8-1.2, then the smallest absolute area difference

Distances/areas use the metric CRS EPSG:6933, same as the notebook.

Product:  output/D50_USA_HydroATLAS.csv
Cache:    work/riveratlas_conus.parquet  (CONUS subset of the 2 GB RiverATLAS)
QC:       printed counts at each stage

Run:  python scripts/s05_hydrorivers.py
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from global_d50.util import INPUT, OUTPUT, WORK, report_qc

NHD_PRODUCT = OUTPUT / "d50_usa_nhd.parquet"
RIVERATLAS = INPUT / "RiverATLAS_v10.parquet"
HR_CACHE = WORK / "riveratlas_conus.parquet"
PRODUCT = OUTPUT / "D50_USA_HydroATLAS.csv"

CONUS_BBOX = (-126.0, 23.0, -66.0, 51.0)  # lon/lat, a margin around the lower 48
METRIC_CRS = "EPSG:6933"
MIN_NHD_UPAREA = 10.0
SEARCH_BUFFER_M = 2_000.0
HR_BUFFER_M = 300.0
MIN_OVERLAP = 0.30
AREA_TOL = 0.20  # ratio must be within 1 +/- AREA_TOL


def _riveratlas_conus() -> gpd.GeoDataFrame:
    """CONUS subset of RiverATLAS (streamed once from the 2 GB file, then cached)."""
    if HR_CACHE.exists():
        return gpd.read_parquet(HR_CACHE)

    west, south, east, north = CONUS_BBOX
    parquet = pq.ParquetFile(RIVERATLAS)
    keep: list[pd.DataFrame] = []
    for batch in parquet.iter_batches(
        columns=["HYRIV_ID", "LENGTH_KM", "UPLAND_SKM", "geometry"], batch_size=250_000
    ):
        df = batch.to_pandas()
        geom = shapely.from_wkb(df["geometry"].to_numpy())
        bounds = shapely.bounds(geom)  # columns: minx, miny, maxx, maxy
        mask = (
            (bounds[:, 0] <= east)
            & (bounds[:, 2] >= west)
            & (bounds[:, 1] <= north)
            & (bounds[:, 3] >= south)
        )
        if mask.any():
            sub = df.loc[mask].copy()
            sub["geometry"] = geom[mask]
            keep.append(sub)

    hr = gpd.GeoDataFrame(pd.concat(keep, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    WORK.mkdir(parents=True, exist_ok=True)
    hr.to_parquet(HR_CACHE, index=False)
    return hr


def _match(nhd: gpd.GeoDataFrame, hr: gpd.GeoDataFrame) -> pd.DataFrame:
    """Best HydroRIVERS overlap candidate per NHDPlus flowline."""
    nhd = nhd.to_crs(METRIC_CRS)
    hr = hr.to_crs(METRIC_CRS)
    sindex = hr.sindex
    hr_geom = hr.geometry.to_numpy()
    hr_id = hr["HYRIV_ID"].to_numpy()
    hr_area = pd.to_numeric(hr["UPLAND_SKM"], errors="coerce").to_numpy()

    rows: list[dict] = []
    stats = {"bad_geometry": 0, "no_candidate": 0, "below_overlap": 0}
    for row in nhd.itertuples():
        line = row.geometry
        if line is None or line.is_empty or line.length <= 0:
            stats["bad_geometry"] += 1
            continue
        length = line.length
        candidates = sindex.query(line.buffer(SEARCH_BUFFER_M), predicate="intersects")
        best_j, best_pct = None, -1.0
        for j in candidates:
            inter = line.intersection(hr_geom[j].buffer(HR_BUFFER_M))
            if inter.is_empty:
                continue
            pct = inter.length / length
            if pct > best_pct:
                best_pct, best_j = pct, j
        if best_j is None:
            stats["no_candidate"] += 1
            continue
        if best_pct < MIN_OVERLAP:
            stats["below_overlap"] += 1
            continue
        rows.append(
            {
                "comid": int(row.comid),
                "hyriv_id": int(hr_id[best_j]),
                "overlap_fraction": float(min(best_pct, 1.0)),
                "nhd_uparea_km2": float(row.totdasqkm),
                "hyriver_uparea_km2": float(hr_area[best_j]),
            }
        )
    return pd.DataFrame(rows), stats


def _resolve_collisions(provisional: pd.DataFrame) -> pd.DataFrame:
    """One COMID per HYRIV_ID, by notebook area rules."""
    prov = provisional.copy()
    prov["area_ratio"] = prov["nhd_uparea_km2"] / prov["hyriver_uparea_km2"]
    prov["area_diff"] = (prov["nhd_uparea_km2"] - prov["hyriver_uparea_km2"]).abs()

    winners: list[pd.Series] = []
    for _, group in prov.groupby("hyriv_id", sort=True):
        eligible = group[(group["area_ratio"] >= 1 - AREA_TOL) & (group["area_ratio"] <= 1 + AREA_TOL)]
        pool = eligible if len(eligible) else group
        winners.append(
            pool.sort_values(["area_diff", "overlap_fraction"], ascending=[True, False]).iloc[0]
        )
    return pd.DataFrame(winners).reset_index(drop=True)


def main() -> None:
    nhd = gpd.read_parquet(NHD_PRODUCT)
    nhd["totdasqkm"] = pd.to_numeric(nhd["totdasqkm"], errors="coerce")
    n_all = len(nhd)
    nhd = nhd[nhd["totdasqkm"] >= MIN_NHD_UPAREA].copy()

    hr = _riveratlas_conus()
    provisional, stats = _match(nhd, hr)
    resolved = _resolve_collisions(provisional)

    d50 = pd.read_csv(OUTPUT / "d50_usa_comid.csv")[
        ["comid", "d50_mm", "label", "latitude", "longitude"]
    ]
    final = resolved.merge(d50, on="comid", how="left")
    final = final.rename(columns={"hyriv_id": "HYRIV_ID", "comid": "COMID"})
    final = final[
        ["HYRIV_ID", "COMID", "latitude", "longitude", "d50_mm", "label",
         "overlap_fraction", "nhd_uparea_km2", "hyriver_uparea_km2", "area_ratio"]
    ].sort_values("HYRIV_ID").reset_index(drop=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    final.to_csv(PRODUCT, index=False)

    n_usgs = int(final["label"].eq("usgs").sum())
    report_qc(
        "s05",
        "NHDPlus flowlines -> HydroRIVERS reaches",
        [
            ("NHD flowlines from s04", n_all),
            (f"  dropped: TotDASqKM < {MIN_NHD_UPAREA:g} km2", n_all - len(nhd)),
            ("flowlines searched", len(nhd)),
            ("RiverATLAS CONUS candidate reaches", len(hr)),
            ("  dropped: invalid geometry", stats["bad_geometry"]),
            (f"  dropped: no HydroRIVERS within {SEARCH_BUFFER_M:g} m", stats["no_candidate"]),
            (f"  dropped: best overlap < {MIN_OVERLAP:.0%}", stats["below_overlap"]),
            ("provisional COMID->HYRIV matches", len(provisional)),
            ("  dropped: lost a many-COMID-to-one-reach collision", len(provisional) - len(final)),
            ("CONUS HYRIV_IDs (product)", len(final)),
            ("  labelled usgs", n_usgs),
            ("  labelled usace", len(final) - n_usgs),
            ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
        ],
    )


if __name__ == "__main__":
    main()
