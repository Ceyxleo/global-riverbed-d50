"""Step 04 - add NHDPlus geometry + upstream drainage area to matched COMIDs (notebook 02).

The notebook read the full NHDPlus National Seamless gdb off a local drive.  We
don't have it, so we fetch only the ~2,400 flowlines we actually matched, one
queryable GET each from the official USGS Fabric service, and cache them to a
local parquet so re-runs are offline.

Product:  output/d50_usa_nhd.parquet   (comid, d50_mm, label, totdasqkm, geometry [EPSG:4326])
Cache:    work/nhd_flowlines.parquet
QC:       printed counts (requested, downloaded, not found)

Run:  python scripts/s04_nhd.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import httpx
import pandas as pd
from shapely import force_2d
from shapely.geometry import shape

from global_d50.util import OUTPUT, WORK, report_qc, retry

COMID_PRODUCT = OUTPUT / "d50_usa_comid.csv"
PRODUCT = OUTPUT / "d50_usa_nhd.parquet"
CACHE = WORK / "nhd_flowlines.parquet"

FABRIC_URL = (
    "https://api.water.usgs.gov/fabric/pygeoapi/collections/nhdflowline_network/items"
)
_RETRYABLE = (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError)


def _fetch_one(client: httpx.Client, comid: int) -> dict | None:
    """Fetch one flowline's geometry + TotDASqKM, or None if the service has no feature."""

    def _get() -> httpx.Response:
        resp = client.get(FABRIC_URL, params={"comid": comid, "f": "json", "limit": 1})
        if resp.status_code == 429 or resp.status_code >= 500:
            resp.raise_for_status()
        return resp

    resp = retry(_get, attempts=4, delay=0.5, exceptions=_RETRYABLE)
    if resp.status_code != 200:
        return None
    features = resp.json().get("features", [])
    if not features:
        return None
    props = features[0]["properties"]
    geometry = force_2d(shape(features[0]["geometry"]))
    return {"comid": comid, "totdasqkm": props.get("totdasqkm"), "geometry": geometry}


def _download(comids: list[int]) -> gpd.GeoDataFrame:
    cached = (
        gpd.read_parquet(CACHE)
        if CACHE.exists()
        else gpd.GeoDataFrame(columns=["comid", "totdasqkm", "geometry"], geometry="geometry", crs="EPSG:4326")
    )
    have = set(cached["comid"].astype("int64")) if len(cached) else set()
    todo = [c for c in comids if c not in have]
    print(f"COMIDs: {len(comids):,} | cached: {len(have):,} | to fetch: {len(todo):,}", flush=True)

    rows: list[dict] = []
    if todo:
        with httpx.Client(timeout=40.0, follow_redirects=True) as client:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i, result in enumerate(pool.map(lambda c: _fetch_one(client, c), todo), start=1):
                    if result is not None:
                        rows.append(result)
                    if i % 300 == 0:
                        print(f"  fetched {i:,}/{len(todo):,}", flush=True)

    fresh = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326") if rows else None
    parts = [part for part in (cached, fresh) if part is not None and len(part)]
    combined = pd.concat(parts, ignore_index=True) if parts else cached
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs="EPSG:4326")
    WORK.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(CACHE, index=False)
    return combined


def main() -> None:
    d50 = pd.read_csv(COMID_PRODUCT)
    comids = sorted(d50["comid"].astype("int64").unique())

    flowlines = _download(comids)
    flowlines["comid"] = flowlines["comid"].astype("int64")

    product = d50.merge(flowlines, on="comid", how="inner")
    product = gpd.GeoDataFrame(product, geometry="geometry", crs="EPSG:4326")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    product.to_parquet(PRODUCT, index=False)

    n_missing = len(comids) - product["comid"].nunique()
    print()
    report_qc(
        "s04",
        "add NHDPlus geometry + drainage area",
        [
            ("COMIDs requested from s03", len(comids)),
            ("  dropped: no flowline record in USGS Fabric", n_missing),
            ("COMIDs WITH GEOMETRY (product)", int(product["comid"].nunique())),
            ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
        ],
    )


if __name__ == "__main__":
    main()
