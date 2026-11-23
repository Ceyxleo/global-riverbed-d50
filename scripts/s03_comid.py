"""Step 03 - match USGS stations + USACE samples to NHDPlus COMID (notebook 02, part 1).

This is the notebook's ``NLDI.comid_byloc`` step: one query per point, keep the
first returned COMID, then average D50 per COMID.

Why not call ``pynhd.NLDI.comid_byloc`` directly?  In this environment
(pynhd 0.20.0 + geopandas 1.1.4) that wrapper raises ``AttributeError`` deep in
``pygeoutils.json2geodf`` for most points and returns nothing.  The original
CONUS run swallowed that in a bare ``except`` and silently dropped ~52% of its
points (1,700 of 1,710 drops were this bug, only 10 were real timeouts).  So we
call the exact same NLDI ``comid/position`` endpoint directly and parse the JSON
ourselves -- identical query, but robust.  Coordinates are reprojected to WGS84
first (the CRS the endpoint expects), honoring each source's declared CRS.

Product:  output/d50_usa_comid.csv   (comid, d50_mm, label, n_points, latitude, longitude)
Cache:    work/comid_cache.csv        (skip already-queried points on re-run)
QC:       output/qc/s03.json + printed counts (matched, no-match, error, unique COMIDs)

Run:  python scripts/s03_comid.py
"""

from __future__ import annotations

import httpx
import pandas as pd
from pyproj import Transformer

from global_d50.util import OUTPUT, WORK, report_qc, retry

USGS_PRODUCT = OUTPUT / "usgs_station_d50.csv"
USACE_PRODUCT = OUTPUT / "usace_sample_d50.csv"
PRODUCT = OUTPUT / "d50_usa_comid.csv"
CACHE = WORK / "comid_cache.csv"

NLDI_URL = "https://api.water.usgs.gov/nldi/linked-data/comid/position"
_RETRYABLE = (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError)


def _points() -> pd.DataFrame:
    """USGS stations + USACE samples as one point table (WGS84 lon/lat)."""
    usgs = pd.read_csv(USGS_PRODUCT, dtype={"site_no": str})
    usace = pd.read_csv(USACE_PRODUCT, dtype={"sample_name": str})

    usgs_pts = pd.DataFrame(
        {
            "point_id": "USGS:" + usgs["site_no"],
            "source": "usgs",
            "longitude": usgs["longitude"],
            "latitude": usgs["latitude"],
            "coordinate_crs": usgs["coordinate_crs"],
            "d50_mm": usgs["d50_mm"],
        }
    )
    usace_pts = pd.DataFrame(
        {
            "point_id": "USACE:" + usace["sample_name"],
            "source": "usace",
            "longitude": usace["longitude"],
            "latitude": usace["latitude"],
            "coordinate_crs": "EPSG:4326",  # fixed input contract
            "d50_mm": usace["d50_mm"],
        }
    )
    pts = pd.concat([usgs_pts, usace_pts], ignore_index=True)
    return pts.dropna(subset=["longitude", "latitude"]).reset_index(drop=True)


def _to_wgs84(lon: float, lat: float, crs: str) -> tuple[float, float]:
    if str(crs).strip().upper() in {"EPSG:4326", "4326", "WGS84"}:
        return lon, lat
    x, y = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(lon, lat)
    return float(x), float(y)


def _query_comid(client: httpx.Client, lon: float, lat: float) -> int | None:
    """One NLDI comid/position query. Returns COMID, or None for a genuine no-match."""
    resp = client.get(NLDI_URL, params={"coords": f"POINT({lon:.6f} {lat:.6f})", "f": "json"})
    if resp.status_code == 429 or resp.status_code >= 500:
        resp.raise_for_status()  # -> HTTPStatusError, retried
    if resp.status_code != 200:
        return None
    features = resp.json().get("features", [])
    if not features:
        return None
    return int(features[0]["properties"]["comid"])


def _load_cache() -> dict[str, tuple[object, str]]:
    if not CACHE.exists():
        return {}
    done = pd.read_csv(CACHE, dtype={"point_id": str})
    return {r.point_id: (r.comid, r.status) for r in done.itertuples()}


def _lookup_all(pts: pd.DataFrame) -> pd.DataFrame:
    cache = _load_cache()
    WORK.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    todo = pts[~pts["point_id"].isin(cache)]
    print(f"points: {len(pts):,} | cached: {len(cache):,} | to query: {len(todo):,}", flush=True)

    with httpx.Client(timeout=30.0, follow_redirects=True) as client, CACHE.open(
        "a", encoding="utf-8"
    ) as cache_file:
        if CACHE.stat().st_size == 0:
            cache_file.write("point_id,comid,status\n")
        for i, row in enumerate(todo.itertuples(), start=1):
            lon, lat = _to_wgs84(row.longitude, row.latitude, row.coordinate_crs)
            try:
                comid = retry(
                    lambda: _query_comid(client, lon, lat),
                    attempts=4,
                    delay=1.0,
                    exceptions=_RETRYABLE,
                )
                status = "matched" if comid is not None else "no_match"
            except Exception as error:  # noqa: BLE001
                comid, status = None, type(error).__name__
            cache[row.point_id] = (comid, status)
            cache_file.write(f"{row.point_id},{'' if comid is None else comid},{status}\n")
            if i % 200 == 0:
                cache_file.flush()
                print(f"  queried {i:,}/{len(todo):,}", flush=True)

    for row in pts.itertuples():
        comid, status = cache[row.point_id]
        records.append(
            {
                "point_id": row.point_id,
                "source": row.source,
                "d50_mm": row.d50_mm,
                "latitude": row.latitude,
                "longitude": row.longitude,
                "comid": comid,
                "status": status,
            }
        )
    return pd.DataFrame(records)


def _aggregate(looked_up: pd.DataFrame) -> pd.DataFrame:
    """Per-COMID mean D50, USGS kept on USGS/USACE collisions (notebook rule).

    Coordinates are averaged over the observations that fell on that flowline, so
    the final table can report where the D50 was actually measured.
    """
    matched = looked_up[looked_up["status"] == "matched"].copy()
    matched["comid"] = matched["comid"].astype("int64")

    def per_source(source: str, label: str) -> pd.DataFrame:
        sub = matched[matched["source"] == source]
        grouped = sub.groupby("comid", as_index=False).agg(
            d50_mm=("d50_mm", "mean"),
            n_points=("d50_mm", "size"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
        grouped["label"] = label
        return grouped

    usgs_c = per_source("usgs", "usgs")
    usace_c = per_source("usace", "usace")
    usace_new = usace_c[~usace_c["comid"].isin(usgs_c["comid"])]
    combined = pd.concat([usgs_c, usace_new], ignore_index=True)
    return (
        combined[["comid", "d50_mm", "label", "n_points", "latitude", "longitude"]]
        .sort_values("comid")
        .reset_index(drop=True)
    )


def main() -> None:
    pts = _points()
    looked_up = _lookup_all(pts)
    combined = _aggregate(looked_up)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined.to_csv(PRODUCT, index=False)

    status = looked_up["status"].value_counts()
    errors = looked_up[~looked_up["status"].isin(["matched", "no_match"])]
    matched = looked_up[looked_up["status"] == "matched"]
    n_usgs_pts = int(looked_up["source"].eq("usgs").sum())
    n_usace_pts = int(looked_up["source"].eq("usace").sum())
    n_usgs_matched = int(matched["source"].eq("usgs").sum())
    n_usace_matched = int(matched["source"].eq("usace").sum())
    usgs_comids = int(combined["label"].eq("usgs").sum())

    lines: list[tuple[str, object]] = [
        ("points queried (USGS stations + USACE samples)", len(looked_up)),
        ("  USGS stations", n_usgs_pts),
        ("  USACE samples", n_usace_pts),
        ("matched to a COMID", int(status.get("matched", 0))),
        ("  from USGS", n_usgs_matched),
        ("  from USACE", n_usace_matched),
        ("  dropped: no NHD flowline at this location", int(status.get("no_match", 0))),
        ("  dropped: query error after retries", len(errors)),
    ]
    lines += [(f"    - {reason}", int(count)) for reason, count in errors["status"].value_counts().items()]
    lines += [
        ("UNIQUE COMIDs (product)", len(combined)),
        ("  labelled usgs", usgs_comids),
        ("  labelled usace (COMID not already from USGS)", len(combined) - usgs_comids),
        ("  points merged away (several points on one flowline)",
         int(status.get("matched", 0)) - len(combined)),
        ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
    ]
    print()
    report_qc("s03", "USGS/USACE points -> NHDPlus COMID", lines)


if __name__ == "__main__":
    main()
