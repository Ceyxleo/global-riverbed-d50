"""Step 00 - download the USGS bed-sediment sieve snapshot that s01 consumes.

Rebuilds ``input/usgs/<date>/`` from the live USGS services so the pipeline no
longer depends on a pre-downloaded snapshot.  Three files, matching what s01
reads:

  * parameter_codes.txt  - the "Bed sediment, sieve diameter" pcodes + grain size (mm)
  * results/usgs_bed_sediment_pcode_<code>.txt  - raw WQP results per pcode (legacy schema)
  * site_info.txt        - station metadata for every monitoring location in the results

The notebook used ``dataretrieval`` (``nwis.get_pmcodes`` + ``wqp.get_results``),
but ``get_pmcodes`` was removed in dataretrieval 1.2.0, so we call the current
USGS endpoints directly:

  parameter codes : api.waterdata.usgs.gov/ogcapi/v0  parameter-codes
  results         : waterqualitydata.us  legacy Result/Search (mimeType=tsv)
  site metadata   : api.waterdata.usgs.gov/ogcapi/v0  monitoring-locations

Product:  output/usgs/<date>/  (the three files above)
QC:       output/qc/s00.json + printed counts (pcodes, pcodes with data, rows, sites)

Run:  python scripts/s00_download_usgs.py [YYYY-MM-DD]   (default: today)
"""

from __future__ import annotations

import io
import re
import sys
from datetime import date

import httpx
import pandas as pd

from global_d50.util import OUTPUT, report_qc, retry

OGC = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
WQP_RESULT = "https://www.waterqualitydata.us/data/Result/Search"
SIEVE_PREFIX = "Bed sediment, sieve diameter, percent smaller than"
SITE_BATCH = 100

# OGC monitoring-location property -> our site_info column
_SITE_COLS = {
    "agency_code": "agency_cd",
    "monitoring_location_number": "site_no",
    "monitoring_location_name": "station_nm",
    "site_type_code": "site_tp_cd",
    "horizontal_positional_accuracy_code": "coord_acy_cd",
    "hydrologic_unit_code": "huc_cd",
    "drainage_area": "drain_area_va",
    "contributing_drainage_area": "contrib_drain_area_va",
    "country_code": "country_cd",
    "state_code": "state_cd",
    "county_code": "county_cd",
    "original_horizontal_datum": "original_horizontal_datum",
}
_SITE_ORDER = [
    "monitoring_location_id", "agency_cd", "site_no", "station_nm", "site_tp_cd",
    "dec_lat_va", "dec_long_va", "coordinate_crs", "dec_coord_datum_cd", "coord_acy_cd",
    "huc_cd", "drain_area_va", "contrib_drain_area_va", "country_cd", "state_cd",
    "county_cd", "original_horizontal_datum",
]


def _get(client: httpx.Client, url: str, **params) -> httpx.Response:
    def go() -> httpx.Response:
        r = client.get(url, params=params)
        r.raise_for_status()
        return r

    return retry(go, attempts=4, delay=2.0)


def _parameter_codes(client: httpx.Client) -> pd.DataFrame:
    """Every 'Bed sediment, sieve diameter' pcode with its grain size in mm."""
    feats = _get(client, f"{OGC}/parameter-codes/items", f="json", limit=50000).json()["features"]
    rows = []
    for f in feats:
        p = f["properties"]
        desc = p.get("parameter_description") or ""
        if not desc.startswith(SIEVE_PREFIX):
            continue
        m = re.search(r"([\d.]+)\s*mm", (p.get("particle_size_basis") or "").replace("&lt", "<"))
        if not m:
            continue
        rows.append({
            "parameter_code": f["id"],
            "diameter_mm": float(m.group(1)),
            "parameter_name": p.get("parameter_name"),
            "parameter_description": desc,
            "particle_size_basis": p.get("particle_size_basis"),
        })
    return pd.DataFrame(rows).sort_values("diameter_mm").reset_index(drop=True)


def _download_results(client: httpx.Client, codes: list[str], results_dir) -> tuple[int, int, set[str]]:
    """Write one raw WQP file per pcode that has data; return (files, rows, location ids)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    n_files, n_rows, mlids = 0, 0, set()
    for code in codes:
        text = _get(client, WQP_RESULT, pCode=code, mimeType="tsv", zip="no").text
        header = text.splitlines()[0] if text.strip() else ""
        if "MonitoringLocationIdentifier" not in header:
            continue
        loc = pd.read_csv(
            io.StringIO(text), sep="\t", dtype=str, usecols=["MonitoringLocationIdentifier"]
        )["MonitoringLocationIdentifier"].dropna()
        if loc.empty:
            continue
        (results_dir / f"usgs_bed_sediment_pcode_{code}.txt").write_text(text)
        n_files += 1
        n_rows += len(loc)
        mlids |= set(loc)
    return n_files, n_rows, mlids


def _site_info(client: httpx.Client, mlids: set[str]) -> pd.DataFrame:
    """Station metadata for each monitoring location, keyed by monitoring_location_id."""
    ids = sorted(mlids)
    rows = []
    for i in range(0, len(ids), SITE_BATCH):
        chunk = ids[i:i + SITE_BATCH]
        feats = _get(
            client, f"{OGC}/monitoring-locations/items",
            f="json", id=",".join(chunk), limit=SITE_BATCH,
        ).json()["features"]
        for f in feats:
            p = f["properties"]
            geom = f.get("geometry") or {}
            lon, lat = (list(geom.get("coordinates", [])) + [None, None])[:2]
            row = {"monitoring_location_id": f["id"]}
            row.update({col: p.get(key) for key, col in _SITE_COLS.items()})
            row.update({
                "dec_lat_va": lat,
                "dec_long_va": lon,
                "coordinate_crs": "EPSG:4326",
                "dec_coord_datum_cd": "WGS84",
            })
            rows.append(row)
    return pd.DataFrame(rows).reindex(columns=_SITE_ORDER)


def main() -> None:
    snapshot_date = sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat()
    out = OUTPUT / "usgs" / snapshot_date
    out.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        pcodes = _parameter_codes(client)
        pcodes.to_csv(out / "parameter_codes.txt", sep="\t", index=False)

        n_files, n_rows, mlids = _download_results(
            client, pcodes["parameter_code"].tolist(), out / "results"
        )

        site = _site_info(client, mlids)
        site.to_csv(out / "site_info.txt", sep="\t", index=False)

    report_qc(
        "s00",
        "download USGS bed-sediment sieve snapshot",
        [
            ("sieve parameter codes found", len(pcodes)),
            ("  with data (files written)", n_files),
            ("  empty (no observations)", len(pcodes) - n_files),
            ("raw measurement rows downloaded", n_rows),
            ("unique monitoring locations", len(mlids)),
            ("site metadata rows retrieved", len(site)),
            ("snapshot written to", f"output/usgs/{snapshot_date}/"),
        ],
    )


if __name__ == "__main__":
    main()
