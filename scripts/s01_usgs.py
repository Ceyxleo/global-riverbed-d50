"""Step 01 - USGS bed-sediment sieve data -> per-station D50.

Reproduces notebook ``01_data_retrive_cv`` (USGS part) from the WQP snapshot
that ``scripts/s00_download_usgs.py`` writes to ``output/usgs/<date>/``:

  * one sample = (Organization, Activity, MonitoringLocation)
  * per sample, interpolate D50 in log2(diameter) space (see global_d50.d50)
  * keep only stream sites (site_tp_cd == "ST") whose distribution brackets 50%
  * average sample D50 per station

Product:  output/usgs_station_d50.csv
QC:       output/qc/s01.json + printed counts (samples,每一步 filter 掉多少, stations)

Run:  python scripts/s01_usgs.py [YYYY-MM-DD]   (default: newest snapshot)
"""

from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd

from global_d50.d50 import D50Error, calculate_d50
from global_d50.util import OUTPUT, report_qc

PRODUCT = OUTPUT / "usgs_station_d50.csv"

# columns we need out of the raw WQP result files
_USE_COLS = [
    "OrganizationIdentifier",
    "ActivityIdentifier",
    "MonitoringLocationIdentifier",
    "ActivityStartDate",
    "USGSPCode",
    "ResultMeasureValue",
]

# D50Error message -> short, readable rejection reason for the QC summary
_REASONS = {
    "The distribution does not include a value at or below 50 percent":
        "finest sieve already >50% (does not bracket 50%)",
    "The distribution does not include a value at or above 50 percent":
        "coarsest sieve still <50% (does not bracket 50%)",
    "Percent-finer values must be nondecreasing with diameter":
        "non-monotonic distribution",
    "Percent-finer values must be within [0, 100]":
        "percent outside 0-100",
    "No finite sieve measurements are available":
        "no usable measurement",
    "Sieve diameters must be unique":
        "duplicate sieve diameter",
}


def _snapshot_dir():
    """The requested snapshot, or the newest one s00 has written."""
    base = OUTPUT / "usgs"
    if len(sys.argv) > 1:
        chosen = base / sys.argv[1]
        if not chosen.is_dir():
            raise FileNotFoundError(f"No USGS snapshot at {chosen}. Run scripts/s00_download_usgs.py first.")
        return chosen
    dirs = sorted(d for d in base.glob("*") if d.is_dir() and (d / "site_info.txt").is_file())
    if not dirs:
        raise FileNotFoundError(
            f"No USGS snapshot under {base}. Run scripts/s00_download_usgs.py first."
        )
    return dirs[-1]


def _load_long_measurements(raw_dir) -> tuple[pd.DataFrame, int, int]:
    """All raw pcode files as one (sample, diameter, percent) table."""
    pcode_size = pd.read_csv(
        raw_dir / "parameter_codes.txt", sep="\t", dtype={"parameter_code": str}
    )
    diameter_of = dict(zip(pcode_size["parameter_code"], pcode_size["diameter_mm"]))

    files = sorted(glob.glob(str(raw_dir / "results" / "usgs_bed_sediment_pcode_*.txt")))
    if not files:
        raise FileNotFoundError(f"No raw USGS pcode files under {raw_dir/'results'}")

    frames = [
        pd.read_csv(path, sep="\t", dtype=str, usecols=lambda c: c in _USE_COLS)
        for path in files
    ]
    raw = pd.concat(frames, ignore_index=True)
    n_raw = len(raw)

    raw["diameter_mm"] = raw["USGSPCode"].map(diameter_of)
    raw["percent"] = pd.to_numeric(raw["ResultMeasureValue"], errors="coerce")
    raw = raw.dropna(subset=["diameter_mm", "percent"])
    n_usable = len(raw)

    raw["sample_id"] = (
        raw["OrganizationIdentifier"].astype(str)
        + "|" + raw["ActivityIdentifier"].astype(str)
        + "|" + raw["MonitoringLocationIdentifier"].astype(str)
    )
    # same (sample, sieve) reported twice -> average
    raw = (
        raw.groupby(["sample_id", "MonitoringLocationIdentifier", "diameter_mm"], as_index=False)
        .agg(percent=("percent", "mean"))
    )
    return raw, n_raw, n_usable


def _sample_d50(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Interpolate one D50 per sample; return valid samples and rejection counts."""
    rows = []
    rejects: dict[str, int] = {}
    for (sample_id, location), grp in raw.groupby(
        ["sample_id", "MonitoringLocationIdentifier"], sort=False
    ):
        try:
            result = calculate_d50(grp["diameter_mm"].to_numpy(), grp["percent"].to_numpy())
        except D50Error as error:
            key = str(error).rstrip(".").split(".")[0]
            reason = _REASONS.get(key, key)
            rejects[reason] = rejects.get(reason, 0) + 1
            continue
        rows.append(
            {
                "monitoring_location_id": location,
                "sample_id": sample_id,
                "d50_mm": result.d50_mm,
                "n_points": result.n_sieve_points,
            }
        )
    return pd.DataFrame(rows), rejects


def main() -> None:
    raw_dir = _snapshot_dir()
    raw, n_raw, n_usable = _load_long_measurements(raw_dir)
    n_samples = raw["sample_id"].nunique()

    samples, rejects = _sample_d50(raw)

    site = pd.read_csv(raw_dir / "site_info.txt", sep="\t", dtype=str)
    site["latitude"] = pd.to_numeric(site["dec_lat_va"], errors="coerce")
    site["longitude"] = pd.to_numeric(site["dec_long_va"], errors="coerce")

    merged = samples.merge(site, on="monitoring_location_id", how="left")
    n_no_site = int(merged["site_no"].isna().sum())

    # notebook rule: only stream samples
    stream = merged[merged["site_tp_cd"] == "ST"].copy()
    n_non_stream = len(merged) - len(stream)
    before_coords = len(stream)
    stream = stream.dropna(subset=["latitude", "longitude"])
    n_no_coords = before_coords - len(stream)

    station = (
        stream.groupby("site_no", sort=False)
        .agg(
            station_name=("station_nm", "first"),
            site_type=("site_tp_cd", "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            coordinate_crs=("coordinate_crs", "first"),
            country_code=("country_cd", "first"),
            huc_code=("huc_cd", "first"),
            d50_mm=("d50_mm", "mean"),
            n_samples=("d50_mm", "size"),
            d50_std_mm=("d50_mm", lambda s: float(np.std(s))),
        )
        .reset_index()
    )
    station["d50_cv"] = station["d50_std_mm"] / station["d50_mm"]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    station.to_csv(PRODUCT, index=False)

    lines: list[tuple[str, object]] = [
        ("snapshot used", raw_dir.relative_to(OUTPUT.parent).as_posix()),
        ("raw measurement rows", n_raw),
        ("  dropped: no diameter/percent value", n_raw - n_usable),
        ("usable measurement rows", n_usable),
        ("sieve samples (Org|Activity|Location)", n_samples),
        ("  rejected by D50 rules", sum(rejects.values())),
    ]
    lines += [(f"    - {reason}", count) for reason, count in sorted(rejects.items(), key=lambda kv: -kv[1])]
    lines += [
        ("samples with valid D50", len(samples)),
        ("  dropped: no site metadata", n_no_site),
        ("  dropped: site is not a stream (site_tp_cd != ST)", n_non_stream),
        ("  dropped: no coordinates", n_no_coords),
        ("stream samples kept", len(stream)),
        ("USGS STATIONS (product)", len(station)),
        ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
    ]
    report_qc("s01", "USGS sieve data -> station D50", lines)


if __name__ == "__main__":
    main()
