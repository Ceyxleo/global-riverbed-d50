"""Sect. 4.2: how much within-class skill the observed D50 allows (the label-noise ceiling).

A CONUS observation is log2 of the mean D50 of all USGS samples at a station (s01), so repeated samples at
one station show how far a label can sit from the station's long-term value.  From the archived
2026-07-28 snapshot (same rules as s01) this takes, at every station with >= 2 samples, two different
samples A and B at random (200 draws), groups the stations by the bed type of A (sand < 2 mm, gravel
>= 2 mm) and reads the test-retest reliability of one sample as corr(log2 A, log2 B) within the group.  That
reliability gives q = noise variance / true variance; a label averaging n samples has noise q/n, so a group
of training reaches has reliability 1 / (1 + q * mean(1/n)) and a perfect model of the long-term value could
reach at most r_max = sqrt(reliability).  Thresholding the noisy label at 2 mm truncates the group, which is
why the pairs are grouped by one noisy sample too, the same way the training groups are.

USGS reaches get their station's n by coordinate match; unmatched multi-station reaches and USACE reaches
get n = 1, which understates r_max.  Outside CONUS there are no repeats, so those rows assume the USGS
single-sample reliability.

Product: output/analyses/noise_ceiling.csv   QC: output/qc/noise_ceiling.json
Run:  python analyses/noise_ceiling.py      (a few seconds)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from global_d50.modeling import OBSERVATION_TABLE as OBSERVATIONS, SEED
from global_d50.util import OUTPUT, ROOT, load_script, report_qc

OUT = OUTPUT / "analyses"
SNAPSHOT = OUTPUT / "usgs" / "2026-07-28"
SAND_LOG2 = np.log2(2000.0)  # 2 mm in log2 um
DRAWS = 200


def coord_key(frame: pd.DataFrame) -> pd.Series:
    return frame["latitude"].round(5).astype(str) + "|" + frame["longitude"].round(5).astype(str)


def pair_reliability(stream: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Mean over draws of corr(A, B) per bed type of A, and how often A and B fall on different sides of 2 mm."""

    groups = [g.to_numpy() for _, g in stream.groupby("site_no")["y"] if len(g) >= 2]
    out = []
    for _ in range(DRAWS):
        pairs = np.array([rng.choice(g, 2, replace=False) for g in groups])
        a, b = pairs[:, 0], pairs[:, 1]
        for bed, mask in (("sand", a < SAND_LOG2), ("gravel", a >= SAND_LOG2)):
            out.append({"bed": bed, "rel1": np.corrcoef(a[mask], b[mask])[0, 1],
                        "crossing": np.mean((b[mask] < SAND_LOG2) != (a[mask] < SAND_LOG2)), "stations": mask.sum()})
    return pd.DataFrame(out).groupby("bed").mean()


def main() -> None:
    s01 = load_script("s01_usgs")
    raw, _, _ = s01._load_long_measurements(SNAPSHOT)
    samples, _ = s01._sample_d50(raw)
    site = pd.read_csv(SNAPSHOT / "site_info.txt", sep="\t", dtype=str)
    site["latitude"] = pd.to_numeric(site["dec_lat_va"], errors="coerce")
    site["longitude"] = pd.to_numeric(site["dec_long_va"], errors="coerce")
    stream = samples.merge(site, on="monitoring_location_id", how="left")
    stream = stream[stream["site_tp_cd"] == "ST"].dropna(subset=["latitude", "longitude"])
    stream["y"] = np.log2(stream["d50_mm"] * 1000)

    station = stream.groupby("site_no").agg(
        latitude=("latitude", "first"), longitude=("longitude", "first"), d50_mm=("d50_mm", "mean"), n=("y", "size"))
    published = pd.read_csv(OUTPUT / "usgs_station_d50.csv", dtype={"site_no": str}).set_index("site_no")
    same = station.join(published[["d50_mm", "n_samples"]], rsuffix="_s01")
    max_diff = float((same["d50_mm"] - same["d50_mm_s01"]).abs().max())
    n_equal = bool((same["n"] == same["n_samples"]).all())

    rel = pair_reliability(stream, np.random.default_rng(SEED))
    q = (1 - rel["rel1"]) / rel["rel1"]

    obs = pd.read_csv(OBSERVATIONS)
    obs = obs[obs["split"] == "train"].copy()
    obs["conus"] = obs["source"].isin(["usgs", "usace"])
    obs["bed"] = np.where(np.log2(obs["D50"]) < SAND_LOG2, "sand", "gravel")
    n_at = station.assign(k=coord_key(station)).groupby("k")["n"].sum()
    obs["n"] = coord_key(obs).map(n_at).where(obs["source"] == "usgs")
    n_matched = int(obs["n"].notna().sum())
    obs["n"] = obs["n"].fillna(1)

    rows = []
    for (conus, bed), g in obs.groupby(["conus", "bed"]):
        inv_n = float((1 / g["n"]).mean()) if conus else 1.0
        reliability = 1 / (1 + q[bed] * inv_n)
        rows.append({
            "region": "CONUS" if conus else "outside CONUS", "bed": bed,
            "assumption": "station n" if conus else "USGS single-sample reliability",
            "n_reaches": len(g), "mean_samples": float(g["n"].mean()) if conus else np.nan,
            "rel1": rel.loc[bed, "rel1"], "reliability": reliability, "r_max": np.sqrt(reliability),
        })
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "noise_ceiling.csv", index=False, float_format="%.4f")

    lines = [
        ("snapshot", SNAPSHOT.relative_to(ROOT).as_posix()),
        ("stream samples with valid D50", len(stream)),
        ("stations", len(station)),
        ("  station mean D50 vs s01 product, max |diff| (mm)", f"{max_diff:.2e}"),
        ("  station sample counts equal to s01", n_equal),
        ("stations with >= 2 samples", int((station["n"] >= 2).sum())),
        (f"one-sample reliability corr(A, B), mean of {DRAWS} draws (sand / gravel)",
         f"{rel.loc['sand', 'rel1']:.3f} / {rel.loc['gravel', 'rel1']:.3f}"),
        ("  stations per draw (sand / gravel)", f"{rel.loc['sand', 'stations']:.0f} / {rel.loc['gravel', 'stations']:.0f}"),
        ("  share of pairs where B is on the other side of 2 mm (sand / gravel)",
         f"{rel.loc['sand', 'crossing']:.3f} / {rel.loc['gravel', 'crossing']:.3f}"),
        ("training reaches", len(obs)),
        ("  USGS reaches matched to a station by coordinates", f"{n_matched} of {int((obs['source'] == 'usgs').sum())}"),
    ]
    lines += [(f"  {r.region} {r.bed}: n {r.n_reaches} ({r.assumption})",
               f"reliability {r.reliability:.2f}, r_max {r.r_max:.2f}") for r in table.itertuples()]
    lines.append(("product", (OUT / "noise_ceiling.csv").relative_to(ROOT).as_posix()))
    report_qc("noise_ceiling", "label-noise ceiling per region x bed type", lines)


if __name__ == "__main__":
    main()
