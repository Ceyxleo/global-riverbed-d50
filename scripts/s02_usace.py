"""Step 02 - USACE bed-sediment sieve data -> per-sample D50.

Reproduces the USACE part of notebook ``01_data_retrive_cv``.  Each input row is
one sample with 11 cumulative percent-finer sieve columns ("0.063 mm" ...
"63.5 mm").  We interpolate one D50 per sample (same log2 method as USGS) and
keep only samples whose distribution brackets 50%.

Product:  output/usace_sample_d50.csv
QC:       output/qc/s02.json + printed counts (samples, rejected by reason)

Run:  python scripts/s02_usace.py
"""

from __future__ import annotations

import re

import pandas as pd

from global_d50.d50 import D50Error, calculate_d50
from global_d50.util import INPUT, OUTPUT, report_qc

SOURCE = INPUT / "usace_bedsediment_data.csv"
PRODUCT = OUTPUT / "usace_sample_d50.csv"

_SIEVE_RE = re.compile(r"^\s*([0-9.]+)\s*mm\s*$")

# D50Error message -> short, readable rejection reason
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
}


def main() -> None:
    data = pd.read_csv(SOURCE, dtype={"sample_name": str})

    sieve_cols = {c: float(_SIEVE_RE.match(c).group(1)) for c in data.columns if _SIEVE_RE.match(c)}
    if not sieve_cols:
        raise ValueError("No sieve columns ('<diameter> mm') found in USACE input.")

    rows = []
    rejects: dict[str, int] = {}
    for _, sample in data.iterrows():
        percents = pd.to_numeric(
            pd.Series({d: sample[c] for c, d in sieve_cols.items()}), errors="coerce"
        ).dropna()
        try:
            result = calculate_d50(percents.index.to_numpy(), percents.to_numpy())
        except D50Error as error:
            key = str(error).rstrip(".").split(".")[0]
            reason = _REASONS.get(key, key)
            rejects[reason] = rejects.get(reason, 0) + 1
            continue
        rows.append(
            {
                "sample_name": sample["sample_name"],
                "reach": sample.get("Reach Designation"),
                "latitude": pd.to_numeric(sample.get("Latitude"), errors="coerce"),
                "longitude": pd.to_numeric(sample.get("Longitude"), errors="coerce"),
                "d50_mm": result.d50_mm,
                "n_points": result.n_sieve_points,
            }
        )

    samples = pd.DataFrame(rows)
    n_no_coords = int(samples[["latitude", "longitude"]].isna().any(axis=1).sum()) if len(samples) else 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples.to_csv(PRODUCT, index=False)

    lines: list[tuple[str, object]] = [
        ("input samples", len(data)),
        ("sieve columns detected", len(sieve_cols)),
        ("  rejected by D50 rules", sum(rejects.values())),
    ]
    lines += [(f"    - {reason}", count) for reason, count in sorted(rejects.items(), key=lambda kv: -kv[1])]
    lines += [
        ("USACE SAMPLES with valid D50 (product)", len(samples)),
        ("  of which missing coordinates", n_no_coords),
        ("product", PRODUCT.relative_to(OUTPUT.parent).as_posix()),
    ]
    report_qc("s02", "USACE sieve data -> sample D50", lines)


if __name__ == "__main__":
    main()
