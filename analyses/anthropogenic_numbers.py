"""Sect. 4.3 and Fig. 8: the final model against a model whose candidates include the anthropogenic attributes.

The comparison model is the full chain m04 --include-anthropogenic -> m05 -> m09 -> m10 in its own data root
(analyses/anthropogenic_comparison.sh).  This compares the two on the 961 evaluation reaches (paired
bootstrap of the KGE and r differences), counts the reaches whose prediction changes by more than a factor
of two, and measures the steps in the predicted D50 across two straight administrative borders (median over
the river-line vertices within 0.5 degree west and east of 141 E and 141 W).

Product: <main root>/output/analyses/anthropogenic_numbers.csv  (figure, subset, metric, value; the tags
         "anthro" and "fig10" used while the paper was written)
Run:  ANTHRO_DATA=<comparison root> python analyses/anthropogenic_numbers.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from global_d50.evaluation import CONUS, OUTSIDE, held_out, paired_bootstrap, scores
from global_d50.modeling import PICKLE_DIR, PREDICTED_D50, TEST_SET, TrainedModel, load_design, log2_target
from global_d50.network import river_points
from global_d50.util import OUTPUT, report_qc

ANTHRO = Path(os.environ["ANTHRO_DATA"]).expanduser().resolve()
ANTHRO_MODEL = ANTHRO / "model" / "model_kge_200_200.pkl"
ANTHRO_PRED = ANTHRO / "output" / "predicted_D50_global.parquet"
ANTHRO_AOA = ANTHRO / "output" / "applicability.parquet"
BORDERS = {  # straight-line administrative borders
    "South Australia | Victoria–New South Wales, 141° E": dict(lon=(138.0, 144.0), lat=(-38.0, -29.0), border=141.0),
    "Alaska | Yukon, 141° W": dict(lon=(-144.0, -138.0), lat=(61.0, 69.0), border=-141.0),
}
numbers: list[dict] = []


def record(figure: str, subset: str, metric: str, value) -> None:
    numbers.append({"figure": figure, "subset": subset, "metric": metric, "value": value})


def reach_values(path: Path, column: str, pts: pd.DataFrame) -> np.ndarray:
    """A per-reach column of ``path`` aligned to the river-line vertices."""

    table = pq.read_table(path, columns=["HYRIV_ID", column]).to_pandas().set_index("HYRIV_ID")[column]
    return table.reindex(pts["HYRIV_ID"]).to_numpy(dtype="float64")


def border_profile(values: np.ndarray, spec: dict, pts: pd.DataFrame) -> pd.Series:
    lon0, lon1 = spec["lon"]
    lat0, lat1 = spec["lat"]
    keep = ((pts["lon"] >= lon0) & (pts["lon"] < lon1) & (pts["lat"] >= lat0) & (pts["lat"] < lat1)).to_numpy()
    bins = np.floor(pts.loc[keep, "lon"].to_numpy() / 0.1) * 0.1 + 0.05
    return pd.Series(values[keep]).groupby(np.round(bins, 2)).median()


def evaluation(model: TrainedModel) -> list:
    other = TrainedModel.load(ANTHRO_MODEL)
    val = load_design(TEST_SET).dropna(subset=["D50"]).reset_index(drop=True)
    obs = log2_target(val).to_numpy()
    a, b = other.predict(val), model.predict(val)
    region = held_out(model).set_index("HYRIV_ID").loc[val["HYRIV_ID"], "region"].to_numpy()
    lines = []
    for subset, mask in (("all", np.ones(len(val), bool)), ("CONUS", region == CONUS),
                         ("Global (outside CONUS)", region == OUTSIDE)):
        sa, sb = scores(obs[mask], a[mask]), scores(obs[mask], b[mask])
        diff = paired_bootstrap(obs[mask], a[mask], b[mask])
        for metric in ("KGE", "r", "R2", "MASE", "factor"):
            record("anthro", subset, f"with {metric}", sa[metric])
            record("anthro", subset, f"without {metric}", sb[metric])
        for metric in ("KGE", "r"):
            mean, lo, hi = diff[metric]
            record("anthro", subset, f"delta {metric}", mean)
            record("anthro", subset, f"delta {metric} lo", lo)
            record("anthro", subset, f"delta {metric} hi", hi)
        lines.append((subset, f"KGE {sa['KGE']:.3f} -> {sb['KGE']:.3f} (d {diff['KGE'][0]:+.3f} "
                              f"[{diff['KGE'][1]:+.3f}, {diff['KGE'][2]:+.3f}]), r {sa['r']:.3f} -> {sb['r']:.3f}"))
    with_aoa = pq.read_table(ANTHRO_AOA, columns=["inside_aoa"]).to_pandas()["inside_aoa"].mean()
    record("anthro", "network", "AOA share with", float(with_aoa))
    return lines


def borders() -> list:
    pts = river_points()
    with_mm = reach_values(ANTHRO_PRED, "d50_mm", pts)
    without_mm = reach_values(PREDICTED_D50, "d50_mm", pts)
    lines = []
    for name, spec in sorted(BORDERS.items(), key=lambda item: item[1]["border"]):
        steps = {}
        for label, values in (("with", with_mm), ("without", without_mm)):
            prof = border_profile(values, spec, pts)
            west = prof[(prof.index > spec["border"] - 0.5) & (prof.index < spec["border"])].median()
            east = prof[(prof.index > spec["border"]) & (prof.index < spec["border"] + 0.5)].median()
            steps[label] = (west, east)
            record("fig10", name, f"{label}: median d50 mm within 0.5 deg west", west)
            record("fig10", name, f"{label}: median d50 mm within 0.5 deg east", east)
        lines.append((name, ", ".join(f"{m} {w:.2f}|{e:.2f} mm" for m, (w, e) in steps.items())))

    reach = pq.read_table(PREDICTED_D50, columns=["HYRIV_ID", "log2_D50"]).to_pandas().merge(
        pq.read_table(ANTHRO_PRED, columns=["HYRIV_ID", "log2_D50"]).to_pandas(), on="HYRIV_ID",
        suffixes=("_without", "_with"), validate="one_to_one")
    aoa = pq.read_table(ANTHRO_AOA, columns=["HYRIV_ID", "inside_aoa"]).to_pandas()
    reach = reach.merge(aoa, on="HYRIV_ID", validate="one_to_one")
    change = np.abs(reach["log2_D50_without"] - reach["log2_D50_with"]) > 1
    record("fig10", "network", "share changed by more than x2", float(change.mean()))
    record("fig10", "inside AOA of the model with", "share changed by more than x2", float(change[reach["inside_aoa"]].mean()))
    record("fig10", "network", "median d50 mm with", float(2 ** reach["log2_D50_with"].median() / 1000))
    record("fig10", "network", "median d50 mm without", float(2 ** reach["log2_D50_without"].median() / 1000))
    lines.append(("changed by more than x2", f"{100 * change.mean():.1f}% of the reaches"))
    return lines


def main() -> None:
    model = TrainedModel.load(PICKLE_DIR / "model_kge_200_200.pkl")
    lines = [("comparison root", str(ANTHRO))] + evaluation(model) + borders()
    out = OUTPUT / "analyses"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(numbers).to_csv(out / "anthropogenic_numbers.csv", index=False)
    lines.append(("product", f"output/analyses/anthropogenic_numbers.csv ({len(numbers)} rows)"))
    report_qc("anthropogenic", "final model vs the model with anthropogenic candidates", lines)


if __name__ == "__main__":
    main()
