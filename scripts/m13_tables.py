"""Model step 13 - every number the paper reports about the final model, in one table.

The scores by split and region (Table S5, Figs. 4 and 5), by grain-size class (Table 1, Fig. 7) and by
continent; the applicability levels and the error profiles (Sect. 4.4, Figs. 9 and 10); the SHAP ranking
and dependence (Fig. 3, Fig. S1); the leave-one-out and tree-number sensitivities (Figs. S2 and S3); the
network-wide distribution of the predicted D50 and of the implied critical shear stress (Fig. 6, Fig. S7);
and the size of the compilation (Fig. 1).  Each row is (figure, subset, metric, value); the figure tags
are those used while the paper was written.  No figure is drawn here.

Product: output/model/paper_numbers.csv
QC:      output/qc/m13.json
Run:  python scripts/m13_tables.py         (about 1 minute; needs work/river_points.parquet from m11)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from global_d50.evaluation import (
    CLASS_NAME, CONUS, OUTSIDE, REGION_NAME, TAU_PER_MM, full_scores, grain_class, held_out, split_frames,
)
from global_d50.modeling import (
    LOO_SENSITIVITY, MODEL_DIR, OBSERVATION_TABLE, PICKLE_DIR, PREDICTED_D50, SELECTED_FEATURES, SHAP_IMPORTANCE,
    TrainedModel,
)
from global_d50.network import rasterize, river_points
from global_d50.util import report_qc

NUMBERS = MODEL_DIR / "paper_numbers.csv"
MAIN_MODEL = PICKLE_DIR / "model_kge_200_200.pkl"
AOA_LEVELS = MODEL_DIR / "aoa_levels.csv"  # m12
ERROR_DESIGNS = MODEL_DIR / "error_profile_designs.csv"  # m12
ERROR_PROFILE = MODEL_DIR / "error_profile.csv"  # m10
TREESWEEP = MODEL_DIR / "treesweep.csv"  # analyses/side_runs.sh (optional; Fig. S3, keyed "figS2")
DEGREES = 0.1  # cell size of the global maps

numbers: list[dict] = []


def record(figure: str, subset: str, metric: str, value) -> None:
    numbers.append({"figure": figure, "subset": subset, "metric": metric, "value": value})


def compilation() -> list:
    """Fig. 1: size of the compilation and the share of sand-bed observations per region."""

    obs = pd.read_csv(OBSERVATION_TABLE)
    obs["region"] = np.where(obs["source"].isin(("usgs", "usace")), CONUS, OUTSIDE)
    sand = obs.groupby("region")["d50_mm"].apply(lambda s: float((s < 2).mean()))
    for region, value in sand.items():
        record("fig01", REGION_NAME[region], "sand share", value)
    record("fig01", "all", "observations", len(obs))
    record("fig01", "all", "countries", obs["country_group"].nunique())
    spread = obs.groupby("region")["d50_mm"].apply(lambda s: float(np.std(np.log2(s))))
    for region, value in spread.items():
        record("figS1", REGION_NAME[region], "SD log2 d50", value)
    record("fig02", "all", "candidates", json.loads(SELECTED_FEATURES.read_text())["n_candidates"])
    return [("observations", len(obs)),
            ("sand share", " / ".join(f"{REGION_NAME[k]} {100 * v:.0f}%" for k, v in sand.items()))]


def importance() -> list:
    """Fig. 3: mean |SHAP| per predictor."""

    imp = pd.read_csv(SHAP_IMPORTANCE).sort_values("shap_mean", ascending=False)
    for row in imp.itertuples():
        record("fig03", row.feature, "mean |SHAP|", row.shap_mean)
    return [("predictors", len(imp))]


def splits(ctx) -> list:
    """Table S5 / Fig. 4: every score on the training, testing and evaluation reaches, by region."""

    frames = ctx["splits"]
    for split_name, key in (("training", "train"), ("early stopping", "inner test"), ("testing", "held-out validation")):
        frame = frames[key]
        for subset, part in (("all", frame), *((REGION_NAME[r], frame[frame["region"] == r]) for r in (CONUS, OUTSIDE))):
            for metric, value in full_scores(part).items():
                record("fig04", f"{split_name} | {subset}", metric, value)
    s = full_scores(frames["held-out validation"])
    return [("evaluation", f"n {s['n']}, KGE {s['KGE']:.3f}, r {s['r']:.3f}, R2 {s['R2']:.3f}, x{s['factor']:.2f}")]


def continents(ctx) -> list:
    """Fig. 5: evaluation scores by continent and the median residual by region."""

    frame = ctx["held_out"].copy()
    frame["continent"] = frame["continent"].replace({"other": "Other", "N. America": "Canada",
                                                     "S. America": "South America"})
    rows = []
    for name, part in frame.groupby("continent"):
        if len(part) >= 3:
            region = CONUS if name == "CONUS" else OUTSIDE
            rows.append({"continent": name, "region": region, **full_scores(part)})
    table = pd.DataFrame(rows).sort_values("n", ascending=False)
    for row in table.itertuples():
        for metric in ("n", "KGE", "r", "MASE", "factor", "bias"):
            record("fig05", row.continent, metric, getattr(row, metric))
    for region in (CONUS, OUTSIDE):
        part = frame[frame["region"] == region].sort_values("HYRIV_ID")
        record("fig05", REGION_NAME[region], "median |residual| log2", float(np.median(np.abs(part["residual"]))))
    return [(f"  {r.continent}", f"n {r.n}, r {r.r:.3f}, KGE {r.KGE:.3f}, x{r.factor:.2f}") for r in table.itertuples()]


def grain_classes(ctx) -> list:
    """Table 1 / Fig. 7: evaluation scores within the sand, gravel and cobble classes, by region."""

    frame = ctx["held_out"].copy()
    frame["cls"] = grain_class(frame["mm"])
    groups = ["All"] + [n.split(" (")[0] for n in CLASS_NAME]
    lines = []
    for region in (CONUS, OUTSIDE):
        part = frame[frame["region"] == region]
        stats = [full_scores(part)] + [full_scores(part[part["cls"] == k]) for k in range(3)]
        for name, s in zip(groups, stats):
            for metric in ("n", "KGE", "r", "MASE", "factor", "bias", "sd_obs"):
                record("fig09", f"{REGION_NAME[region]} | {name}", metric, s[metric])
            lines.append((f"  {REGION_NAME[region]} {name}", f"n {s['n']}, r {s['r']:.3f}, SD {s['sd_obs']:.2f}"))
    for k, name in enumerate(groups[1:]):
        s = full_scores(frame[frame["cls"] == k])
        for metric in ("n", "KGE", "r", "MASE", "factor", "bias", "sd_obs"):
            record("fig09", f"all | {name}", metric, s[metric])
    return lines


def network() -> list:
    """Fig. 6 and Fig. S7: the predicted D50 over all reaches and the critical shear stress per 0.1 degree cell."""

    net = pq.read_table(PREDICTED_D50, columns=["d50_mm"]).to_pandas()["d50_mm"]
    record("fig06", "network", "median d50 mm", float(net.median()))
    for q in (5, 25, 75, 95):
        record("fig06", "network", f"p{q} d50 mm", float(np.percentile(net, q)))
    record("fig06", "network", "min d50 mm", float(net.min()))
    record("fig06", "network", "max d50 mm", float(net.max()))

    pts = river_points()
    reach = pq.read_table(PREDICTED_D50, columns=["HYRIV_ID", "d50_mm"]).to_pandas().set_index("HYRIV_ID")["d50_mm"]
    cells = rasterize(pts, reach.reindex(pts["HYRIV_ID"]).to_numpy(dtype="float64"), DEGREES)
    cells = cells[np.isfinite(cells)] * TAU_PER_MM
    for q in (5, 50, 95):
        record("figS6", "cells", f"p{q} tau N m-2", float(np.percentile(cells, q)))
    return [("median D50 (mm)", f"{net.median():.3f}")]


def applicability() -> list:
    """Fig. 9 and Fig. 10: the three levels and the error per DI band (m10, m12)."""

    levels = pd.read_csv(AOA_LEVELS).set_index("level")
    shares = {k: float(levels.loc[k, "network_share"]) for k in (1, 2, 3)}
    exclusive = {1: shares[1], 2: shares[2] - shares[1], 3: shares[3] - shares[2], 0: 1 - shares[3]}
    for r in levels.reset_index().itertuples():
        for metric in ("threshold", "network_share", "network_reaches", "reaches_inside", "KGE_inside",
                       "r_inside", "error_factor_inside"):
            record("aoa", f"level {r.level} | {r.design}", metric, getattr(r, metric))
    for k, v in exclusive.items():
        record("aoa", f"level {k}", "network share, this level only", v)

    profile = pd.read_csv(ERROR_PROFILE)
    designs = pd.read_csv(ERROR_DESIGNS)
    for design in ("random", "knndm"):
        part = designs[designs["design"] == design].set_index("di_band").loc[profile["di_band"]]
        for row in part.reset_index().itertuples():
            record("fig10_designs", f"{design} | {row.di_band}", "error factor", row.error_factor)
            record("fig10_designs", f"{design} | {row.di_band}", "n", row.n)
    for row in profile.itertuples():
        record("fig08", row.di_band, "cv factor", row.cv_error_factor)
        record("fig08", row.di_band, "testing factor", row.heldout_error_factor)
        record("fig08", row.di_band, "n cv", row.n_cv)
        record("fig08", row.di_band, "network pct", row.network_pct)
    return [(f"level {k}", f"{100 * v:.1f}% of the network") for k, v in exclusive.items()]


def sensitivities() -> list:
    """Fig. S1 (SHAP dependence), Fig. S2 (leave one out) and Fig. S3 (maximum number of trees, if run)."""

    features = pd.read_csv(SHAP_IMPORTANCE).nlargest(5, "shap_mean")["feature"].tolist()
    dependence = pd.read_csv(MODEL_DIR / "shap_dependence.csv").set_index("feature")
    values = pd.read_parquet(MODEL_DIR / "shap_values_fit.parquet")
    assert values["region"].isin((CONUS, OUTSIDE)).all()
    for feature in features:
        x = values[f"{feature}_raw"].to_numpy(dtype=float)
        if feature == "slp_dg_uav":
            x = x / 10  # RiverATLAS stores degrees times ten
        y = values[f"{feature}_shap"].to_numpy(dtype=float)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        bins = pd.qcut(x, 20, duplicates="drop")
        median = pd.DataFrame({"x": x, "shap": y}).groupby(bins, observed=True).agg(
            x=("x", "median"), shap=("shap", "median"), n=("shap", "size"))
        assert len(median) == 20
        rho = dependence.loc[feature]
        for subset, value in (("all", rho.spearman_rho), (REGION_NAME[CONUS], rho.rho_conus),
                              (REGION_NAME[OUTSIDE], rho.rho_outside)):
            record("figS3", f"{feature} | {subset}", "Spearman rho", value)
        for j, row in enumerate(median.itertuples(), start=1):
            subset = f"{feature} | quantile bin {j:02d}"
            record("figS3", subset, "median predictor", row.x)
            record("figS3", subset, "median SHAP", row.shap)
            record("figS3", subset, "reaches", row.n)
    for subset, mask in (("all", np.ones(len(values), dtype=bool)),
                         (REGION_NAME[CONUS], values.region == CONUS),
                         (REGION_NAME[OUTSIDE], values.region == OUTSIDE)):
        record("figS3", subset, "fit reaches", int(np.sum(mask)))

    table = pd.read_csv(LOO_SENSITIVITY)
    table = table[table["removed"] != "(none - all predictors)"].sort_values("kge_test_change")
    for row in table.itertuples():
        record("figS4", row.removed, "kge change", row.kge_test_change)

    lines = [("largest leave-one-out drop", f"{table.iloc[0]['removed']} {table.iloc[0]['kge_test_change']:+.3f}")]
    if TREESWEEP.is_file():
        sweep = pd.read_csv(TREESWEEP).sort_values("n_tree")
        for row in sweep.itertuples():
            record("figS2", f"budget {row.n_tree}", "kge testing", row.kge_val)
            record("figS2", f"budget {row.n_tree}", "trees used", row.trees_used)
            record("figS2", f"budget {row.n_tree}", "ci width", row.kge_val_hi - row.kge_val_lo)
        lines.append(("maximum-number-of-trees sweep", f"{len(sweep)} models"))
    else:
        lines.append(("maximum-number-of-trees sweep", "not run (analyses/tree_sweep.sh)"))
    return lines


def main() -> None:
    model = TrainedModel.load(MAIN_MODEL)
    ctx = {"held_out": held_out(model), "splits": split_frames(model)}
    lines: list = [("model", f"{MAIN_MODEL.name}, {len(model.features)} predictors, {model.best_iteration + 1} trees")]
    for name, step in (("compilation", lambda: compilation()), ("importance", lambda: importance()),
                       ("splits", lambda: splits(ctx)), ("continents", lambda: continents(ctx)),
                       ("grain classes", lambda: grain_classes(ctx)), ("network", lambda: network()),
                       ("applicability", lambda: applicability()), ("sensitivities", lambda: sensitivities())):
        print(f"--- {name}", flush=True)
        lines.append((f"[{name}]", ""))
        lines += step()
    table = pd.DataFrame(numbers)
    table.to_csv(NUMBERS, index=False)
    lines.append(("product", f"output/model/paper_numbers.csv ({len(table)} rows)"))
    report_qc("m13", "numbers reported in the paper", lines)


if __name__ == "__main__":
    main()
