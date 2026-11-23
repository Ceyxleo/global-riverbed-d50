"""Build the data record (Zenodo) from a finished run_all.sh: observations, sample sites, sources, predictions, model.

Reads the data root and the files in zenodo/ of this repository (README, data dictionary, licence, and
table_s1_sources.csv, the published sources of Table S1), and writes one folder whose files are uploaded as
they are:

  README.md, data_dictionary.csv, LICENSE.txt      what is where, every column, CC BY 4.0
  D50_observations.csv                 3,202 observations, one per HydroRIVERS reach, with split and source
  D50_sample_sites_CONUS.csv           3,346 U.S. sample sites (USGS stations, USACE samples) before matching,
                                       with the NHDPlus flowline and HydroRIVERS reach they were matched to
  D50_sample_sites_outside_CONUS.csv   1,257 sample sites from the published sources, before matching
  D50_sources.csv                      the published sources with their counts and references (Table S1)
  D50_predictions.parquet              D50, dissimilarity index and applicability level of all 8,477,883 reaches
  model.zip                            the final model in XGBoost's JSON format, model card and tables
  reproduction_inputs.zip              the inputs of run_all.sh except the HydroSHEDS products, the design
                                       matrices and the cross-validation folds

Every file is checked after it is written: row counts, source names against Table S1, the JSON model against
the stored prediction of every reach, every column in the data dictionary.

Run:  python scripts/export_zenodo.py --out /path/to/zenodo_v1.0        (about 10 minutes)
"""

from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

from global_d50.evaluation import split_frames
from global_d50.modeling import (
    ATTRIBUTES_INFO, DESIGN_JSON, MODEL_DIR, OBSERVATION_TABLE, PICKLE_DIR, PREDICT_SET, PREDICTED_D50, TEST_SET,
    TRAIN_SET, TrainedModel,
)
from global_d50.util import INPUT, OUTPUT, REPO, ROOT, WORK, report_qc

MAIN_MODEL = PICKLE_DIR / "model_kge_200_200.pkl"
DOCS = REPO / "zenodo"
SNAPSHOT = OUTPUT / "usgs" / "2026-07-28"
COUNTRY = {"Netherland": "Netherlands", "Phillipines": "Philippines", "Scotland": "United Kingdom (Scotland)",
           "usgs": "United States", "usace": "United States"}
SPLIT_NAME = {"train": "training", "inner test": "testing", "held-out validation": "evaluation"}
FIG04_SPLIT = {"training": "training", "early stopping": "testing", "testing": "evaluation"}
DOI = re.compile(r"https?://doi\.org/(\S+?)[.,]?(?:\s|$)")
INPUTS = ("input/attributes_info_all.csv", "input/usace_bedsediment_data.csv", "input/global_d50_before_merged.csv",
          "input/global_d50_after_merged.csv", "work/comid_cache.csv", "work/nhd_flowlines.parquet")
CV_FILES = ("folds.parquet", "knndm_candidates.csv", "oof_E0.parquet", "scores_E0.csv", "selection_E0.csv")
MODEL_TABLES = ("aoa_levels.csv", "error_profile.csv", "error_profile_designs.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="folder to write (must not exist yet)")
    parser.add_argument("--docs", type=Path, default=DOCS, help="README.md, data_dictionary.csv, LICENSE.txt")
    parser.add_argument("--sources", type=Path, default=DOCS / "table_s1_sources.csv")
    return parser.parse_args()


def clean(name: str) -> str:
    """Source names in the inputs carry stray spaces and HTML entities; compare them normalised."""

    return re.sub(r"\s+", " ", str(name).replace("\xa0", " ").replace("&amp;", "&")).strip()


def source_map(sources: pd.DataFrame) -> dict[str, str]:
    """Name in the inputs -> name in Table S1 (one Table S1 row can merge several names)."""

    return {clean(raw): row.source for row in sources.itertuples() for raw in row.raw_sources.split(" | ")}


def country(name: str) -> str:
    return "; ".join(COUNTRY.get(part.strip(), part.strip()) for part in str(name).split(";"))


def table_s1_name(mapping: dict[str, str]):
    def name(raw: str) -> str:
        return mapping.get(clean(raw), "UNMAPPED")
    return name


# --- observations, sample sites, sources ------------------------------------------------------------
def observations(model: TrainedModel, mapping: dict[str, str]) -> pd.DataFrame:
    obs = pd.read_csv(OBSERVATION_TABLE).drop(columns="split")  # train/test only; three splits below
    split = pd.concat([f[["HYRIV_ID"]].assign(split=SPLIT_NAME[name]) for name, f in split_frames(model).items()])
    obs = obs.merge(split, on="HYRIV_ID", how="left", validate="one_to_one")
    conus = obs["source"].isin(("usgs", "usace"))
    out = pd.DataFrame({
        "HYRIV_ID": obs["HYRIV_ID"],
        "latitude": obs["latitude"].round(6),
        "longitude": obs["longitude"].round(6),
        "d50_mm": obs["d50_mm"],
        "region": np.where(conus, "CONUS", "outside CONUS"),
        "country": obs["country"].map(country),
        "source": np.select([obs["source"] == "usgs", obs["source"] == "usace"], ["USGS", "USACE"],
                            obs["source"].map(table_s1_name(mapping))),
        "split": obs["split"],
    })
    assert (out["source"] != "UNMAPPED").all(), obs.loc[out["source"] == "UNMAPPED", "source"].unique()
    assert out["split"].notna().all()
    return out.sort_values("HYRIV_ID").reset_index(drop=True)


def sites_conus() -> pd.DataFrame:
    """Every U.S. sample site with a valid D50, and the step of the matching (s03-s05) where it stopped."""

    usgs = pd.read_csv(OUTPUT / "usgs_station_d50.csv", dtype={"site_no": str})
    usace = pd.read_csv(OUTPUT / "usace_sample_d50.csv")
    sites = pd.concat([
        pd.DataFrame({"site_id": "USGS:" + usgs["site_no"], "source": "USGS", "name": usgs["station_name"],
                      "latitude": usgs["latitude"], "longitude": usgs["longitude"], "d50_mm": usgs["d50_mm"],
                      "n_samples": usgs["n_samples"]}),
        pd.DataFrame({"site_id": "USACE:" + usace["sample_name"], "source": "USACE", "name": usace["reach"],
                      "latitude": usace["latitude"], "longitude": usace["longitude"], "d50_mm": usace["d50_mm"],
                      "n_samples": 1}),
    ], ignore_index=True)
    cache = pd.read_csv(WORK / "comid_cache.csv").rename(columns={"point_id": "site_id"})
    sites = sites.merge(cache, on="site_id", how="left", validate="one_to_one")
    kept = pd.read_csv(OUTPUT / "d50_usa_comid.csv")[["comid", "label"]]  # one value per flowline (s03)
    flowlines = pd.read_parquet(OUTPUT / "d50_usa_nhd.parquet", columns=["comid", "totdasqkm"])  # s04
    reaches = pd.read_csv(OUTPUT / "D50_USA_HydroATLAS.csv")[["HYRIV_ID", "COMID"]]  # s05
    sites = (sites.merge(kept, on="comid", how="left", validate="many_to_one")
                  .merge(flowlines, on="comid", how="left", validate="many_to_one")
                  .merge(reaches.rename(columns={"COMID": "comid"}), on="comid", how="left", validate="many_to_one"))
    status = np.select(
        [sites["status"] != "matched",
         sites["label"].str.upper() != sites["source"],
         sites["totdasqkm"].isna(),
         sites["totdasqkm"] < 10,
         sites["HYRIV_ID"].isna()],
        ["no NHDPlus flowline at the site",
         "a USGS value was kept for its flowline",
         "flowline missing from the NHDPlus fabric",
         "flowline drainage area below 10 km2",
         "flowline not matched to a HydroRIVERS reach"],
        "matched")
    out = sites.assign(NHDPlus_COMID=sites["comid"].astype("Int64"),
                       HYRIV_ID=sites["HYRIV_ID"].where(status == "matched").astype("Int64"), matching=status)
    return out[["site_id", "source", "name", "latitude", "longitude", "d50_mm", "n_samples", "NHDPlus_COMID",
                "HYRIV_ID", "matching"]]


def sites_outside(mapping: dict[str, str]) -> pd.DataFrame:
    before = pd.read_csv(INPUT / "global_d50_before_merged.csv")
    return pd.DataFrame({
        "site_id": [f"G{i:04d}" for i in range(1, len(before) + 1)],
        "river": before["river"], "reach": before["reach"], "country": before["country"].map(country),
        "latitude": before["latitude"], "longitude": before["longitude"], "d50_mm": before["d50_mm"],
        "source": before["source"].map(table_s1_name(mapping)),
    })


def source_table(sources: pd.DataFrame) -> pd.DataFrame:
    def dois(refs: str) -> str:
        return "; ".join(m.group(1) for ref in refs.split(" || ") for m in [DOI.search(ref)] if m)

    return pd.DataFrame({
        "country": sources["country"], "source": sources["source"], "samples": sources["samples"],
        "sample_sites": sources["sample_sites"], "observations": sources["observations"],
        "references": sources["references"].str.replace(" || ", "\n", regex=False),
        "doi": sources["references"].map(dois), "names_in_inputs": sources["raw_sources"],
    })


# --- predictions and model ------------------------------------------------------------------------
def predictions() -> pd.DataFrame:
    pred = pq.read_table(PREDICTED_D50, columns=["HYRIV_ID", "d50_mm", "log2_D50"]).to_pandas()
    di = pq.read_table(OUTPUT / "applicability.parquet", columns=["HYRIV_ID", "DI"]).to_pandas()
    level = pq.read_table(OUTPUT / "aoa_levels.parquet").to_pandas()
    out = pred.merge(di, on="HYRIV_ID", validate="one_to_one").merge(level, on="HYRIV_ID", validate="one_to_one")
    return out.rename(columns={"log2_D50": "log2_d50_um"})[["HYRIV_ID", "d50_mm", "log2_d50_um", "DI", "aoa_level"]]


def performance() -> pd.DataFrame:
    numbers = pd.read_csv(MODEL_DIR / "paper_numbers.csv")
    perf = numbers[numbers["figure"] == "fig04"].copy()
    parts = perf["subset"].str.split(" | ", n=1, expand=True, regex=False)
    perf["split"] = parts[0].map(FIG04_SPLIT)
    perf["region"] = parts[1].replace("Global (outside CONUS)", "outside CONUS")
    perf = perf.pivot_table(index=["split", "region"], columns="metric", values="value", aggfunc="first").reset_index()
    perf["n"] = perf["n"].astype(int)
    perf["order"] = perf["split"].map({"training": 0, "testing": 3, "evaluation": 6}) + perf["region"].map(
        {"all": 0, "CONUS": 1, "outside CONUS": 2})
    perf = perf.sort_values("order")
    return perf[["split", "region", "n", "KGE", "r", "R2", "MASE", "factor", "bias", "sd_obs"]]


def model_files(model: TrainedModel, folder: Path, preds: pd.DataFrame) -> list:
    folder.mkdir()
    trees = model.best_iteration + 1
    features = list(model.features)
    model.booster[:trees].save_model(folder / "final_model.json")  # only the trees the model uses

    # a plain predict() with the JSON model must give the stored prediction of every reach
    booster = xgb.Booster()
    booster.load_model(folder / "final_model.json")
    stored = preds.set_index("HYRIV_ID")["log2_d50_um"]
    worst = 0.0
    for batch in pq.ParquetFile(PREDICT_SET).iter_batches(columns=["HYRIV_ID", *features], batch_size=1_000_000):
        frame = batch.to_pandas()
        got = booster.predict(xgb.DMatrix(frame[features], missing=np.nan))
        worst = max(worst, float(np.abs(got - stored.loc[frame["HYRIV_ID"]].to_numpy()).max()))
    assert worst < 1e-6, worst

    info = pd.read_csv(ATTRIBUTES_INFO).rename(columns=str.strip).set_index("atlas_name")
    dep = pd.read_csv(MODEL_DIR / "shap_dependence.csv").set_index("feature")
    predictors = pd.DataFrame({
        "predictor": features, "column_in_model": range(1, len(features) + 1),
        "description": info["Description"].reindex(features).to_numpy(),
        "spatial_extent": info["spatial extent"].reindex(features).to_numpy(),
        "units": info["units"].reindex(features).str.replace("a.s.I.", "a.s.l.", regex=False).to_numpy(),
        "shap_rank": dep["rank"].reindex(features).astype(int).to_numpy(),
        "mean_abs_shap_log2": dep["shap_mean"].reindex(features).to_numpy(),
        "spearman_rho_value_shap": dep["spearman_rho"].reindex(features).to_numpy(),
    }).sort_values("shap_rank")
    predictors.to_csv(folder / "selected_predictors.csv", index=False)
    params = pd.DataFrame({"parameter": list(model.best_params), "value": list(model.best_params.values())})
    extra = pd.DataFrame({"parameter": ["maximum number of trees", "early-stopping rounds", "trees kept"],
                          "value": [model.n_tree, 50, trees]})
    pd.concat([params, extra]).to_csv(folder / "hyperparameters.csv", index=False)
    transform = pd.read_csv(MODEL_DIR / "transform_params.csv").set_index("feature").reindex(features)
    transform[["lambda", "mean", "std"]].reset_index().to_csv(folder / "transform_params.csv", index=False)
    perf = performance()
    perf.to_csv(folder / "performance.csv", index=False)
    for name in MODEL_TABLES:
        shutil.copy(MODEL_DIR / name, folder / name)
    shutil.copy(MAIN_MODEL, folder / MAIN_MODEL.name)
    write_card(model, folder, features, trees, pd.read_csv(MODEL_DIR / "aoa_levels.csv"), perf)
    return [("JSON model vs stored predictions, max |difference| (log2)", f"{worst:.1e}"),
            ("model.zip", ", ".join(sorted(p.name for p in folder.iterdir())))]


def write_card(model: TrainedModel, folder: Path, features, trees: int, levels: pd.DataFrame,
               perf: pd.DataFrame) -> None:
    ev = perf[perf["split"] == "evaluation"].set_index("region")
    design = {"random": "random 5-fold", "block5": "5-degree block", "knndm": "kNNDM"}
    thresholds = "; ".join(f"level {r.level}: DI <= {r.threshold:.4f} ({design[r.design]} cross-validation, "
                           f"KGE {r.KGE_inside:.2f} on the observations inside)" for r in levels.itertuples())
    text = f"""# Model card: global riverbed D50, final model

- **Model**: gradient-boosted regression trees, XGBoost 3.3.0.  `final_model.json` is XGBoost's native JSON
  format and holds the {trees} trees the model uses; `{MAIN_MODEL.name}` is the same model as the code pickles
  it (with its training rows), for the scripts of the code repository.
- **Target**: log2 of D50 in micrometres.  D50 in mm = 2 ** prediction / 1000.
- **Predictors** ({len(features)}, in the column order the model expects): {", ".join(features)}.
  Descriptions, units and SHAP importance: `selected_predictors.csv`.
- **Predictor values**: RiverATLAS v1.0 attributes (Linke et al., 2019); -999 set to missing; each column
  Yeo-Johnson transformed and standardised, with lambda, mean and standard deviation fitted on all
  8,477,883 reaches (`transform_params.csv`).
- **Training**: 2,241 observations, of which 1,568 fit the trees and 673 decide when to stop adding trees
  (early stopping after 50 rounds without improvement, at most {model.n_tree} trees).  Hyperparameters were
  tuned with Optuna ({model.trials} trials, 5-fold cross-validation, KGE) on the 1,568: `hyperparameters.csv`.
- **Evaluation**: 961 observations never used for fitting, early stopping, tuning or predictor selection.
  KGE {ev.loc['all', 'KGE']:.3f}, r {ev.loc['all', 'r']:.3f}, R2 {ev.loc['all', 'R2']:.3f}; KGE
  {ev.loc['CONUS', 'KGE']:.3f} within CONUS and {ev.loc['outside CONUS', 'KGE']:.3f} outside it.  Every split
  and region: `performance.csv` (KGE, r, R2 and MASE of log2 D50; factor = 2 ** median |error|, the typical
  multiplicative error; bias = 2 ** median (predicted - observed)).
- **Where the accuracy holds**: the dissimilarity index (DI) of each reach to the 2,241 training and testing
  observations and the applicability level in `D50_predictions.parquet`.  {thresholds}; level 0 lies outside all three.
  `aoa_levels.csv` gives the shares of the network; `error_profile.csv` and `error_profile_designs.csv` the
  cross-validated error against DI.

## Predict

```python
import numpy as np, pandas as pd, xgboost as xgb

booster = xgb.Booster()
booster.load_model("final_model.json")
features = pd.read_csv("selected_predictors.csv").sort_values("column_in_model")["predictor"].tolist()
X = pd.read_parquet("design_matrices/network_predictors.parquet")   # from reproduction_inputs.zip
d50_mm = 2 ** booster.predict(xgb.DMatrix(X[features], missing=np.nan)) / 1000
```

For new reaches, take the RiverATLAS v1.0 attributes, set -999 to missing and apply
`transform_params.csv`: x' = (yeo_johnson(x, lambda) - mean) / std.

## Intended use

Telling sand-bed from gravel-bed reaches and first-order D50 estimates where no observations exist, read with
the applicability level.  Not a substitute for measurements in site-specific design.
"""
    (folder / "model_card.md").write_text(text, encoding="utf-8")


# --- archives ----------------------------------------------------------------------------------
def zip_folder(folder: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(folder).as_posix())


def reproduction_inputs(stage: Path, model: TrainedModel) -> list:
    """The inputs of run_all.sh in the data-root layout, the design matrices and the m11 folds."""

    for rel in INPUTS:
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, stage / rel)
    shutil.copytree(SNAPSHOT, stage / "output" / "usgs" / SNAPSHOT.name)
    design = stage / "design_matrices"
    design.mkdir()
    for path in (OBSERVATION_TABLE, TRAIN_SET, TEST_SET, DESIGN_JSON, MODEL_DIR / "transform_params.csv"):
        shutil.copy(path, design / path.name)
    pq.write_table(pq.read_table(PREDICT_SET, columns=["HYRIV_ID", *model.features]),
                   design / "network_predictors.parquet", compression="zstd")
    (stage / "cv").mkdir()
    for name in CV_FILES:
        shutil.copy(OUTPUT / "cv" / name, stage / "cv" / name)
    return [("reproduction_inputs.zip", f"{sum(1 for p in stage.rglob('*') if p.is_file())} files")]


def check_dictionary(out: Path) -> None:
    dictionary = pd.read_csv(out / "data_dictionary.csv")
    for name in ("D50_observations.csv", "D50_sample_sites_CONUS.csv", "D50_sample_sites_outside_CONUS.csv",
                 "D50_sources.csv", "D50_predictions.parquet"):
        path = out / name
        columns = pq.read_schema(path).names if path.suffix == ".parquet" else pd.read_csv(path, nrows=0).columns
        listed = dictionary.loc[dictionary["file"] == name, "column"]
        assert set(columns) == set(listed), (name, set(columns) ^ set(listed))
    with zipfile.ZipFile(out / "model.zip") as z:
        for name in z.namelist():
            if name.endswith(".csv"):
                columns = pd.read_csv(z.open(name), nrows=0).columns
                listed = dictionary.loc[dictionary["file"] == f"model.zip/{name}", "column"]
                assert set(columns) == set(listed), (name, set(columns) ^ set(listed))


def main() -> None:
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    sources = pd.read_csv(args.sources)
    mapping = source_map(sources)
    model = TrainedModel.load(MAIN_MODEL)
    lines: list = [("data root", ROOT), ("model", f"{MAIN_MODEL.name}: {len(model.features)} predictors, "
                                                 f"{model.best_iteration + 1} trees")]

    obs = observations(model, mapping)
    conus, outside, table = sites_conus(), sites_outside(mapping), source_table(sources)
    assert len(obs) == 3202 and (obs["region"] == "CONUS").sum() == 2206
    assert obs["split"].value_counts().to_dict() == {"training": 1568, "evaluation": 961, "testing": 673}
    assert len(conus) == 3346
    assert set(conus["HYRIV_ID"].dropna()) == set(obs.loc[obs["region"] == "CONUS", "HYRIV_ID"])
    assert len(outside) == 1257 and (outside["source"] != "UNMAPPED").all()
    assert table[["samples", "sample_sites", "observations"]].sum().tolist() == [1929, 1257, 996]
    listed = table.set_index("source")
    per_source = obs[obs["region"] == "outside CONUS"].groupby("source").size()
    assert per_source.reindex(listed.index, fill_value=0).tolist() == listed["observations"].tolist()
    per_source = outside.groupby("source").size()
    assert per_source.reindex(listed.index, fill_value=0).tolist() == listed["sample_sites"].tolist()
    obs.to_csv(out / "D50_observations.csv", index=False)
    conus.to_csv(out / "D50_sample_sites_CONUS.csv", index=False)
    outside.to_csv(out / "D50_sample_sites_outside_CONUS.csv", index=False)
    table.to_csv(out / "D50_sources.csv", index=False)
    lines += [("observations", f"{len(obs):,} ({(obs['region'] == 'CONUS').sum():,} CONUS); "
                               + ", ".join(f"{k} {v:,}" for k, v in obs["split"].value_counts().items())),
              ("U.S. sample sites", f"{len(conus):,}"),
              *[(f"  {k}", f"{v:,}") for k, v in conus["matching"].value_counts().items()],
              ("sample sites outside CONUS", f"{len(outside):,}"),
              ("Table S1 rows / references", f"{len(table)} / {table['references'].str.count(chr(10)).sum() + len(table)}")]

    preds = predictions()
    assert len(preds) == 8_477_883 and preds.notna().all().all()
    pq.write_table(pa.Table.from_pandas(preds, preserve_index=False), out / "D50_predictions.parquet",
                   compression="zstd")
    counts = np.bincount(preds["aoa_level"], minlength=4)
    lines.append(("predictions", f"{len(preds):,} reaches; applicability levels 0/1/2/3: "
                                 + " / ".join(f"{n:,}" for n in counts)))

    stage = out / "_model"
    lines += model_files(model, stage, preds)
    zip_folder(stage, out / "model.zip")
    shutil.rmtree(stage)
    stage = out / "_inputs"
    stage.mkdir()
    lines += reproduction_inputs(stage, model)
    zip_folder(stage, out / "reproduction_inputs.zip")
    shutil.rmtree(stage)

    for name in ("README.md", "data_dictionary.csv", "LICENSE.txt"):
        shutil.copy(args.docs / name, out / name)
    check_dictionary(out)
    lines.append(("files", ", ".join(f"{p.name} ({p.stat().st_size / 1e6:,.1f} MB)" for p in sorted(out.iterdir()))))
    report_qc("export", "data record for Zenodo", lines)


if __name__ == "__main__":
    main()
