# Global riverbed median grain size (D50) for 8.5 million river reaches

Code for

> Gerasimova, K. A., Li, L., Li, H.-Y., Rahaman, A. Z., Papanicolaou, A. N., and Leung, L. R.: A global
> riverbed median grain-size (D50) map for 8.5 million reaches, Earth Syst. Sci. Data (in preparation), 2026.

It compiles 3,202 observations of riverbed D50 (2,206 in the contiguous United States from USGS and USACE
sieve analyses, 996 in 38 other countries from 96 published sources), matches them to the HydroRIVERS
network, trains an XGBoost model on 19 HydroATLAS/HydroRIVERS attributes, predicts D50 for all 8,477,883
HydroRIVERS reaches, and states for every reach how far it lies from the observations (dissimilarity index)
and which cross-validated accuracy applies there (applicability level 0–3).

The data products and the inputs needed to rerun this code are archived on Zenodo: <https://doi.org/10.5281/zenodo.24457951>.

## Contents

```
run_all.sh                 the whole chain, raw inputs -> final model, map, applicability levels, numbers
scripts/
  s00-s08                  observations: USGS download (optional) and D50, USACE D50, NHDPlus and
                           HydroRIVERS matching in CONUS, the literature compilation, the merged table
  m01-m03                  observation table, attribute screening and Yeo-Johnson transform, design matrices
  m04                      predictor selection against a random attribute (175 candidates)
  m05-m10                  training, evaluation, SHAP, leave-one-out, global prediction, dissimilarity index
  m11-m13                  spatial cross-validation, applicability levels, the numbers reported in the paper
  prepare_riveratlas.py    converts the RiverATLAS v1.0 geodatabase into the parquet the chain reads
  export_zenodo.py         builds the data record from a finished run (its README, dictionary and
                           licence are in zenodo/)
  make_geopackage.py       joins the archived predictions to the HydroRIVERS geometry (GeoPackage)
analyses/                  the supplementary analyses (Tables S6 and S7, Sects. 3.1-4.4); see analyses/README.md
src/global_d50/            shared code: paths and QC (util), D50 from grain-size distributions (d50),
                           modeling helpers (modeling), cross-validation designs (cv), scores (evaluation),
                           river-network points (network)
tests/                     unit tests of the D50 derivation
```

Figures are not part of this repository.  Some comments refer to "the notebook": the original analysis
notebook of the research group, which this code replaces.

## Terms

- A **sample** is one grain-size analysis; a **sample site** is a location with one or more samples (a USGS
  station, a USACE sample location, or a site in a published source) and carries the mean D50 of its samples;
  an **observation** is the D50 of one HydroRIVERS reach, from the sample sites matched to it.  The model is
  trained and evaluated on the 3,202 observations.
- The observations are split at random into **training** (1,568 reaches, fit the trees), **testing** (673,
  decide when to stop adding trees) and **evaluation** (961, never used for fitting, early stopping, tuning or
  predictor selection).  In the code, `test.parquet`, the `*_val` columns of `metrics.csv` and the key
  `"held-out validation"` are the evaluation reaches; `"inner test"` and the `*_test` columns are the testing
  reaches.

## Installation

Python 3.12 and the pinned environment of `requirements.lock` (xgboost must be 3.3.0: other versions retrain to
a different number of trees).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pip install -e .
# macOS only: xgboost needs OpenMP -> brew install libomp
python -m unittest discover -s tests
```

## Data

The chain reads and writes only below one data directory, given by `GLOBAL_D50_DATA` (default `./data`):

```
data/
  input/
    RiverATLAS_v10.parquet            from RiverATLAS v1.0, see below
    HydroRIVERS_v10.gdb/HydroRIVERS_v10.gdb
    attributes_info_all.csv           which RiverATLAS columns can be predictors
    usace_bedsediment_data.csv        USACE grain-size distributions (Gaines and Priestas, 2016)
    global_d50_before_merged.csv      the 1,257 sample sites outside CONUS
    global_d50_after_merged.csv       their match to 996 HydroRIVERS reaches (made by hand in QGIS)
  output/usgs/2026-07-28/             the USGS Water Quality Portal download used in the paper
  work/comid_cache.csv                NLDI answers for the 3,346 U.S. sample sites
  work/nhd_flowlines.parquet          the matched NHDPlus flowlines (USGS Geospatial Fabric)
```

1. Download `reproduction_inputs.zip` from the data record and unzip it into `data/`; it holds everything above
   except the two HydroSHEDS products, plus `design_matrices/` and `cv/`, which `run_all.sh` rebuilds and
   does not read (they let you check a rerun, or use the model without RiverATLAS).
2. Download RiverATLAS v1.0 (<https://www.hydrosheds.org/hydroatlas>, CC BY 4.0) and HydroRIVERS v1.0
   (<https://www.hydrosheds.org/products/hydrorivers>, HydroSHEDS licence) as file geodatabases.  Neither is
   redistributed here or in the data record.  Unzip HydroRIVERS into `data/input/HydroRIVERS_v10.gdb/`, and
   convert RiverATLAS once: `python scripts/prepare_riveratlas.py /path/to/RiverATLAS_v10.gdb`.

Without RiverATLAS, the archived model (`model.zip` of the data record) still reproduces the map from the
archived predictor values of every reach; see its model card.  For a GIS layer of the map, download
HydroRIVERS and run `python scripts/make_geopackage.py D50_predictions.parquet /path/to/HydroRIVERS_v10.gdb`.

## Running

```bash
GLOBAL_D50_DATA=$PWD/data ./run_all.sh      # about 1.5 h on a 14-core laptop
```

| Step | Runtime | Main products (below `data/`) |
|---|---|---|
| s01–s08 | < 1 min | `output/D50_ALL_HydroATLAS.csv` (3,202 observations), `output/pipeline_summary.txt` |
| m01–m03 | ~20 min | `output/model/observations.csv`, `train.parquet`, `test.parquet`, `work/model_predict.parquet` |
| m04 | ~50 min | `output/model/selected_features.json` (19 predictors) |
| m05–m10 | ~10 min | `model/model_kge_200_200.pkl`, `output/model/metrics.csv`, `shap_importance.csv`, `shap_dependence.csv`, `output/predicted_D50_global.parquet`, `output/applicability.parquet` |
| m11–m13 | ~1 min | `output/cv/` (three CV designs), `output/aoa_levels.parquet`, `output/model/aoa_levels.csv`, `output/model/paper_numbers.csv` |

Every step prints a QC block and saves it to `output/qc/<step>.json`; `s08` collects the observation steps
in `output/pipeline_summary.txt`.  The default settings of every script are those of the paper.

## Reproducibility

Run from the archived inputs, `run_all.sh` reproduces the published final model, the predictions for all
8,477,883 reaches, the dissimilarity index, the applicability levels and the 655 numbers `m13` writes to
`paper_numbers.csv` exactly: every product of s01–m13 is identical to the published one (checked on macOS 26,
Python 3.12, `requirements.lock`, November 2026).  The paper's other numbers come from `analyses/`: the
tree sweep of Fig. S3 (`side_runs.sh`, after which `m13` adds its 15 numbers) and the comparison with the
model that includes anthropogenic attributes (`anthropogenic_comparison.sh`, 61 numbers).  The matching of the
sample sites outside CONUS was done by hand and enters as an input; the NLDI and Geospatial Fabric answers
are archived because the web services may change (`s04` still asks the Fabric once more for the 12 flowlines it
has no record of, so the chain needs a network connection there; they stay without geometry either way).  Starting from a new USGS download (`s00`) gives different
numbers, as the Water Quality Portal keeps changing.

## License and citation

Code: MIT (`LICENSE`).  Data products: CC BY 4.0 (data record).  Please cite the paper and the data record;
`CITATION.cff` has the details.
