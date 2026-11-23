#!/usr/bin/env bash
# Reproduce the final model, the global map, the dissimilarity index, the applicability levels and every
# number the paper reports about them, from the archived inputs (README.md, "Data").
#
#   GLOBAL_D50_DATA=/path/to/data ./run_all.sh        # about 1.5 h on a 14-core laptop
#
# The supplementary analyses (Tables S6 and S7, Sects. 3.2, 4.2-4.4) run afterwards from analyses/.
# Every script's defaults are the paper's settings, so the commands below carry no tuning flags; each step
# prints a QC block and saves it to output/qc/.
set -euo pipefail
cd "$(dirname "$0")"

export GLOBAL_D50_DATA=${GLOBAL_D50_DATA:-$PWD/data}
export PYTHONHASHSEED=0
PY=${PYTHON:-python}
MAIN=$GLOBAL_D50_DATA/model/model_kge_200_200.pkl
# The USGS download the paper used.  s00 fetches *today's* Water Quality Portal data, which has changed since,
# so an exact reproduction starts from the archived snapshot in output/usgs/2026-07-28/.
USGS_SNAPSHOT=2026-07-28

# --- 1. samples -> sample sites -> one observation per HydroRIVERS reach ------------------------
if [ -d "$GLOBAL_D50_DATA/output/usgs/$USGS_SNAPSHOT" ]; then
  $PY scripts/s01_usgs.py "$USGS_SNAPSHOT"
else
  echo "USGS snapshot $USGS_SNAPSHOT not found: downloading today's data - numbers will differ from the paper" >&2
  $PY scripts/s00_download_usgs.py      # network, ~10 min -> output/usgs/<today>/
  $PY scripts/s01_usgs.py
fi
$PY scripts/s02_usace.py
$PY scripts/s03_comid.py        # NLDI web service, unless work/comid_cache.csv is present
$PY scripts/s04_nhd.py          # USGS Geospatial Fabric, unless work/nhd_flowlines.parquet is present
$PY scripts/s05_hydrorivers.py
$PY scripts/s06_global.py       # the 996 reaches matched by hand outside CONUS (input/global_d50_after_merged.csv)
$PY scripts/s07_merge_all.py    # -> output/D50_ALL_HydroATLAS.csv, 3,202 observations
$PY scripts/s08_summary.py

# --- 2. the model -----------------------------------------------------------------------------
$PY scripts/m01_dataset.py      # ~6 min
$PY scripts/m02_transform.py    # ~20 min
$PY scripts/m03_design.py
$PY scripts/m04_features.py     # ~45 min: predictor selection among the 175 candidates
$PY scripts/m05_train.py        # ~10 min -> $MAIN
$PY scripts/m06_evaluate.py "$MAIN"
$PY scripts/m07_shap.py --model "$MAIN"
$PY scripts/m08_sensitivity.py --model "$MAIN"
$PY scripts/m09_predict.py --model "$MAIN"
$PY scripts/m10_applicability.py --model "$MAIN"

# --- 3. accuracy away from the observations, applicability levels, the reported numbers ---------
$PY scripts/m11_spatial_cv.py   # builds work/river_points.parquet from the HydroRIVERS gdb on its first run
$PY scripts/m12_aoa_levels.py
$PY scripts/m13_tables.py
