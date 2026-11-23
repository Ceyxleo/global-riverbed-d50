#!/usr/bin/env bash
# Sect. 4.3 and Fig. 8: the chain rerun with the 18 anthropogenic attributes among the candidates (193 columns),
# in its own data root, and compared with the final model.  About 2 h (predictor selection dominates).
set -euo pipefail
cd "$(dirname "$0")/.."
export GLOBAL_D50_DATA=${GLOBAL_D50_DATA:-$PWD/data} PYTHONHASHSEED=0
PY=${PYTHON:-python}
MAIN=$GLOBAL_D50_DATA
source analyses/_root.sh

ANTHRO=$MAIN/analyses/anthropogenic
make_root "$ANTHRO"
M=$ANTHRO/model/model_kge_200_200.pkl
GLOBAL_D50_DATA=$ANTHRO $PY scripts/m04_features.py --include-anthropogenic
GLOBAL_D50_DATA=$ANTHRO $PY scripts/m05_train.py
GLOBAL_D50_DATA=$ANTHRO $PY scripts/m06_evaluate.py "$M"
GLOBAL_D50_DATA=$ANTHRO $PY scripts/m09_predict.py --model "$M"
GLOBAL_D50_DATA=$ANTHRO $PY scripts/m10_applicability.py --model "$M"
ANTHRO_DATA=$ANTHRO $PY analyses/anthropogenic_numbers.py   # -> <main root>/output/analyses/anthropogenic_numbers.csv
