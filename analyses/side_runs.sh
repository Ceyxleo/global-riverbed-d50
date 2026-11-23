#!/usr/bin/env bash
# Side runs on the main data root; each writes tagged products next to the final model's and leaves it unchanged.
#   Sect. 3.2, Fig. S3: maximum number of trees 400-1,000 (hyperparameters tuned anew) -> output/model/treesweep.csv
#   Sect. 3.2: MASE instead of KGE as the tuning objective                          -> output/model/metrics_objective.csv
#   Sect. 3.1: predictor selection with early-stopping patience 20, on all 175 candidates and without the class
#              and stream-order columns                       -> output/model/selected_features_es20{,_noclasses}.json
# About 4 h in sequence; the three groups are independent and can run in parallel.  Rerun m13 afterwards to add the
# tree-number rows to paper_numbers.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
export GLOBAL_D50_DATA=${GLOBAL_D50_DATA:-$PWD/data} PYTHONHASHSEED=0
PY=${PYTHON:-python}
M=$GLOBAL_D50_DATA/model
OUT=$GLOBAL_D50_DATA/output/model

for n in 400 600 800 1000; do $PY scripts/m05_train.py --n-tree "$n"; done
$PY scripts/m06_evaluate.py "$M"/model_kge_{200,400,600,800,1000}_200.pkl --out "$OUT"/treesweep.csv
$PY scripts/m05_train.py --metric mase
$PY scripts/m06_evaluate.py "$M"/model_kge_200_200.pkl "$M"/model_mase_200_200.pkl --out "$OUT"/metrics_objective.csv
$PY scripts/m04_features.py --early-stopping 20 --tag es20
$PY scripts/m04_features.py --early-stopping 20 --candidates no_classes --tag es20_noclasses
$PY scripts/m13_tables.py
