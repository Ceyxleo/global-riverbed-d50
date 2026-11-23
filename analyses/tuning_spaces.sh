#!/usr/bin/env bash
# Table S6: the final model's tuning repeated in six hyperparameter search spaces (E0-E5), scored on the training,
# out-of-fold CV and evaluation reaches, and the whole chain (m04-m10) in the depth-3 space.  Both run in their own
# data roots under <main root>/analyses/, so the final model is untouched.  About 5.5 h of CPU (three jobs in
# parallel took 3 h).
set -euo pipefail
cd "$(dirname "$0")/.."
export GLOBAL_D50_DATA=${GLOBAL_D50_DATA:-$PWD/data} PYTHONHASHSEED=0
PY=${PYTHON:-python}
MAIN=$GLOBAL_D50_DATA
source analyses/_root.sh

# six spaces with the final model's 19 predictors
SPACES=$MAIN/analyses/tuning_spaces
make_root "$SPACES"
cp "$MAIN"/output/model/selected_features.json "$SPACES"/output/model/
cp "$MAIN"/output/qc/m04.json "$SPACES"/output/qc/
export GLOBAL_D50_DATA=$SPACES
$PY scripts/m05_train.py --space wide         --n-tree 200  --tag E0_wide
$PY scripts/m05_train.py --space conservative --n-tree 200  --tag E1_conservative
$PY scripts/m05_train.py --space mcw100       --n-tree 200  --tag E2_mcw100
$PY scripts/m05_train.py --space reg          --n-tree 1000 --tag E3_reg
$PY scripts/m05_train.py --space depth3       --n-tree 1000 --tag E4_depth3
$PY scripts/m05_train.py --space depth5       --n-tree 1000 --tag E5_depth5
FINAL_MODEL=$MAIN/model/model_kge_200_200.pkl $PY analyses/overfit_table.py   # -> output/model/overfit_table.csv

# the chain in the depth-3 space: predictor selection, training, evaluation (Table S6 caption)
CHAIN=$MAIN/analyses/tuning_depth3_chain
GLOBAL_D50_DATA=$MAIN make_root "$CHAIN"
export GLOBAL_D50_DATA=$CHAIN
M=$CHAIN/model/model_kge_1000_200.pkl
$PY scripts/m04_features.py --space depth3 --n-tree 1000
$PY scripts/m05_train.py --space depth3 --n-tree 1000
$PY scripts/m06_evaluate.py "$M"
$PY scripts/m07_shap.py --model "$M"
$PY scripts/m08_sensitivity.py --model "$M"
$PY scripts/m09_predict.py --model "$M"
$PY scripts/m10_applicability.py --model "$M"
