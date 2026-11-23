#!/usr/bin/env bash
# Table S7 and Sect. 3.2: alternatives to the final model, each tuned anew inside every fold of m11's three
# cross-validation designs (global_d50.cv) and compared with the baseline B0 under kNNDM.  Needs m11.
# About 45 minutes on 8 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export GLOBAL_D50_DATA=${GLOBAL_D50_DATA:-$PWD/data} PYTHONHASHSEED=0
PY=${PYTHON:-python}

$PY analyses/alternatives/x04_objective.py      # baseline B0 (three seeds, 100 trials), criteria, weights, tuning folds
$PY analyses/alternatives/x03_regional.py       # one model per region
$PY analyses/alternatives/x05_models.py         # two-stage sand/gravel model, random forest
$PY analyses/alternatives/x06_subsets.py        # the 8-15 most important predictors (kNNDM only)
$PY analyses/alternatives/x07_summary.py        # -> output/cv/explore_summary.csv
