# Supplementary analyses

These scripts reproduce the analyses that the paper reports beside the final model: the tests that led to
it and the checks around it.  None of them changes the final model, the map or the applicability levels.
Run them after `run_all.sh`, with the same `GLOBAL_D50_DATA`.

| Runner | Paper | What it does | Products | Time |
|---|---|---|---|---|
| `side_runs.sh` | Sects. 3.1, 3.2; Fig. S3 | maximum number of trees 200–1,000; MASE instead of KGE as tuning objective; predictor selection with early-stopping patience 20 | `output/model/treesweep.csv`, `metrics_objective.csv`, `selected_features_es20*.json` | ~4 h |
| `alternatives.sh` | Sect. 3.2; Table S7 | tuning criteria, observation weights, tuning on spatial folds, one model per region, a two-stage sand/gravel model, a random forest, fewer predictors; all tuned inside every fold of the three designs of `m11` | `output/cv/oof_*.parquet`, `output/cv/explore_summary.csv` | ~45 min |
| `python analyses/noise_ceiling.py` | Sect. 4.2 | how far repeated samples at one USGS station disagree, and the correlation a perfect model could reach | `output/analyses/noise_ceiling.csv` | seconds |
| `python analyses/conformal_interval.py` | Sect. 4.4 | a DI-banded split-conformal 90 % interval, calibrated on m10's CV residuals | `output/model/conformal_note.csv` | ~1 min |
| `tuning_spaces.sh` | Table S6 | the final model's tuning in six hyperparameter search spaces, and the whole chain in the depth-3 space | `analyses/tuning_spaces/output/model/overfit_table.csv`, `analyses/tuning_depth3_chain/` | ~5.5 h CPU |
| `anthropogenic_comparison.sh` | Sect. 4.3; Fig. 8 | the chain with the 18 anthropogenic attributes among the candidates, compared with the final model on the evaluation reaches and across two straight administrative borders | `output/analyses/anthropogenic_numbers.csv` | ~2 h |

Paths are relative to the data root.  `tuning_spaces.sh` and `anthropogenic_comparison.sh` retrain the
chain in their own data roots under `<data root>/analyses/` (`_root.sh` sets them up from the main root's
inputs and design matrices).  The QC blocks of all steps go to `output/qc/` of the root they ran in.

The alternatives use the cross-validation designs and scoring of `src/global_d50/cv.py`, the same code as
`scripts/m11_spatial_cv.py`; the variant names in the products (`B0`, `M_rmse`, `X_mix`, …) are those
of Table S7's rows.
