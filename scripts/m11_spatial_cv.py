"""Model step 11 - accuracy of the final model under random, 5 degree block and kNNDM cross-validation.

Folds for the three designs on the 2,241 training and testing reaches (global_d50.cv), the final model
refitted in every fold with its tuned parameters and tree count, and the out-of-fold scores (Sect. 3.2 of
the paper, Table S7's first row).  The fold models only estimate the accuracy of the framework at the
distance each design withholds; the map, the SHAP values and the DI all come from the one final model.

The random design is the 5-fold CV of m10, so its out-of-fold KGE must equal the value recorded for the
paper; the QC block reports whether it does.  Also reported: the median distance from withheld to fitting
reaches per design, from the evaluation reaches to the nearest training or testing reach (11.6 km in the
paper), and from the network to the nearest training or testing reach (1,033 km, from a sample of 300,000
reaches, one vertex each).

Products: output/cv/folds.parquet          (per reach: fold of each design, cell, group, ips weight)
          output/cv/oof_E0.parquet         (out-of-fold predictions of the final model, three designs)
          output/cv/scores_E0.csv          (scores per design and subset)
          output/cv/selection_E0.csv       (pooled KGE and within-group RMSE with cluster-bootstrap SE)
          output/cv/knndm_candidates.csv   (kNNDM's candidate fold assignments)
QC:       output/qc/m11.json
Run:  python scripts/m11_spatial_cv.py      (about 1 minute; needs work/river_points.parquet, built here once)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from global_d50 import cv
from global_d50.modeling import OBSERVATION_TABLE, SEED, TEST_SET, TrainedModel, load_design
from global_d50.network import river_points
from global_d50.util import report_qc

# The paper's random-fold out-of-fold KGE of the final model (all / CONUS / outside CONUS).
PAPER_RANDOM_OOF = {"all": 0.759969, "CONUS": 0.499922, "outside CONUS": 0.832088}


def main() -> None:
    model = TrainedModel.load(cv.E0_MODEL)
    train = cv.training_frame(model.features)
    river_points()  # builds work/river_points.parquet from the HydroRIVERS gdb on the first run
    network = cv.network_points()
    folds, candidates, distances = cv.fold_table(train, network)

    # self-test: training reaches drawn at random from the network must fall back to random CV
    fake = network.sample(len(train), random_state=SEED + 1)[["lat", "lon"]].to_numpy(dtype=float)
    fake_km = cv.nearest_km(network.sample(cv.NETWORK_SAMPLE, random_state=SEED)[["lat", "lon"]].to_numpy(dtype=float), fake)
    self_test = cv.knndm(fake, fake_km)[1]["q"].iloc[0] == "random CV"

    e0 = cv.oof(train, folds, cv.e0_fit_predict(model))
    scores = cv.score_table(e0, folds)
    check = scores[(scores["design"] == "random") & scores["subset"].isin(PAPER_RANDOM_OOF)].set_index("subset")["KGE"]
    reproduced = all(abs(check[s] - v) < 5e-7 for s, v in PAPER_RANDOM_OOF.items())
    uncertainty = pd.concat([cv.paired_bootstrap(e0, None, folds, d) for d in cv.DESIGNS], ignore_index=True)

    cv.OUT.mkdir(parents=True, exist_ok=True)
    folds.to_parquet(cv.OUT / "folds.parquet", index=False)
    e0.to_parquet(cv.OUT / "oof_E0.parquet", index=False)
    scores.to_csv(cv.OUT / "scores_E0.csv", index=False, float_format="%.4f")
    uncertainty.to_csv(cv.OUT / "selection_E0.csv", index=False, float_format="%.4f")
    candidates.to_csv(cv.OUT / "knndm_candidates.csv", index=False, float_format="%.5g")

    lines = [("training reaches", len(train))]
    lines += [(f"  {g}", int((train["group"] == g).sum())) for g in cv.GROUPS]
    valid = candidates[pd.to_numeric(candidates["q"], errors="coerce").notna() & candidates["W"].notna()]
    chosen = valid.loc[valid["W"].astype(float).idxmin()] if len(valid) else None
    lines += [
        ("kNNDM self-test (random network reaches -> random CV)", self_test),
        (f"kNNDM k={cv.K}, maxp={cv.MAXP}: candidates tried / valid", f"{len(candidates) - 1} / {len(valid)}"),
        ("  chosen q, W (km)", "random CV (KS pre-check)" if chosen is None else f"{chosen['q']}, {chosen['W']:.1f}"),
        ("  W of random CV (km)", f"{candidates['W'].iloc[-1]:.1f}"),
    ]
    for design in cv.DESIGNS:
        sizes = folds[f"fold_{design}"].value_counts().sort_index().tolist()
        lines.append((f"fold sizes {design}", sizes))
        lines.append((f"  median CV distance {design} (km)", f"{np.median(distances[f'CV {design}']):.1f}"))
    lines.append(("median network -> training distance (km)", f"{np.median(distances['network -> training']):.1f}"))
    latlon = train[["latitude", "longitude"]].to_numpy()
    obs = pd.read_csv(OBSERVATION_TABLE)[["HYRIV_ID", "latitude", "longitude"]]
    evaluation = load_design(TEST_SET, []).dropna(subset=["D50"])[["HYRIV_ID"]].merge(obs, on="HYRIV_ID", how="left")
    eval_km = cv.nearest_km(evaluation[["latitude", "longitude"]].to_numpy(), latlon)
    net_km = cv.nearest_km(network.sample(300_000, random_state=SEED)[["lat", "lon"]].to_numpy(dtype=float), latlon)
    lines.append(("median evaluation -> training distance (km)", f"{np.median(eval_km):.1f}"))
    lines.append(("median network -> training distance, 300,000-reach sample (km)", f"{np.median(net_km):.0f}"))
    lines.append(("random OOF reproduces the paper (all / CONUS / outside)",
                  f"{reproduced}: {check['all']:.6f} / {check['CONUS']:.6f} / {check['outside CONUS']:.6f}"))
    for row in scores[scores["subset"].isin(["all", "CONUS", "outside CONUS", *cv.GROUPS])].itertuples():
        lines.append((f"{row.design} / {row.subset}",
                      f"n {row.n}, KGE {row.KGE:.3f}, r {row.r:.3f}, RMSE {row.RMSE:.3f}, bias {row.bias:+.3f}, hit {row.hit:.3f}"))
    for row in uncertainty.itertuples():
        lines.append((f"{row.design} / {row.metric} (cluster bootstrap)", f"{row.estimate:.3f} (SE {row.se:.3f})"))
    report_qc("m11", "spatial cross-validation of the final model", lines)
    if not reproduced:
        print("WARNING: the random-fold out-of-fold KGE differs from the paper's (check the xgboost version: 3.3.0)")


if __name__ == "__main__":
    main()
