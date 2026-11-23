"""Model step 12 - applicability levels from three cross-validation designs (Sect. 4.4, Fig. 9b).

m10 derives the DI of every reach and one threshold from random 5-fold CV.  Random folds withhold reaches a
median 13 km from the fitting reaches, while network reaches lie about 1,000 km from the nearest training
reach, so the paper reports the thresholds of three designs (m11's folds): random, 5 degree blocks and
kNNDM.  The DI is m10's (same space and weights); only the threshold changes, m10's rule (the
outlier-removed maximum) applied to the training DI against the other folds of each design.  The thresholds
grow with the withholding distance, so the areas are nested and one level per reach says it:

  1  inside the random-CV area (m10's inside_aoa)     2  inside the 5 degree block area
  3  inside the kNNDM area                             0  outside all three

For each design, the accuracy that applies inside is the final model's out-of-fold prediction under that
design (m11) on the training and testing reaches inside the area; the error per DI band feeds Fig. 10.

Products: output/aoa_levels.parquet (HYRIV_ID, aoa_level)
          output/model/aoa_levels.csv (per design), output/model/error_profile_designs.csv (per DI band)
QC:       output/qc/m12.json
Run:  python scripts/m12_aoa_levels.py      (a few seconds)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from global_d50 import cv
from global_d50.modeling import MODEL_DIR, TrainedModel, kge_2009
from global_d50.util import OUTPUT, load_script, report_qc

m10 = load_script("m10_applicability")
APPLICABILITY = OUTPUT / "applicability.parquet"
LEVELS = OUTPUT / "aoa_levels.parquet"
SUMMARY = MODEL_DIR / "aoa_levels.csv"
PROFILE = MODEL_DIR / "error_profile_designs.csv"
LEVEL_OF = {"random": 1, "block5": 2, "knndm": 3}


def training_di(space, fold: np.ndarray, d_bar: float) -> np.ndarray:
    """DI of each training reach to the reaches of the other folds (m10.cross_validated, without refitting)."""

    di = np.empty(len(fold))
    for f in np.unique(fold):
        fit, hold = fold != f, fold == f
        di[hold] = space.nearest(space.reference[hold], space.reference[fit], space.reference_sq[fit]) / d_bar
    return di


def main() -> None:
    model = TrainedModel.load(cv.E0_MODEL)
    train = cv.training_frame(model.features)
    folds = pd.read_parquet(cv.OUT / "folds.parquet")
    oof = pd.read_parquet(cv.OUT / "oof_E0.parquet")
    assert (folds["HYRIV_ID"].to_numpy() == train["HYRIV_ID"].to_numpy()).all()

    space = m10.Space(train, model.features, m10.shap_weights(model))
    d_bar = space.mean_pairwise()
    net = pq.read_table(APPLICABILITY, columns=["HYRIV_ID", "DI", "inside_aoa"]).to_pandas()
    di_net = net["DI"].to_numpy(dtype="float64")

    rows, bands, threshold = [], [], {}
    for design in cv.DESIGNS:
        di = training_di(space, folds[f"fold_{design}"].to_numpy(), d_bar)
        threshold[design] = m10.upper_whisker(di)
        part = oof[oof["design"] == design].set_index("HYRIV_ID").loc[train["HYRIV_ID"]]
        obs, pred = part["observed"].to_numpy(), part["predicted"].to_numpy()
        inside = di <= threshold[design]
        error = np.abs(pred - obs)
        rows.append({"design": design, "level": LEVEL_OF[design], "threshold": threshold[design],
                     "network_share": float(np.mean(di_net <= threshold[design])),
                     "network_reaches": int(np.sum(di_net <= threshold[design])),
                     "reaches_inside": int(inside.sum()), "KGE_inside": kge_2009(obs[inside], pred[inside]),
                     "r_inside": float(np.corrcoef(obs[inside], pred[inside])[0, 1]),
                     "error_factor_inside": float(2 ** error[inside].mean())})
        for low, high in zip(m10.DI_BANDS[:-1], m10.DI_BANDS[1:]):
            band = (di >= low) & (di < high)
            bands.append({"design": design, "di_band": m10.band_label(low, high), "n": int(band.sum()),
                          "error_factor": float(2 ** error[band].mean()) if band.any() else np.nan})
    summary, profile = pd.DataFrame(rows), pd.DataFrame(bands)

    # the three areas must be nested, and the random one must be m10's
    assert threshold["random"] < threshold["block5"] < threshold["knndm"]
    level = np.select([di_net <= threshold["random"], di_net <= threshold["block5"], di_net <= threshold["knndm"]],
                      [1, 2, 3], default=0).astype("int8")
    assert ((level == 1) == net["inside_aoa"].to_numpy()).all()
    cv_m10 = pd.read_csv(MODEL_DIR / "error_profile.csv").set_index("di_band")
    mine = profile[profile["design"] == "random"].set_index("di_band")
    assert (mine["n"] == cv_m10["n_cv"]).all()
    assert np.allclose(mine["error_factor"], cv_m10["cv_error_factor"], rtol=1e-6, equal_nan=True)

    pq.write_table(pa.Table.from_pydict({"HYRIV_ID": net["HYRIV_ID"].to_numpy(dtype="int64"), "aoa_level": level}),
                   LEVELS, compression="zstd")
    summary.to_csv(SUMMARY, index=False)
    profile.to_csv(PROFILE, index=False)

    counts = np.bincount(level, minlength=4)
    lines = [("reaches", f"{len(level):,}"),
             ("random-CV threshold (m10's area of applicability)", f"{threshold['random']:.4f}"),
             ("level 1 equals m10 inside_aoa", "yes, reach by reach"),
             ("random-CV error per DI band equals m10's error_profile.csv", "yes")]
    for r in summary.itertuples():
        lines.append((f"level {r.level} ({r.design})", f"DI <= {r.threshold:.4f}; network {100 * r.network_share:.1f}% "
                                                       f"({r.network_reaches:,}); KGE inside {r.KGE_inside:.3f} on "
                                                       f"{r.reaches_inside:,} reaches, x{r.error_factor_inside:.2f}"))
    lines.append(("reaches per level 0 / 1 / 2 / 3", " / ".join(f"{c:,}" for c in counts)))
    report_qc("m12", "area-of-applicability levels from three CV designs", lines)


if __name__ == "__main__":
    main()
