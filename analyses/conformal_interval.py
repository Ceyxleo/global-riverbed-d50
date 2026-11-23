"""Sect. 4.4: what a DI-banded split-conformal 90 % prediction interval would look like for the final model.

No interval layer is published; the paper only notes the result.  Calibration on m10's own 5-fold CV
residuals, one conformal quantile per DI band (Vovk et al., 2005; Angelopoulos and Bates, 2023), scored on
the 961 evaluation reaches.

Product: output/model/conformal_note.csv   (coverage and median width, overall / inside the AOA / region)
QC:      output/qc/conformal.json
Run:  python analyses/conformal_interval.py      (about 1 minute)
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from global_d50.modeling import (MODEL_DIR, PICKLE_DIR, REGION_CONUS, SEED, TEST_SET, TRAIN_SET, TrainedModel, load_design,
                                 log2_target, observation_context)
from global_d50.util import load_script, report_qc

ALPHA = 0.10
CAL_BANDS = (0.0, 0.1, 0.2, 0.3, 0.4, np.inf)

m10 = load_script("m10_applicability")


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def band_of(di: np.ndarray, bands=CAL_BANDS) -> np.ndarray:
    return np.clip(np.digitize(di, bands[1:-1]), 0, len(bands) - 2)


def mondrian(cal_di, cal_err, bands=CAL_BANDS) -> np.ndarray:
    b = band_of(cal_di, bands)
    return np.array([conformal_quantile(cal_err[b == i]) for i in range(len(bands) - 1)])


def main() -> None:
    model = TrainedModel.load(PICKLE_DIR / "model_kge_200_200.pkl")
    feats = model.features
    train = load_design(TRAIN_SET, feats).dropna(subset=["D50"]).reset_index(drop=True)
    test = load_design(TEST_SET, feats).dropna(subset=["D50"]).reset_index(drop=True)
    space = m10.Space(train, feats, m10.shap_weights(model))
    d_bar = space.mean_pairwise()
    di_cv, err_cv = m10.cross_validated(model, space, train, SimpleNamespace(folds=5, seed=SEED))
    di_cv = di_cv / d_bar
    profile = pd.read_csv(MODEL_DIR / "error_profile.csv")
    assert (np.histogram(di_cv, bins=m10.DI_BANDS)[0] == profile["n_cv"].to_numpy()).all()

    q_band = mondrian(di_cv, err_cv)
    di_te = space.nearest(space.project(test)) / d_bar
    half = q_band[band_of(di_te)]
    err_te = np.abs(model.predict(test) - log2_target(test).to_numpy())
    covered = err_te <= half

    threshold = round(float(pd.read_csv(MODEL_DIR / "aoa_levels.csv").set_index("level").loc[1, "threshold"]), 3)
    region = observation_context().set_index("HYRIV_ID").loc[test["HYRIV_ID"], "region"].to_numpy()
    rows = []
    for name, mask in (("all", np.ones(len(test), bool)), ("inside AOA", di_te <= threshold),
                       ("CONUS", region == REGION_CONUS), ("outside CONUS", region != REGION_CONUS)):
        rows.append({"subset": name, "n": int(mask.sum()), "coverage": float(covered[mask].mean()),
                     "median_factor": float(2 ** np.median(half[mask]))})
    bands = pd.DataFrame({"band": [f"{CAL_BANDS[i]:g}-{CAL_BANDS[i + 1]:g}" for i in range(len(CAL_BANDS) - 1)],
                          "n_cal": np.bincount(band_of(di_cv), minlength=len(CAL_BANDS) - 1),
                          "factor": 2 ** q_band})
    table = pd.DataFrame(rows)
    table.to_csv(MODEL_DIR / "conformal_note.csv", index=False)
    lines = [(f"{r.subset} (n={r.n})", f"coverage {r.coverage:.3f}, median interval x/{r.median_factor:.1f}")
             for r in table.itertuples()]
    lines += [(f"  band {b.band}", f"x{b.factor:.1f} (n_cal={b.n_cal})") for b in bands.itertuples()]
    report_qc("conformal", "DI-banded split-conformal 90 % interval, final model", lines)


if __name__ == "__main__":
    main()
