"""Scores of the final model on its training, testing and evaluation reaches, by region, class and continent."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .modeling import (
    OBSERVATION_TABLE,
    TEST_SET,
    TrainedModel,
    kge_2009,
    load_design,
    log2_target,
    mase,
    observation_context,
    training_rows,
)

CONUS, OUTSIDE = "CONUS (USGS/USACE)", "outside CONUS"
REGION_NAME = {CONUS: "CONUS", OUTSIDE: "Global (outside CONUS)"}
CLASS_NAME = ("Sand (< 2 mm)", "Gravel (2–64 mm)", "Cobble (≥ 64 mm)")
CLASS_EDGES = (0.0, 2.0, 64.0, np.inf)  # Udden-Wentworth in mm; the 25 silt values are counted as sand
MIN_GROUP = 10  # below this a KGE or r on a subset is not worth reporting as a number
TAU_PER_MM = 0.047 * 9.81 * (2650.0 - 1000.0) / 1000.0  # critical shear stress per mm of D50 (Eq. 1)

# Continent of each country as recorded in the observation table (the raw country names of the data).
CONTINENT = {
    "USA": "CONUS",
    **{c: "Asia" for c in ("China", "India", "Bangladesh", "Vietnam", "Nepal", "Indonesia",
                           "Malaysia", "South Korea", "Japan", "Thailand", "Phillipines", "Kyrgyzstan")},
    **{c: "Europe" for c in ("Scotland", "France", "Italy", "Romania", "Belgium", "Germany",
                             "Hungary", "Croatia", "Czechia", "Netherland", "Austria", "Slovakia",
                             "Switzerland", "Albania", "Spain", "Poland")},
    **{c: "S. America" for c in ("Brazil", "Peru", "Bolivia", "Ecuador")},
    **{c: "Africa" for c in ("Nigeria", "Egypt", "South Africa")},
    **{c: "Oceania" for c in ("New Zealand", "Australia")},
    "Canada": "N. America",
}


def scores(observed, predicted) -> dict[str, float]:
    """n, KGE, MASE, r, R2 and the typical error factor (2 to the median absolute log2 error)."""

    o = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    r = float(np.corrcoef(o, p)[0, 1])
    return {
        "n": int(len(o)),
        "KGE": kge_2009(o, p),
        "MASE": mase(o, p),
        "r": r,
        "R2": float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)),
        "factor": float(2 ** np.median(np.abs(o - p))),
    }


def full_scores(frame: pd.DataFrame) -> dict:
    """scores() plus the median bias factor and the SD of the observed log2 D50; NaN for tiny subsets."""

    o, p = frame["observed"].to_numpy(), frame["predicted"].to_numpy()
    out = scores(o, p) if len(frame) > 2 else {"n": len(frame), "KGE": np.nan, "MASE": np.nan,
                                               "r": np.nan, "R2": np.nan, "factor": np.nan}
    out["bias"] = float(2 ** np.median(p - o)) if len(frame) else np.nan
    out["sd_obs"] = float(np.std(o)) if len(frame) else np.nan
    return out


def bootstrap(observed, predicted, resamples: int = 1000, seed: int = 42) -> dict[str, tuple[float, float]]:
    """95% percentile intervals of KGE / MASE / r / R2 (m06's resampling scheme, seed 42)."""

    o = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    rows = np.random.default_rng(seed).integers(0, len(o), size=(resamples, len(o)))
    values = {k: [] for k in ("KGE", "MASE", "r", "R2")}
    for i in rows:
        s = scores(o[i], p[i])
        for k in values:
            values[k].append(s[k])
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in values.items()}


def paired_bootstrap(observed, pred_a, pred_b, resamples: int = 1000, seed: int = 42) -> dict[str, tuple]:
    """Mean and 95% interval of (b - a) for each metric, the same resamples for both models."""

    o = np.asarray(observed, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    rows = np.random.default_rng(seed).integers(0, len(o), size=(resamples, len(o)))
    diffs = {k: [] for k in ("KGE", "MASE", "r", "R2")}
    for i in rows:
        sa, sb = scores(o[i], a[i]), scores(o[i], b[i])
        for k in diffs:
            diffs[k].append(sb[k] - sa[k])
    out = {}
    for k, v in diffs.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = (float(np.mean(v)), float(lo), float(hi))
    return out


def grain_class(mm) -> np.ndarray:
    return np.digitize(np.asarray(mm, dtype=float), CLASS_EDGES[1:-1])


def split_frames(model: TrainedModel) -> dict[str, pd.DataFrame]:
    """Observed and predicted log2(D50) for each split, with region and country attached.

    m05 built its inner split from ``training_rows(features, rows)``, so the stored ``X_train.index`` maps
    straight back into that frame - which is how each row gets its HYRIV_ID back.  Keys: "train" (the
    1,568 training reaches), "inner test" (the 673 testing reaches of early stopping) and "held-out
    validation" (the 961 evaluation reaches).
    """

    train = training_rows(
        model.features, getattr(model, "rows", "all"), getattr(model, "drop_sources", ())
    )
    validation = load_design(TEST_SET, model.features).dropna(subset=["D50"]).reset_index(drop=True)
    context = observation_context()

    frames: dict[str, pd.DataFrame] = {}
    for name, X, y in (
        ("train", model.X_train, model.y_train),
        ("inner test", model.X_test, model.y_test),
    ):
        rows = train.loc[X.index]
        assert np.allclose(np.log2(rows["D50"]), y), f"{name}: cannot line rows up with HYRIV_ID"
        frames[name] = pd.DataFrame(
            {
                "HYRIV_ID": rows["HYRIV_ID"].to_numpy(),
                "observed": np.asarray(y, dtype=float),
                "predicted": model.predict(X),
            }
        )
    frames["held-out validation"] = pd.DataFrame(
        {
            "HYRIV_ID": validation["HYRIV_ID"].to_numpy(),
            "observed": np.log2(validation["D50"]).to_numpy(),
            "predicted": model.predict(validation),
        }
    )
    return {name: frame.merge(context, on="HYRIV_ID", how="left") for name, frame in frames.items()}


def held_out(model: TrainedModel) -> pd.DataFrame:
    """The 961 evaluation observations with prediction, region, coordinates, continent and residual."""

    val = load_design(TEST_SET).dropna(subset=["D50"]).reset_index(drop=True)
    frame = pd.DataFrame(
        {"HYRIV_ID": val["HYRIV_ID"].to_numpy(), "observed": log2_target(val).to_numpy(),
         "predicted": model.predict(val)}
    ).merge(observation_context(), on="HYRIV_ID", how="left")
    frame = frame.merge(
        pd.read_csv(OBSERVATION_TABLE)[["HYRIV_ID", "latitude", "longitude"]], on="HYRIV_ID", how="left"
    )
    frame["mm"] = 2 ** frame["observed"] / 1000.0
    frame["continent"] = frame["country_group"].map(CONTINENT).fillna("other")
    frame["residual"] = frame["predicted"] - frame["observed"]
    return frame
