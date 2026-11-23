"""Shared pieces of the D50 modeling chain (``scripts/m01`` - ``m13``).

The modeling half of the repo turns RiverATLAS attributes into D50 for every HydroRIVERS reach with
XGBoost.  It started as a port of the group's original analysis notebook, which some comments
still refer to as "the notebook".  This module keeps what more than
one m-script needs: where things live, which columns count as predictors, the two objective
functions, and the hyper-parameter search space.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .util import INPUT, OUTPUT, ROOT, WORK

# --- inputs -----------------------------------------------------------------
RIVERATLAS = INPUT / "RiverATLAS_v10.parquet"
ATTRIBUTES_INFO = INPUT / "attributes_info_all.csv"
OBSERVATIONS = OUTPUT / "D50_ALL_HydroATLAS.csv"  # product of scripts/s07_merge_all.py

# --- products ---------------------------------------------------------------
MODEL_DIR = OUTPUT / "model"  # tables the modeling steps produce
PICKLE_DIR = ROOT / "model"  # trained models, the notebook's ``path_model``
PLOT_DIR = ROOT / "plot"  # figures, the notebook's ``path_plot``

OBSERVATION_TABLE = MODEL_DIR / "observations.csv"  # m01: split + country + source per reach
ALL_RAW = WORK / "model_all_raw.parquet"  # m01: untransformed predictors, all rows
ALL_TRANS = WORK / "model_all_trans.parquet"  # m02: Yeo-Johnson + standardized
TRAIN_SET = MODEL_DIR / "train.parquet"  # m03: design matrix, 70% of the observations
TEST_SET = MODEL_DIR / "test.parquet"  # m03: design matrix, held-out 30%
PREDICT_SET = WORK / "model_predict.parquet"  # m03: design matrix, whole network
DESIGN_JSON = MODEL_DIR / "design_columns.json"  # m03: what the design matrix holds
REP_CHECK = MODEL_DIR / "rep_check.csv"  # m04 (tagged variants via rep_check_path)
SELECTED_FEATURES = MODEL_DIR / "selected_features.json"  # m04
METRICS_TABLE = MODEL_DIR / "metrics.csv"  # m06
SHAP_IMPORTANCE = MODEL_DIR / "shap_importance.csv"  # m07
LOO_SENSITIVITY = MODEL_DIR / "loo_sensitivity.csv"  # m08
PREDICTED_D50 = OUTPUT / "predicted_D50_global.parquet"  # m09

# The notebook always keeps these three as the *last* columns and slices predictors with
# ``columns[:-3]``; we keep the same layout but never rely on the position.
METADATA = ("label", "HYRIV_ID", "D50")
TARGET = "D50"  # micrometres; the model is fitted on log2 of it

# CONUS rows carry ``country == source == usgs|usace`` (see s07), so they are grouped as USA.
CONUS_SOURCES = ("usgs", "usace")
REGION_CONUS = "CONUS (USGS/USACE)"
REGION_OUTSIDE = "outside CONUS"

SPARSE_FRACTION_LIMIT = 0.95  # drop a predictor when this share of the train rows is 0 or missing
SENTINEL = -999.0  # RiverATLAS's no-data code; m01 turns it into NaN
SEED = 42

# RiverATLAS's "anthropogenic influences" category (18 of m03's columns): population count and density,
# urban extent, night lights, road density, human footprint, GDP, HDI.  The paper excludes them from the
# candidates (m04); land cover, including cropland and pasture, and the reservoir attributes stay in.
ANTHROPOGENIC_PREFIXES = ("pop_ct", "ppd_pk", "urb_pc", "nli_ix", "rdd_mk", "hft_ix", "gdp_ud", "hdi_ix")


def is_anthropogenic(name: str) -> bool:
    return name.startswith(ANTHROPOGENIC_PREFIXES)

# The two "which columns may be predictors at all" rules flagged in attributes_info_all.csv.
# ``status all`` (206) is a strict superset of ``no classes no months`` (193).
NO_CLASSES = "no_classes"
STATUS_ALL = "status_all"
PREDICTOR_SETS = {NO_CLASSES: "no classes no months", STATUS_ALL: "status all"}

# The extra 13 split in two.  These three are numbers with a real order (Strahler order, flow
# order, a 0/1 endorheic flag), so they travel with the other predictors.
ORDINAL_EXTRAS = ("ORD_STRA", "ORD_FLOW", "ENDORHEIC")
# These ten are nominal codes - lithology 4 is not "twice" lithology 2.  A monotone transform
# cannot hurt a tree, but an ordinal *split* on a rock-type code is arbitrary, so they skip m01/m02
# and enter in m03 as one-hot indicators instead (``m03 --categorical auto``).
NOMINAL_EXTRAS = (
    "cls_cl_cmj", "clz_cl_cmj", "fec_cl_cmj", "fmh_cl_cmj", "glc_cl_cmj",
    "lit_cl_cmj", "pnv_cl_cmj", "tbi_cl_cmj", "tec_cl_cmj", "wet_cl_cmj",
)


def mask_sentinels(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Turn RiverATLAS's ``-999`` no-data code into NaN, in place; returns cells changed per column.

    The code is not missing data as far as pandas is concerned, so it used to travel all the way
    into the model: 9% of the reaches have ``-999`` for the soil-texture columns, 1.6% for the
    slope ones.  Left in, it fits the power transform on a spike, dominates every Pearson
    correlation as a leverage point, and teaches the trees that a reach with no soil data has a
    silt content of -999%.  As NaN it is what it is, and XGBoost splits on missingness itself.
    """

    counts = {}
    for name in columns:
        values = frame[name].to_numpy(dtype="float32", na_value=np.nan)
        hit = values == SENTINEL
        counts[name] = int(hit.sum())
        frame[name] = np.where(hit, np.nan, values) if counts[name] else values
    return pd.Series(counts, dtype="int64")


def predictor_names(pset: str = NO_CLASSES) -> list[str]:
    """The RiverATLAS columns one of the two flag columns in ``attributes_info_all.csv`` marks.

    ``no classes no months == 1`` (193 columns) is the notebook's rule: every column holding a
    single value per reach, i.e. no class or month breakdowns.  ``status all == 1`` (206) is the
    same list plus the 13 columns that rule throws away - ``ORD_STRA``/``ORD_FLOW``/``ENDORHEIC``
    and the ten ``*_cl_cmj`` majority-class columns, lithology among them.  The 193 are a strict
    subset of the 206, which is what lets one m01/m02/m03 pass serve both experiments.
    """

    if pset not in PREDICTOR_SETS:
        raise ValueError(f"unknown predictor set {pset!r}; use one of {sorted(PREDICTOR_SETS)}")
    info = pd.read_csv(ATTRIBUTES_INFO)
    return info.loc[info[PREDICTOR_SETS[pset]] == 1, "atlas_name"].tolist()


def country_group(frame: pd.DataFrame) -> pd.Series:
    """Country label used for the train/test balance check, CONUS collapsed to ``USA``."""

    return pd.Series(
        np.where(frame["source"].isin(CONUS_SOURCES), "USA", frame["country"]),
        index=frame.index,
        name="country_group",
    )


def observation_context() -> pd.DataFrame:
    """Per observed reach: its region, its country group and the split m01 put it in."""

    table = pd.read_csv(OBSERVATION_TABLE)
    table["region"] = np.where(table["source"].isin(CONUS_SOURCES), REGION_CONUS, REGION_OUTSIDE)
    return table[["HYRIV_ID", "region", "country_group", "source", "split"]]


def iter_riveratlas(columns: Sequence[str], batch_rows: int = 250_000) -> Iterator[pd.DataFrame]:
    """Stream the 8.5M-reach RiverATLAS table in row batches, ``columns`` only.

    Reading all predictors for the whole network at once needs >10 GB; every m-script that
    touches the full network walks it in batches instead.
    """

    for batch in pq.ParquetFile(RIVERATLAS).iter_batches(columns=list(columns), batch_size=batch_rows):
        yield batch.to_pandas()


def selection_path(tag: str | None = None) -> Path:
    """``output/model/selected_features.json``, or a tagged variant for a side experiment."""

    suffix = f"_{tag}" if tag else ""
    return MODEL_DIR / f"selected_features{suffix}.json"


def rep_check_path(tag: str | None = None) -> Path:
    """``output/model/rep_check.csv``, or a tagged variant for a side experiment."""

    suffix = f"_{tag}" if tag else ""
    return MODEL_DIR / f"rep_check{suffix}.csv"


def design_columns() -> list[str]:
    """Every column m03 put in the design matrix, before m04 has judged any of them."""

    return [name for name in pq.ParquetFile(TRAIN_SET).schema_arrow.names if name not in METADATA]


def indicator_columns() -> list[str]:
    """The one-hot class columns m03 added, if any - they are compared on prevalence, not quantiles."""

    payload = json.loads(DESIGN_JSON.read_text(encoding="utf-8"))
    return [f"{name}_c{code}" for name, codes in payload.get("categorical", {}).items() for code in codes]


def selected_features(path: Path | None = None) -> list[str]:
    """m04's final predictor list, from its default product or a tagged one."""

    source = Path(path) if path else SELECTED_FEATURES
    return json.loads(source.read_text(encoding="utf-8"))["selected"]


def load_design(path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read one of m03's design matrices; ``columns`` are predictors, metadata comes along."""

    wanted = None if columns is None else [*columns, *METADATA]
    return pq.read_table(path, columns=wanted).to_pandas()


def training_rows(
    features: Sequence[str], rows: str = "all", drop_sources: Sequence[str] = ()
) -> pd.DataFrame:
    """The frame m05 fits on: m03's train design matrix, D50 present, optionally filtered.

    ``rows`` keeps one region; ``drop_sources`` removes observations by their ``source`` (e.g.
    ``usace``, or one literature collection).  Anything that needs to line a trained model's
    ``X_train.index`` back up with HYRIV_ID has to rebuild the frame exactly this way, which is
    why this lives here and not in m05.
    """

    frame = load_design(TRAIN_SET, features).dropna(subset=[TARGET]).reset_index(drop=True)
    if rows == "all" and not drop_sources:
        return frame
    context = frame[["HYRIV_ID"]].merge(observation_context(), on="HYRIV_ID", how="left")
    keep = np.ones(len(frame), dtype=bool)
    if rows != "all":
        keep &= context["region"].to_numpy() == (REGION_CONUS if rows == "conus" else REGION_OUTSIDE)
    if drop_sources:
        keep &= ~context["source"].isin(list(drop_sources)).to_numpy()
    return frame[keep].reset_index(drop=True)


def log2_target(frame: pd.DataFrame) -> pd.Series:
    """The modelled variable: log2 of D50 in micrometres (positive over the whole range)."""

    return np.log2(frame[TARGET])


# --- objective functions ----------------------------------------------------
# Kept as plain numpy so the repo does not need spotpy (its ``objectivefunctions.kge`` is
# this same formula); verified against the notebook's own inline ``kge`` in cell 38.


def kge_2009(observed, simulated) -> float:
    """Kling-Gupta efficiency (Gupta et al. 2009), 1 is perfect."""

    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        # a tuning trial can predict a constant, which makes the correlation undefined; the
        # xgboost wrapper below turns that NaN into a very bad score, as the notebook does
        correlation = np.corrcoef(observed, simulated)[0, 1]
        alpha = np.std(simulated) / np.std(observed)
    beta = np.mean(simulated) / np.mean(observed)
    return float(1 - np.sqrt((correlation - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def mase(observed, simulated) -> float:
    """Mean absolute error scaled by the geometric mean of |observed| (notebook's ``mase_p``)."""

    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    nonzero = observed[observed != 0]
    if not nonzero.size:
        return float("nan")
    geometric_mean = np.exp(np.mean(np.log(np.abs(nonzero))))
    return float(np.mean(np.abs(observed - simulated)) / geometric_mean)


def xgb_kge(predictions, dtrain) -> tuple[str, float]:
    """KGE as an xgboost custom metric; a NaN score is pushed far away, as in the notebook."""

    score = kge_2009(dtrain.get_label(), predictions)
    return "kge", -9999.0 if np.isnan(score) else score


def xgb_mase(predictions, dtrain) -> tuple[str, float]:
    """MASE as an xgboost custom metric (geometric mean over all labels, as in the notebook)."""

    labels = dtrain.get_label()
    geometric_mean = np.exp(np.mean(np.log(np.abs(labels))))
    return "mase", float(np.mean(np.abs(labels - predictions)) / geometric_mean)


METRICS: dict[str, dict[str, object]] = {
    "kge": {"feval": xgb_kge, "score": kge_2009, "maximize": True, "direction": "maximize"},
    "mase": {"feval": xgb_mase, "score": mase, "maximize": False, "direction": "minimize"},
}


def metric_setup(name: str) -> tuple[Callable, Callable, bool, str]:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; use one of {sorted(METRICS)}")
    spec = METRICS[name]
    return spec["feval"], spec["score"], bool(spec["maximize"]), str(spec["direction"])


# --- hyper-parameter search space -------------------------------------------
# One space for both objectives on purpose: a narrower box for MASE would mix "different
# metric" with "different search space" and make the two runs incomparable.  ``conservative``
# is the notebook's narrowed box, kept available for when a run goes pathological.

SEARCH_SPACES: dict[str, dict[str, tuple[float, float]]] = {
    "wide": {
        "lambda": (1e-4, 100),
        "alpha": (1e-4, 100),
        "gamma": (1e-4, 100),
        "eta": (1e-4, 10),
        "max_delta_step": (1e-1, 10),
        "min_child_weight": (1e-1, 10),
        "colsample_bytree": (0.3, 1),
        "subsample": (0.3, 1),
        "max_depth": (2, 20),
    },
    "conservative": {
        "lambda": (1e-1, 100),
        "alpha": (1e-1, 100),
        "gamma": (1e-1, 100),
        "eta": (1e-4, 1),
        "max_delta_step": (1, 10),
        "min_child_weight": (1e-1, 20),
        "colsample_bytree": (0.3, 0.8),
        "subsample": (0.3, 0.8),
        "max_depth": (2, 15),
    },
}

# More regularised boxes, used only by analyses/tuning_spaces.sh (Table S6 of the paper).  Same key order as
# ``wide``: suggest_params samples in dict order.
_REG = {
    "lambda": (1e-1, 100),
    "alpha": (1e-3, 10),
    "gamma": (1e-2, 10),
    "eta": (1e-2, 0.3),
    "max_delta_step": (1e-1, 10),
    "min_child_weight": (1, 100),
    "colsample_bytree": (0.5, 0.9),
    "subsample": (0.5, 0.9),
    "max_depth": (2, 8),
}
SEARCH_SPACES |= {
    "mcw100": SEARCH_SPACES["wide"] | {"min_child_weight": (1e-1, 100)},
    "reg": _REG,
    "depth3": _REG | {"max_depth": (3, 3)},
    "depth5": _REG | {"max_depth": (5, 5)},
}


def suggest_params(trial, space: str = "wide") -> dict[str, object]:
    """Sample one xgboost parameter set, exactly the ranges the notebook searches."""

    limits = SEARCH_SPACES[space]
    params: dict[str, object] = {"booster": "gbtree", "disable_default_eval_metric": 1}
    for name, (low, high) in limits.items():
        if name == "max_depth":
            params[name] = trial.suggest_int(name, int(low), int(high))
        else:
            params[name] = trial.suggest_float(name, low, high, log=True)
    return params


# --- a trained model -------------------------------------------------------
# The notebook pickles its whole ``XGBModelPipeline`` object, because the evaluation and
# plotting cells read ``model.X_train`` / ``model.best_params`` back out of it.  Same idea
# here, but the class lives in the package, so the pickle can actually be loaded again from
# another script or a notebook.


@dataclass
class TrainedModel:
    """One training run: the booster plus the split and settings that produced it."""

    metric: str
    space: str
    n_tree: int
    trials: int
    seed: int
    features: list[str]
    best_params: dict[str, object]
    cv_n_estimators: int
    best_iteration: int
    booster: object
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scores: dict[str, float] = field(default_factory=dict)
    rows: str = "all"  # which observations it was fitted on: all / conus / global
    drop_sources: tuple[str, ...] = ()  # observation sources left out of the fit
    selection: str = "unknown"  # which predictor list this run was given (older pickles: unset)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict log2(D50) with the trees the early stopping kept."""

        import xgboost as xgb  # local: keeps the data-pipeline scripts free of xgboost

        matrix = xgb.DMatrix(X[self.features], missing=np.nan)
        return self.booster.predict(matrix, iteration_range=(0, self.best_iteration + 1))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: Path) -> "TrainedModel":
        with Path(path).open("rb") as handle:
            return pickle.load(handle)


def model_path(metric: str, n_tree: int, trials: int, tag: str | None = None) -> Path:
    """``model/model_kge_300_300.pkl`` - metric, trees, optuna trials, in that order.

    ``tag`` appends a label, so a side experiment (a different predictor set, say) does not
    overwrite the run it is being compared with.
    """

    suffix = f"_{tag}" if tag else ""
    return PICKLE_DIR / f"model_{metric}_{n_tree}_{trials}{suffix}.pkl"


def best_model_path() -> Path:
    """The model with the highest held-out KGE in m06's metrics table."""

    if not METRICS_TABLE.is_file():
        raise FileNotFoundError(f"{METRICS_TABLE} is missing - run scripts/m06_evaluate.py first")
    metrics = pd.read_csv(METRICS_TABLE)
    return PICKLE_DIR / metrics.loc[metrics["kge_val"].idxmax(), "model"]


def megabytes(path) -> str:
    return f"{path.stat().st_size / 1e6:,.0f} MB"
