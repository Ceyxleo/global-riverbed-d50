"""Cross-validation designs and scoring for the final model and its alternatives (Sects. 2.4, 3.2, 4.4).

Three designs on the 2,241 training and testing reaches (m03's train set; the 961 evaluation reaches are
never used here):

  random   KFold(5, shuffle, seed 42) - the folds of m10's area of applicability
  block5   GroupKFold(5, shuffle, seed 42) on 5 x 5 degree cells
  knndm    k-fold nearest-neighbour distance matching (Linnenbrink et al., 2024): folds whose withheld ->
           fitting distances match the network-reach -> training-reach distances
  random_ips  the random out-of-fold predictions scored with inverse sampling-intensity weights (network
           reaches per 1 degree cell / training reaches in it; de Bruin et al., 2022) - no refit

Scores per design and subset (all, CONUS, outside CONUS and the four region x bed-type groups, sand <
2 mm): n, KGE, r, RMSE, mean bias (log2 um), and the 2-mm bed-type hit rate.  The two selection metrics
used to compare alternatives (analyses/alternatives) are the pooled KGE and the within-group RMSE (mean
of the four groups); their uncertainty is a cluster bootstrap over 5-degree cells, and paired_bootstrap()
gives alternative-minus-baseline differences.

The final model (E0) is refitted per fold with its tuned parameters and tree count, without early
stopping.  m11_spatial_cv.py runs it; m12_aoa_levels.py turns the folds into applicability levels.
Products go to output/cv/.
"""

from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from optuna.samplers import TPESampler
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import BallTree

from .modeling import (
    CONUS_SOURCES, OBSERVATION_TABLE, PICKLE_DIR, SEED, TrainedModel, kge_2009, log2_target, suggest_params,
    training_rows,
)
from .network import POINTS as RIVER_POINTS
from .util import OUTPUT, report_qc

OUT = OUTPUT / "cv"
E0_MODEL = PICKLE_DIR / "model_kge_200_200.pkl"
K = 5
SAND_LOG2 = np.log2(2000.0)
EARTH_KM = 6371.0
DESIGNS = ("random", "block5", "knndm")
GROUPS = ("CONUS sand", "CONUS gravel", "outside sand", "outside gravel")
NETWORK_SAMPLE = 100_000
BOOTSTRAP = 1000
MAXP = 0.5  # CAST default: no fold may hold more than half the reaches
NK_LEN = 100  # CAST default: 100 log-spaced candidate cluster numbers from k to N-2
TRIALS = 30  # per nested tuning (m05 uses 200 once; analyses/alternatives checks 30 against 100, variant B0_t100)
ROUNDS = np.arange(5, 201, 5)  # m05's 200-round budget, scored every 5 rounds
NTHREAD = 2
N_JOBS = 6


# --- data ----------------------------------------------------------------------------------
def training_frame(features) -> pd.DataFrame:
    """m05's training rows (same order as m10, so KFold(seed 42) gives the same folds) plus context."""

    train = training_rows(features)
    obs = pd.read_csv(OBSERVATION_TABLE)[["HYRIV_ID", "latitude", "longitude", "source"]]
    meta = train[["HYRIV_ID"]].merge(obs, on="HYRIV_ID", how="left")
    assert len(meta) == len(train) and meta["latitude"].notna().all()
    train["latitude"], train["longitude"] = meta["latitude"].to_numpy(), meta["longitude"].to_numpy()
    train["conus"] = meta["source"].isin(CONUS_SOURCES).to_numpy()
    train["y"] = log2_target(train).to_numpy()
    train["bed"] = np.where(train["y"] < SAND_LOG2, "sand", "gravel")
    train["is_gravel"] = (train["y"] >= SAND_LOG2).astype(int)
    train["group"] = np.where(train["conus"], "CONUS ", "outside ") + train["bed"]
    train["cell5"] = cell(train["latitude"], train["longitude"], 5)
    return train


def cell(lat, lon, deg) -> np.ndarray:
    return (np.floor(lat / deg).astype(int).astype(str) + "_" + np.floor(lon / deg).astype(int).astype(str)).to_numpy()


def network_points() -> pd.DataFrame:
    """One vertex per HydroRIVERS reach (its first vertex)."""

    return pd.read_parquet(RIVER_POINTS).drop_duplicates("HYRIV_ID")


def nearest_km(query_latlon: np.ndarray, ref_latlon: np.ndarray) -> np.ndarray:
    tree = BallTree(np.radians(ref_latlon), metric="haversine")
    return tree.query(np.radians(query_latlon), k=1)[0][:, 0] * EARTH_KM


# --- folds ---------------------------------------------------------------------------------
def knndm(latlon: np.ndarray, network_km: np.ndarray, k: int = K, maxp: float = MAXP) -> tuple[np.ndarray, pd.DataFrame]:
    """CAST knndm() (master 1.2.0) for lon/lat points: KS pre-check, ward.D2 on great-circle distances, clusters
    sorted along PC1 of the coordinates and dealt to folds, the candidate with the smallest Wasserstein W."""

    n = len(latlon)
    tree = BallTree(np.radians(latlon), metric="haversine")
    gj = tree.query(np.radians(latlon), k=2)[0][:, 1] * EARTH_KM  # leave-one-out nearest neighbour
    random = random_folds(n, k)
    w_random = wasserstein_distance(cv_distances(latlon, random), network_km)
    if ks_2samp(gj, network_km, alternative="greater").pvalue >= 0.05:  # samples already like predictions
        return random, pd.DataFrame({"q": ["random CV"], "W": [w_random], "max_fold_share": [1 / k]})

    pairwise = haversine_distances(np.radians(latlon)) * EARTH_KM
    tree_h = linkage(squareform(pairwise, checks=False), method="ward")  # = R hclust ward.D2 on distances
    qs = np.unique(np.round(np.exp(np.linspace(np.log(k), np.log(n - 2), NK_LEN))).astype(int))
    cuts = cut_tree(tree_h, n_clusters=qs)
    pc1 = PCA(1).fit_transform(latlon)[:, 0]

    best, rows = (np.inf, None), []
    for q, clust in zip(qs, cuts.T):
        sizes = np.bincount(clust)
        order = np.argsort([pc1[clust == c].mean() for c in range(len(sizes))], kind="stable")
        big = [c for c in order if sizes[c] >= n / k]
        rest_ids = list(range(len(big), k))
        small = [c for c in order if sizes[c] < n / k]
        if len(big) > k or (small and not rest_ids):
            rows.append({"q": q, "W": np.nan, "max_fold_share": np.nan})
            continue
        fold_of = {c: i for i, c in enumerate(big)} | {c: rest_ids[j % len(rest_ids)] for j, c in enumerate(small)}
        fold = np.array([fold_of[c] for c in clust])
        share = np.bincount(fold, minlength=k).max() / n
        w = np.nan if share > maxp else wasserstein_distance(cv_distances(latlon, fold), network_km)
        rows.append({"q": q, "W": w, "max_fold_share": share})
        if w < best[0]:
            best = (w, fold)
    candidates = pd.DataFrame(rows)
    candidates.loc[len(candidates)] = {"q": "random CV (not a candidate)", "W": w_random, "max_fold_share": 1 / k}
    return best[1], candidates


def random_folds(n: int, k: int = K, seed: int = SEED) -> np.ndarray:
    fold = np.zeros(n, int)
    for f, (_, hold) in enumerate(KFold(k, shuffle=True, random_state=seed).split(np.arange(n))):
        fold[hold] = f
    return fold


def cv_distances(latlon: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Great-circle distance from each reach to the nearest reach in the other folds."""

    out = np.empty(len(fold))
    for f in np.unique(fold):
        hold = fold == f
        out[hold] = nearest_km(latlon[hold], latlon[~hold])
    return out


def fold_table(train: pd.DataFrame, network: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    latlon = train[["latitude", "longitude"]].to_numpy()
    sample = network.sample(NETWORK_SAMPLE, random_state=SEED)
    network_km = nearest_km(sample[["lat", "lon"]].to_numpy(dtype=float), latlon)

    folds = train[["HYRIV_ID", "latitude", "longitude", "conus", "bed", "group", "cell5"]].copy()
    folds["fold_random"] = random_folds(len(train))
    folds["fold_block5"] = -1
    for f, (_, hold) in enumerate(GroupKFold(K, shuffle=True, random_state=SEED).split(train, groups=train["cell5"])):
        folds.iloc[hold, folds.columns.get_loc("fold_block5")] = f
    folds["fold_knndm"], candidates = knndm(latlon, network_km)

    # inverse sampling intensity: network reaches per 1-degree cell over training reaches in it
    net_cell = pd.Series(cell(network["lat"], network["lon"], 1)).value_counts()
    obs_cell = cell(train["latitude"], train["longitude"], 1)
    folds["ips_weight"] = pd.Series(obs_cell).map(net_cell).fillna(0).to_numpy() / pd.Series(obs_cell).map(
        pd.Series(obs_cell).value_counts()).to_numpy()

    distances = {"network -> training": network_km}
    for design in DESIGNS:
        folds[f"km_{design}"] = cv_distances(latlon, folds[f"fold_{design}"].to_numpy())
        distances[f"CV {design}"] = folds[f"km_{design}"].to_numpy()
    return folds, candidates, distances


# --- out-of-fold predictions -----------------------------------------------------------------
def e0_fit_predict(model: TrainedModel):
    """The model's tuned parameters and tree count, refitted without early stopping (as m10)."""

    def fit_predict(fit: pd.DataFrame, hold: pd.DataFrame) -> np.ndarray:
        booster = xgb.train(model.best_params, xgb.DMatrix(fit[model.features], label=fit["y"], missing=np.nan),
                            num_boost_round=model.best_iteration + 1)
        return booster.predict(xgb.DMatrix(hold[model.features], missing=np.nan))

    return fit_predict


def oof(train: pd.DataFrame, folds: pd.DataFrame, fit_predict, designs=DESIGNS) -> pd.DataFrame:
    """Out-of-fold predictions of one variant under each CV design, long format."""

    frames = []
    for design in designs:
        fold = folds[f"fold_{design}"].to_numpy()
        predicted = np.full(len(train), np.nan)
        for f in np.unique(fold):
            hold = fold == f
            predicted[hold] = fit_predict(train[~hold], train[hold])
        frames.append(pd.DataFrame({"design": design, "HYRIV_ID": train["HYRIV_ID"].to_numpy(), "fold": fold,
                                    "observed": train["y"].to_numpy(), "predicted": predicted}))
    return pd.concat(frames, ignore_index=True)


# --- nested tuning (analyses/alternatives) -------------------------------------------------------------------
# A variant is tuned inside every outer fold on that fold's fitting part only, so the evaluation folds
# never choose its hyper-parameters.  Optuna TPE over m05's "wide" box; a trial fits each inner fold for
# 200 rounds and scores the pooled inner out-of-fold prediction every 5 rounds (CAST's global
# validation; spatial folds can hold one region only), keeping the best round count.

def sample_weights(frame: pd.DataFrame, scheme: str) -> np.ndarray | None:
    if scheme == "none":
        return None
    if scheme == "nse":  # NSE* (Kratzert et al. 2019): squared errors over the variance of their region
        w = 1 / frame.groupby("conus")["y"].transform("var")
    elif scheme == "group":  # every region x bed-type group carries the same total weight
        w = 1 / frame.groupby("group")["y"].transform("size")
    else:
        raise ValueError(f"unknown weights {scheme!r}")
    w = w.to_numpy(dtype=float)
    return w / w.mean()


def tuning_score(metric: str, frame: pd.DataFrame, predicted: np.ndarray) -> float:
    """Higher is better; a constant or exploding prediction scores -9999 as in m05."""

    o = frame["y"].to_numpy()
    with np.errstate(all="ignore"):
        if metric == "kge":
            s = kge_2009(o, predicted)
        elif metric == "rmse":
            s = -np.sqrt(np.mean((predicted - o) ** 2))
        elif metric == "rkge":  # mean of the CONUS and outside-CONUS KGE
            c = frame["conus"].to_numpy()
            s = (kge_2009(o[c], predicted[c]) + kge_2009(o[~c], predicted[~c])) / 2
        elif metric == "logloss":  # two-stage gate: predicted is P(gravel)
            t, p = frame["is_gravel"].to_numpy(), np.clip(predicted, 1e-6, 1 - 1e-6)
            s = np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
        else:
            raise ValueError(f"unknown metric {metric!r}")
    return -9999.0 if not np.isfinite(s) else float(s)


def inner_folds(frame: pd.DataFrame, scheme: str, network_latlon: np.ndarray, seed: int = SEED) -> np.ndarray:
    if scheme == "random":
        return random_folds(len(frame), seed=seed)
    latlon = frame[["latitude", "longitude"]].to_numpy()
    return knndm(latlon, nearest_km(network_latlon, latlon))[0]


def tune(frame: pd.DataFrame, features, metric: str, weights: str, folds: np.ndarray, trials: int = TRIALS,
         target: str = "y", extra: dict | None = None, seed: int = SEED):
    """Best parameters, round count and inner score; ``extra`` adds fixed parameters (the two-stage model's classifier)."""

    fixed = (extra or {}) | {"nthread": NTHREAD, "seed": seed}
    w = sample_weights(frame, weights)
    X, y = frame[features], frame[target].to_numpy()
    parts = []
    for f in np.unique(folds):
        fit, hold = folds != f, folds == f
        parts.append((hold, xgb.DMatrix(X[fit], label=y[fit], weight=None if w is None else w[fit], missing=np.nan),
                      xgb.DMatrix(X[hold], missing=np.nan)))

    def objective(trial) -> float:
        params = suggest_params(trial, "wide") | fixed
        predicted = np.empty((len(frame), len(ROUNDS)))
        for hold, dfit, dhold in parts:
            booster = xgb.train(params, dfit, num_boost_round=int(ROUNDS[-1]))
            for j, r in enumerate(ROUNDS):
                predicted[hold, j] = booster.predict(dhold, iteration_range=(0, int(r)))
        scores = [tuning_score(metric, frame, predicted[:, j]) for j in range(len(ROUNDS))]
        best = int(np.argmax(scores))
        trial.set_user_attr("rounds", int(ROUNDS[best]))
        return scores[best]

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    params = study.best_params | {"booster": "gbtree", "disable_default_eval_metric": 1} | fixed
    return params, study.best_trial.user_attrs["rounds"], study.best_value


def fit_tuned(fit: pd.DataFrame, hold: pd.DataFrame, features, spec: dict, network_latlon: np.ndarray):
    seed = spec.get("seed", SEED)
    folds = inner_folds(fit, spec["tuning"], network_latlon, seed)
    params, rounds, score = tune(fit, features, spec["metric"], spec["weights"], folds, spec.get("trials", TRIALS),
                                 seed=seed)
    w = sample_weights(fit, spec["weights"])
    booster = xgb.train(params, xgb.DMatrix(fit[features], label=fit["y"], weight=w, missing=np.nan), num_boost_round=rounds)
    return booster.predict(xgb.DMatrix(hold[features], missing=np.nan)), {"rounds": rounds, "inner_score": score, **params}


def nested_task(spec: dict, design: str, f: int, train: pd.DataFrame, fold: np.ndarray, features, network_latlon):
    """One outer fold of one variant; a regional variant tunes and fits CONUS and outside CONUS separately."""

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    fit, hold = train[fold != f].reset_index(drop=True), train[fold == f].reset_index(drop=True)
    predicted, records = np.full(len(hold), np.nan), []
    regions = ((True, "CONUS"), (False, "outside CONUS")) if spec.get("regional") else ((None, "all"),)
    for conus, label in regions:
        fit_r = fit if conus is None else fit[fit["conus"] == conus].reset_index(drop=True)
        hold_mask = np.ones(len(hold), bool) if conus is None else (hold["conus"] == conus).to_numpy()
        if not hold_mask.any():
            continue
        p, record = spec.get("fit", fit_tuned)(fit_r, hold[hold_mask], features, spec, network_latlon)
        predicted[hold_mask] = p
        for r in record if isinstance(record, list) else [record]:
            records.append({"design": design, "fold": f, "region": label, "n_fit": len(fit_r), **r})
    return design, f, predicted, records


def run_variant(spec: dict, train: pd.DataFrame, folds: pd.DataFrame, features, network_latlon: np.ndarray,
                designs=DESIGNS, n_jobs: int = N_JOBS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested out-of-fold predictions of one variant under each CV design, plus the tuned settings per fold."""

    tasks = [(design, f) for design in designs for f in range(K)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(nested_task)(spec, design, f, train, folds[f"fold_{design}"].to_numpy(), features, network_latlon)
        for design, f in tasks)
    frames, records = [], []
    for design in designs:
        fold = folds[f"fold_{design}"].to_numpy()
        predicted = np.full(len(train), np.nan)
        for d, f, p, rec in results:
            if d == design:
                predicted[fold == f] = p
                records += rec
        frames.append(pd.DataFrame({"design": design, "HYRIV_ID": train["HYRIV_ID"].to_numpy(), "fold": fold,
                                    "observed": train["y"].to_numpy(), "predicted": predicted}))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(records)


def network_sample_latlon(network: pd.DataFrame) -> np.ndarray:
    return network.sample(NETWORK_SAMPLE, random_state=SEED)[["lat", "lon"]].to_numpy(dtype=float)


# --- scores --------------------------------------------------------------------------------
def weighted_scores(o: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    w = np.ones(len(o)) if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    mo, mp = np.sum(w * o), np.sum(w * p)
    so, sp = np.sqrt(np.sum(w * (o - mo) ** 2)), np.sqrt(np.sum(w * (p - mp) ** 2))
    r = np.sum(w * (o - mo) * (p - mp)) / (so * sp)
    kge = 1 - np.sqrt((r - 1) ** 2 + (sp / so - 1) ** 2 + (mp / mo - 1) ** 2)
    hit = np.sum(w * ((o < SAND_LOG2) == (p < SAND_LOG2)))
    return {"n": len(o), "KGE": kge, "r": r, "RMSE": np.sqrt(np.sum(w * (p - o) ** 2)), "bias": mp - mo, "hit": hit}


def score_table(frame: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """One row per design x subset; frame is oof() output for one variant."""

    ctx = folds[["HYRIV_ID", "conus", "group", "ips_weight"]]
    rows = []
    for design, part in frame.groupby("design", sort=False):
        part = part.merge(ctx, on="HYRIV_ID", how="left")
        weighted = [(design, None)] + ([("random_ips", "ips_weight")] if design == "random" else [])
        for label, wcol in weighted:
            subsets = [("all", part), ("CONUS", part[part["conus"]]), ("outside CONUS", part[~part["conus"]])]
            subsets += [(g, part[part["group"] == g]) for g in GROUPS]
            for name, sub in subsets:
                w = None if wcol is None else sub[wcol].to_numpy()
                rows.append({"design": label, "subset": name,
                             **weighted_scores(sub["observed"].to_numpy(), sub["predicted"].to_numpy(), w)})
    return pd.DataFrame(rows)


def selection_metrics(part: pd.DataFrame) -> np.ndarray:
    """[pooled KGE, within-group RMSE (mean of the four groups), CONUS KGE, region-mean KGE]."""

    o, p = part["observed"].to_numpy(), part["predicted"].to_numpy()
    groups = part["group"].to_numpy()
    rmse = [np.sqrt(np.mean((p[groups == g] - o[groups == g]) ** 2)) for g in GROUPS]
    conus = part["conus"].to_numpy()
    k_conus, k_out = kge_2009(o[conus], p[conus]), kge_2009(o[~conus], p[~conus])
    return np.array([kge_2009(o, p), np.mean(rmse), k_conus, (k_conus + k_out) / 2])


METRIC_NAMES = ("pooled KGE", "within-group RMSE", "CONUS KGE", "region-mean KGE")


def paired_bootstrap(frame_a: pd.DataFrame, frame_b: pd.DataFrame | None, folds: pd.DataFrame, design: str,
                     resamples: int = BOOTSTRAP) -> pd.DataFrame:
    """Cluster bootstrap over 5-degree cells of the selection metrics (b - a if b is given, else a)."""

    ctx = folds[["HYRIV_ID", "conus", "group", "cell5"]]
    a = frame_a[frame_a["design"] == design].merge(ctx, on="HYRIV_ID")
    b = None if frame_b is None else frame_b[frame_b["design"] == design].merge(ctx, on="HYRIV_ID")
    if b is not None:
        assert (a["HYRIV_ID"].to_numpy() == b["HYRIV_ID"].to_numpy()).all()
    cells = a["cell5"].to_numpy()
    members = {c: np.flatnonzero(cells == c) for c in np.unique(cells)}
    keys = np.array(list(members))
    stat = lambda idx: selection_metrics(a.iloc[idx]) if b is None else \
        selection_metrics(b.iloc[idx]) - selection_metrics(a.iloc[idx])
    point = stat(np.arange(len(a)))
    rng = np.random.default_rng(SEED)
    draws = np.array([stat(np.concatenate([members[c] for c in rng.choice(keys, len(keys))]))
                      for _ in range(resamples)])
    return pd.DataFrame({"design": design, "metric": METRIC_NAMES, "estimate": point,
                         "se": draws.std(axis=0, ddof=1), "lo": np.quantile(draws, 0.025, axis=0),
                         "hi": np.quantile(draws, 0.975, axis=0)})


def save_variant(step: str, name: str, frame: pd.DataFrame, params: pd.DataFrame, folds: pd.DataFrame) -> None:
    """Products of one variant plus its QC: selection metrics and paired differences against B0 and E0."""

    frame.to_parquet(OUT / f"oof_{name}.parquet", index=False)
    params.to_csv(OUT / f"params_{name}.csv", index=False, float_format="%.5g")
    scores = score_table(frame, folds)
    scores.to_csv(OUT / f"scores_{name}.csv", index=False, float_format="%.4f")
    lines = [("variant", name)]
    for col in ("rounds", "max_depth", "max_features", "min_samples_leaf"):
        if col in params:
            values = params[col].dropna()
            lines.append((f"tuned {col} (median, min-max)", f"{values.median():g}, {values.min():g}-{values.max():g}"))
    for design in frame["design"].unique():
        for row in scores[(scores["design"] == design) & scores["subset"].isin(["all", "CONUS", *GROUPS])].itertuples():
            lines.append((f"{design} / {row.subset}", f"KGE {row.KGE:.3f}, r {row.r:.3f}, RMSE {row.RMSE:.3f}, bias {row.bias:+.3f}"))
        for ref in ("B0", "E0"):
            path = OUT / f"oof_{ref}.parquet"
            if ref == name or not path.exists():
                continue
            other = pd.read_parquet(path)
            if design not in set(other["design"]):
                continue
            diff = paired_bootstrap(other, frame, folds, design)
            for row in diff.itertuples():
                lines.append((f"{design} / {row.metric} minus {ref}", f"{row.estimate:+.3f} (SE {row.se:.3f})"))
    report_qc(step if step == name else f"{step}_{name}", f"{step} variant {name}", lines)
