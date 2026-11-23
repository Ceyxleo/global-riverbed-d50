"""Model step 07 - SHAP importance of the final model.

The notebook plots ``shap_importance_df`` but never builds it (the frame comes from an earlier
session), so this step recreates it: TreeSHAP on the fitted booster, averaged over the rows it
was trained on.  ``shap.TreeExplainer`` on an xgboost booster is the same computation as
``booster.predict(pred_contribs=True)`` - checked here, they agree exactly.

It then describes the direction of each predictor's effect (Sect. 3.1 of the paper, Fig. S1): Spearman
rho between the predictor and its SHAP value on the same rows, overall and per region, and the share of
the SHAP variance that a monotone (isotonic) fit in the direction of rho explains.  The design matrix holds
Yeo-Johnson values, which are monotonic in the raw values, so both statistics are those of the raw predictor.

Products: output/model/shap_importance.csv   (per predictor: mean and summed |SHAP|, in log2 units)
          output/model/shap_dependence.csv   (per predictor: rank, mean |SHAP|, rho overall/CONUS/outside,
                                              monotone R2, mean SHAP of the lowest and highest decile)
          output/model/shap_values_fit.parquet (per fit reach: region, observed log2 D50, raw and SHAP value
                                              of the five most important predictors)
QC:      output/qc/m07.json + printed ranking

Run:  python scripts/m07_shap.py            # best model from m06's metrics
      python scripts/m07_shap.py --model model/model_kge_300_300.pkl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

from global_d50.modeling import (
    MODEL_DIR,
    REGION_CONUS,
    RIVERATLAS,
    SHAP_IMPORTANCE,
    TrainedModel,
    best_model_path,
    mask_sentinels,
    observation_context,
    training_rows,
)
from global_d50.util import report_qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="model pickle (default: best held-out KGE in m06)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.model or best_model_path()
    model = TrainedModel.load(path)

    X = model.X_train[model.features]
    values = shap.TreeExplainer(model.booster).shap_values(X)

    importance = (
        pd.DataFrame(
            {
                "feature": model.features,
                "shap_mean": np.abs(values).mean(axis=0),
                "shap_sum": np.abs(values).sum(axis=0),
            }
        )
        .sort_values("shap_mean", ascending=False)
        .reset_index(drop=True)
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(SHAP_IMPORTANCE, index=False)

    lines: list[tuple[str, object]] = [
        ("model", path.name),
        ("rows explained (inner train split)", len(X)),
        ("predictors", len(model.features)),
        ("mean |SHAP| covers this much of the spread", f"{importance['shap_mean'].sum():.3f} log2 units"),
    ]
    for row in importance.itertuples():
        lines.append((f"  {row.feature}", f"mean |SHAP| {row.shap_mean:.4f}"))
    lines.append(("product", SHAP_IMPORTANCE.relative_to(MODEL_DIR.parents[1]).as_posix()))
    table = dependence(model)
    for row in table.itertuples():
        lines.append((f"  {row.feature}: Spearman rho all / CONUS / outside",
                      f"{row.spearman_rho:+.2f} / {row.rho_conus:+.2f} / {row.rho_outside:+.2f}"))
    lines.append(("products", "output/model/shap_dependence.csv, output/model/shap_values_fit.parquet"))
    report_qc("m07", "SHAP importance and dependence of the final model", lines)


def dependence(model: TrainedModel) -> pd.DataFrame:
    """Direction of each predictor's SHAP dependence on the rows the model was fitted on."""

    feats = model.features
    X = model.X_train[feats]
    matrix = xgb.DMatrix(X, missing=np.nan)
    contribs = model.booster.predict(matrix, pred_contribs=True, iteration_range=(0, model.best_iteration + 1))
    shap_values = pd.DataFrame(contribs[:, :-1], columns=feats, index=X.index)
    pred = model.booster.predict(matrix, iteration_range=(0, model.best_iteration + 1))
    assert np.allclose(contribs.sum(axis=1), pred, atol=1e-3)

    importance = pd.read_csv(SHAP_IMPORTANCE).set_index("feature")["shap_mean"]
    assert np.allclose(shap_values.abs().mean().loc[importance.index], importance, atol=1e-4), "SHAP values differ"
    ids = training_rows(feats).loc[X.index, "HYRIV_ID"].to_numpy()
    region = pd.DataFrame({"HYRIV_ID": ids}).merge(observation_context(), on="HYRIV_ID", how="left")["region"]
    conus = (region == REGION_CONUS).to_numpy()
    rows = []
    for rank, name in enumerate(importance.index, start=1):
        ok = X[name].notna().to_numpy()
        x, s = X[name].to_numpy()[ok], shap_values[name].to_numpy()[ok]
        rho = spearmanr(x, s).statistic
        fit = IsotonicRegression(increasing=bool(rho >= 0)).fit_transform(x, s)
        r2 = 1 - ((s - fit) ** 2).sum() / ((s - s.mean()) ** 2).sum()
        decile = pd.qcut(pd.Series(x).rank(method="first"), 10, labels=False).to_numpy()
        rows.append({"feature": name, "rank": rank, "shap_mean": importance[name], "n": int(ok.sum()),
                     "spearman_rho": rho, "sign": "+" if rho > 0 else "−", "monotone_r2": r2,
                     "rho_conus": spearmanr(x[conus[ok]], s[conus[ok]]).statistic,
                     "rho_outside": spearmanr(x[~conus[ok]], s[~conus[ok]]).statistic,
                     "shap_lowest_decile": s[decile == 0].mean(), "shap_highest_decile": s[decile == 9].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(MODEL_DIR / "shap_dependence.csv", index=False)

    top5 = list(importance.index[:5])
    raw = pq.read_table(RIVERATLAS, columns=["HYRIV_ID", *top5],
                        filters=[("HYRIV_ID", "in", ids.tolist())]).to_pandas()
    mask_sentinels(raw, top5)
    out = pd.DataFrame({"HYRIV_ID": ids, "log2_d50_obs": model.y_train.loc[X.index].to_numpy()})
    out["region"] = region.to_numpy()
    out = out.merge(raw.rename(columns={c: f"{c}_raw" for c in top5}), on="HYRIV_ID", how="left")
    for name in top5:
        out[f"{name}_shap"] = shap_values[name].to_numpy()
    assert len(out) == len(X) and out["region"].notna().all() and out[f"{top5[0]}_raw"].notna().any()
    out[["HYRIV_ID", "region", "log2_d50_obs", *[f"{c}_{k}" for c in top5 for k in ("raw", "shap")]]].to_parquet(
        MODEL_DIR / "shap_values_fit.parquet", index=False)
    return table


if __name__ == "__main__":
    main()
