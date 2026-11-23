"""Table S7 (x07): every alternative side by side and the selection rule fixed before the tests.

Rule: under the kNNDM design an alternative beats the baseline B0 if its within-group RMSE (mean over CONUS
sand, CONUS gravel, outside sand, outside gravel) is lower by more than one paired cluster-bootstrap SE and
its pooled KGE is not lower by more than one SE.  The bootstrap only covers the reaches; B0 rerun with seeds
43 and 44 shows how far tuning noise alone moves the same numbers, so a pass smaller than that spread is
flagged.  The evaluation reaches are not used.

Product: output/cv/explore_summary.csv     QC: output/qc/x07.json
Run:  python analyses/alternatives/x07_summary.py      (after x03-x06)
"""

from __future__ import annotations

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from global_d50 import cv as x01  # noqa: E402  (the CV designs and scoring of m11)
from global_d50.util import report_qc  # noqa: E402

OUT = x01.OUT
SEEDS = ("B0", "B0_s43", "B0_s44")
LABELS = {
    "E0": "paper model, fixed parameters", "B0": "baseline, nested tuning (KGE, random inner folds)",
    "B0_t100": "B0 with 100 trials", "B0_s43": "B0 seed 43", "B0_s44": "B0 seed 44",
    "M_rmse": "tuned on RMSE", "M_rkge": "tuned on mean regional KGE", "W_nse": "weights 1/regional variance",
    "W_grp": "four groups weighted equally", "T_kge": "kNNDM tuning, KGE", "T_rmse": "kNNDM tuning, RMSE",
    "T_rmse_grp": "kNNDM tuning, RMSE, group weights", "R_reg": "one model per region",
    "X_mix": "two-stage gate + sand/gravel experts", "X_mix_T": "two-stage, kNNDM tuning", "X_rf": "random forest",
    "S8": "top 8 predictors", "S10": "top 10 predictors", "S12": "top 12 predictors", "S15": "top 15 predictors",
}


def main() -> None:
    folds = pd.read_parquet(OUT / "folds.parquet")
    oof = {v: pd.read_parquet(OUT / f"oof_{v}.parquet") for v in LABELS if (OUT / f"oof_{v}.parquet").exists()}
    b0 = oof["B0"]
    rows = []
    for v, frame in oof.items():
        for design in frame["design"].unique():
            own = x01.paired_bootstrap(frame, None, folds, design).set_index("metric")
            row = {"variant": v, "label": LABELS[v], "design": design}
            row |= {m: own.loc[m, "estimate"] for m in x01.METRIC_NAMES}
            if v != "B0" and design in set(b0["design"]):
                diff = x01.paired_bootstrap(b0, frame, folds, design).set_index("metric")
                for m in x01.METRIC_NAMES:
                    row[f"d {m}"], row[f"se {m}"] = diff.loc[m, "estimate"], diff.loc[m, "se"]
            rows.append(row)
    table = pd.DataFrame(rows)

    knn = table[table["design"] == "knndm"].set_index("variant")
    seed_spread = {m: float(knn.loc[[s for s in SEEDS if s in knn.index], m].max()
                            - knn.loc[[s for s in SEEDS if s in knn.index], m].min()) for m in x01.METRIC_NAMES}
    passed = (knn["d within-group RMSE"] < -knn["se within-group RMSE"]) & (knn["d pooled KGE"] >= -knn["se pooled KGE"])
    knn["passes rule"] = passed
    knn["beyond seed spread"] = passed & (-knn["d within-group RMSE"] > seed_spread["within-group RMSE"])
    table = table.merge(knn[["passes rule", "beyond seed spread"]].reset_index().assign(design="knndm"),
                        on=["variant", "design"], how="left")
    table.to_csv(OUT / "explore_summary.csv", index=False, float_format="%.4f")

    lines = [("variants", len(oof)), ("B0 seed spread under kNNDM (max - min over seeds 42-44)",
                                      ", ".join(f"{m} {s:.3f}" for m, s in seed_spread.items()))]
    for v, r in knn.sort_values("within-group RMSE").iterrows():
        d = "" if v == "B0" else (f"; vs B0 dRMSE {r['d within-group RMSE']:+.3f} (SE {r['se within-group RMSE']:.3f}), "
                                  f"dKGE {r['d pooled KGE']:+.3f} (SE {r['se pooled KGE']:.3f})")
        lines.append((f"kNNDM {v}", f"KGE {r['pooled KGE']:.3f}, within RMSE {r['within-group RMSE']:.3f}, "
                                    f"CONUS KGE {r['CONUS KGE']:.3f}{d}; passes {bool(r['passes rule'])}, "
                                    f"beyond seed spread {bool(r['beyond seed spread'])}"))
    lines.append(("variants passing the rule", ", ".join(knn.index[knn["passes rule"]]) or "none"))
    report_qc("x07", "alternatives and the selection rule (kNNDM)", lines)


if __name__ == "__main__":
    main()
