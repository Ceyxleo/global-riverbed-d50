"""Table S7: one model per region instead of one pooled model (variant R_reg).

R_reg tunes and fits a CONUS-only model on the CONUS reaches of each outer fitting part and an
outside-CONUS model on the rest (KGE, no weights, random inner folds - the baseline's settings), and
predicts each withheld reach with its own region's model, scored against the pooled baseline B0 on exactly
the same folds (global_d50.cv).

Products: output/cv/{oof,params,scores}_R_reg.{parquet,csv}   QC: output/qc/x03_R_reg.json
Run:  python analyses/alternatives/x03_regional.py      (needs m11's folds; about 5 minutes)
"""
from __future__ import annotations

import time

import pandas as pd  # noqa: E402

from global_d50 import cv as x01  # noqa: E402  (the CV designs and scoring of m11)

SPEC = {"metric": "kge", "weights": "none", "tuning": "random", "regional": True}


def main() -> None:
    model = x01.TrainedModel.load(x01.E0_MODEL)
    train = x01.training_frame(model.features)
    folds = pd.read_parquet(x01.OUT / "folds.parquet")
    assert (folds["HYRIV_ID"].to_numpy() == train["HYRIV_ID"].to_numpy()).all()
    network = x01.network_sample_latlon(x01.network_points())
    start = time.time()
    frame, params = x01.run_variant(SPEC, train, folds, model.features, network)
    print(f"[x03] R_reg: {time.time() - start:.0f} s", flush=True)
    x01.save_variant("x03", "R_reg", frame, params, folds)


if __name__ == "__main__":
    main()
