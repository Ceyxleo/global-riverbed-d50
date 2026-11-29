# Global riverbed median grain size (D50): observations and a map for 8.5 million river reaches

Version 1.0 (November 2026).  Data record of

> Gerasimova, K. A., Li, L., Li, H.-Y., Rahaman, A. Z., Papanicolaou, A. N., and Leung, L. R.: A global
> riverbed median grain-size (D50) map for 8.5 million reaches, Earth Syst. Sci. Data (in preparation), 2026.

Code: <https://github.com/Ceyxleo/global-riverbed-d50>, version 1.0.0 archived at <https://doi.org/10.5281/zenodo.24644502>.
Correspondence: Hong-Yi Li (hol525@lehigh.edu).

## What is here

Two data products and what is needed to rebuild them.

1. **Observations.**  3,202 observed riverbed D50 values, one per reach of the HydroRIVERS v1.0 network:
   2,206 in the contiguous United States (CONUS) from sieve analyses of the U.S. Geological Survey (USGS) and
   the U.S. Army Corps of Engineers (USACE), and 996 in 38 other countries, digitized from 96 published
   sources.  The sample sites behind them are given before matching to the river network.
2. **Map.**  Predicted D50 for all 8,477,883 HydroRIVERS reaches from an XGBoost model with 19 predictors
   from RiverATLAS v1.0, with, for every reach, a dissimilarity index (DI) and an applicability level that
   say which cross-validated accuracy applies there.

On the 961 evaluation observations, never used for fitting, early stopping, tuning or predictor selection,
the model reaches a Kling–Gupta efficiency (KGE) of 0.73, r = 0.78 and R² = 0.60 (log2 D50); 0.85 outside
CONUS and 0.42 within it.  Much of this skill lies in separating sand-bed from gravel-bed reaches.  These
scores describe reaches near sampled rivers; the applicability levels give the accuracy farther away:

| Level | DI | Cross-validation design | KGE inside | Share of the network |
|---|---|---|---|---|
| 1 | ≤ 0.3841 | random 5-fold | 0.77 | 23.7 % |
| 1–2 | ≤ 0.6418 | 5° blocks | 0.58 | 76.3 % |
| 1–3 | ≤ 0.7683 | kNNDM (withheld reaches as far from the fitting data as most of the network) | 0.36 | 90.7 % |
| 0 | > 0.7683 | outside all three | – | 9.3 % |

The map is best suited to telling sand-bed from gravel-bed reaches and to first-order D50 estimates where no
observations exist.  It does not replace measurements for site-specific design.

## Files

| File | Contents |
|---|---|
| `D50_observations.csv` | the 3,202 observations: HYRIV_ID, position, D50 (mm), region, country, source, split (training 1,568 / testing 673 / evaluation 961) |
| `D50_sample_sites_CONUS.csv` | the 3,346 U.S. sample sites with a valid D50 (2,892 USGS stations, 454 USACE samples) before matching: D50, number of samples, NHDPlus flowline, HydroRIVERS reach, and where the matching stopped for the 695 that were not used |
| `D50_sample_sites_outside_CONUS.csv` | the 1,257 sample sites from the published sources before matching (996 observations after) |
| `D50_sources.csv` | the published sources (Table S1 of the paper): counts of samples, sample sites and observations, full references and DOIs |
| `D50_predictions.parquet` | all 8,477,883 reaches: HYRIV_ID, predicted D50 (mm and log2 µm), DI, applicability level |
| `model.zip` | the final model in XGBoost's JSON format (`final_model.json`), a model card (`model_card.md`: predictors, transformation, training, accuracy, how to predict), and tables of predictors, hyperparameters, transformation, performance, applicability thresholds and error against DI |
| `reproduction_inputs.zip` | the inputs of the code apart from the HydroSHEDS products, the design matrices and the cross-validation folds (below) |
| `data_dictionary.csv` | every column of every table above: type, unit, meaning, missing values |
| `LICENSE.txt` | licence of this record and of the parts derived from other datasets |

Coordinates are WGS 84 (EPSG:4326).  D50 is in mm in the tables; the model works with log2 of D50 in µm.
Missing values are empty cells (CSV) or nulls (Parquet); `data_dictionary.csv` says where they occur.

**Terms.**  A *sample* is one grain-size analysis.  A *sample site* is a location with one or more samples (a
USGS station, a USACE sample location, or a site in a published source) and carries the mean D50 of its
samples.  An *observation* is the D50 of one HydroRIVERS reach, the mean of the sample sites matched to it.
The model was trained and evaluated on the observations.

## Use

```python
import pandas as pd

pred = pd.read_parquet("D50_predictions.parquet")          # needs pyarrow; 8,477,883 rows, ~0.3 GB in memory
obs = pd.read_csv("D50_observations.csv")
sand = pred.loc[pred["d50_mm"] < 2]                         # sand-bed reaches by the map
near = pred.loc[pred["aoa_level"].between(1, 2)]            # within the 5° block range
```

In R: `arrow::read_parquet("D50_predictions.parquet")`.

**Maps and GIS.**  The predictions are keyed by `HYRIV_ID`, the reach identifier of HydroRIVERS v1.0.  The
HydroRIVERS geometry is not included: it is distributed by HydroSHEDS under its own licence, which does not
allow passing it on under CC BY 4.0.  Download HydroRIVERS v1.0 (`HydroRIVERS_v10.gdb.zip`,
<https://www.hydrosheds.org/products/hydrorivers>) and join on `HYRIV_ID`, or run the script of the code
repository, which writes a GeoPackage of all reaches with the columns of `D50_predictions.parquet`:

```bash
python scripts/make_geopackage.py D50_predictions.parquet HydroRIVERS_v10.gdb
```

**The model.**  `model.zip` holds the model and its card.  The transformed values of the 19 predictors for
every reach are in `reproduction_inputs.zip` (`design_matrices/network_predictors.parquet`), so the map and
the DI can be recomputed without RiverATLAS; the model card shows how.

## Reproduction

`reproduction_inputs.zip` unzips into the data directory of the code repository:

```
input/attributes_info_all.csv           which RiverATLAS columns are candidate predictors, with descriptions
input/usace_bedsediment_data.csv        the 459 USACE grain-size distributions (Gaines and Priestas, 2016)
input/global_d50_before_merged.csv      the 1,257 sample sites outside CONUS
input/global_d50_after_merged.csv       their match to 996 HydroRIVERS reaches (made by hand in QGIS)
output/usgs/2026-07-28/                 the USGS Water Quality Portal download of 28 July 2026
work/comid_cache.csv                    the USGS NLDI answers (NHDPlus flowline) for the 3,346 U.S. sample sites
work/nhd_flowlines.parquet              the matched NHDPlus flowlines from the USGS Geospatial Fabric
design_matrices/                        observations.csv (the 3,202 with their split); train.parquet
                                        (the 2,241 training and testing observations) and test.parquet
                                        (the 961 evaluation observations): D50 and the 193 design columns,
                                        146 transformed attributes and the one-hot classes of 10
                                        categorical ones (design_columns.json); transform_params.csv (the
                                        146 transformations); network_predictors.parquet (the 19
                                        predictors of the final model for every reach)
cv/                                     folds of the three cross-validation designs and the out-of-fold
                                        predictions of the final model (code step m11)
```

With these files, RiverATLAS v1.0 (<https://www.hydrosheds.org/hydroatlas>, converted once with
`scripts/prepare_riveratlas.py`) and HydroRIVERS v1.0, `run_all.sh` of the code repository rebuilds the
observations, the model, the map, the DI and the applicability levels.  The web services the code would
otherwise query (Water Quality Portal, NLDI, Geospatial Fabric) change over time, so their answers are
archived here (only the 12 flowlines that the Geospatial Fabric has no record of are queried again).  In the code's names, `test.parquet` and the `*_val` columns of `metrics.csv` refer to the
evaluation observations, and "inner test" to the testing split.

## Sources and licences

This record is licensed under CC BY 4.0, with the exceptions listed in `LICENSE.txt`: the predictor values in
`reproduction_inputs.zip/design_matrices/` are derived from RiverATLAS v1.0 and keep the licence RiverATLAS
gives each column (CC BY 4.0 or ODbL 1.0).  When using the observations, please cite the paper and, for the
observations of a given source, the original publication in `D50_sources.csv`.

- USGS: Water Quality Portal (<https://www.waterqualitydata.us>), NLDI and the Geospatial Fabric (NHDPlus
  v2); U.S. public domain.
- USACE: Gaines and Priestas (2016), cited in the paper.
- HydroRIVERS v1.0: Lehner, B. and Grill, G.: Global river hydrography and network routing: baseline data and
  new approaches to study the world's large river systems, Hydrol. Process., 27, 2171–2186,
  https://doi.org/10.1002/hyp.9740, 2013.  Not included.
- RiverATLAS v1.0: Linke, S., Lehner, B., Ouellet Dallaire, C., Ariwi, J., Grill, G., Anand, M., Beames, P.,
  Burchard-Levine, V., Maxwell, S., Moidu, H., Tan, F., and Thieme, M.: Global hydro-environmental sub-basin and
  river reach characteristics at high spatial resolution, Sci. Data, 6, 283,
  https://doi.org/10.1038/s41597-019-0300-6, 2019.  Only the transformed predictor values are included.
