# OBSCURA: Site-Grouped LightGBM with Sentinel-2 Image Statistics

My solution to the **OBSCURA Satellite AI Research Challenge** (Kaggle + Devpost, Nov 2026). The task: predict five atmospheric targets at industrial facilities the model has never seen, using Sentinel-2 image chips plus weather, terrain and spectral-index features.

![Overview](media/gallery_1_overview.png)

**Final private leaderboard: 0.9014 masked MCRMSE, rank 50** (9 places higher than on the public LB; constant baseline 1.0158). Public LB: 1.1174.

| Link | |
| --- | --- |
| Kaggle notebook (reproduces v3) | [obscura-lightgbm-baseline-site-grouped-cv](https://www.kaggle.com/code/tuanfelixnguyen/obscura-lightgbm-baseline-site-grouped-cv) |
| Research write-up (PDF) | [report/OBSCURA_Research_Writeup_NguyenVoDuyTuan.pdf](report/OBSCURA_Research_Writeup_NguyenVoDuyTuan.pdf) |
| Demo video | [YouTube](https://youtu.be/WAuHcOA7xvU) |
| Kaggle profile | [tuanfelixnguyen](https://www.kaggle.com/tuanfelixnguyen) |

## Problem

Each sample is one industrial site during one observation window. There are five targets, all released as z-scores, so predicting the train mean scores about 1.0:

| Target | Meaning |
| --- | --- |
| `t_ch4` | Methane enhancement (site minus background) |
| `t_no2` | NO2 enhancement |
| `t_co` | CO enhancement |
| `t_aai` | Absorbing aerosol index (smoke, dust) |
| `t_firms` | Fire and flare thermal intensity |

Missing targets are not scored. Train, public test and private test contain **different facilities and different time periods**, so the model has to generalize to new sites rather than memorize the ones it has seen.

## Approach

![Pipeline](media/gallery_3_pipeline.png)

1. **Image features** (`image_features.py`): every 14-band chip is cloud-masked (cloud probability < 40, SCL not cloud, shadow or cirrus). Each chip is then reduced to 75 statistics:
   - band mean, std, p10 and p90 for B1–B12
   - scene-class fractions
   - **SWIR B11/B12 hotspot** percentiles and maxima, which catch flares and furnaces
   - smoke and built-up proxies
2. **Model** (`baseline.py`): one LightGBM per target, trained only on rows where that target is present. It is validated with **5-fold GroupKFold on `site_key`** and uses strong regularization.
3. **Shrinkage**: each target's prediction becomes `w * model + (1 - w) * train_mean`, with `w` chosen on out-of-fold RMSE. A target the model cannot generalize falls back to the mean.

## Results

| Version | Change | CV (site-grouped) | Public LB (17%) | Private LB (83%) |
| --- | --- | --- | --- | --- |
| Constant | predict train mean (0) | ~1.000 | 1.1452 | 1.0158 |
| v1 | LightGBM, 28 tabular features | 0.9176 | 1.1681 | 0.9114 |
| v2 | + humidity fix, stronger regularization, shrinkage | 0.9073 | 1.1561 | 0.9085 |
| **v3 (final)** | **+ 75 Sentinel-2 image features** | **0.8993** | **1.1174** | **0.9014** |
| v4 (late, not selected) | + pseudo-site smoothing (`smoothing.py`) | 0.8972 | 1.1219 | 0.9017 |

**Site-grouped CV predicted the private leaderboard almost exactly** (v3: CV 0.899 vs private 0.901), and it ranked v1 < v2 < v3 in the same order. The public LB was only 17% of the test set; it sat about 0.22 higher and was noisy. v4 grouped test rows into pseudo-sites by (elevation, slope). Those groups were impure: 81 real sites collapsed into 29 groups. Its small CV gain did not carry over to the private set.

![Per-target RMSE](media/gallery_2_rmse_chart.png)

Key findings:

- Image features improved the public LB **5x more than CV** (−0.039 vs −0.008), which suggests they transfer across facilities.
- SWIR hotspot features made `t_firms` beat the constant baseline on unseen sites (0.982 vs 1.000).
- `t_aai` is the most predictable target (RMSE 0.595). `t_ch4` stays at the baseline: 65% of its labels are missing.

## How to run

The code expects the Kaggle environment, with the OBSCURA competition data attached as input.

1. Create a Kaggle notebook and attach the OBSCURA competition data.
2. Cell 1: paste `image_features.py`. It writes `/kaggle/working/img_feats.csv` in about 5.4 minutes on CPU.
3. Cell 2: paste `baseline.py`. It trains the models, prints CV scores and writes `submission.csv`.

Without cell 1, `baseline.py` runs on tabular features only (this is v2).

Dependencies: `lightgbm`, `scikit-learn`, `pandas`, `numpy`, `tifffile`, `joblib` (all preinstalled on Kaggle). No external data and no pretrained models were used.

## Data notice

This repository contains **no competition data**: no CSVs, image chips, targets, derived features or predictions. Under the competition rules, the dataset may only be accessed through the [OBSCURA Kaggle competition](https://www.kaggle.com/competitions/obscura).
