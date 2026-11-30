# OBSCURA baseline: LightGBM per target on the tabular features,
# validated with GroupKFold on site_key. Paste into a Kaggle notebook cell
# (competition data attached) and run. Writes submission.csv.
import glob, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

TARGETS = ["t_ch4", "t_no2", "t_co", "t_aai", "t_firms"]
N_FOLDS = 5
SEED = 42

# ---- locate data ----
train_path = glob.glob("/kaggle/input/**/train.csv", recursive=True)[0]
data_dir = os.path.dirname(train_path)
print("data dir:", data_dir)
train = pd.read_csv(os.path.join(data_dir, "train.csv"), dtype={"sample_id": str})
test = pd.read_csv(os.path.join(data_dir, "test.csv"), dtype={"sample_id": str})
sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), dtype={"sample_id": str})
print(train.shape, test.shape, sub.shape)
print(train.columns.tolist())

# ---- optional image features from image_features.py ----
IMG_FEATS = "/kaggle/working/img_feats.csv"
if os.path.exists(IMG_FEATS):
    img = pd.read_csv(IMG_FEATS, dtype={"sample_id": str})
    img = img.drop(columns=[c for c in img.columns if c != "sample_id" and c in train.columns])
    train = train.merge(img, on="sample_id", how="left")
    test = test.merge(img, on="sample_id", how="left")
    print("merged image features:", img.shape[1] - 1)

# ---- features: numeric columns only, no targets / identifiers ----
def is_id_like(c):
    c = c.lower()
    return c in ("sample_id", "site_key", "index") or c.endswith("_id") or c.endswith("_key")

features = [
    c for c in test.columns
    if c not in TARGETS and not is_id_like(c) and pd.api.types.is_numeric_dtype(test[c])
]
print(f"{len(features)} features")
print("target missing rate:\n", train[TARGETS].isna().mean())

groups = train["site_key"].values
params = dict(
    objective="regression", learning_rate=0.02, num_leaves=7, min_child_samples=50,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
    n_estimators=3000, random_state=SEED, verbose=-1,
)

oof = pd.DataFrame(np.nan, index=train.index, columns=TARGETS)
test_pred = pd.DataFrame(0.0, index=test.index, columns=TARGETS)
gkf = GroupKFold(n_splits=N_FOLDS)

for t in TARGETS:
    mask = train[t].notna().values
    X, y, g = train.loc[mask, features], train.loc[mask, t], groups[mask]
    idx = np.where(mask)[0]
    for fold, (tr, va) in enumerate(gkf.split(X, y, g)):
        m = lgb.LGBMRegressor(**params)
        m.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof.iloc[idx[va], TARGETS.index(t)] = m.predict(X.iloc[va])
        test_pred[t] += m.predict(test[features]) / N_FOLDS

# ---- masked MCRMSE on out-of-fold predictions ----
rmses = {}
for t in TARGETS:
    mk = train[t].notna()
    rmses[t] = np.sqrt(np.mean((train.loc[mk, t] - oof.loc[mk, t]) ** 2))
print("per-target RMSE:", {k: round(v, 5) for k, v in rmses.items()})
print("CV MCRMSE (site-grouped):", round(np.mean(list(rmses.values())), 5))

# ---- shrink each target toward its train mean; weight chosen on OOF ----
# w=0 -> constant mean prediction, w=1 -> raw model. Protects targets the
# model cannot generalize (e.g. RMSE > constant baseline on unseen sites).
test_raw = test_pred.copy()   # unshrunk test predictions (used by smoothing.py)
best_w, final_rmses = {}, {}
for t in TARGETS:
    mk = train[t].notna()
    y, p, mu = train.loc[mk, t], oof.loc[mk, t], train[t].mean()
    scores = {w: np.sqrt(np.mean((y - (w * p + (1 - w) * mu)) ** 2))
              for w in np.round(np.arange(0, 1.01, 0.1), 1)}
    best_w[t] = min(scores, key=scores.get)
    final_rmses[t] = scores[best_w[t]]
    print(f"{t}: const RMSE={scores[0.0]:.5f}  model={scores[1.0]:.5f}  "
          f"best w={best_w[t]} -> {final_rmses[t]:.5f}")
    test_pred[t] = best_w[t] * test_pred[t] + (1 - best_w[t]) * mu
print("CV MCRMSE after shrinkage:", round(np.mean(list(final_rmses.values())), 5))

# ---- submission ----
test_pred["sample_id"] = test["sample_id"].values
out = sub[["sample_id"]].merge(test_pred, on="sample_id", how="left")
for t in TARGETS:  # safety: no NaN / inf
    out[t] = out[t].replace([np.inf, -np.inf], np.nan).fillna(train[t].median())
assert len(out) == len(sub) and np.isfinite(out[TARGETS].values).all()
out.to_csv("submission.csv", index=False)
print(out.head())
