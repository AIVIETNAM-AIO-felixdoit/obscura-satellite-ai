# OBSCURA v4: pseudo-site smoothing. Run AFTER baseline.py in the same session
# (uses train, test, oof, test_raw, TARGETS, sub). Targets are shifted per site, so
# rows of the same site should get similar predictions. elevation and slope are
# static per chip/site, so (elevation, slope) groups rows into pseudo-sites without
# using any identifier. Blend weights are chosen on site-grouped out-of-fold RMSE.
import shutil
import numpy as np
import pandas as pd

shutil.copy("submission.csv", "submission_v3.csv")


def pkey(df):
    return df["elevation"].round(3).astype(str) + "_" + df["slope"].round(3).astype(str)


train["pkey"], test["pkey"] = pkey(train), pkey(test)

# how well do pseudo-sites match real sites in train?
sites_per_key = train.groupby("pkey")["site_key"].nunique()
keys_per_site = train.groupby("site_key")["pkey"].nunique()
pure_rows = train["pkey"].map(sites_per_key).eq(1).mean()
print(f"train: {train.site_key.nunique()} sites, {train.pkey.nunique()} pseudo-sites | "
      f"rows in single-site keys: {pure_rows:.1%} | sites split over >1 key: {(keys_per_site > 1).mean():.1%}")
print(f"test: {test.pkey.nunique()} pseudo-sites, mean rows/pseudo-site {len(test) / test.pkey.nunique():.1f}")

grid = np.round(np.arange(0, 1.01, 0.1), 1)
final_test = pd.DataFrame(index=test.index)
before, after = {}, {}
for t in TARGETS:
    mk = train[t].notna()
    y, p, mu = train.loc[mk, t], oof.loc[mk, t], train[t].mean()
    gm = p.groupby(train.loc[mk, "pkey"]).transform("mean")
    best = (np.inf, 1.0, 1.0)
    for a in grid:              # a = weight on own row, (1-a) on pseudo-site mean
        s = a * p + (1 - a) * gm
        for w in grid:          # w = shrink toward train mean
            r = np.sqrt(np.mean((y - (w * s + (1 - w) * mu)) ** 2))
            if r < best[0]:
                best = (r, a, w)
            if a == 1.0 and w == best_w[t]:
                before[t] = r
    after[t], a, w = best
    tg = test_raw[t].groupby(test["pkey"]).transform("mean")
    final_test[t] = w * (a * test_raw[t] + (1 - a) * tg) + (1 - w) * mu
    print(f"{t}: v3={before[t]:.5f} -> v4={after[t]:.5f}  (row weight a={a}, shrink w={w})")

print("CV MCRMSE v3:", round(np.mean(list(before.values())), 5),
      "| v4 smoothed:", round(np.mean(list(after.values())), 5))

final_test["sample_id"] = test["sample_id"].values
out = sub[["sample_id"]].merge(final_test, on="sample_id", how="left")
for t in TARGETS:
    out[t] = out[t].replace([np.inf, -np.inf], np.nan).fillna(train[t].mean())
assert len(out) == len(sub) and np.isfinite(out[TARGETS].values).all()
out.to_csv("submission.csv", index=False)
print("wrote submission.csv (v4); v3 kept as submission_v3.csv")
