# OBSCURA image features: per-chip statistics from the 14-band Sentinel-2 tifs.
# Run this cell BEFORE baseline.py. Writes /kaggle/working/img_feats.csv.
import glob, os
import numpy as np
import pandas as pd
import tifffile
from joblib import Parallel, delayed

DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
B = {b: i for i, b in enumerate(BANDS)}
SCL_I, CLD_I = 12, 13
SCL_CLASSES = {2: "dark", 3: "shadow", 4: "veg", 5: "bare", 6: "water",
               7: "unclass", 8: "cloud_med", 9: "cloud_high", 10: "cirrus", 11: "snow"}


def feats_one(sid):
    a = tifffile.imread(os.path.join(DATA, "images", f"{sid}.tif"))
    if a.shape[0] != 14:          # (H, W, 14) -> (14, H, W)
        a = np.moveaxis(a, -1, 0)
    a = a.astype(np.float32)
    refl = a[:12] * 1e-4
    scl, cld = a[SCL_I], a[CLD_I]
    f = {"sample_id": sid}

    clear = (cld < 40) & ~np.isin(scl, [3, 8, 9, 10]) & (refl[B["B2"]] > 0)
    f["img_clear_frac"] = clear.mean()
    f["img_cld_mean"] = cld.mean()
    for k, name in SCL_CLASSES.items():
        f[f"scl_{name}"] = (scl == k).mean()

    m = clear if clear.sum() >= 500 else (refl[B["B2"]] > 0)
    px = refl[:, m]                     # (12, n_pixels)
    if px.shape[1] == 0:
        return f
    for b, i in B.items():
        v = px[i]
        f[f"{b}_mean"], f[f"{b}_std"] = v.mean(), v.std()
        f[f"{b}_p10"], f[f"{b}_p90"] = np.percentile(v, [10, 90])

    # thermal / flare hotspots: SWIR is sensitive to very hot surfaces
    b11, b12, b8a = px[B["B11"]], px[B["B12"]], px[B["B8A"]]
    for b, v in (("B11", b11), ("B12", b12)):
        f[f"{b}_p99"], f[f"{b}_p999"] = np.percentile(v, [99, 99.9])
        f[f"{b}_max"] = v.max()
    nhi = (b12 - b11) / (b12 + b11 + 1e-6)          # hot pixels: B12 > B11
    f["hot_frac"] = ((nhi > 0.05) & (b12 > 0.25)).mean()
    f["hot_frac2"] = ((b12 > 0.5) & (b12 > b8a)).mean()
    f["nhi_p99"] = np.percentile(nhi, 99)
    f["nhi_max"] = nhi.max()
    # dark smoke/dust & bright-roof proxies
    vis = px[[B["B2"], B["B3"], B["B4"]]].mean(0)
    f["vis_p99"], f["vis_p1"] = np.percentile(vis, [99, 1])
    f["blue_red_ratio"] = px[B["B2"]].mean() / (px[B["B4"]].mean() + 1e-6)
    ndbi = (b11 - b8a) / (b11 + b8a + 1e-6)          # built-up index
    f["ndbi_mean"], f["ndbi_p90"] = ndbi.mean(), np.percentile(ndbi, 90)
    return f


if os.path.exists("/kaggle/working/img_feats.csv"):
    print("img_feats.csv already exists - skipping extraction")
else:
    ids = pd.concat([pd.read_csv(f"{DATA}/train.csv", usecols=["sample_id"], dtype=str),
                     pd.read_csv(f"{DATA}/test.csv", usecols=["sample_id"], dtype=str)])["sample_id"]
    print("chips:", len(ids), "| first shape:", tifffile.imread(f"{DATA}/images/{ids.iloc[0]}.tif").shape)
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(feats_one)(s) for s in ids)
    img = pd.DataFrame(rows)
    img.to_csv("/kaggle/working/img_feats.csv", index=False)
    print(img.shape)
    print(img.describe().T[["mean", "std", "min", "max"]].head(40))
