# %% [markdown]
# # Njalgies December 2026: weight, fat class and fat maps from the scans
#
# This notebook runs **after** `december_analysis.ipynb`: it reads that notebook's results (one folder per scan with
# the outline and the carcass spectrum, and `tables/measures_per_scan.csv`) and asks three questions.
#
# | Section | Question |
# |---|---|
# | 1 | Paths and settings |
# | 2 | Weight: how well does the picture alone give the carcass weight? |
# | 3 | Fat class: how well does the spectrum give the grader's fat class? |
# | 4 | Fat map: where on each carcass is the fat, and how much of the surface does it cover? |
# | 5 | Meat class (conformation) from shape and fat |
# | 6 | Animal type: male (oxe, tjur) or female (vaja) |
# | 7 | Calf or adult from the picture alone |
# | 8 | Where the fat sits along the carcass |
# | 9 | Summary |
#
# **How models are tested.** Every number is *leave-one-out*: each carcass is predicted by a model fitted on all the
# others, so no carcass helps predict itself. Days are kept apart (day 1 = chilled, ultimate pH; day 2 = fresh), and
# for fat class calves and adults too, because calf against adult alone explains much of weight and fat class.
#
# Section 4 reads the raw scans again (about 2 s per scan). It saves each scan as it goes and continues where it
# stopped if run again.

# %% [markdown]
# ## 1. Paths and settings

# %%
import os
import json
import time
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from scipy.signal import savgol_filter
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import LeaveOneOut, KFold, cross_val_predict

warnings.filterwarnings("ignore", category=UserWarning)


def find_data_root():
    if os.environ.get("NJALGIES_DATA_ROOT"):
        return Path(os.environ["NJALGIES_DATA_ROOT"])
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / "2026-12-03 and 04 Njalgies dataset").exists():
            return p
    usual = Path.home() / "OneDrive - Luleå University of Technology" / "Desktop" / "PostDoc" / "DataSets"
    if (usual / "2026-12-03 and 04 Njalgies dataset").exists():
        return usual
    raise FileNotFoundError("Could not find the 'DataSets' folder: set DATA_ROOT by hand in this cell.")


DATA_ROOT = find_data_root()
SCAN_DIR = DATA_ROOT / "2026-12-03 and 04 Njalgies dataset"
OUT = Path(os.environ.get("NJALGIES_OUT", DATA_ROOT / "Njalgies 2026-12 analysis" / "results" / "december"))

REDO_FAT_MAPS = False  # True = make every fat map again
FAT_MAP_VERSION = 1    # raised whenever the fat map changes: older maps are redone

CONFIG = dict(
    rotate_k=3, saturated_dn=4095,
    CAMERA_DISTANCE_M=2.0, CAMERA_FOV_DEG=31.0,   # same as december_analysis
    # lipid band: fat absorbs at about 930 nm (C-H bonds), lean meat and membrane hardly at all.
    # index = R(920-935) / mean(R(895-905), R(945-955)); below 1 where fat absorbs
    lipid_band=(920, 935), lipid_left=(895, 905), lipid_right=(945, 955),
    fat_cut=0.985,        # a pixel with index below this counts as fat (my pick from the scans: lean areas sit at 1.00-1.02)
    fat_smooth=3,         # pixels averaged (3 x 3) before the index, to calm sensor noise
    min_brightness=0.05,  # darker pixels (deep shadow) are left out of the fat share
    pls_max_comp=10,      # most PLS components tried
    random_state=0,
)
CM_PER_PX = 2 * CONFIG["CAMERA_DISTANCE_M"] * 100 * np.tan(np.radians(CONFIG["CAMERA_FOV_DEG"] / 2)) / 512

for d_ in ("figures", "tables"):
    (OUT / d_).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
DAY_NAME = {"2026-12-03": "day 1 (chilled)", "2026-12-04": "day 2 (fresh)"}
PLURAL = {"calf": "calves", "adult": "adults"}


def savefig(fig, name):
    fig.savefig(OUT / "figures" / name, dpi=150, bbox_inches="tight")


DF = pd.read_csv(OUT / "tables" / "measures_per_scan.csv", index_col="scan")
DF = DF[DF.weight_kg.notna()].copy()
DF["area_cm2"] = DF.area_px * CM_PER_PX ** 2
DF["max_width_cm"] = DF.max_width_px * CM_PER_PX
DF["median_width_cm"] = DF.median_width_px * CM_PER_PX
spec = {s: np.load(OUT / "scans" / s / "spectrum.npy") for s in DF.index}
WL = spec[DF.index[0]][0]
X = np.vstack([spec[s][1] for s in DF.index])

# check
print("results:", OUT)
print(f"{len(DF)} carcasses with weight; spectra {X.shape[1]} bands, {WL[0]:.0f}-{WL[-1]:.0f} nm")
print(DF.groupby(["day", "calf_or_adult"]).size().to_dict())

# %% [markdown]
# ## 2. Weight from the picture
#
# The carcass outline gives its **area** and its **widths** (widest point and median width over the body) in cm,
# from the camera geometry (2 m, 31° field of view). Weight grows with volume, so weight and area are compared on a
# log scale (a straight line there is a power law, weight ∝ area^b).
#
# Models, each tested leave-one-out on one day at a time:
# - *guess the day's mean* (the floor any model must beat)
# - *calf or adult only*
# - *area*, *area + widths*, *area + widths + calf/adult*
#
# Before modelling, a check: at the **same weight**, is a carcass the same size in the picture on both days?
# If not, the days cannot share one model.

# %%
def loo_predict(F, y):
    return cross_val_predict(make_pipeline(StandardScaler(), LinearRegression()), F, y, cv=LeaveOneOut())


def weight_scores(y, p):
    return dict(MAE_kg=np.mean(np.abs(p - y)), MAPE_pct=100 * np.mean(np.abs(p - y) / y),
                rho=spearmanr(p, y)[0])


# check: picture size at matched weight
same = DF[(DF.weight_kg > 18) & (DF.weight_kg < 26)]
print("carcasses of 18-26 kg, medians per day:")
print(same.groupby("day")[["weight_kg", "area_cm2", "max_width_cm", "width_cm"]].median().round(1)
      .assign(n=same.groupby("day").size()).to_string())

W_MODELS = {
    "guess the mean": None,
    "calf or adult only": lambda d: (d.calf_or_adult == "adult").astype(float).values[:, None],
    "area": lambda d: np.log(d[["area_cm2"]].values),
    "area + widths": lambda d: np.log(d[["area_cm2", "max_width_cm", "median_width_cm"]].values),
    "area + widths + calf/adult": lambda d: np.column_stack([np.log(d[["area_cm2", "max_width_cm", "median_width_cm"]].values),
                                                             (d.calf_or_adult == "adult").astype(float)]),
}
rows, WPRED = [], {}
for day, d in DF.groupby("day"):
    y = d.weight_kg.values
    for name, f in W_MODELS.items():
        if f is None:
            p = np.array([np.delete(y, i).mean() for i in range(len(y))])
        else:
            p = np.exp(loo_predict(f(d), np.log(y)))
        WPRED[(day, name)] = pd.Series(p, index=d.index)
        r = dict(day=day, n=len(y), model=name, **weight_scores(y, p))
        for grp in ("calf", "adult"):
            k = (d.calf_or_adult == grp).values
            if k.sum() >= 4:
                r[f"MAE_kg_{PLURAL[grp]}"] = np.mean(np.abs(p[k] - y[k]))
        rows.append(r)
weight_table = pd.DataFrame(rows)
weight_table.loc[weight_table.model == "guess the mean", "rho"] = np.nan
weight_table.to_csv(OUT / "tables" / "weight_from_picture.csv", index=False)
print("\nleave-one-out, per day:")
print(weight_table.round(2).to_string(index=False))

BEST_W = "area + widths + calf/adult"
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for a, (day, d) in zip(axes, DF.groupby("day")):
    p = WPRED[(day, BEST_W)]
    for grp, mk in (("calf", "o"), ("adult", "^")):
        k = d.calf_or_adult == grp
        a.scatter(d.weight_kg[k], p[k], marker=mk, s=18, alpha=0.7, label=PLURAL[grp])
    lo, hi = d.weight_kg.min() - 2, d.weight_kg.max() + 2
    a.plot([lo, hi], [lo, hi], color="grey", ls="--", lw=0.8, label="predicted = weighed")
    sc = weight_table[(weight_table.day == day) & (weight_table.model == BEST_W)].iloc[0]
    a.set_title(f"{DAY_NAME[day]}: off by {sc.MAE_kg:.1f} kg on average (n {int(sc.n)})", fontsize=9)
    a.set_xlabel("weighed carcass weight (kg)")
    a.legend(frameon=False, fontsize=7)
axes[0].set_ylabel("weight from the picture (kg)")
plt.tight_layout(); savefig(fig, "weight_from_picture.png"); plt.show()

# %% [markdown]
# ## 3. Fat class from the spectrum
#
# Fat absorbs light at about **930 nm** (C–H bonds); lean meat and membranes hardly do. The **lipid index** is the
# reflectance in that band divided by the mean of its two shoulders: 1 for no fat, lower the more fat the light
# passes through. It is computed from each carcass's median spectrum (shine left out).
#
# Models, each tested leave-one-out within one day and one group (calves or adults):
# - *guess the mean*, *weight only* (heavier animals are fatter, so any spectral model must beat this)
# - *lipid index*, *NIR slope* (from the first notebook), *lipid index + weight*
# - *whole spectrum (PLS)*: partial least squares on all bands (SNV, then first derivative); the number of
#   components is chosen inside each training set by 5-fold cross-validation, so the test carcass never picks it.
#
# Fat class is graded in thirds (1−, 1, 1+, 2−, …): one **step** is one third of a class. Reported: mean error in
# steps, share predicted to the exact step, share within one step, and Spearman's rho.

# %%
def band(A, w):
    return A[..., (WL >= w[0]) & (WL <= w[1])].mean(-1)


c = CONFIG
DF["lipid_index"] = band(X, c["lipid_band"]) / (0.5 * (band(X, c["lipid_left"]) + band(X, c["lipid_right"])))
Xd = savgol_filter((X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True), 11, 2, deriv=1, axis=1)


def pls_loo(Xg, y, max_comp=c["pls_max_comp"]):
    pred = np.empty(len(y))
    for tr, te in LeaveOneOut().split(Xg):
        cv = KFold(5, shuffle=True, random_state=c["random_state"])
        err = [np.abs(cross_val_predict(PLSRegression(k, scale=False), Xg[tr], y[tr], cv=cv).ravel() - y[tr]).mean()
               for k in range(1, max_comp + 1)]
        k = int(np.argmin(err)) + 1
        pred[te] = PLSRegression(k, scale=False).fit(Xg[tr], y[tr]).predict(Xg[te]).ravel()
    return pred


def fat_scores(y, p):
    ys, ps = np.round(y * 3), np.clip(np.round(p * 3), 2, 8)     # steps of one third
    return dict(MAE_steps=np.mean(np.abs(p * 3 - ys)), exact=np.mean(ps == ys), within_one_step=np.mean(np.abs(ps - ys) <= 1),
                rho=spearmanr(p, y)[0])


rows, FPRED = [], {}
for (day, grp), d in DF.groupby(["day", "calf_or_adult"]):
    if len(d) < 15:
        print(f"{day} {PLURAL[grp]}: only {len(d)}, skipped")
        continue
    y, idx = d.fat_class_num.values, DF.index.get_indexer(d.index)
    preds = {"guess the mean": np.array([np.delete(y, i).mean() for i in range(len(y))]),
             "weight only": loo_predict(d[["weight_kg"]].values, y),
             "lipid index": loo_predict(d[["lipid_index"]].values, y),
             "NIR slope": loo_predict(d[["nir_slope"]].values, y),
             "lipid index + weight": loo_predict(d[["lipid_index", "weight_kg"]].values, y),
             "whole spectrum (PLS)": pls_loo(Xd[idx], y)}
    for name, p in preds.items():
        FPRED[(day, grp, name)] = pd.Series(p, index=d.index)
        rows.append(dict(day=day, group=grp, n=len(y), model=name, **fat_scores(y, p)))
fat_table = pd.DataFrame(rows)
fat_table.loc[fat_table.model == "guess the mean", "rho"] = np.nan
fat_table.to_csv(OUT / "tables" / "fat_class_from_spectrum.csv", index=False)
print(fat_table.round(2).to_string(index=False))

# check: confusion table for day-1 adults, lipid index
k = ("2026-12-03", "adult", "lipid index")
if k in FPRED:
    d = DF.loc[FPRED[k].index]
    names = {2: "1-", 3: "1", 4: "1+", 5: "2-", 6: "2", 7: "2+", 8: "3-"}
    print("\nday-1 adults, lipid index: rows = graded, columns = predicted")
    graded = pd.Categorical(np.round(d.fat_class_num * 3).map(names), categories=list(names.values()))
    predicted = pd.Categorical(np.clip(np.round(FPRED[k] * 3), 2, 8).map(names), categories=list(names.values()))
    print(pd.crosstab(graded, predicted, rownames=["graded"], colnames=["predicted"], dropna=False))

ORDER = ["1-", "1", "1+", "2-", "2", "2+", "3-"]
groups = [(dy, g) for dy, g in (("2026-12-03", "adult"), ("2026-12-03", "calf"), ("2026-12-04", "calf"))]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for a, (day, grp) in zip(axes, groups):
    d = DF[(DF.day == day) & (DF.calf_or_adult == grp)]
    cls = [o for o in ORDER if (d.fat_class == o).any()]
    rng = np.random.default_rng(0)
    for i, o in enumerate(cls):
        v = d.lipid_index[d.fat_class == o]
        a.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, alpha=0.6, color="#2F6FA8")
        a.plot([i - 0.25, i + 0.25], [v.median()] * 2, color="black", lw=1.5)
    a.set_xticks(range(len(cls)), cls)
    rho = spearmanr(d.fat_class_num, d.lipid_index)[0]
    a.set_title(f"{DAY_NAME[day]}, {PLURAL[grp]} (n {len(d)}): rho {rho:.2f}", fontsize=9)
    a.set_xlabel("graded fat class")
axes[0].set_ylabel("lipid index at 930 nm\n(lower = more fat)")
plt.tight_layout(); savefig(fig, "fat_class_lipid_index.png"); plt.show()

# %% [markdown]
# ## 4. Fat map per carcass
#
# The lipid index of section 3, now for every pixel: a pixel counts as **fat** where the index is below
# `fat_cut` (0.985). The **fat share** is the fat pixels as a percentage of the carcass outline (shine and deep
# shadow left out). Each scan gets `fat_map.png` (colour picture, fat in yellow) and `fat.json` in its folder.
#
# The cut was set by eye on a few scans: lean surfaces and membranes sit at 1.00–1.02, fat-covered backs of fat
# adults at 0.85–0.95. Change it in section 1 if the maps say otherwise.

# %%
DT = {1: np.uint8, 2: np.int16, 4: np.float32, 12: np.uint16}


def read_envi(hdr):
    t = Path(hdr).read_text(errors="ignore")
    g = lambda k: re.search(rf"^{k}\s*=\s*(.+)$", t, re.M | re.I).group(1).strip()
    lines, samples, bands = int(g("lines")), int(g("samples")), int(g("bands"))
    il = g("interleave").lower()
    wl = re.search(r"wavelength\s*=\s*\{([^}]*)\}", t, re.I)
    a = np.fromfile(Path(hdr).with_suffix(".raw"), dtype=DT[int(g("data type"))])
    if il == "bil":
        a = a.reshape(lines, bands, samples).transpose(0, 2, 1)
    elif il == "bip":
        a = a.reshape(lines, samples, bands)
    else:
        a = a.reshape(bands, lines, samples).transpose(1, 2, 0)
    return a.astype(np.float32), (np.array([float(x) for x in wl.group(1).split(",")]) if wl else None)


def reflectance(scan, c=CONFIG):
    cap = SCAN_DIR / scan / "capture"
    raw, wl = read_envi(cap / f"{scan}.hdr")
    dark = read_envi(cap / f"DARKREF_{scan}.hdr")[0].mean(0)
    white = read_envi(cap / f"WHITEREF_{scan}.hdr")[0].mean(0) - dark
    refl = np.clip((raw - dark[None]) / np.maximum(white[None], 1e-6), 0, 1.5)
    return np.ascontiguousarray(np.rot90(refl, c["rotate_k"])), wl


def to_rgb(cube, wl, nm=(640, 550, 460)):
    rgb = cube[..., [int(np.argmin(abs(wl - x))) for x in nm]]
    lo, hi = np.percentile(rgb, (1, 99))
    return np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)


def fat_map(scan, c=CONFIG):
    refl, wl = reflectance(scan, c)
    d = OUT / "scans" / scan
    mask = np.load(d / "mask.npy")
    shine = np.load(d / "shine.npy") if (d / "shine.npy").exists() else np.zeros_like(mask)
    sm = ndi.uniform_filter(refl, size=(c["fat_smooth"], c["fat_smooth"], 1))
    bm = lambda w: sm[..., (wl >= w[0]) & (wl <= w[1])].mean(-1)
    lipid = bm(c["lipid_band"]) / np.maximum(0.5 * (bm(c["lipid_left"]) + bm(c["lipid_right"])), 1e-6)
    use = ndi.binary_erosion(mask, iterations=2) & ~shine & (refl.mean(2) >= c["min_brightness"])
    fat = use & (lipid < c["fat_cut"])
    rgb = to_rgb(refl, wl)
    over = rgb.copy()
    over[fat] = 0.35 * over[fat] + 0.65 * np.array([1.0, 0.85, 0.0])
    plt.imsave(d / "fat_map.png", np.concatenate([rgb, over], axis=1))
    rec = dict(scan=scan, fat_map_version=FAT_MAP_VERSION, fat_share_pct=100 * float(fat.sum() / use.sum()),
               fat_area_cm2=float(fat.sum() * CM_PER_PX ** 2), lipid_index_median=float(np.median(lipid[use])))
    (d / "fat.json").write_text(json.dumps(rec, indent=1))
    return rec


def fat_done(scan):
    f = OUT / "scans" / scan / "fat.json"
    return f.exists() and json.loads(f.read_text()).get("fat_map_version") == FAT_MAP_VERSION


have_raw = [s for s in DF.index if (SCAN_DIR / s / "capture" / f"{s}.raw").exists()]
todo = [s for s in have_raw if REDO_FAT_MAPS or not fat_done(s)]
print(f"{len(have_raw)} scans with raw data; {len(todo)} fat maps to make")
errors, t0 = [], time.time()
for i, s in enumerate(todo, 1):
    try:
        fat_map(s)
    except Exception as e:
        errors.append(f"{s}: {type(e).__name__}: {e}")
    print(f"[{i}/{len(todo)}] {s}  ({time.time() - t0:.0f} s)", end="\r")
for e in errors:
    print("failed:", e)

FAT = pd.DataFrame([json.loads((OUT / "scans" / s / "fat.json").read_text()) for s in have_raw
                    if (OUT / "scans" / s / "fat.json").exists()]).set_index("scan")
FAT = FAT.join(DF[["day", "calf_or_adult", "fat_class", "fat_class_num", "weight_kg", "lipid_index"]])
FAT.to_csv(OUT / "tables" / "fat_share_per_scan.csv")

# check
print(f"\nfat maps: {len(FAT)}")
print(FAT.groupby(["day", "calf_or_adult", "fat_class"]).fat_share_pct.agg(["count", "median"]).round(1).to_string())
for (day, grp), d in FAT.groupby(["day", "calf_or_adult"]):
    if len(d) >= 6:
        print(f"{day} {PLURAL[grp]} (n {len(d)}): fat share against fat class rho {spearmanr(d.fat_share_pct, d.fat_class_num)[0]:.2f}")

# %%
# a few fat maps, from lean to fat
show = FAT.sort_values("fat_class_num").index
show = list(dict.fromkeys(show[np.linspace(0, len(show) - 1, min(6, len(show))).astype(int)]))
fig, axes = plt.subplots(1, len(show), figsize=(2.2 * len(show), 3.6))
for a, s in zip(np.atleast_1d(axes), show):
    img = plt.imread(OUT / "scans" / s / "fat_map.png")
    a.imshow(img[:, img.shape[1] // 2:])
    r = FAT.loc[s]
    a.set_title(f"{s[5:]}, {r.calf_or_adult}\nclass {r.fat_class}, fat {r.fat_share_pct:.0f}%", fontsize=8)
    a.set_axis_off()
fig.suptitle("Fat (yellow) where the 930 nm lipid band is deep", fontsize=9)
plt.tight_layout(); savefig(fig, "fat_maps_examples.png"); plt.show()

fig, a = plt.subplots(figsize=(4.5, 3.4))
for (day, grp), mk in ((("2026-12-03", "adult"), "^"), (("2026-12-03", "calf"), "o"), (("2026-12-04", "adult"), "v"), (("2026-12-04", "calf"), "s")):
    d = FAT[(FAT.day == day) & (FAT.calf_or_adult == grp)]
    if len(d):
        a.scatter(d.fat_class_num + np.random.default_rng(1).uniform(-0.06, 0.06, len(d)), d.fat_share_pct, marker=mk,
                  s=20, alpha=0.75, label=f"{DAY_NAME[day]}, {PLURAL[grp]} ({len(d)})")
a.set_xticks([0.67, 1, 1.33, 1.67, 2, 2.33, 2.67], ORDER)
a.set_xlabel("graded fat class"); a.set_ylabel("fat share of the visible carcass (%)")
a.legend(frameon=False, fontsize=7)
plt.tight_layout(); savefig(fig, "fat_share_vs_class.png"); plt.show()

# %% [markdown]
# ## 5. Meat class (conformation) from shape and fat
#
# The grader gives a meat class for the carcass build: O− (thinner), O, O+, P+. Almost all carcasses are O− or O,
# so the question is: **O− or better?** We describe the build from the picture alone (no scale):
# - area and widest width (cm), median width over the body (cm)
# - **shape ratio** = median width / widest width (a carcass with even width along the body scores high)
# - the **lipid index** from section 3 (fat cover)
#
# Each is tested leave-one-out with logistic regression, per day and group, against two baselines: always guessing
# the most common class, and the scale weight alone. Reported: AUC (0.5 = coin flip, 1 = perfect sorting) and the share
# predicted right.

# %%
def loo_proba(F, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return cross_val_predict(model, F, y, cv=LeaveOneOut(), method="predict_proba")[:, 1]


def class_scores(y, p):
    return dict(AUC=roc_auc_score(y, p), correct=np.mean((p >= 0.5) == y), always_most_common=max(y.mean(), 1 - y.mean()))


DF["shape_ratio"] = DF.median_width_cm / DF.max_width_cm
PICTURE = ["area_cm2", "max_width_cm", "median_width_cm", "shape_ratio", "lipid_index"]
print("meat classes per day and group:")
print(pd.crosstab([DF.day, DF.calf_or_adult], DF.meat_class).to_string())
rows = []
for (day, grp), d in DF.groupby(["day", "calf_or_adult"]):
    y = (d.meat_class != "O-").values.astype(int)
    if len(d) < 15 or y.sum() < 5 or (1 - y).sum() < 5:
        continue
    for name, cols in (("scale weight only", ["weight_kg"]), ("fat (lipid index) only", ["lipid_index"]),
                       ("picture only: size, shape, fat", PICTURE)):
        rows.append(dict(day=day, group=grp, n=len(d), n_O_or_better=int(y.sum()), model=name,
                         **class_scores(y, loo_proba(d[cols].values, y))))
meat_table = pd.DataFrame(rows)
meat_table.to_csv(OUT / "tables" / "meat_class_from_picture.csv", index=False)
print(meat_table.round(2).to_string(index=False))

# %% [markdown]
# ## 6. Animal type: male (oxe, tjur) or female (vaja)
#
# Only the adults of day 1 have enough of each (40 vaja, 18 oxe, 5 tjur). The question: from the picture alone, is it
# a male (oxe or tjur) or a female (vaja)?

# %%
d = DF[(DF.day == "2026-12-03") & (DF.calf_or_adult == "adult")]
print(d.groupby("type_sv")[["weight_kg", "area_cm2", "max_width_cm", "shape_ratio", "lipid_index"]].median().round(3).to_string())
y = (d.type_sv != "Vaja").values.astype(int)
rows = []
for name, cols in (("scale weight only", ["weight_kg"]), ("shape ratio only", ["shape_ratio"]),
                   ("picture only: size, shape, fat", PICTURE)):
    rows.append(dict(task="male or female, day-1 adults", n=len(d), n_male=int(y.sum()), model=name,
                     **class_scores(y, loo_proba(d[cols].values, y))))

# %% [markdown]
# ## 7. Calf or adult from the picture alone

# %%
for day, d in DF.groupby("day"):
    y = (d.calf_or_adult == "adult").values.astype(int)
    for name, cols in (("area only", ["area_cm2"]), ("picture only: size, shape, fat", PICTURE)):
        rows.append(dict(task=f"calf or adult, {DAY_NAME[day]}", n=len(d), n_male=np.nan, model=name,
                         **class_scores(y, loo_proba(d[cols].values, y))))
type_table = pd.DataFrame(rows).rename(columns={"n_male": "n_male_or_adult"})
type_table.to_csv(OUT / "tables" / "type_and_age_from_picture.csv", index=False)
print(type_table.round(2).to_string(index=False))

# %% [markdown]
# ## 8. Where the fat sits along the carcass
#
# Each fat map (section 4) is cut into five equal bands from the top of the picture (hind legs) to the bottom (neck),
# and the middle three bands into a centre strip (the middle third of the width) and the two sides. The fat share is
# then given per band. Carcasses are grouped as lean (class 1 and below), medium (1+) and fat (2− and up).

# %%
ZONES = 5
zone_rows = []
for s in FAT.index:
    refl, wl = reflectance(s)
    mask = np.load(OUT / "scans" / s / "mask.npy")
    shine_f = OUT / "scans" / s / "shine.npy"
    shine = np.load(shine_f) if shine_f.exists() else np.zeros_like(mask)
    sm = ndi.uniform_filter(refl, size=(c["fat_smooth"], c["fat_smooth"], 1))
    bm = lambda w: sm[..., (wl >= w[0]) & (wl <= w[1])].mean(-1)
    lipid = bm(c["lipid_band"]) / np.maximum(0.5 * (bm(c["lipid_left"]) + bm(c["lipid_right"])), 1e-6)
    use = ndi.binary_erosion(mask, iterations=2) & ~shine & (refl.mean(2) >= c["min_brightness"])
    fat = use & (lipid < c["fat_cut"])
    rr = np.where(use.any(1))[0]
    edges = np.linspace(rr.min(), rr.max() + 1, ZONES + 1).astype(int)
    rec = dict(scan=s)
    for z in range(ZONES):
        u, f = use[edges[z]:edges[z + 1]], fat[edges[z]:edges[z + 1]]
        rec[f"band{z + 1}"] = 100 * f.sum() / max(u.sum(), 1)
    cc = np.where(use[edges[1]:edges[4]].any(0))[0]
    third = (cc.max() - cc.min()) / 3
    centre = np.zeros_like(use)
    centre[edges[1]:edges[4], int(cc.min() + third):int(cc.max() - third)] = True
    sides = np.zeros_like(use)
    sides[edges[1]:edges[4], :] = True
    sides &= ~centre
    rec["centre_strip"] = 100 * (fat & centre).sum() / max((use & centre).sum(), 1)
    rec["sides"] = 100 * (fat & sides).sum() / max((use & sides).sum(), 1)
    zone_rows.append(rec)
ZONE = pd.DataFrame(zone_rows).set_index("scan").join(DF[["day", "calf_or_adult", "fat_class", "fat_class_num"]])
ZONE["fat_group"] = np.select([ZONE.fat_class_num >= 1.67, ZONE.fat_class_num >= 1.33], ["fat (2- and up)", "medium (1+)"], "lean (1)")
ZONE.to_csv(OUT / "tables" / "fat_share_by_band.csv")
cols = [f"band{z + 1}" for z in range(ZONES)]
med = ZONE.groupby("fat_group")[cols + ["centre_strip", "sides"]].median()
print(ZONE.groupby("fat_group").size().to_dict())
print(med.round(1).to_string())

fig, a = plt.subplots(figsize=(4.8, 3.4))
for grp, mk in (("lean (1)", "o"), ("medium (1+)", "s"), ("fat (2- and up)", "^")):
    if grp in med.index:
        a.plot(range(1, ZONES + 1), med.loc[grp, cols], marker=mk, label=f"{grp} (n {int((ZONE.fat_group == grp).sum())})")
a.set_xticks(range(1, ZONES + 1), ["1\nhind legs", "2", "3", "4", "5\nneck"])
a.set_xlabel("band along the hanging carcass (top to bottom)")
a.set_ylabel("fat share of the band (%, median)")
a.legend(frameon=False, fontsize=7)
plt.tight_layout(); savefig(fig, "fat_along_carcass.png"); plt.show()

# %% [markdown]
# ## 9. Summary

# %%
print("WEIGHT from the picture (leave-one-out):")
print(weight_table[weight_table.model.isin(["guess the mean", "area", BEST_W])][["day", "n", "model", "MAE_kg", "MAPE_pct", "rho"]]
      .round(2).to_string(index=False))
print("\nFAT CLASS from the spectrum (leave-one-out; one step = one third of a class):")
print(fat_table[fat_table.model.isin(["guess the mean", "weight only", "lipid index", "whole spectrum (PLS)"])]
      .round(2).to_string(index=False))
print("\nFAT MAPS: median fat share (%) per graded fat class:")
print(FAT.groupby(["day", "calf_or_adult", "fat_class"]).fat_share_pct.median().round(1).unstack().to_string())
print("\nMEAT CLASS, O- or better (leave-one-out):")
print(meat_table.round(2).to_string(index=False))
print("\nMALE/FEMALE and CALF/ADULT from the picture (leave-one-out):")
print(type_table.round(2).to_string(index=False))
print("\nFAT ALONG THE CARCASS (median % per band, 1 = hind legs, 5 = neck):")
print(med.round(1).to_string())
print("\nTables:", sorted(p.name for p in (OUT / "tables").glob("*.csv") if p.stem in
                          ("weight_from_picture", "fat_class_from_spectrum", "fat_share_per_scan", "meat_class_from_picture",
                           "type_and_age_from_picture", "fat_share_by_band")))
