# %% [markdown]
# # March 2026 against December 2026: does the December fat method work on the March scans?
#
# A **separate** notebook: it only *reads* results of both campaigns and changes nothing in either.
#
# - **March** (4 March 2026, Njalgies): the carcass-only reflectance cubes and outlines that
#   `reindeer_carcass_analysis.py` saved in `results_full/scans/`, and its `tables/carcass_table.csv`
#   (type, weight, fat class from the slaughter list).
# - **December** (3 December 2026, day 1 = chilled): `fat_share_per_scan.csv` from `december_models`.
#
# The December method is used **unchanged**: the same lipid index (930 nm band against its shoulders), the same fat
# cut for the fat map (0.985) and the same model, *fitted on December only*, predicts the March fat classes.
# If it works, the method carries over between campaigns, months and outline methods.
#
# | Section | What it does |
# |---|---|
# | 1 | Paths and settings |
# | 2 | Lipid index and fat share for every March scan (one scan per animal) |
# | 3 | December model on March carcasses, and March on its own |
# | 4 | Figure and summary |
#
# Note: March used its own outlines (from `reindeer_carcass_analysis`), not December's outline v2, and another
# light set-up. Both can shift the lipid index a little; section 3 reports any such shift as a bias.

# %% [markdown]
# ## 1. Paths and settings

# %%
import os
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

MARCH_DIR = Path(os.environ.get("MARCH_RESULTS", r"C:\Users\muhsat\reindeer_hsi\results_full"))
DEC_OUT = Path(os.environ.get("NJALGIES_OUT", Path.home() / "OneDrive - Luleå University of Technology" / "Desktop" /
                              "PostDoc" / "DataSets" / "Njalgies 2026-12 analysis" / "results" / "december"))
OUT = Path(os.environ.get("COMPARE_OUT", DEC_OUT.parent / "march_vs_december"))

CONFIG = dict(   # same numbers as december_models
    lipid_band=(920, 935), lipid_left=(895, 905), lipid_right=(945, 955),
    fat_cut=0.985, fat_smooth=3, min_brightness=0.05,
)
ORDER = ["1-", "1", "1+", "2-", "2", "2+", "3-"]
NUM = dict(zip(ORDER, [0.67, 1.0, 1.33, 1.67, 2.0, 2.33, 2.67]))

for d_ in ("figures", "tables", "scans"):
    (OUT / d_).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})

MARCH = pd.read_csv(MARCH_DIR / "tables" / "carcass_table.csv")
DEC = pd.read_csv(DEC_OUT / "tables" / "fat_share_per_scan.csv", index_col="scan")
DEC = DEC[DEC.day == "2026-12-03"]   # chilled day only: March carcasses were also graded after chilling

# one scan per animal: drop test and extra scans ("test", "also maybe", "rib"), then keep the first scan of an animal
MARCH["extra"] = MARCH.scan.str.split().str.len() > 2
MARCH = MARCH[~MARCH.extra & MARCH.fat_class.notna()].drop_duplicates("animal").set_index("scan")
MARCH["calf_or_adult"] = np.where(MARCH.type == "Kalv", "calf", "adult")
MARCH["fat_class_num"] = MARCH.fat_class.map(NUM)

# check
print("March results:", MARCH_DIR, "| December results:", DEC_OUT, "| saving to:", OUT)
print(f"March: {len(MARCH)} animals ({(MARCH.calf_or_adult == 'calf').sum()} calves, {(MARCH.calf_or_adult == 'adult').sum()} adults)")
print(f"December day 1: {len(DEC)} carcasses")
print(pd.crosstab(MARCH.calf_or_adult, MARCH.fat_class).reindex(columns=[o for o in ORDER if o in set(MARCH.fat_class)]))

# %% [markdown]
# ## 2. Lipid index and fat share for every March scan
#
# For each scan: the **lipid index** of the carcass's median spectrum (as in December section 3), and the
# **fat share** = pixels with a lipid index below 0.985 as a percentage of the outline (as in the December fat map).
# Each scan's numbers are saved in `scans/<scan>.json`; a scan already done is not read again.

# %%
DT = {1: np.uint8, 2: np.int16, 4: np.float32, 12: np.uint16}


def read_envi(hdr):
    t = Path(hdr).read_text(errors="ignore")
    g = lambda k: re.search(rf"^{k}\s*=\s*(.+)$", t, re.M | re.I).group(1).strip()
    lines, samples, bands = int(g("lines")), int(g("samples")), int(g("bands"))
    il = g("interleave").lower()
    wl = np.array([float(x) for x in re.search(r"wavelength\s*=\s*\{([^}]*)\}", t, re.I).group(1).split(",")])
    img = Path(hdr).with_suffix(".img")
    a = np.fromfile(img if img.exists() else Path(hdr).with_suffix(".raw"), dtype=DT[int(g("data type"))])
    if il == "bil":
        a = a.reshape(lines, bands, samples).transpose(0, 2, 1)
    elif il == "bip":
        a = a.reshape(lines, samples, bands)
    else:
        a = a.reshape(bands, lines, samples).transpose(1, 2, 0)
    return a.astype(np.float32), wl


def measure(scan, c=CONFIG):
    d = MARCH_DIR / "scans" / scan
    refl, wl = read_envi(d / "carcass_reflectance.hdr")
    mask = np.load(d / "carcass_mask_crop.npy").astype(bool)
    use = ndi.binary_erosion(mask, iterations=2) & (refl.mean(2) >= c["min_brightness"])
    inband = lambda w: (wl >= w[0]) & (wl <= w[1])
    med = np.median(refl[use], 0)
    lipid_carcass = med[inband(c["lipid_band"])].mean() / (0.5 * (med[inband(c["lipid_left"])].mean() + med[inband(c["lipid_right"])].mean()))
    sm = ndi.uniform_filter(refl, size=(c["fat_smooth"], c["fat_smooth"], 1))
    bm = lambda w: sm[..., inband(w)].mean(-1)
    lipid = bm(c["lipid_band"]) / np.maximum(0.5 * (bm(c["lipid_left"]) + bm(c["lipid_right"])), 1e-6)
    fat = use & (lipid < c["fat_cut"])
    rec = dict(scan=scan, lipid_index=float(lipid_carcass), fat_share_pct=100 * float(fat.sum() / use.sum()),
               usable_px=int(use.sum()))
    (OUT / "scans" / f"{scan}.json").write_text(json.dumps(rec, indent=1))
    return rec


errors = []
for i, s in enumerate(MARCH.index, 1):
    if (OUT / "scans" / f"{s}.json").exists():
        continue
    try:
        measure(s)
    except Exception as e:
        errors.append(f"{s}: {type(e).__name__}: {e}")
    print(f"[{i}/{len(MARCH)}] {s}", end="\r")
for e in errors:
    print("failed:", e)
got = [json.loads((OUT / "scans" / f"{s}.json").read_text()) for s in MARCH.index if (OUT / "scans" / f"{s}.json").exists()]
MARCH = MARCH.join(pd.DataFrame(got).set_index("scan"), how="inner")
MARCH[["calf_or_adult", "type", "weight", "fat_class", "fat_class_num", "lipid_index", "fat_share_pct"]].to_csv(
    OUT / "tables" / "march_lipid_and_fat_share.csv")

# check
print(f"\n{len(MARCH)} March animals measured")
print(MARCH.groupby(["calf_or_adult", "fat_class"])[["lipid_index", "fat_share_pct"]].median().round(3).to_string())

# %% [markdown]
# ## 3. December model on March, and March on its own
#
# - **December → March**: lipid index → fat class, fitted on December day-1 carcasses of the same group (calves or
#   adults) and used unchanged on March. *Bias* says whether March comes out fatter (+) or leaner (−) than graded.
# - **March on its own**: the same model fitted leave-one-out on March only (how well the index works in March at all).
# - **Guess the mean**: always the March mean (the floor).
# - Also the same for **fat share**.
#
# Fat class is graded in thirds (1−, 1, 1+, 2−, …): one **step** is one third of a class.

# %%
def model():
    return make_pipeline(StandardScaler(), LinearRegression())


def steps(y, p):
    yt, pt = np.round(np.asarray(y) * 3), np.clip(np.round(np.asarray(p) * 3), 2, 8)
    return dict(MAE_steps=3 * np.mean(np.abs(np.asarray(p) - y)), exact=np.mean(yt == pt),
                within_one_step=np.mean(np.abs(yt - pt) <= 1), bias_steps=3 * np.mean(np.asarray(p) - y))


rows, PRED = [], {}
for grp in ("adult", "calf"):
    m, dz = MARCH[MARCH.calf_or_adult == grp], DEC[DEC.calf_or_adult == grp]
    if len(m) < 5:
        continue
    y = m.fat_class_num.values
    rows.append(dict(group=grp, n_march=len(m), n_december=len(dz), model="guess the March mean",
                     **steps(y, [np.delete(y, i).mean() for i in range(len(y))])))
    for col in ("lipid_index", "fat_share_pct"):
        p = model().fit(dz[[col]], dz.fat_class_num).predict(m[[col]])
        PRED[(grp, col)] = p
        rows.append(dict(group=grp, n_march=len(m), n_december=len(dz), model=f"December model on March: {col}",
                         **steps(y, p), rho=abs(spearmanr(m[col], y)[0])))
        p = cross_val_predict(model(), m[[col]], y, cv=LeaveOneOut())
        rows.append(dict(group=grp, n_march=len(m), n_december=len(dz), model=f"March on its own: {col}",
                         **steps(y, p), rho=abs(spearmanr(m[col], y)[0])))
compare = pd.DataFrame(rows)
compare.to_csv(OUT / "tables" / "december_model_on_march.csv", index=False)
print(compare.round(2).to_string(index=False))

# %% [markdown]
# ## 4. Figure and summary

# %%
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
for a, grp in zip(axes, ("adult", "calf")):
    dz, m = DEC[DEC.calf_or_adult == grp], MARCH[MARCH.calf_or_adult == grp]
    rng = np.random.default_rng(0)
    a.scatter(dz.lipid_index, dz.fat_class_num + rng.uniform(-0.05, 0.05, len(dz)), s=16, alpha=0.5, marker="o",
              label=f"December, day 1 ({len(dz)})")
    a.scatter(m.lipid_index, m.fat_class_num + rng.uniform(-0.05, 0.05, len(m)), s=26, alpha=0.9, marker="^",
              label=f"March ({len(m)})")
    if len(dz) > 3:
        xs = np.linspace(min(dz.lipid_index.min(), m.lipid_index.min()), max(dz.lipid_index.max(), m.lipid_index.max()), 50)
        a.plot(xs, model().fit(dz[["lipid_index"]], dz.fat_class_num).predict(pd.DataFrame({"lipid_index": xs})),
               color="grey", ls="--", lw=0.9, label="December model")
    a.set_yticks(list(NUM.values()), ORDER)
    a.set_xlabel("lipid index (lower = more fat)")
    a.set_title("adults" if grp == "adult" else "calves", fontsize=9)
    a.legend(frameon=False, fontsize=7)
axes[0].set_ylabel("graded fat class")
plt.tight_layout(); fig.savefig(OUT / "figures" / "march_vs_december_lipid.png", dpi=150, bbox_inches="tight"); plt.show()

print("DECEMBER MODEL ON MARCH (fat class in steps of one third; bias + = March predicted fatter than graded):")
print(compare.round(2).to_string(index=False))
print("\nResults in:", OUT)
