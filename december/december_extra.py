# %% [markdown]
# # Njalgies December 2026: herds, chilled against fresh, and fat colour
#
# This notebook runs **after** `december_analysis.ipynb` and `december_models.ipynb`. It reads their tables
# (`measures_per_scan.csv`, `fat_share_per_scan.csv`) and, for section 4, the raw scans again.
#
# | Section | Question |
# |---|---|
# | 1 | Paths and settings |
# | 2 | Herds: do the herds differ, and does the fat model still work on a herd it has never seen? |
# | 3 | Chilled (day 1) against fresh (day 2): what changes in the picture at the same weight and fat class? |
# | 4 | Fat colour: how yellow is the fat, and what goes with it? |
# | 5 | Summary |
#
# **Herd names.** With `ANONYMISE_HERDS = True` (the default) tables and figures show herds as *herd A, B, ...*,
# so they can be shared. The key to the letters is printed in section 1 only.
#
# **How models are tested.** As before, leave-one-out: no carcass helps predict itself. Section 2 adds a harder test,
# *leave one herd out*: the model is fitted on the other herds only and then predicts every carcass of the herd left out.
#
# Section 4 reads the raw scans (about 2 s per scan). It saves each scan as it goes and continues where it
# stopped if run again.

# %% [markdown]
# ## 1. Paths and settings

# %%
import os
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import spearmanr, kruskal, mannwhitneyu
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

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

ANONYMISE_HERDS = True   # herd A, B, ... in tables and figures
REDO_FAT_COLOUR = False  # True = measure every scan's fat colour again
FAT_COLOUR_VERSION = 1

CONFIG = dict(
    rotate_k=3,
    CAMERA_DISTANCE_M=2.0, CAMERA_FOV_DEG=31.0,   # same as the other notebooks
    lipid_band=(920, 935), lipid_left=(895, 905), lipid_right=(945, 955),
    fat_cut=0.985, fat_smooth=3, min_brightness=0.05,   # same fat pixels as december_models section 4
    # fat colour: carotenoids (the yellow in fat) absorb blue light, 440-500 nm. Reference band 500-520 nm sits
    # past the carotenoid band and before the blood (haem) bands at 540 and 575 nm (my pick, from the scans)
    blue=(450, 480), yellow=(500, 520),
    lean_cut=1.0,          # pixels with lipid index above this count as lean, for comparison
    min_fat_pixels=500,    # fewer fat pixels than this: no fat colour for that carcass
)
CM_PER_PX = 2 * CONFIG["CAMERA_DISTANCE_M"] * 100 * np.tan(np.radians(CONFIG["CAMERA_FOV_DEG"] / 2)) / 512

for d_ in ("figures", "tables"):
    (OUT / d_).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
DAY_NAME = {"2026-12-03": "day 1 (chilled)", "2026-12-04": "day 2 (fresh)"}
PLURAL = {"calf": "calves", "adult": "adults"}
SEX = {"Vaja": "female", "Oxe": "male (oxe)", "Tjur": "male (tjur)", "Kalv": "calf"}


def savefig(fig, name):
    fig.savefig(OUT / "figures" / name, dpi=150, bbox_inches="tight")


DF = pd.read_csv(OUT / "tables" / "measures_per_scan.csv", index_col="scan")
DF = DF[DF.weight_kg.notna()].copy()
DF["area_cm2"] = DF.area_px * CM_PER_PX ** 2
DF["max_width_cm"] = DF.max_width_px * CM_PER_PX
DF["median_width_cm"] = DF.median_width_px * CM_PER_PX
DF = DF.join(pd.read_csv(OUT / "tables" / "fat_share_per_scan.csv", index_col="scan")[["fat_share_pct", "lipid_index"]])

herds = sorted(DF.herd.dropna().unique(), key=lambda h: (DF[DF.herd == h].day.iloc[0], h))
HERD_KEY = {h: f"herd {chr(65 + i)}" for i, h in enumerate(herds)}
DF["herd_label"] = DF.herd.map(HERD_KEY) if ANONYMISE_HERDS else DF.herd

# check
print("results:", OUT)
print(f"{len(DF)} carcasses with weight; {DF.lipid_index.notna().sum()} with lipid index and fat share")
print("herd key (do not share):", HERD_KEY)
print(pd.crosstab([DF.day, DF.herd_label], DF.type_sv.map(SEX)).to_string())

# %% [markdown]
# ## 2. Herds
#
# **Read the table above first.** Herd and animal type go together: one herd sent only females, another most of the
# oxen, and day 2's herds were nearly all calves. So a plain herd difference may only be a sex or age difference.
# We therefore compare herds within one group at a time (day-1 adults, day-1 calves, day-2 calves, and day-1 females).
#
# Then the test that matters for the method: **leave one herd out**. The fat class model (lipid index → fat class,
# section 3 of `december_models`) is fitted on the other herds and predicts the herd left out. If it works as well
# as plain leave-one-out, the method does not just learn the herds. The same for weight.

# %%
def fit_predict(train, test, cols, y):
    m = make_pipeline(StandardScaler(), LinearRegression()).fit(train[cols], train[y])
    return m.predict(test[cols])


def leave_out(d, cols, y, by=None):
    """by=None: leave one carcass out; by='herd': leave one herd out."""
    p = pd.Series(index=d.index, dtype=float)
    groups = d.index if by is None else d[by]
    for g in pd.unique(groups):
        k = (groups == g) if by else (d.index == g)
        p[k] = fit_predict(d[~k], d[k], cols, y)
    return p


def steps(y, p):
    """fat class in thirds of a class: 1 = 3, 1+ = 4, 2- = 5 ..."""
    yt, pt = np.round(y * 3), np.clip(np.round(p * 3), 2, 8)
    return dict(MAE_steps=np.mean(np.abs(y - p)) * 3, exact=np.mean(yt == pt), within_one_step=np.mean(np.abs(yt - pt) <= 1))


GROUPS = {"day-1 adults": (DF.day == "2026-12-03") & (DF.calf_or_adult == "adult"),
          "day-1 calves": (DF.day == "2026-12-03") & (DF.calf_or_adult == "calf"),
          "day-2 calves": (DF.day == "2026-12-04") & (DF.calf_or_adult == "calf"),
          "day-1 females": (DF.day == "2026-12-03") & (DF.type_sv == "Vaja")}
rows = []
for gname, k in GROUPS.items():
    d = DF[k]
    for herd, x in d.groupby("herd_label"):
        rows.append(dict(group=gname, herd=herd, n=len(x), weight_kg=x.weight_kg.median(), fat_class=x.fat_class_num.median(),
                         fat_share_pct=x.fat_share_pct.median(), lipid_index=x.lipid_index.median(),
                         share_O_or_better=(x.meat_class != "O-").mean()))
    big = [x for _, x in d.groupby("herd_label") if len(x) >= 5]
    for col in ("weight_kg", "fat_class_num", "fat_share_pct"):
        test = kruskal if len(big) > 2 else mannwhitneyu
        rows.append(dict(group=gname, herd=f"p, herds differ in {col}", n=sum(map(len, big)),
                         **{col.replace("_num", ""): test(*[x[col].dropna() for x in big]).pvalue}))
herd_table = pd.DataFrame(rows)
herd_table.to_csv(OUT / "tables" / "herds.csv", index=False)
print("medians per herd (p rows: Kruskal-Wallis, or Mann-Whitney for two herds; herds of 5 or more only):")
print(herd_table.round(3).to_string(index=False))

# %%
rows, PRED = [], {}
for gname in ("day-1 adults", "day-1 calves"):
    d = DF[GROUPS[gname]]
    for test, by in (("leave one carcass out", None), ("leave one herd out", "herd_label")):
        p = leave_out(d, ["lipid_index"], "fat_class_num", by)
        PRED[(gname, test)] = p
        rows.append(dict(group=gname, herd="all", test=test, n=len(d), **steps(d.fat_class_num, p)))
        for herd, x in d.groupby("herd_label"):
            r = steps(x.fat_class_num, p[x.index])
            rows.append(dict(group=gname, herd=herd, test=test, n=len(x), **r,
                             bias_steps=3 * np.mean(p[x.index] - x.fat_class_num)))
    for herd, x in d.groupby("herd_label"):
        if len(x) >= 8:
            rows.append(dict(group=gname, herd=herd, test="within this herd: rho of lipid index with fat class", n=len(x),
                             rho=spearmanr(x.lipid_index, x.fat_class_num)[0]))
loho_fat = pd.DataFrame(rows)

rows = []
d = DF[DF.day == "2026-12-03"].assign(lw=lambda x: np.log(x.weight_kg), la=lambda x: np.log(x.area_cm2),
                                      lmax=lambda x: np.log(x.max_width_cm), lmed=lambda x: np.log(x.median_width_cm))
for test, by in (("leave one carcass out", None), ("leave one herd out", "herd_label")):
    e = np.abs(np.exp(leave_out(d, ["la", "lmax", "lmed"], "lw", by)) - d.weight_kg)
    rows.append(dict(group="day-1, all", herd="all", test=test, n=len(d), MAE_kg=e.mean()))
    for herd, x in e.groupby(d.herd_label):
        rows.append(dict(group="day-1, all", herd=herd, test=test, n=len(x), MAE_kg=x.mean()))
loho_weight = pd.DataFrame(rows)
pd.concat([loho_fat.assign(model="fat class from lipid index"), loho_weight.assign(model="weight from area + widths")]
          ).to_csv(OUT / "tables" / "leave_one_herd_out.csv", index=False)
print("FAT CLASS, leave one herd out against leave one carcass out:")
print(loho_fat.round(2).to_string(index=False))
print("\nWEIGHT (day 1), leave one herd out against leave one carcass out:")
print(loho_weight.round(2).to_string(index=False))

# %%
d = DF[GROUPS["day-1 adults"]]
p = PRED[("day-1 adults", "leave one herd out")]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
a = axes[0]
for (herd, x), mk in zip(d.groupby("herd_label"), "o^sDv"):
    a.scatter(x.lipid_index, x.fat_class_num + np.random.default_rng(2).uniform(-0.05, 0.05, len(x)), marker=mk, s=22,
              alpha=0.8, label=f"{herd} ({len(x)})")
a.set_xlabel("lipid index (lower = more fat)"); a.set_ylabel("graded fat class")
a.set_yticks([0.67, 1, 1.33, 1.67, 2, 2.33, 2.67], ["1-", "1", "1+", "2-", "2", "2+", "3-"])
a.set_title("Day-1 adults: one line fits all herds", fontsize=9)
a.legend(frameon=False, fontsize=7)
a = axes[1]
for (herd, x), mk in zip(d.groupby("herd_label"), "o^sDv"):
    a.scatter(x.fat_class_num + np.random.default_rng(3).uniform(-0.05, 0.05, len(x)), p[x.index], marker=mk, s=22, alpha=0.8)
a.plot([0.6, 2.8], [0.6, 2.8], color="grey", ls="--", lw=0.8)
s_ = loho_fat[(loho_fat.group == "day-1 adults") & (loho_fat.herd == "all") & (loho_fat.test == "leave one herd out")].iloc[0]
a.set_title(f"Each herd predicted by the other herds: {100 * s_.exact:.0f}% exact,\n"
            f"{100 * s_.within_one_step:.0f}% within one step", fontsize=9)
a.set_xticks([0.67, 1, 1.33, 1.67, 2, 2.33, 2.67], ["1-", "1", "1+", "2-", "2", "2+", "3-"])
a.set_xlabel("graded fat class"); a.set_ylabel("fat class from the picture")
plt.tight_layout(); savefig(fig, "fat_class_by_herd.png"); plt.show()

# %% [markdown]
# ## 3. Chilled (day 1) against fresh (day 2)
#
# Day 1's carcasses were chilled about a day before scanning; day 2's were scanned fresh. The days also had different
# herds, so we compare like with like: **calves of the same graded fat class and the same weight range**. For each
# measure the table gives the median on each day and a Mann-Whitney p.
#
# - *area per weight^(2/3)* and *width per weight^(1/3)*: picture size corrected for weight (both 1 for a fixed shape)
# - *redness*, *water depth* (970 nm), *brightness*, *NIR slope*: surface colour and water, from `december_analysis`
# - *lipid index* and *fat share*: the fat measures
#
# Last, the day-1 calf model is used, unchanged, on day-2 calves.

# %%
c = DF[DF.calf_or_adult == "calf"].copy()
c["area_per_w23"] = c.area_cm2 / c.weight_kg ** (2 / 3)
c["width_per_w13"] = c.max_width_cm / c.weight_kg ** (1 / 3)
MEASURES = ["weight_kg", "area_per_w23", "width_per_w13", "redness", "water_depth", "brightness", "nir_slope",
            "lipid_index", "fat_share_pct"]
rows = []
for fc in ("1", "1+"):
    x = c[c.fat_class == fc]
    a_, b_ = x[x.day == "2026-12-03"], x[x.day == "2026-12-04"]
    lo, hi = max(a_.weight_kg.min(), b_.weight_kg.min()), min(a_.weight_kg.max(), b_.weight_kg.max())
    a_, b_ = a_[a_.weight_kg.between(lo, hi)], b_[b_.weight_kg.between(lo, hi)]
    for m in MEASURES:
        rows.append(dict(fat_class=fc, measure=m, n_chilled=len(a_), n_fresh=len(b_), chilled=a_[m].median(),
                         fresh=b_[m].median(), p=mannwhitneyu(a_[m], b_[m]).pvalue))
chill_table = pd.DataFrame(rows)

d1, d2 = c[c.day == "2026-12-03"], c[c.day == "2026-12-04"]
transfer = []
for cols in (["lipid_index"], ["fat_share_pct"]):
    p = fit_predict(d1, d2, cols, "fat_class_num")
    transfer.append(dict(model=f"day-1 calves -> day-2 calves, {cols[0]}", n=len(d2), **steps(d2.fat_class_num, p),
                         rho=abs(spearmanr(d2[cols[0]], d2.fat_class_num)[0])))
transfer.append(dict(model="day-2 calves, guess the mean", n=len(d2),
                     **steps(d2.fat_class_num, np.full(len(d2), d2.fat_class_num.mean()))))
transfer = pd.DataFrame(transfer)
chill_table.to_csv(OUT / "tables" / "chilled_vs_fresh.csv", index=False)
transfer.to_csv(OUT / "tables" / "chilled_to_fresh_transfer.csv", index=False)
print("calves, same fat class and weight range, medians:")
print(chill_table.round(3).to_string(index=False))
print("\nday-1 calf model used on day-2 calves:")
print(transfer.round(2).to_string(index=False))

# %%
show = [("area_per_w23", "picture area / weight^(2/3)"), ("redness", "redness"), ("water_depth", "water band depth"),
        ("lipid_index", "lipid index (lower = fat)"), ("fat_share_pct", "fat share (%)")]
fig, axes = plt.subplots(1, len(show), figsize=(12, 3.2))
for a, (m, lab) in zip(axes, show):
    data, ticks = [], []
    for fc in ("1", "1+"):
        for day in ("2026-12-03", "2026-12-04"):
            data.append(c[(c.fat_class == fc) & (c.day == day)][m].dropna())
            ticks.append(f"{fc}\n{'chilled' if day == '2026-12-03' else 'fresh'}")
    a.boxplot(data, widths=0.6, showfliers=False)
    for i, v in enumerate(data, 1):
        a.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=8, alpha=0.6)
    a.set_xticks(range(1, 5), ticks, fontsize=7)
    a.set_title(lab, fontsize=9)
fig.suptitle("Calves of fat class 1 and 1+: chilled (day 1) against fresh (day 2)", fontsize=9)
plt.tight_layout(); savefig(fig, "chilled_vs_fresh.png"); plt.show()

# %% [markdown]
# ## 4. Fat colour
#
# Fat turns yellow with carotenoids from the diet (green plants) and with age. Carotenoids absorb blue light
# (440–500 nm) and hardly any green-yellow, so we measure on the **fat pixels only** (the same pixels as the fat map:
# lipid index below 0.985):
#
# **yellowness = R(500–520 nm) / R(450–480 nm)** (higher = more yellow)
#
# The reference band 500–520 nm is chosen to sit before the blood (haem) bands at 540 and 575 nm, which the thin
# membrane over the fat still shows; with them in, the number follows the redness of the meat more than the fat.
#
# The same is measured on lean pixels (lipid index above 1.00) to see whether the fat number only follows the meat
# around it. Carcasses with fewer than `min_fat_pixels` fat pixels get no fat colour. Each scan gets `fat_colour.json`.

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


def fat_colour(scan, c=CONFIG):
    refl, wl = reflectance(scan, c)
    d = OUT / "scans" / scan
    mask = np.load(d / "mask.npy")
    shine = np.load(d / "shine.npy") if (d / "shine.npy").exists() else np.zeros_like(mask)
    sm = ndi.uniform_filter(refl, size=(c["fat_smooth"], c["fat_smooth"], 1))
    bm = lambda w: sm[..., (wl >= w[0]) & (wl <= w[1])].mean(-1)
    lipid = bm(c["lipid_band"]) / np.maximum(0.5 * (bm(c["lipid_left"]) + bm(c["lipid_right"])), 1e-6)
    use = ndi.binary_erosion(mask, iterations=2) & ~shine & (refl.mean(2) >= c["min_brightness"])
    fat, lean = use & (lipid < c["fat_cut"]), use & (lipid > c["lean_cut"])
    rec = dict(scan=scan, fat_colour_version=FAT_COLOUR_VERSION, fat_pixels=int(fat.sum()), lean_pixels=int(lean.sum()))
    for name, k in (("fat", fat), ("lean", lean)):
        if k.sum() >= c["min_fat_pixels"]:
            s = refl[k].mean(0)
            band = lambda w: s[(wl >= w[0]) & (wl <= w[1])].mean()
            rec[f"{name}_yellowness"] = float(band(c["yellow"]) / band(c["blue"]))
            rec[f"{name}_brightness"] = float(band((450, 700)))
            np.save(d / f"{name}_spectrum.npy", np.vstack([wl, s]))
    (d / "fat_colour.json").write_text(json.dumps(rec, indent=1))
    return rec


def colour_done(scan):
    f = OUT / "scans" / scan / "fat_colour.json"
    return f.exists() and json.loads(f.read_text()).get("fat_colour_version") == FAT_COLOUR_VERSION


have_raw = [s for s in DF.index if (SCAN_DIR / s / "capture" / f"{s}.raw").exists()]
todo = [s for s in have_raw if REDO_FAT_COLOUR or not colour_done(s)]
print(f"{len(have_raw)} scans with raw data; {len(todo)} to measure")
errors, t0 = [], time.time()
for i, s in enumerate(todo, 1):
    try:
        fat_colour(s)
    except Exception as e:
        errors.append(f"{s}: {type(e).__name__}: {e}")
    print(f"[{i}/{len(todo)}] {s}  ({time.time() - t0:.0f} s)", end="\r")
for e in errors:
    print("failed:", e)

COL = pd.DataFrame([json.loads((OUT / "scans" / s / "fat_colour.json").read_text()) for s in have_raw
                    if (OUT / "scans" / s / "fat_colour.json").exists()]).set_index("scan")
COL = COL.join(DF[["day", "calf_or_adult", "type_sv", "herd_label", "fat_class", "fat_class_num", "weight_kg", "fat_share_pct"]])
COL.to_csv(OUT / "tables" / "fat_colour_per_scan.csv")

# check
k = COL.fat_yellowness.notna()
print(f"\nfat colour measured on {k.sum()} of {len(COL)} carcasses (the rest have too little fat)")
print("fat is more yellow than lean on the same carcass in "
      f"{np.mean(COL.fat_yellowness[k & COL.lean_yellowness.notna()] > COL.lean_yellowness[k & COL.lean_yellowness.notna()]):.0%}")

# %%
c_ = COL[COL.fat_yellowness.notna()]
rows = []
for name, by, k in (("by day", "day", slice(None)),
                    ("calf or adult, day 1", "calf_or_adult", c_.day == "2026-12-03"),
                    ("animal type, day-1 adults", "type_sv", (c_.day == "2026-12-03") & (c_.calf_or_adult == "adult")),
                    ("herd, day-1 adults", "herd_label", (c_.day == "2026-12-03") & (c_.calf_or_adult == "adult")),
                    ("herd, day-1 females", "herd_label", (c_.day == "2026-12-03") & (c_.type_sv == "Vaja"))):
    x = c_[k]
    g = {v: y.fat_yellowness for v, y in x.groupby(by) if len(y) >= 4}
    for v, y in g.items():
        rows.append(dict(comparison=name, group=v, n=len(y), fat_yellowness=y.median(),
                         lean_yellowness=x[x[by] == v].lean_yellowness.median()))
    if len(g) >= 2:
        p_ = (kruskal if len(g) > 2 else mannwhitneyu)(*g.values()).pvalue
        rows.append(dict(comparison=name, group="p, groups differ", n=sum(map(len, g.values())), fat_yellowness=p_))
for col in ("weight_kg", "fat_class_num", "fat_share_pct", "lean_yellowness"):
    x = c_[c_.day == "2026-12-03"].dropna(subset=[col])
    rows.append(dict(comparison=f"day 1: rho of fat yellowness with {col}", group="all", n=len(x),
                     fat_yellowness=spearmanr(x.fat_yellowness, x[col])[0]))
colour_table = pd.DataFrame(rows)
colour_table.to_csv(OUT / "tables" / "fat_colour.csv", index=False)
print(colour_table.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
x = c_[(c_.day == "2026-12-03")]
grp = x.calf_or_adult.where(x.calf_or_adult == "calf", x.type_sv.map(SEX))
for a, (by, title) in zip(axes, ((grp, "day 1: by animal type"), (x.herd_label, "day 1: by herd"))):
    cats = sorted(by.dropna().unique())
    data = [x.fat_yellowness[by == v] for v in cats]
    a.boxplot(data, widths=0.6, showfliers=False)
    for i, v in enumerate(data, 1):
        a.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=10, alpha=0.6)
    a.set_xticks(range(1, len(cats) + 1), [f"{v}\n({len(d)})" for v, d in zip(cats, data)], fontsize=7)
    a.set_title(title, fontsize=9)
axes[0].set_ylabel("fat yellowness, R(500-520) / R(450-480)")
plt.tight_layout(); savefig(fig, "fat_colour.png"); plt.show()

# %% [markdown]
# ## 5. Summary

# %%
print("HERDS (medians; p rows test whether herds differ):")
print(herd_table.round(3).to_string(index=False))
print("\nLEAVE ONE HERD OUT (fat class in thirds of a class; weight in kg):")
print(loho_fat[loho_fat.herd == "all"].round(2).to_string(index=False))
print(loho_weight[loho_weight.herd == "all"].round(2).to_string(index=False))
print("\nCHILLED AGAINST FRESH (calves, same fat class and weight range):")
print(chill_table.round(3).to_string(index=False))
print(transfer.round(2).to_string(index=False))
print("\nFAT COLOUR:")
print(colour_table.round(3).to_string(index=False))
print("\nTables:", ["herds.csv", "leave_one_herd_out.csv", "chilled_vs_fresh.csv", "chilled_to_fresh_transfer.csv",
                  "fat_colour_per_scan.csv", "fat_colour.csv"])
