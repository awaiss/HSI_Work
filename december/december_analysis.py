# %% [markdown]
# # Njalgies December 2026: carcass scans against the slaughter data
#
# Hyperspectral scans (Specim IQ) of reindeer carcasses at Njalgies on 3 and 4 December 2026, with the tape
# measurements, pH and the slaughter lists.
#
# | Day | Carcasses | State when scanned | pH |
# |---|---|---|---|
# | 3 December | 105 | chilled, slaughtered the day before | ultimate pH |
# | 4 December | 46 | fresh, slaughtered the same morning | early pH |
#
# The two days differ in more than the date (carcass surface, temperature, pH stage, camera distance, mostly calves on
# day 2), so every result is reported **per day** and the days are never pooled blindly.
#
# **How to use.** Run the cells from top to bottom. Each section ends with a check: look at it before going on.
# Section 1 holds every path and setting. Section 6 is the long one (about 3 s per scan); it saves each scan's
# results as it goes, so if it stops you can run it again and it continues where it was.
#
# | Section | What it does |
# |---|---|
# | 1 | Paths and settings |
# | 2 | Ground truth: clean the slaughter lists and the experiment sheet into one table |
# | 3 | Loading and calibration of one scan |
# | 4 | Finding the carcass in one scan |
# | 5 | Shine (mirror-like reflection of the lamps) in one scan |
# | 6 | Process every scan |
# | 7 | Quality check of every outline |
# | 8 | Size: camera against tape (width, length) |
# | 9 | Spectra against the slaughter data |
# | 10 | Summary |

# %% [markdown]
# ## 1. Paths and settings
#
# The notebook expects this layout (the default), and finds everything from its own folder:
#
# ```
# DataSets/
#   2026-12-03 and 04 Njalgies dataset/     <- one folder per scan
#   2026-12-03 and 04 Njalgies Lists/       <- slaughter lists + MeatExperiments sheet
#   Njalgies 2026-12 analysis/
#       code/december/december_analysis.ipynb   <- this notebook
#       results/december/                      <- everything it makes
# ```
#
# If your folders are elsewhere, set `DATA_ROOT` by hand, e.g. `DATA_ROOT = Path(r"C:\...\DataSets")`.

# %%
import os
import re
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import spearmanr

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
LIST_DIR = DATA_ROOT / "2026-12-03 and 04 Njalgies Lists"
OUT = Path(os.environ.get("NJALGIES_OUT", DATA_ROOT / "Njalgies 2026-12 analysis" / "results" / "december"))

ONLY_SCANS = None      # e.g. ["2026-12-03_009", "2026-12-04_020"] to try a few scans first; None = all
REDO = False           # True = process every scan again, even those already done
METHOD_VERSION = 2     # raised whenever the outline or measures change: scans done with an older version are redone

CONFIG = dict(
    rotate_k=3,                 # rotate 270 degrees so the carcass hangs upright, as in the camera preview
    wl_range=(420, 980),        # bands used for spectra (the ends are noisy)
    saturated_dn=4095,          # 12-bit sensor: a raw value at 4095 is clipped

    # white reference panel in the picture (used for the camera-distance check and the cm scale)
    panel_percentile=99.5, panel_rel_thresh=0.85, panel_min_area=300, panel_exclude_dilate=15,

    # carcass: every index is a mean over a wavelength window
    red_win=(640, 670), green_win=(555, 575),             # redness = R(640-670) / R(555-575), myoglobin
    water_left=(880, 910), water_centre=(955, 985), water_right=(995, 1004),   # depth of the 970 nm water band
    slope_num=(950, 980), slope_den=(860, 900),           # NIR slope: above 1 on walls and stands
    seed_ratio_min=1.4,         # "surely meat": the start of the outline
    grow_ratio_min=1.18,        # reddish tissue the outline may grow into, if also wet ...
    grow_depth_min=0.06,
    fat_depth_min=0.06,         # ... or pale tissue that is clearly wet (fresh membranes on day 2, fat)
    grow_slope_max=0.98,        # only where the NIR slope is tissue-like
    grow_spill_max=1.8,
    wall_slope_min=1.05,
    grow_iter=250,              # March used 40; fresh day-2 carcasses are pale, so the outline must grow further
    nb_nir_win=(780, 850), nb_blue_win=(450, 500),     # carcass against background: log(NIR / blue), cut per scan
    nb_smooth=5,                # median filter (pixels) on that ratio before the cut
    min_brightness=0.06, closing_radius=6, min_carcass_px=10000,

    # shine: the lamp seen as in a mirror carries no tissue information
    shine_reflectance=0.95,     # brightest band at least this bright ...
    shine_white_min=0.65,       # ... and white (green/red >= this); tissue keeps its own colour even when bright

    # size
    border_px=3,                # an outline this close to the picture edge is cut by the frame
    centre_smooth_rows=31,
    width_body=(0.15, 0.90),    # share of the visible length where width is measured (skips legs and neck)
    PANEL_SIDE_CM=10.0,         # the white panel is 10 x 10 cm (used only as a check of the cm scale)
    CAMERA_DISTANCE_M=2.0,      # camera to carcass, both days
    CAMERA_FOV_DEG=31.0,        # Specim IQ field of view across its 512 pixels

    random_state=0,
)

for d in ("scans", "figures", "tables"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def savefig(fig, name):
    fig.savefig(OUT / "figures" / name, dpi=150, bbox_inches="tight")


print("data:   ", SCAN_DIR, "| exists:", SCAN_DIR.exists())
print("lists:  ", LIST_DIR, "| exists:", LIST_DIR.exists())
print("results:", OUT)

# %% [markdown]
# ## 2. Ground truth: one clean table per scan
#
# Three sources, joined by the ear tag:
# - **MeatExperiments sheet**: tag, tape length and width (cm), three pH readings, scan file, notes.
#   Sheet1 = 3 December, Sheet2 = 4 December. From row 59 on day 1 the scan column holds only a number; it is expanded.
# - **Slaughter lists of 2 December** (Kuri, Renudden, Sandsele, Tärnaby): scanned paper lists turned into Excel, so
#   the text has recognition errors ("45..00", "ljur", zero for the letter O). They are read row by row in the order
#   number, breed, type, weight, meat class, fat class. Where two animals were merged into one row, the row is split.
# - **Slaughter lists of 4 December** (Malå-Örtträsk, VK-Sjöträskholmen): clean exports.
#
# Sandsele's fat class was unreadable for 15 animals. The list's own class totals (count and kg per class) settle all
# 15 exactly; they are filled in and flagged in `fat_class_note`.

# %%
TYPE_FIX = {"kalv": "Kalv", "vaja": "Vaja", "oxe": "Oxe", "tjur": "Tjur", "ljur": "Tjur", "sarv": "Sarv", "rak": "Rak"}
FAT_NUM = {"1-": 0.67, "1": 1.0, "1+": 1.33, "2-": 1.67, "2": 2.0, "2+": 2.33, "3-": 2.67, "3": 3.0, "3+": 3.33}
SANDSELE_FAT_FROM_TOTALS = {986: "2+", 4679: "3-"}     # the other unreadable Sandsele animals are class 1


def _norm(c):
    return str(c).replace("•", "").replace("·", "").strip()


def parse_scanned_list(path):
    """Rows of a scanned slaughter list, in the order: number, Ren, type, weight, meat class, fat class."""
    herd = re.sub(r"^\d{4}-\d{2}-\d{2} ", "", path.stem)
    df = pd.read_excel(path, header=None)
    rows = []
    for i, r in df.iterrows():
        cells = [_norm(x) for x in r.tolist() if pd.notna(x) and _norm(x) not in ("", ")")]
        parts = [[p.strip() for p in c.split("\n") if p.strip() not in ("", ")")] for c in cells]
        nums = [p for p in parts if p and all(re.fullmatch(r"\)?\s*\d{3,6}", x) for x in p)]
        if not nums:
            continue
        k = len(nums[0])                                   # two animals merged into one row: k = 2
        for j in range(k):
            toks = [(p[j], False) if len(p) == k else (p[0], k > 1) for p in parts if len(p) in (1, k)]
            rec, stage = dict(source=path.name, herd=herd), "num"
            for t, shared in toks:
                t0 = t.lstrip(")").strip()
                if stage == "num" and re.fullmatch(r"\d{3,6}", t0):
                    rec["tag"], stage = int(t0), "type"
                elif t0.lower().startswith("ren"):
                    continue
                elif stage == "type" and t0.lower() in TYPE_FIX:
                    rec["type_sv"], stage = TYPE_FIX[t0.lower()], "weight"
                elif stage == "weight" and re.fullmatch(r"\d{1,3}\.{1,2}\d{1,2}", t0):
                    rec["weight_kg"], stage = float(t0.replace("..", ".")), "meat"
                elif stage == "meat" and re.fullmatch(r"[0OoPp][+-]?", t0):
                    rec["meat_class"], stage = re.sub(r"^[0o]", "O", t0).upper(), "fat"
                elif stage == "fat" and re.fullmatch(r"[1-4][+-]?", t0) and not shared:
                    rec["fat_class"], stage = t0, "done"
                elif "nej" in t0.lower():
                    break
            if "tag" in rec and "weight_kg" in rec:
                rows.append(rec)
    return rows


def parse_export_list(path):
    d = pd.read_excel(path, sheet_name=0)
    herd = "Malå-Örtträsk" if "Mal" in path.name else "VK-Sjöträskholmen"
    return [dict(source=path.name, herd=herd, tag=int(r["Djurnummer"]), type_sv=str(r["Djurtyp"]).strip(),
                 weight_kg=float(r["Vikt"]), meat_class=str(r["Köttklass"]).strip(), fat_class=str(r["Fettklass"]).strip())
            for _, r in d.iterrows()]


def load_slaughter_lists(list_dir):
    rows = []
    for p in sorted(list_dir.glob("*.xlsx")):
        if p.name.startswith("MeatExperiments"):
            continue
        rows += parse_export_list(p) if "Djurnummer" in pd.read_excel(p, nrows=0).columns else parse_scanned_list(p)
    s = pd.DataFrame(rows)
    s["fat_class_note"] = ""
    miss = (s.herd == "Sandsele") & s.fat_class.isna()
    for i in s.index[miss]:
        s.loc[i, "fat_class"] = SANDSELE_FAT_FROM_TOTALS.get(int(s.loc[i, "tag"]), "1")
        s.loc[i, "fat_class_note"] = "unreadable in list; set from the list's class totals (count and kg match)"
    s["fat_class_num"] = s.fat_class.map(FAT_NUM)
    s["calf_or_adult"] = np.where(s.type_sv == "Kalv", "calf", "adult")
    return s


def load_experiment_sheet(path):
    out = []
    for sheet, day in (("Sheet1", "2026-12-03"), ("Sheet2", "2026-12-04")):
        d = pd.read_excel(path, sheet_name=sheet, header=None)
        hdr = [i for i in range(8) if str(d.iat[i, 1]).strip() == "No"][0]
        for _, r in d.iloc[hdr + 1:].iterrows():
            if pd.isna(pd.to_numeric(r[1], errors="coerce")) or pd.isna(pd.to_numeric(r[2], errors="coerce")):
                continue
            ph_txt = str(r[6]) if pd.notna(r[6]) else ""
            ph = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ph_txt)]
            f = str(r[7]).strip() if pd.notna(r[7]) else ""
            f = re.sub(r"^(\d{4}-\d{2}-\d{2})[-_](\d{3})$", r"\1_\2", f)
            if re.fullmatch(r"\d{1,3}", f):
                f = f"{day}_{int(f):03d}"
            out.append(dict(scan=f, day=day, no=int(r[1]), tag=int(r[2]),
                            length_cm=pd.to_numeric(r[3], errors="coerce"), width_cm=pd.to_numeric(r[4], errors="coerce"),
                            ph_mean=np.mean(ph) if ph else np.nan, ph_readings=ph_txt,
                            notes=" ".join(str(r[c]).strip() for c in d.columns if c > 7 and pd.notna(r[c]))))
    ex = pd.DataFrame(out)
    ex["ph_stage"] = np.where(ex.day == "2026-12-03", "ultimate (chilled ~1 day)", "early (fresh, same day)")
    return ex


slaughter = load_slaughter_lists(LIST_DIR)
experiment = load_experiment_sheet(LIST_DIR / "MeatExperiments 2026-12-03 and 04.xlsx")
GT = experiment.merge(slaughter, on="tag", how="left", validate="one_to_one").set_index("scan").sort_index()
GT.to_csv(OUT / "tables" / "ground_truth_per_scan.csv")
slaughter.to_csv(OUT / "tables" / "slaughter_lists_clean.csv", index=False)

# check
print(f"slaughter lists: {len(slaughter)} animals", slaughter.groupby("herd").weight_kg.agg(["count", "sum"]).round(1).to_dict("index"))
print(f"experiment sheet: {len(experiment)} scans", experiment.day.value_counts().to_dict())
print("scans with no slaughter-list match:", GT.index[GT.herd.isna()].tolist())
print("calves / adults per day:", GT.groupby(["day", "calf_or_adult"]).size().to_dict())

# %% [markdown]
# ## 3. Loading and calibration
#
# Every scan folder holds the raw cube and, measured with it, a dark and a white reference (`capture/`).
# Reflectance = (raw − dark) / (white − dark), then the picture is turned upright. Pixels where the raw value hit
# the sensor's maximum (4095) are clipped and are counted as shine later.

# %%
DT = {1: np.uint8, 2: np.int16, 4: np.float32, 12: np.uint16}


def read_hdr(p):
    t = Path(p).read_text(errors="ignore")
    g = lambda k: re.search(rf"^{k}\s*=\s*(.+)$", t, re.M | re.I).group(1).strip()
    wl = re.search(r"wavelength\s*=\s*\{([^}]*)\}", t, re.I)
    return dict(samples=int(g("samples")), lines=int(g("lines")), bands=int(g("bands")), dtype=int(g("data type")),
                interleave=g("interleave").lower(),
                wl=np.array([float(x) for x in wl.group(1).split(",")]) if wl else None)


def read_envi(hdr):
    h = read_hdr(hdr)
    a = np.fromfile(Path(hdr).with_suffix(".raw"), dtype=DT[h["dtype"]])
    if h["interleave"] == "bil":
        a = a.reshape(h["lines"], h["bands"], h["samples"]).transpose(0, 2, 1)
    elif h["interleave"] == "bip":
        a = a.reshape(h["lines"], h["samples"], h["bands"])
    else:
        a = a.reshape(h["bands"], h["lines"], h["samples"]).transpose(1, 2, 0)
    return a.astype(np.float32), h["wl"]


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def band_mean(px, wl, w):
    return px[..., (wl >= w[0]) & (wl <= w[1])].mean(-1)


def detect_panel(refl, c=CONFIG):
    """The white panel: the brightest large, compact blob."""
    bright = refl.mean(2)
    lab, _ = ndi.label(ndi.binary_opening(bright > c["panel_rel_thresh"] * np.percentile(bright, c["panel_percentile"]),
                                          structure=disk(2)))
    best, best_score = 0, 0.0
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        area = int((lab[sl] == i).sum())
        if area < c["panel_min_area"]:
            continue
        score = area * (area / lab[sl].size) * bright[lab == i].mean()
        if score > best_score:
            best, best_score = i, score
    return (lab == best) if best else None


def calibrate(scan, c=CONFIG):
    cap = SCAN_DIR / scan / "capture"
    raw, wl = read_envi(cap / f"{scan}.hdr")
    clipped = (raw >= c["saturated_dn"]).any(2)
    dark = read_envi(cap / f"DARKREF_{scan}.hdr")[0].mean(0)
    white = read_envi(cap / f"WHITEREF_{scan}.hdr")[0].mean(0) - dark
    refl = np.clip((raw - dark[None]) / np.maximum(white[None], 1e-6), 0, 1.5)
    panel = detect_panel(refl, c)
    rot = lambda a: None if a is None else np.ascontiguousarray(np.rot90(a, c["rotate_k"]))
    return rot(refl), wl, rot(panel), rot(clipped)


def to_rgb(cube, wl, nm=(640, 550, 460)):
    rgb = cube[..., [int(np.argmin(abs(wl - x))) for x in nm]]
    lo, hi = np.percentile(rgb, (1, 99))
    return np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)


def all_scans():
    found = sorted(p.parent.parent.name for p in SCAN_DIR.glob("*/capture/*.hdr")
                   if not p.stem.upper().startswith(("DARKREF", "WHITEREF")) and p.with_suffix(".raw").exists())
    return [s for s in found if ONLY_SCANS is None or s in ONLY_SCANS]


SCANS = all_scans()
print(f"{len(SCANS)} scans with raw data; {sum(s in GT.index for s in SCANS)} of them in the experiment sheet")
print("scans not in the sheet (tests or references, left out):", [s for s in SCANS if s not in GT.index])

# check: one scan
EXAMPLE = next(s for s in SCANS if s in GT.index)
refl, wl, panel, clipped = calibrate(EXAMPLE)
print(f"{EXAMPLE}: {refl.shape}, {wl[0]:.0f}-{wl[-1]:.0f} nm; panel {0 if panel is None else int(panel.sum())} px, "
      f"panel reflectance {np.median(refl[panel].mean(1)) if panel is not None else float('nan'):.2f} (should be about 1)")
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(to_rgb(refl, wl))
if panel is not None:
    ax[0].contour(panel, [0.5], colors="cyan", linewidths=1)
ax[0].set_title(f"{EXAMPLE}: colour picture, panel in cyan")
ax[0].set_axis_off()
if panel is not None:
    ax[1].plot(wl, np.median(refl[panel], 0), label="white panel")
ax[1].plot(wl, np.median(refl[refl.shape[0] // 2, refl.shape[1] // 2 - 5:refl.shape[1] // 2 + 5], 0), label="picture centre")
ax[1].set_xlabel("wavelength (nm)"); ax[1].set_ylabel("reflectance"); ax[1].legend(frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Finding the carcass
#
# Two steps, combined.
#
# **a. Carcass against background (new since the first December run).** The background (dark cloth, walls, the
# stand) reflects much more near-infrared (780-850 nm) than blue (450-500 nm); every part of the carcass, red meat,
# pale membrane and fat alike, reflects them about equally. So the log ratio NIR / blue splits the picture into two
# groups, and the cut between them is found for each scan by itself (Otsu's method), so it follows changes in light
# and camera distance. The piece of that split that holds the most clearly red meat is the carcass.
#
# **b. The March recipe** (seed in red meat, grow into reddish-wet or pale-wet tissue, stop at walls). On its own it
# missed large pale areas, above all the membrane-covered fresh carcasses of day 2 and the pale flanks of day 1. It
# is kept because it catches the darkest red meat (neck, cut surfaces), which is almost as dark as the background in
# blue and NIR. The outline is the union of a and b, closed and with holes filled.

# %%
def red_green(px, wl, c=CONFIG):
    return band_mean(px, wl, c["red_win"]) / (band_mean(px, wl, c["green_win"]) + 1e-6)


def water_depth(px, wl, c=CONFIG):
    """Depth of the 970 nm water band below a straight line: independent of brightness."""
    lw, cw, rw = c["water_left"], c["water_centre"], c["water_right"]
    L, C, R = band_mean(px, wl, lw), band_mean(px, wl, cw), band_mean(px, wl, rw)
    xl, xc, xr = np.mean(lw), np.mean(cw), np.mean(rw)
    return 1 - C / (L + (R - L) * (xc - xl) / (xr - xl) + 1e-6)


def nir_slope(px, wl, c=CONFIG):
    return band_mean(px, wl, c["slope_num"]) / (band_mean(px, wl, c["slope_den"]) + 1e-6)


def green_spill(px, wl):
    return band_mean(px, wl, (540, 550)) / ((band_mean(px, wl, (520, 530)) + band_mean(px, wl, (560, 570))) / 2 + 1e-6)


def grow_from_red_meat(refl, wl, panel, c=CONFIG):
    """The March recipe: seed in very red meat and grow into tissue-like neighbours."""
    bright = refl.mean(2)
    ratio, depth, slope = red_green(refl, wl, c), water_depth(refl, wl, c), nir_slope(refl, wl, c)
    valid = bright > c["min_brightness"]
    if panel is not None:
        valid &= ~ndi.binary_dilation(panel, structure=disk(c["panel_exclude_dilate"]))
    clean = lambda m: ndi.median_filter(m.astype(np.uint8), size=3).astype(bool)
    seed = clean(valid & (ratio > c["seed_ratio_min"]))
    meat = valid & (ratio > c["grow_ratio_min"]) & (depth > c["grow_depth_min"]) & (slope < c["grow_slope_max"])
    pale = (valid & ~meat & (depth > c["fat_depth_min"]) & (slope < c["grow_slope_max"])
            & (green_spill(refl, wl) < c["grow_spill_max"]))
    tissue = clean(meat | pale)
    lab, n = ndi.label(ndi.binary_closing(seed, structure=disk(c["closing_radius"])) & valid)
    if n == 0:
        raise RuntimeError("no red meat found")
    counts = np.bincount(lab[seed], minlength=n + 1)
    counts[0] = 0
    core = ndi.binary_fill_holes(lab == int(counts.argmax()))
    core = ndi.binary_dilation(core, iterations=c["grow_iter"], mask=tissue | core)
    mask = ndi.binary_closing(core, structure=disk(c["closing_radius"])) & valid | core
    mask = ndi.binary_fill_holes(mask)
    mask &= ~((slope > c["wall_slope_min"]) & (ratio < c["grow_ratio_min"]))
    mask = ndi.binary_opening(mask, structure=disk(2))
    lab2, n2 = ndi.label(mask)
    if n2 > 1:
        mask = lab2 == (np.bincount(lab2.ravel())[1:].argmax() + 1)
    if mask.sum() < c["min_carcass_px"]:
        raise RuntimeError(f"carcass too small ({int(mask.sum())} px): no carcass in view?")
    return mask, dict(ratio=ratio, depth=depth, slope=slope, seed=seed)


def otsu_threshold(v, bins=256):
    """The cut that best splits v into two groups (Otsu's method)."""
    h, e = np.histogram(v, bins=bins)
    mid = (e[:-1] + e[1:]) / 2
    w1 = np.cumsum(h)
    w2 = w1[-1] - w1
    s1 = np.cumsum(h * mid)
    m1, m2 = s1 / np.maximum(w1, 1), (s1[-1] - s1) / np.maximum(w2, 1)
    return float(mid[np.argmax(w1 * w2 * (m1 - m2) ** 2)])


def nir_blue(px, wl, c=CONFIG):
    """log(NIR / blue): high on cloth, walls and stand, low on every kind of carcass surface."""
    return np.log(band_mean(px, wl, c["nb_nir_win"]) + 1e-3) - np.log(band_mean(px, wl, c["nb_blue_win"]) + 1e-3)


def edge_safe(op, m, r):
    """Opening or closing that treats the picture edge as continuing, so a carcass cut by the frame keeps its edge rows."""
    p = r + 1
    return op(np.pad(m, p, mode="edge"), structure=disk(r))[p:-p, p:-p]


def segment_carcass(refl, wl, panel, c=CONFIG):
    nb = ndi.median_filter(nir_blue(refl, wl, c), c["nb_smooth"])
    ratio = red_green(refl, wl, c)
    valid = np.isfinite(nb)
    if panel is not None:
        valid &= ~ndi.binary_dilation(panel, structure=disk(c["panel_exclude_dilate"]))
    v = nb[valid]
    cut = otsu_threshold(np.clip(v, *np.percentile(v, (1, 99))))
    body = edge_safe(ndi.binary_opening, valid & (nb < cut), 2)
    lab, n = ndi.label(body)
    seed = ndi.median_filter((valid & (ratio > c["seed_ratio_min"])).astype(np.uint8), size=3).astype(bool)
    counts = np.bincount(lab[seed], minlength=n + 1)
    counts[0] = 0
    if n == 0 or counts.max() == 0:
        raise RuntimeError("no red meat found")
    mask = lab == int(counts.argmax())
    try:
        red_part, diag = grow_from_red_meat(refl, wl, panel, c)
        mask |= red_part
    except RuntimeError:
        diag = dict(ratio=ratio, depth=water_depth(refl, wl, c), slope=nir_slope(refl, wl, c), seed=seed)
    mask = ndi.binary_fill_holes(edge_safe(ndi.binary_closing, mask, 5))
    mask = edge_safe(ndi.binary_opening, mask, 3)
    lab2, n2 = ndi.label(mask)
    if n2 > 1:
        mask = lab2 == (np.bincount(lab2.ravel())[1:].argmax() + 1)
    if mask.sum() < c["min_carcass_px"]:
        raise RuntimeError(f"carcass too small ({int(mask.sum())} px): no carcass in view?")
    diag.update(nir_blue=nb, nir_blue_cut=cut)
    return mask, diag


# check: one scan from each day
fig, axes = plt.subplots(1, 4, figsize=(10, 3.4))
for k, s in enumerate([next((x for x in SCANS if x.startswith(d) and x in GT.index), None) for d in ("2026-12-03", "2026-12-04")]):
    if s is None:
        continue
    r_, w_, p_, _ = calibrate(s)
    m_, d_ = segment_carcass(r_, w_, p_)
    axes[2 * k].imshow(to_rgb(r_, w_)); axes[2 * k].contour(m_, [0.5], colors="lime", linewidths=1)
    axes[2 * k].set_title(f"{s}\n{GT.loc[s, 'type_sv']}, outline in green", fontsize=8)
    axes[2 * k + 1].imshow(d_["depth"], vmin=0, vmax=0.15); axes[2 * k + 1].set_title("water-band depth", fontsize=8)
for a in axes:
    a.set_axis_off()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Shine
#
# Shine is the lamp seen as in a mirror: it carries no tissue information and is left out of every spectrum.
# A pixel is shine when the raw value was clipped at the sensor maximum, **or** when its brightest band is at least
# as bright as the white panel (≥ 0.95) **and** it is white (green at least 0.65 × red). The second condition is new
# since March: in the lab scans, bright fat kept its own colour (green about 0.4 × red) while shine had the lamp's
# colour, so brightness alone threw away good fat pixels.

# %%
def find_shine(refl, wl, mask, clipped, c=CONFIG):
    keep = (wl >= c["wl_range"][0]) & (wl <= c["wl_range"][1])
    sm = ndi.uniform_filter(refl, size=(3, 3, 1))
    bright = sm[..., keep].max(-1) >= c["shine_reflectance"]
    white = band_mean(sm, wl, c["green_win"]) / (band_mean(sm, wl, c["red_win"]) + 1e-6) >= c["shine_white_min"]
    return mask & (clipped | (bright & white)), mask & bright


# check
m_, _ = segment_carcass(refl, wl, panel)
sh_, old_ = find_shine(refl, wl, m_, clipped)
print(f"{EXAMPLE}: shine {100 * sh_.sum() / m_.sum():.2f}% of the carcass "
      f"(brightness alone, as in March, would be {100 * old_.sum() / m_.sum():.2f}%)")
img = to_rgb(refl, wl).copy()
img[sh_] = (0, 0.7, 0.85)
plt.figure(figsize=(4, 4)); plt.imshow(img); plt.contour(m_, [0.5], colors="lime", linewidths=0.8)
plt.title(f"{EXAMPLE}: shine in cyan"); plt.axis("off"); plt.show()

# %% [markdown]
# ## 6. Process every scan
#
# For each scan: calibrate, find the carcass and its shine, measure its size, and average its spectrum (shine left
# out). Each scan's results go to `results/december/scans/<scan>/` as soon as it is done. A scan that fails is
# skipped and written to `errors.log`, and the loop goes on. Running the cell again only does the scans that are
# missing or were made with an older version of the method (set `REDO = True` in section 1 to redo all).
#
# **Size in pixels.** Length runs along the carcass's centre line, so a tilted carcass gets its true length.
# Width is measured across the centre line (row width × cos of the tilt) in the middle part of the body
# (15-90 % of the visible length, which skips the legs and the neck); the table keeps the maximum and the median.
# When the outline touches the top or bottom of the picture, the frame cut the carcass and the length is only what
# is visible.

# %%
def centre_line(m, c=CONFIG):
    rows = np.flatnonzero(m.any(1))
    sub = m[rows]
    x = (sub.argmax(1) + (m.shape[1] - 1 - sub[:, ::-1].argmax(1))) / 2
    k = min(c["centre_smooth_rows"], len(x) // 2 * 2 - 1)
    xs = ndi.uniform_filter1d(x, k, mode="nearest") if k >= 3 else x
    return rows, xs


def size_measures(m, c=CONFIG):
    rows, xs = centre_line(m, c)
    seg = np.hypot(np.diff(rows), np.diff(xs))
    along = np.r_[0, np.cumsum(seg)]
    L = float(along[-1])
    tilt = np.arctan(np.gradient(xs, rows))
    w = m[rows].sum(1) * np.cos(tilt)
    body = (along >= c["width_body"][0] * L) & (along <= c["width_body"][1] * L)
    b = c["border_px"]
    return dict(visible_length_px=L, max_width_px=float(w[body].max()), median_width_px=float(np.median(w[body])),
                widest_at_share=float(along[body][np.argmax(w[body])] / L), area_px=int(m.sum()),
                cut_top=bool(m[:b].any()), cut_bottom=bool(m[-b:].any()),
                touch_side=bool(m[:, :b].any() or m[:, -b:].any()))


def process_scan(scan, c=CONFIG):
    d = OUT / "scans" / scan
    d.mkdir(parents=True, exist_ok=True)
    refl, wl, panel, clipped = calibrate(scan, c)
    mask, diag = segment_carcass(refl, wl, panel, c)
    shine, shine_old = find_shine(refl, wl, mask, clipped, c)
    use = ndi.binary_erosion(mask, iterations=2) & ~shine
    keep = (wl >= c["wl_range"][0]) & (wl <= c["wl_range"][1])
    spec = np.median(refl[use][:, keep], 0)
    rec = dict(scan=scan, method_version=METHOD_VERSION, **size_measures(mask, c),
               panel_px=0 if panel is None else int(panel.sum()),
               panel_side_px=np.nan if panel is None else float(np.sqrt(panel.sum())),
               panel_reflectance=np.nan if panel is None else float(np.median(refl[panel].mean(1))),
               shine_pct=100 * float(shine.sum() / mask.sum()), shine_brightness_only_pct=100 * float(shine_old.sum() / mask.sum()),
               clipped_pct=100 * float((clipped & mask).sum() / mask.sum()),
               redness=float(np.median(diag["ratio"][use])), water_depth=float(np.median(diag["depth"][use])),
               nir_slope=float(np.median(diag["slope"][use])), brightness=float(np.median(refl[use][:, keep].mean(1))))
    np.save(d / "mask.npy", mask)
    np.save(d / "shine.npy", shine)
    np.save(d / "spectrum.npy", np.vstack([wl[keep], spec]))
    plt.imsave(d / "picture.png", to_rgb(refl, wl))
    (d / "measures.json").write_text(json.dumps(rec, indent=1))
    return rec


def is_done(scan):
    f = OUT / "scans" / scan / "measures.json"
    return f.exists() and json.loads(f.read_text()).get("method_version", 1) == METHOD_VERSION


todo = [s for s in SCANS if s in GT.index and (REDO or not is_done(s))]
print(f"{len(todo)} scans to process ({len(SCANS) - len(todo)} done before or not in the sheet)")
errors, t0 = [], time.time()
for k, s in enumerate(todo, 1):
    try:
        process_scan(s)
    except Exception as e:
        errors.append(f"{s}: {type(e).__name__}: {e}")
    print(f"[{k}/{len(todo)}] {s}  ({time.time() - t0:.0f} s)", end="\r")
with open(OUT / "errors.log", "a", encoding="utf-8") as f:
    for e in errors:
        f.write(time.strftime("%Y-%m-%d %H:%M ") + e + "\n")

M = pd.DataFrame([json.loads((OUT / "scans" / s / "measures.json").read_text())
                  for s in SCANS if (OUT / "scans" / s / "measures.json").exists()]).set_index("scan")
DF = M.join(GT, how="inner")
DF.to_csv(OUT / "tables" / "measures_per_scan.csv")

# check
print(f"\ndone: {len(M)} scans; failed this run: {len(errors)}")
for e in errors:
    print("  ", e)
print(DF.groupby("day")[["visible_length_px", "max_width_px", "panel_side_px", "shine_pct"]].median().round(1))

# %% [markdown]
# ## 7. Quality check: every outline
#
# One picture per scan with the outline (green), the centre line (yellow) and the white panel (cyan).
# Look for outlines that leak into the background or miss part of the carcass, and note the scan names.
# The table lists scans whose outline touches the side of the picture or whose area is far from the day's median.

# %%
def gallery(scans, name, ncol=10):
    nrow = -(-len(scans) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.7 * ncol, 2.1 * nrow), squeeze=False)
    for a in axes.flat:
        a.set_axis_off()
    for a, s in zip(axes.flat, scans):
        d = OUT / "scans" / s
        m = np.load(d / "mask.npy")
        rows, xs = centre_line(m)
        a.imshow(plt.imread(d / "picture.png")); a.contour(m, [0.5], colors="lime", linewidths=0.5)
        a.plot(xs, rows, color="yellow", lw=0.6)
        a.set_title(f"{s[5:]}\n{GT.loc[s, 'type_sv']} {GT.loc[s, 'weight_kg']:.0f} kg", fontsize=6)
    plt.tight_layout()
    savefig(fig, name)
    plt.show()


for day in sorted(DF.day.unique()):
    gallery(list(DF.index[DF.day == day]), f"outlines_{day}.png")

med = DF.groupby("day").area_px.transform("median")
qc = DF[(DF.touch_side) | (DF.area_px < 0.5 * med) | (DF.area_px > 1.8 * med)][["day", "area_px", "touch_side"]]
qc.to_csv(OUT / "tables" / "quality_flags.csv")
print("scans to look at:", "none" if qc.empty else "")
print(qc.to_string())

# %% [markdown]
# ## 8. Size: camera against tape
#
# **Pixels to centimetres.** The camera stood 2 m from the carcass on both days. The Specim IQ sees 31 degrees across
# its 512 pixels, so one pixel is 2 x 200 cm x tan(15.5 deg) / 512 = 0.217 cm at the carcass. The 10 cm white panel
# checks this: on day 1 it is about 45 px wide (0.221 cm/px, 2 % off). On day 2 it is only about 31 px, so the panel
# stood further back than the carcass that day (about 3 m); a cm scale taken from the panel would make day-2
# carcasses 50 % too large. The fixed 2 m scale is therefore used for every scan and the panel is only a check.
#
# The camera's widths in cm are compared with the tape **directly**, without any fitting: the mean difference
# (camera minus tape, its bias), the mean absolute difference, and Spearman's rho, per day and per calf / adult.
# Two camera widths: the maximum and the median across the body (15-90 % of the visible length).
#
# **Length** can only be compared for carcasses the frame did not cut (top and bottom both free).

# %%
c_ = CONFIG
CM_PER_PX = 2 * c_["CAMERA_DISTANCE_M"] * 100 * np.tan(np.radians(c_["CAMERA_FOV_DEG"] / 2)) / 512
print(f"cm per pixel at {c_['CAMERA_DISTANCE_M']} m: {CM_PER_PX:.4f}")
print("check with the white panel (cm per pixel it would give, median per day):",
      (c_["PANEL_SIDE_CM"] / DF.groupby("day").panel_side_px.median()).round(4).to_dict())
for k in ("max_width", "median_width", "visible_length"):
    DF[f"{k}_cm_cam"] = DF[f"{k}_px"] * CM_PER_PX

size_rows = []
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for (cam, tape, label), a in zip((("max_width_cm_cam", "width_cm", "max width"), ("median_width_cm_cam", "width_cm", "median width"),
                                   ("visible_length_cm_cam", "length_cm", "length")), axes):
    d0 = DF[DF[tape].notna()]
    if label == "length":
        d0 = d0[~(d0.cut_top | d0.cut_bottom)]
    for day, d1 in d0.groupby("day"):
        for grp, d in [("all", d1), *d1.groupby("calf_or_adult")]:
            if len(d) < 4:
                size_rows.append(dict(measure=label, day=day, group=grp, n=len(d)))
                continue
            diff = d[cam] - d[tape]
            size_rows.append(dict(measure=label, day=day, group=grp, n=len(d), bias_cm=diff.mean(),
                                  mean_abs_diff_cm=diff.abs().mean(), spearman_rho=spearmanr(d[cam], d[tape])[0]))
        for grp, mk in (("calf", "o"), ("adult", "^")):
            g = d1[d1.calf_or_adult == grp]
            a.scatter(g[cam], g[tape], marker=mk, s=16, alpha=0.7, label=f"{day[5:]} {grp}")
    if len(d0) < 4:
        a.text(0.5, 0.5, f"{len(d0)} uncut carcasses: too few", ha="center", transform=a.transAxes); a.set_axis_off()
        continue
    lo, hi = np.nanmin(d0[[cam, tape]].values), np.nanmax(d0[[cam, tape]].values)
    a.plot([lo, hi], [lo, hi], color="grey", lw=0.8, ls="--", label="camera = tape")
    a.set_xlabel(f"camera {label} (cm)"); a.set_ylabel(f"tape {'length' if label == 'length' else 'width'} (cm)")
    a.set_title(f"{label}: camera against tape", fontsize=9); a.legend(frameon=False, fontsize=7)
plt.tight_layout(); savefig(fig, "size_camera_vs_tape.png"); plt.show()
size_table = pd.DataFrame(size_rows)
size_table.to_csv(OUT / "tables" / "size_camera_vs_tape.csv", index=False)
print(size_table.round(2).to_string(index=False))
print("complete (uncut) carcasses per day:", DF[~(DF.cut_top | DF.cut_bottom)].groupby("day").size().to_dict())

# %% [markdown]
# ## 9. Spectra against the slaughter data
#
# Four simple numbers per carcass, from the median spectrum of its non-shine pixels: **redness** (myoglobin),
# **water-band depth**, **NIR slope** and **brightness**. Each is compared with weight, fat class and pH by Spearman's
# rho, **per day and separately for calves and adults**, because calf against adult alone explains most of weight and
# fat class. With many tests some p-values fall under 0.05 by chance: the table says how many to expect.

# %%
FEATURES = ["redness", "water_depth", "nir_slope", "brightness"]
TARGETS = ["weight_kg", "fat_class_num", "ph_mean"]
rows = []
for day in sorted(DF.day.unique()):
    for grp in ("calf", "adult"):
        d = DF[(DF.day == day) & (DF.calf_or_adult == grp)]
        for f in FEATURES:
            for t in TARGETS:
                dd = d[[f, t]].dropna()
                if len(dd) < 8 or dd[t].nunique() < 2:
                    continue
                rho, p = spearmanr(dd[f], dd[t])
                rows.append(dict(day=day, group=grp, n=len(dd), feature=f, target=t, rho=rho, p=p))
corr = pd.DataFrame(rows)
corr.to_csv(OUT / "tables" / "spectra_vs_slaughter.csv", index=False)
if len(corr):
    print(f"{len(corr)} tests; {int((corr.p < 0.05).sum())} with p < 0.05, about {0.05 * len(corr):.1f} expected by chance")
    print(corr.sort_values("p").head(12).round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(corr.groupby(["day", "group"])), figsize=(3.2 * len(corr.groupby(["day", "group"])), 3), squeeze=False)
    for a, ((day, grp), g) in zip(axes[0], corr.groupby(["day", "group"])):
        tab = g.pivot(index="feature", columns="target", values="rho").reindex(index=FEATURES, columns=TARGETS)
        im = a.imshow(tab.values, cmap="RdBu_r", vmin=-1, vmax=1)
        for (r_, c_), v in np.ndenumerate(tab.values):
            if np.isfinite(v):
                a.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=7)
        a.set_xticks(range(len(TARGETS)), ["weight", "fat class", "pH"], fontsize=7)
        a.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
        a.set_title(f"{day}, {grp}s (n {g.n.max()})", fontsize=8)
    fig.colorbar(im, ax=axes[0].tolist(), label="Spearman rho", shrink=0.8)
    savefig(fig, "spectra_vs_slaughter.png"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for a, day in zip(ax, sorted(DF.day.unique())):
    for grp, col in (("calf", "#2F6FA8"), ("adult", "#D2691E")):
        for s in DF.index[(DF.day == day) & (DF.calf_or_adult == grp)]:
            w_, sp = np.load(OUT / "scans" / s / "spectrum.npy")
            a.plot(w_, sp, color=col, lw=0.5, alpha=0.4)
        a.plot([], [], color=col, label=grp)
    a.set_title(day); a.set_xlabel("wavelength (nm)"); a.legend(frameon=False)
ax[0].set_ylabel("median reflectance (shine left out)")
plt.tight_layout(); savefig(fig, "spectra_per_carcass.png"); plt.show()

# %% [markdown]
# ## 10. Summary

# %%
print("DATA")
print(f"  scans processed: {len(M)}; failed: see {OUT / 'errors.log'}")
print("  per day:", DF.groupby(["day", "calf_or_adult"]).size().to_dict())
print("CARCASS IN THE PICTURE")
print("  cut by the frame (top or bottom):", DF.groupby("day").apply(lambda d: f"{int((d.cut_top | d.cut_bottom).sum())} of {len(d)}").to_dict())
print("  white panel side (px, median):", DF.groupby("day").panel_side_px.median().round(1).to_dict())
print("SHINE  (median % of a carcass)")
print("  new rule:", DF.groupby("day").shine_pct.median().round(2).to_dict(),
      "| brightness only (March rule):", DF.groupby("day").shine_brightness_only_pct.median().round(2).to_dict())
print("SIZE: camera against tape")
print(size_table.round(2).to_string(index=False))
print("\nAll tables:", OUT / "tables")
print("All figures:", OUT / "figures")
