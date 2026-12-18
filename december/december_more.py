# %% [markdown]
# # Njalgies December 2026: unsure carcasses, high pH and herds
#
# This notebook runs **after** `december_analysis.ipynb` and `december_models.ipynb`. It only reads their tables
# (`measures_per_scan.csv`, `fat_share_per_scan.csv`, `slaughter_lists_clean.csv`); it does not open the scans.
# It uses December data only.
#
# | Section | Question |
# |---|---|
# | 1 | Paths and settings |
# | 2 | Unsure carcasses: can the picture grade the carcasses it is sure about, and send the rest to the grader? |
# | 3 | High pH: which carcasses end up at pH 6.0 or above (day 1)? |
# | 4 | Herds: which herd sends the best animals, comparing like with like? |
# | 5 | Where the grader looks: fat at the tail (calves) and along the spine (bulls) against fat over the whole carcass |
# | 6 | Summary |
#
# **Herd names.** With `ANONYMISE_HERDS = True` (the default) tables and figures show herds as *herd A, B, ...*,
# with the same letters as `december_extra`. The key is printed in section 1 only.

# %% [markdown]
# ## 1. Paths and settings

# %%
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, mannwhitneyu, kruskal, fisher_exact, spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)


def find_out():
    if os.environ.get("NJALGIES_OUT"):
        return Path(os.environ["NJALGIES_OUT"])
    here = Path.cwd().resolve()
    usual = Path.home() / "OneDrive - Luleå University of Technology" / "Desktop" / "PostDoc" / "DataSets"
    for p in [here, *here.parents, usual]:
        if (p / "Njalgies 2026-12 analysis" / "results" / "december").exists():
            return p / "Njalgies 2026-12 analysis" / "results" / "december"
    raise FileNotFoundError("Could not find 'Njalgies 2026-12 analysis/results/december': set OUT by hand in this cell.")


OUT = find_out()
ANONYMISE_HERDS = True
CONFIG = dict(
    sure_share=(0.25, 0.50, 0.75, 1.00),   # share of carcasses the picture grades by itself (rest to the grader)
    high_ph=6.0,                           # pH at or above this counts as high (DFD risk; 5.8 also shown)
    min_herd_n=4,                          # herds with fewer animals of a type are left out of tests
)
for d_ in ("figures", "tables"):
    (OUT / d_).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
SEX = {"Vaja": "female", "Oxe": "male (oxe)", "Tjur": "male (tjur)", "Kalv": "calf"}
FAT_TICKS = ([0.67, 1, 1.33, 1.67, 2, 2.33, 2.67], ["1-", "1", "1+", "2-", "2", "2+", "3-"])


def savefig(fig, name):
    fig.savefig(OUT / "figures" / name, dpi=150, bbox_inches="tight")


DF = pd.read_csv(OUT / "tables" / "measures_per_scan.csv", index_col="scan")
DF = DF[DF.weight_kg.notna()].copy()
DF = DF.join(pd.read_csv(OUT / "tables" / "fat_share_per_scan.csv", index_col="scan")[["fat_share_pct", "lipid_index"]])
SL = pd.read_csv(OUT / "tables" / "slaughter_lists_clean.csv")   # every animal on the lists, scanned or not
SL = SL[SL.weight_kg.notna()].copy()

day_of_herd = DF.groupby("herd").day.first()
herds = sorted(SL.herd.dropna().unique(), key=lambda h: (day_of_herd.get(h, "9"), h))
HERD_KEY = {h: f"herd {chr(65 + i)}" for i, h in enumerate(sorted(DF.herd.dropna().unique(),
                                                                       key=lambda h: (day_of_herd[h], h)))}
for h in herds:   # herds on the lists but never scanned get the next letters
    HERD_KEY.setdefault(h, f"herd {chr(65 + len(HERD_KEY))}")
for t in (DF, SL):
    t["herd_label"] = t.herd.map(HERD_KEY) if ANONYMISE_HERDS else t.herd
    t["meat_O_or_better"] = t.meat_class.isin(["O", "O+", "R-", "R", "R+"]).astype(int)

# check
print("results:", OUT)
print(f"{len(DF)} scanned carcasses; {len(SL)} animals on the slaughter lists")
print("herd key (do not share):", HERD_KEY)
print(pd.crosstab(SL.herd_label, SL.type_sv.map(SEX), margins=True).to_string())

# %% [markdown]
# ## 2. Unsure carcasses: grade the sure ones, send the rest to the grader
#
# **Idea.** The picture does not have to grade every carcass. If it can tell how sure it is, the sure carcasses can be
# graded by the picture and only the unsure ones need a person. The question is: how many carcasses can the
# picture take over, and how often is it then right?
#
# **How.**
# 1. Fat class: the lipid index model from `december_models` (a straight line from lipid index to fat class),
#    fitted leave-one-out, separately for day-1 adults and day-1 calves.
# 2. For each carcass: how sure is the model? From the spread of the model's errors on the other carcasses we compute
#    the chance that the true class is the class predicted (normal errors; a prediction in the middle of a class
#    is sure, one near the border between two classes is not).
# 3. Sort the carcasses from most sure to least sure. Let the picture grade the surest 25%, 50%, 75% and 100%, and
#    count how often it is exactly right among those.
# 4. The same for meat class (O- against O or better) with the logistic model of `december_models` section 5:
#    a chance near 0 or 1 is sure, near 0.5 is not.
#
# Day 2 is left out: on fresh carcasses the fat model does not work (see `december_models`), so on day 2
# every carcass goes to the grader.

# %%
GROUPS = {"day-1 adults": (DF.day == "2026-12-03") & (DF.calf_or_adult == "adult"),
          "day-1 calves": (DF.day == "2026-12-03") & (DF.calf_or_adult == "calf")}


def loo_fat(d):
    """leave-one-out prediction and its sureness (chance that the rounded class is right)"""
    pred, sure = pd.Series(index=d.index, dtype=float), pd.Series(index=d.index, dtype=float)
    X, y = d[["lipid_index"]].values, d.fat_class_num.values
    for i in range(len(d)):
        k = np.arange(len(d)) != i
        m = make_pipeline(StandardScaler(), LinearRegression()).fit(X[k], y[k])
        s = np.std(y[k] - m.predict(X[k]), ddof=2)
        p = m.predict(X[i:i + 1])[0]
        c = np.clip(np.round(p * 3), 2, 8) / 3                      # predicted class, in thirds
        lo, hi = c - 1 / 6, c + 1 / 6                               # borders of that class
        pred.iloc[i], sure.iloc[i] = p, norm.cdf((hi - p) / s) - norm.cdf((lo - p) / s)
    return pred, sure


def loo_meat(d):
    X = d[["weight_kg", "lipid_index"]].values
    y = d.meat_O_or_better.values
    prob = np.empty(len(d))
    for i in range(len(d)):
        k = np.arange(len(d)) != i
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[k], y[k])
        prob[i] = m.predict_proba(X[i:i + 1])[0, 1]
    return pd.Series(prob, index=d.index)


rows, TRIAGE = [], {}
for gname, mask in GROUPS.items():
    d = DF[mask & DF.lipid_index.notna() & DF.fat_class_num.notna()]
    pred, sure = loo_fat(d)
    right = np.round(d.fat_class_num * 3) == np.clip(np.round(pred * 3), 2, 8)
    one = (np.round(d.fat_class_num * 3) - np.clip(np.round(pred * 3), 2, 8)).abs() <= 1
    order = sure.sort_values(ascending=False).index
    TRIAGE[(gname, "fat")] = pd.DataFrame(dict(sure=sure, right=right, within_one=one)).loc[order]
    for share in CONFIG["sure_share"]:
        top = order[:max(1, int(round(share * len(d))))]
        rows.append(dict(group=gname, grade="fat class", n=len(d), picture_grades_pct=int(100 * share),
                         n_by_picture=len(top), exact_pct=100 * right[top].mean(), within_one_step_pct=100 * one[top].mean()))
    if gname == "day-1 adults" and d.meat_O_or_better.nunique() == 2:
        prob = loo_meat(d)
        sure_m = (prob - 0.5).abs() * 2
        right_m = (prob >= 0.5).astype(int) == d.meat_O_or_better
        order = sure_m.sort_values(ascending=False).index
        TRIAGE[(gname, "meat")] = pd.DataFrame(dict(sure=sure_m, right=right_m)).loc[order]
        for share in CONFIG["sure_share"]:
            top = order[:max(1, int(round(share * len(d))))]
            rows.append(dict(group=gname, grade="meat class O- vs O or better", n=len(d),
                             picture_grades_pct=int(100 * share), n_by_picture=len(top),
                             exact_pct=100 * right_m[top].mean(), within_one_step_pct=np.nan))
triage = pd.DataFrame(rows)
triage.round(1).to_csv(OUT / "tables" / "triage_unsure_carcasses.csv", index=False)
print("Picture grades the surest X% of carcasses; the rest go to the grader. Accuracy on those the picture grades:")
print(triage.round(1).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
for a, gname in zip(axes, GROUPS):
    t = TRIAGE[(gname, "fat")]
    x = 100 * np.arange(1, len(t) + 1) / len(t)
    st = 4   # lines start at the 5th surest carcass: before that, one carcass moves the line a lot
    x, t = x[st:], t.assign(right_c=t.right.expanding().mean(), one_c=t.within_one.expanding().mean()).iloc[st:]
    a.plot(x, 100 * t.right_c, color="#1f4e79", lw=1.8, label="fat class exactly right")
    a.plot(x, 100 * t.one_c, color="#1f4e79", lw=1.2, ls="--", label="fat class within one step")
    if (gname, "meat") in TRIAGE:
        m = TRIAGE[(gname, "meat")]
        a.plot((100 * np.arange(1, len(m) + 1) / len(m))[st:], 100 * m.right.expanding().mean().iloc[st:], color="#FF8247", lw=1.8,
               label="meat class (O- or better) right")
    a.set_xlim(0, 101); a.set_ylim(0, 103)
    a.set_xlabel("share of carcasses graded by the picture (%)\nsurest first, the rest go to the grader")
    a.set_ylabel("right among those (%)")
    a.set_title(f"{gname} (n {len(x) + st})", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7, loc="lower left")
plt.tight_layout(); savefig(fig, "triage_unsure_carcasses.png"); plt.show()

# %% [markdown]
# **How to read it.** Left end of each line: only the surest few carcasses are graded by the picture. Right end: the
# picture grades all of them (the same numbers as in `december_models`). A line that stays high far to the right
# means the picture can take over many carcasses with few mistakes, and the grader only checks the rest.

# %% [markdown]
# ## 3. High pH (day 1)
#
# **Why.** High ultimate pH (6.0 and above; DFD meat: dark, firm, dry) keeps less well. The scans cannot see pH (see
# `december_models`), so here we ask the slaughter lists instead: which carcasses end up with high pH?
#
# **How.** Day 1 only (ultimate pH after chilling; day-2 pH was measured too early). For each factor
# (herd, animal type, weight, fat class, meat class, fat on the picture, place in the slaughter order) we compare the
# carcasses with high pH against the rest. Then all factors together in one model, tested leave-one-out: if it
# cannot tell high from normal pH better than chance (AUC near 0.5), these factors do not explain high pH.

# %%
P = DF[(DF.day == "2026-12-03") & DF.ph_mean.notna()].copy()
P["high_ph"] = (P.ph_mean >= CONFIG["high_ph"]).astype(int)
P["type"] = P.type_sv.map(SEX)
print(f"day 1: {len(P)} carcasses with pH; {P.high_ph.sum()} ({100 * P.high_ph.mean():.0f}%) at pH {CONFIG['high_ph']} or above;"
      f" {(P.ph_mean >= 5.8).sum()} ({100 * (P.ph_mean >= 5.8).mean():.0f}%) at 5.8 or above")

rows = []
for col in ("herd_label", "type"):
    tab = P.groupby(col).agg(n=("high_ph", "size"), n_high=("high_ph", "sum"), mean_ph=("ph_mean", "mean"))
    tab["high_pct"] = 100 * tab.n_high / tab.n
    keep = [x.ph_mean.values for _, x in P.groupby(col) if len(x) >= CONFIG["min_herd_n"]]
    p = kruskal(*keep).pvalue if len(keep) > 1 else np.nan
    print(f"\n{col}: pH differs between groups? Kruskal-Wallis p = {p:.2f}")
    print(tab.round(2).to_string())
    rows.append(dict(factor=col, test="Kruskal-Wallis on pH", p=p))
for col, label in (("weight_kg", "weight (kg)"), ("fat_class_num", "fat class"), ("fat_share_pct", "fat on picture (%)"),
                   ("no", "place in slaughter order")):
    x = P.dropna(subset=[col])
    hi, lo = x[x.high_ph == 1][col], x[x.high_ph == 0][col]
    rho, p_rho = spearmanr(x[col], x.ph_mean)
    p = mannwhitneyu(hi, lo).pvalue
    print(f"{label:28s} high pH median {hi.median():6.2f} | normal {lo.median():6.2f} | Mann-Whitney p {p:.2f} | rho with pH {rho:+.2f}")
    rows.append(dict(factor=label, test="Mann-Whitney high vs normal", p=p, median_high=hi.median(),
                     median_normal=lo.median(), rho_with_ph=rho, p_rho=p_rho))
ct = pd.crosstab(P.meat_O_or_better, P.high_ph)
p = fisher_exact(ct)[1] if ct.shape == (2, 2) else np.nan
print(f"meat class O or better: high pH in {100 * P[P.meat_O_or_better == 1].high_ph.mean():.0f}% vs "
      f"{100 * P[P.meat_O_or_better == 0].high_ph.mean():.0f}% of O- (Fisher p {p:.2f})")
rows.append(dict(factor="meat class O or better", test="Fisher", p=p))

# all together, leave-one-out
X = pd.get_dummies(P[["weight_kg", "fat_class_num", "no", "type", "herd_label"]], columns=["type", "herd_label"],
                   drop_first=True, dtype=float).fillna(P[["weight_kg", "fat_class_num", "no"]].median())
prob = np.empty(len(P))
for i in range(len(P)):
    k = np.arange(len(P)) != i
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X.values[k], P.high_ph.values[k])
    prob[i] = m.predict_proba(X.values[i:i + 1])[0, 1]
auc = roc_auc_score(P.high_ph, prob)
print(f"\nall factors together, leave-one-out: AUC {auc:.2f} (0.5 = chance, 1 = perfect)")
rows.append(dict(factor="all together (logistic, leave-one-out)", test="AUC", p=np.nan, auc=auc))
PH = pd.DataFrame(rows)
PH.round(3).to_csv(OUT / "tables" / "high_ph_factors.csv", index=False)

# %%
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
rng = np.random.default_rng(4)
a = axes[0]
labs = sorted(P.herd_label.unique())
for i, h in enumerate(labs):
    for j, (t, mk) in enumerate((("calf", "o"), ("female", "s"))):
        x = P[(P.herd_label == h) & (P.type == t)]
        a.scatter(i + (j - 0.5) * 0.3 + rng.uniform(-0.08, 0.08, len(x)), x.ph_mean, s=16, marker=mk, alpha=0.75,
                  color=["#1f4e79", "#FF8247"][j], label=t if i == 0 else None)
    x = P[(P.herd_label == h) & ~P.type.isin(["calf", "female"])]
    a.scatter(i + rng.uniform(-0.08, 0.08, len(x)), x.ph_mean, s=16, marker="^", alpha=0.75, color="grey",
              label="male" if i == len(labs) - 1 else None)
a.axhline(CONFIG["high_ph"], color="#c00000", lw=0.8, ls="--")
a.set_xticks(range(len(labs)), labs); a.set_ylabel("ultimate pH (day 1)")
a.set_title("pH by herd and type", fontsize=9, loc="left"); a.legend(frameon=False, fontsize=7)
for a, col, lab in ((axes[1], "weight_kg", "carcass weight (kg)"), (axes[2], "no", "place in slaughter order (day 1)")):
    a.scatter(P[col], P.ph_mean, s=14, alpha=0.7, color="#1f4e79")
    a.axhline(CONFIG["high_ph"], color="#c00000", lw=0.8, ls="--")
    a.set_xlabel(lab); a.set_ylabel("ultimate pH")
    a.set_title(f"rho {spearmanr(P[col], P.ph_mean, nan_policy='omit')[0]:+.2f}", fontsize=9, loc="left")
plt.tight_layout(); savefig(fig, "high_ph_factors.png"); plt.show()

# %% [markdown]
# ## 4. Herds: who sends the best animals?
#
# **How.** Herd and animal type go together (one herd sent nearly all oxen, another only females on the scan list), so
# we compare **like with like**: calves with calves, females with females. We use every animal on the slaughter
# lists (also those not scanned). For each herd: mean carcass weight, share with meat class O or better, share with
# fat class 1+ or more, and, for scanned carcasses, the fat seen on the picture and the pH (day 1).
# Tests: Kruskal-Wallis across herds, then the best herd against each other herd (Mann-Whitney for weight,
# Fisher for meat class). Herds with fewer than 4 animals of a type are left out of the tests.
#
# Note: picture fat is only comparable within a day (chilled day 1 against fresh day 2, see `december_extra`).

# %%
SL["fat_1plus"] = (SL.fat_class_num >= 1.33).astype(int)
DF["high_ph"] = (DF.ph_mean >= CONFIG["high_ph"]).where(DF.ph_mean.notna() & (DF.day == "2026-12-03"))
rows, tests = [], []
for t in ("Kalv", "Vaja"):
    s, g = SL[SL.type_sv == t], DF[DF.type_sv == t]
    for h, x in s.groupby("herd_label"):
        y = g[g.herd_label == h]
        rows.append(dict(type=SEX[t], herd=h, n=len(x), weight_mean_kg=x.weight_kg.mean(), weight_sd_kg=x.weight_kg.std(),
                         meat_O_or_better_pct=100 * x.meat_O_or_better.mean(), fat_1plus_pct=100 * x.fat_1plus.mean(),
                         n_scanned=len(y), scan_day=", ".join(sorted(y.day.unique())),
                         picture_fat_median_pct=y.fat_share_pct.median(), ph_mean_day1=y.ph_mean[y.day == "2026-12-03"].mean(),
                         high_ph_pct_day1=100 * y.high_ph.mean()))
    big = [x for _, x in s.groupby("herd_label") if len(x) >= CONFIG["min_herd_n"]]
    tests.append(dict(type=SEX[t], test="weight across herds (Kruskal-Wallis)", p=kruskal(*[x.weight_kg for x in big]).pvalue))
    tests.append(dict(type=SEX[t], test="fat class across herds (Kruskal-Wallis)", p=kruskal(*[x.fat_class_num.dropna() for x in big]).pvalue))
    best = max(big, key=lambda x: x.weight_kg.mean())
    bname = best.herd_label.iloc[0]
    for x in big:
        if x.herd_label.iloc[0] == bname:
            continue
        both = pd.concat([best, x])
        tests.append(dict(type=SEX[t], test=f"{bname} vs {x.herd_label.iloc[0]}: weight (Mann-Whitney)",
                          p=mannwhitneyu(best.weight_kg, x.weight_kg).pvalue))
        tests.append(dict(type=SEX[t], test=f"{bname} vs {x.herd_label.iloc[0]}: meat O or better (Fisher)",
                          p=fisher_exact(pd.crosstab(both.herd_label, both.meat_O_or_better).reindex(columns=[0, 1], fill_value=0))[1]))
HERDS = pd.DataFrame(rows).sort_values(["type", "weight_mean_kg"], ascending=[True, False])
TESTS = pd.DataFrame(tests)
HERDS.round(2).to_csv(OUT / "tables" / "herds_like_with_like.csv", index=False)
TESTS.round(4).to_csv(OUT / "tables" / "herds_like_with_like_tests.csv", index=False)
print(HERDS.round(1).to_string(index=False))
print()
print(TESTS.round(4).to_string(index=False))
print("\nmales (oxe, tjur) by herd: too few herds to compare")
print(SL[SL.type_sv.isin(["Oxe", "Tjur"])].groupby(["type_sv", "herd_label"]).weight_kg.agg(["size", "mean"]).round(1).to_string())

# %%
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
rng = np.random.default_rng(5)
for a, t in zip(axes[:2], ("Kalv", "Vaja")):
    s = SL[SL.type_sv == t]
    order = s.groupby("herd_label").weight_kg.mean().sort_values(ascending=False).index
    for i, h in enumerate(order):
        x = s[s.herd_label == h]
        ok = x.meat_O_or_better == 1
        a.scatter(i + rng.uniform(-0.12, 0.12, ok.sum()), x.weight_kg[ok], s=14, color="#1f4e79", alpha=0.75,
                  label="meat class O or better" if i == 0 else None)
        a.scatter(i + rng.uniform(-0.12, 0.12, (~ok).sum()), x.weight_kg[~ok], s=14, facecolor="white",
                  edgecolor="#1f4e79", alpha=0.9, label="meat class O-" if i == 0 else None)
        a.plot([i - 0.25, i + 0.25], [x.weight_kg.mean()] * 2, color="#FF8247", lw=2.2, label="mean" if i == 0 else None)
    a.set_xticks(range(len(order)), [f"{h}\n(n {int((s.herd_label == h).sum())})" for h in order], fontsize=7)
    a.set_ylabel("carcass weight (kg)")
    a.set_title(f"{SEX[t]}s, heaviest herd first" if t == "Vaja" else "calves, heaviest herd first", fontsize=9, loc="left")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0.05, -0.08))
a = axes[2]
h = HERDS[HERDS.type == "calf"].set_index("herd")
a.barh(range(len(h)), h.meat_O_or_better_pct, color="#1f4e79", height=0.4, label="meat class O or better")
a.barh(np.arange(len(h)) + 0.4, h.fat_1plus_pct, color="#FF8247", height=0.4, label="fat class 1+ or more")
a.set_yticks(np.arange(len(h)) + 0.2, h.index); a.invert_yaxis(); a.set_xlim(0, 100)
a.set_xlabel("share of calves (%)"); a.set_title("calves: grades by herd", fontsize=9, loc="left")
a.legend(frameon=False, fontsize=7, loc="lower right")
plt.tight_layout(); savefig(fig, "herds_like_with_like.png"); plt.show()

# %% [markdown]
# ## 5. Where the grader looks
#
# **Why.** The grader told Joel (Dec 2026) that for calves she looks at the fat around the tail, and for bulls at the
# thick fat layer down the spine. Does fat in just those places predict her fat class better than fat over the whole
# carcass?
#
# **How.** We reuse the fat maps cut into bands (`fat_share_by_band.csv`, section 8 of `december_models`):
# five bands from the top of the picture (hind legs, tail end) to the bottom (neck), plus a centre strip (middle third
# of the width, bands 2-4, our stand-in for the spine) and the sides. *Tail area* = mean of bands 1 and 2.
# Each measure alone goes into a straight-line model of fat class, tested leave-one-out as before.
# Note: the bands are coarse (fifths of the carcass), so "tail area" and "spine" are approximate.

# %%
Z = pd.read_csv(OUT / "tables" / "fat_share_by_band.csv", index_col="scan")[["band1", "band2", "band3", "band4", "band5",
                                                                           "centre_strip", "sides"]]
Z = DF.join(Z, how="inner")
Z["tail_area"] = Z[["band1", "band2"]].mean(axis=1)
MEASURES = {"whole carcass": "fat_share_pct", "tail area (bands 1-2)": "tail_area", "centre strip (spine)": "centre_strip",
            "sides": "sides", "neck (band 5)": "band5", "lipid index (current model)": "lipid_index"}
WHERE_GROUPS = {"day-1 calves": (Z.day == "2026-12-03") & (Z.calf_or_adult == "calf"),
                "day-2 calves": (Z.day == "2026-12-04") & (Z.calf_or_adult == "calf"),
                "day-1 females": (Z.day == "2026-12-03") & (Z.type_sv == "Vaja"),
                "day-1 males": (Z.day == "2026-12-03") & Z.type_sv.isin(["Oxe", "Tjur"])}


def loo_class(d, col):
    X, y = d[[col]].values, d.fat_class_num.values
    p = np.empty(len(d))
    for i in range(len(d)):
        k = np.arange(len(d)) != i
        p[i] = make_pipeline(StandardScaler(), LinearRegression()).fit(X[k], y[k]).predict(X[i:i + 1])[0]
    yt, pt = np.round(y * 3), np.clip(np.round(p * 3), 2, 8)
    return 100 * (yt == pt).mean(), 100 * (np.abs(yt - pt) <= 1).mean(), 3 * np.abs(y - p).mean()


rows = []
for g, m in WHERE_GROUPS.items():
    d = Z[m].dropna(subset=["fat_class_num", "fat_share_pct", "lipid_index"])
    for name, col in MEASURES.items():
        ex, w1, mae = loo_class(d, col)
        rows.append(dict(group=g, n=len(d), measure=name, rho=spearmanr(d[col], d.fat_class_num)[0],
                         exact_pct=ex, within_one_step_pct=w1, error_in_steps=mae))
WHERE = pd.DataFrame(rows)
WHERE.round(2).to_csv(OUT / "tables" / "where_the_grader_looks.csv", index=False)
print(WHERE.round(2).to_string(index=False))

# %%
fig, axes = plt.subplots(1, len(WHERE_GROUPS), figsize=(11, 3.2), sharey=True)
cols_ = ["#1f4e79", "#FF8247", "#7f7f7f", "#b0b0b0", "#d9d9d9", "#5b9bd5"]
for a, (g, x) in zip(axes, WHERE.groupby("group", sort=False)):
    a.barh(range(len(x)), x.exact_pct, color=cols_)
    for i, v in enumerate(x.exact_pct):
        a.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=7)
    a.set_yticks(range(len(x)), x.measure); a.invert_yaxis(); a.set_xlim(0, 110)
    a.set_title(f"{g} (n {x.n.iloc[0]})", fontsize=9, loc="left"); a.set_xlabel("fat class exactly right (%)")
plt.tight_layout(); savefig(fig, "where_the_grader_looks.png"); plt.show()

# %% [markdown]
# ## 6. Summary

# %%
print("UNSURE CARCASSES (picture grades the surest share, grader the rest):")
for (g, k), x in triage.groupby(["group", "grade"], sort=False):
    print(f"  {g}, {k}: " + "; ".join(f"{r.picture_grades_pct}% by picture -> {r.exact_pct:.0f}% right" for r in x.itertuples()))
print(f"\nHIGH pH (day 1, pH >= {CONFIG['high_ph']}): {P.high_ph.sum()} of {len(P)}.")
for r in PH.itertuples():
    if r.test == "AUC":
        print(f"  {r.factor}: AUC {r.auc:.2f}")
    else:
        print(f"  {r.factor}: p {r.p:.2f}")
print("\nHERDS (like with like):")
for t, x in HERDS.groupby("type", sort=False):
    b = x.iloc[0]
    print(f"  {'calves' if t == 'calf' else t + 's'}: heaviest {b.herd} {b.weight_mean_kg:.1f} kg (others {x.weight_mean_kg.iloc[1:].min():.1f}-"
          f"{x.weight_mean_kg.iloc[1:].max():.1f}); meat O or better {b.meat_O_or_better_pct:.0f}% "
          f"(others {x.meat_O_or_better_pct.iloc[1:].min():.0f}-{x.meat_O_or_better_pct.iloc[1:].max():.0f}%)")
print("\nWHERE THE GRADER LOOKS (fat class exactly right, leave-one-out):")
for g, x in WHERE.groupby("group", sort=False):
    print(f"  {g}: " + "; ".join(f"{r.measure} {r.exact_pct:.0f}%" for r in x.itertuples()))
print("\nTables in", OUT / "tables", "| figures in", OUT / "figures")
