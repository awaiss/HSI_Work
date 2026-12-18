# December models: weight, fat class and fat maps

Made by `december_models.ipynb` from the outline-version-2 results of `december_analysis.ipynb`.
Every number is leave-one-out: each carcass is predicted by a model fitted on all the others.

| File | Contents |
|---|---|
| `weight_from_picture.csv` / `.png` | Carcass weight from outline area and widths, per day. Mean error in kg (all, calves, adults), mean % error, Spearman rho. |
| `fat_class_from_spectrum.csv` | Fat class from the spectrum per day and group: guess the mean, weight only, lipid index (930 nm), NIR slope, lipid + weight, whole spectrum (PLS). Error in steps of one third of a class, share exact, share within one step, rho. |
| `fat_class_lipid_index.png` | Lipid index of every carcass against its graded fat class. |
| `fat_maps_examples.png` | Six carcasses from lean to fat, fat pixels in yellow. |
| `fat_share_vs_class.png`, `fat_share_24_scans.csv` | Fat share of the visible carcass against fat class. **Test run on 24 scans only** (the full cubes available to the test); the notebook makes it for all 151 when run on the project drive. |

**Lipid index.** R(920-935 nm) / mean of R(895-905) and R(945-955): fat absorbs at about 930 nm, lean meat and
membranes hardly do. A pixel counts as fat when its index (3 x 3 average) is below 0.985.

No slaughter-list columns are in these files.

**Added 17 Dec (sections 5-8):**

| File | Contents |
|---|---|
| `meat_class_from_picture.csv` | O− or better, from scale weight, fat (lipid index) or the picture alone (area, widths, shape ratio, lipid index). AUC, share right, and the share from always guessing the most common class. |
| `type_and_age_from_picture.csv` | Male (oxe, tjur) or female (vaja) for day-1 adults; calf or adult per day. |
| `fat_along_carcass.png`, `fat_share_by_band_24_scans.csv` | Fat share in five bands from hind legs (top) to neck (bottom), and centre strip against sides. 24 scans only. |
