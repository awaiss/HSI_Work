# December segmentation results (outline method version 2)

Made by `december_analysis.ipynb` on all 151 scans of 3 and 4 December 2026.

| File | Contents |
|---|---|
| `masks/<scan>.png` | Carcass outline for each scan: white = carcass, black = background. 512 x 512, the picture turned upright as in the notebook (raw cube rotated 270 degrees). |
| `outlines_2026-12-03.png`, `outlines_2026-12-04.png` | Every scan with its outline (green) and centre line (yellow). |
| `outline_before_after.png` | Old outline (red, grown from red meat only) against the new one (green) on five scans. |
| `segmentation_measures.csv` | Per scan: area, visible length, maximum and median width (pixels and cm), whether the frame cuts the carcass, white-panel size, shine share. No slaughter-list data. |

**Method.** The carcass is split from the background by log(NIR 780-850 nm / blue 450-500 nm), with the cut found
per scan by Otsu's method, and joined with the March outline (grown from very red meat) for the darkest meat.

**Centimetres.** Camera 2 m from the carcass, Specim IQ 31 degrees over 512 px: 0.217 cm per pixel. The 10 cm white
panel agrees on day 1; on day 2 it stood further back, so it is not used for the scale.
