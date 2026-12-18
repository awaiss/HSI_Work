# Reindeer carcass hyperspectral imaging

Analysis notebooks for hyperspectral scans of reindeer carcasses (Specim IQ, 397–1004 nm) recorded at the
Njalgies slaughterhouse, compared with the slaughter lists (weight, fat class, meat class), tape measurements
and pH.

| Folder | Contents | Status |
|---|---|---|
| `december/` | Scans of 3 and 4 December 2026: 151 carcasses with tape length, width and pH. Outlines and camera measures in `december/segmentation_results/` | outline version 2 |
| `december/december_models.ipynb` | Weight, fat class and fat maps from the December scans (run after `december_analysis`). Results in `december/model_results/` | first version |
| `december/december_extra.ipynb` | Herds (anonymised), chilled against fresh, and fat colour (run after `december_models`) | first version |
| `december/december_more.ipynb` | Unsure carcasses (picture grades the sure ones), high pH on day 1, herds compared like with like (run after `december_models`) | first version |
| `comparison/march_vs_december.ipynb` | December fat method used unchanged on the March 2026 scans (reads both campaigns' results, changes neither) | first version |
| `compare/` | March 2026 against December 2026 | to come |

No data is kept here. The scans, the slaughter lists and all results stay on the project drive; `.gitignore`
keeps them out of the repository.

## Running a notebook

1. Install the packages once: `python -m pip install -r requirements.txt`
2. Put the notebook in `DataSets/Njalgies 2026-12 analysis/code/december/`, next to the data folders it reads:

   ```
   DataSets/
     2026-12-03 and 04 Njalgies dataset/
     2026-12-03 and 04 Njalgies Lists/
     Njalgies 2026-12 analysis/
       code/december/december_analysis.ipynb
       results/december/          <- made by the notebook
   ```

   The notebook finds the data from its own folder. If the data is elsewhere, set `DATA_ROOT` in section 1.
3. Open it in Jupyter and run the cells from top to bottom. Each section ends with a check to look at.
   Section 6 processes every scan (about 3 s each), saves each scan as it goes and picks up where it stopped if
   it is run again.

`december_analysis.py` is the same notebook as a plain script, one `# %%` per cell; it is the version to read
in a diff.

## December notebook: sections

1. Paths and settings
2. Ground truth: slaughter lists and the experiment sheet cleaned into one table per scan
3. Loading and calibration
4. Finding the carcass
5. Shine
6. Processing every scan
7. Quality check of every outline
8. Size: camera against tape
9. Spectra against the slaughter data
10. Summary

## December models notebook: sections

Run `december_models.ipynb` after `december_analysis.ipynb`, from the same folder. It needs scikit-learn
(in Anaconda already).

1. Paths and settings
2. Weight from the picture (area and widths, per day)
3. Fat class from the spectrum (lipid band at 930 nm, NIR slope, whole-spectrum PLS, against weight only)
4. Fat map per carcass (fat share of the visible surface; reads the raw scans again, about 2 s each)
5. Summary

