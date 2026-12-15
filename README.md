# Project 11: dimensionality reduction on meat spectra

Data: the Tecator meat data, near-infrared spectra at 100 wavelengths plus lab-measured water, fat and protein, from the modeldata R package (MIT licence) as mirrored by Rdatasets. analysis.ipynb downloads it automatically (about 200 KB), so it needs an internet connection.

To run: install numpy, pandas, matplotlib and scikit-learn, then run analysis.ipynb top to bottom (under a minute). It prints every table in report.md and writes final_figure.png. Seed 42 throughout (train/test split, repeated K-fold, noise control, t-SNE seeds 0 to 2); the robustness check also uses CV seed 7.

Files: analysis.ipynb, report.md (with R7 as its own section and the limitations note at the end), final_figure.png (the final figure; its caption is in report.md).
