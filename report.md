# Project 11: should 100 spectral channels be reduced?

All numbers come from analysis.ipynb, which runs top to bottom with seed 42.

## R1: The data

The Tecator meat data (modeldata::meats, mirrored by Rdatasets): near-infrared absorbance spectra of finely chopped meat samples at **100 wavelengths** from 850 to 1050 nm, with water, fat and protein measured in the laboratory. As downloaded it has 215 rows; 22 are exact duplicates (identical spectrum and lab values) and were dropped before anything else, because a duplicate on both sides of a split flatters every score. That leaves **193 rows x 100 columns**, split once into 154 training and 39 test rows.

**Task:** predict fat content (%) from the spectrum with linear regression. This is the instrument's real job: a fast spectrum replacing a slow chemical test. Fat has a mean of 18.5% and an sd of 12.7. Score: RMSE in percentage points (pp), 5 x 5 repeated K-fold cross-validation on the training rows.

## R2: The scree finding

On the standardised training spectra:

| | Spectra | Noise control (same shape) |
|---|---|---|
| Components for 80% / 90% / 95% / 99% of variance | 1 / 1 / 1 / 2 | 48 / 62 / 73 / 90 |
| First five ratios | 0.985, 0.011, 0.003, 0.001, 0.0001 | 0.030, 0.028, 0.027, 0.027, 0.026 |

The spectra are almost perfectly redundant: one component carries 98.5% of the variance, where structureless noise of the same shape spreads it across most of its components. The columns are absorbance at 100 neighbouring points of one smooth curve (adjacent channels correlate at 0.99, and the least-correlated pair at 0.96). The curve's dominant variation is an overall up-down shift from how much light each sample scatters, which moves all 100 channels together: every standardised channel loads on PC1 almost equally.

## R3: My own PCA, checked

pca_fit (centre, covariance, eigendecomposition, sort) against scikit-learn's PCA at k = 20:

| Check | Largest difference |
|---|---|
| Components, after sign alignment | 1.9e-08 |
| Explained variance | 2.8e-14 |
| Projections | 4.9e-11 |
| Reconstruction | 4.2e-11 |

All four pass as asserts in the notebook. The dense covariance matrix is only 100 x 100, so the covariance route is the right one here. The component tolerance (1e-6, absolute) reflects components 15 to 20 having eigenvalues around 1e-4 of the first: low-variance directions are numerically less sharply defined.

## R4: What reduction costs

Every row is one Pipeline (StandardScaler, then PCA(k), then LinearRegression), refitted inside each of the same 25 folds.

| k | CV RMSE (pp) | Fold sd | Difference vs none | sd of difference | Folds better than none |
|---|---|---|---|---|---|
| none (100) | 5.06 | 3.09 | | | |
| 1 | 11.65 | 1.41 | +6.59 | 3.36 | 3 |
| 2 | 11.46 | 1.37 | +6.40 | 3.15 | 2 |
| 5 | 3.44 | 0.46 | -1.62 | 2.91 | 14 |
| 10 | 3.18 | 0.56 | -1.87 | 2.68 | 17 |
| 15 | 3.07 | 0.77 | -1.99 | 2.44 | 19 |
| 20 | 2.69 | 0.43 | -2.37 | 2.86 | 23 |
| 25 | 2.85 | 0.82 | -2.21 | 2.85 | 22 |
| 30 | 3.02 | 1.02 | -2.04 | 2.71 | 22 |
| 40 | 4.57 | 2.20 | -0.49 | 1.69 | 16 |
| 50 | 4.34 | 1.94 | -0.72 | 1.91 | 15 |
| 75 | 4.89 | 2.88 | -0.17 | 0.69 | 12 |
| 100 = d | 5.06 | 3.09 | 0.00 | 0.00 | identical |

- **k = d reproduces the no-reduction row on every fold.** That is checked by an assert, as it must hold for a rotation-invariant model.
- **The components that hold the variance do not hold the fat.** Two components keep 99.6% of the variance and give an RMSE of 11.5 pp, barely better than predicting the mean (sd 12.7). The fat signal sits in components that together hold well under 1% of the variance.
- **Unreduced OLS is unstable.** Its fold sd is 3.09. The standardised channel matrix has a condition number of about 3.2 million, each training fold has about 123 rows for 101 parameters, and the fitted coefficients average 3,650 in size and move by about 2,880 from fold to fold. With PCA at k = 20, the condition number falls to 25,000 and the coefficients (mapped back to channels) average 169 and move by about 100.
- **k = 20 is the CV minimum, and also the smallest k within one standard error of it.** It was chosen on training folds only. It beats no reduction on 23 of 25 folds, but its mean gain of 2.37 pp is inside the sd of the per-fold differences (2.86), so by the strict reading the *size* of the gain is not measured precisely. What is clear is that reduction removes OLS's blow-ups.
- **Converted into test rows** (39 samples, scored once): RMSE 1.84 for k = 20 against 5.42 unreduced. Almost all of that gap is **one sample that unreduced OLS misses by 31.9 pp**, against a worst error of 4.1 for k = 20. Elsewhere they are close: 3 against 4 samples off by more than 3 pp.
- **Ridge without reduction is indistinguishable from PCA k = 20.** In CV the gap is 0.045 pp (sd 0.50; k = 20 ahead on 13 of 25 folds). On test it is 1.71 against 1.84, about 0.1 pp per sample. That is **no measurable difference.**

## R5: Extraction against selection

| Budget | PCA | SelectKBest (F-test) | Selection minus PCA (sd) | Folds PCA better |
|---|---|---|---|---|
| 5 | 3.44 | 3.29 | -0.15 (0.53) | 7 of 25 |
| 10 | 3.18 | 3.55 | +0.36 (0.68) | 16 of 25 |
| 20 | 2.69 | 3.43 | +0.74 (0.80) | 23 of 25 |

All three differences are inside their spread. The direction is still informative.
- **At a budget of 5, selection edges ahead.** It picks five adjacent wavelengths at 927 to 935 nm, where the spectra visibly change with fat, while PCA's first components are spent on overall level and tilt.
- **As the budget grows, selection stalls and PCA improves.** The selected channels are near-copies of each other (the 10 selected correlate at 0.98 or more), whereas each new principal component is uncorrelated with the others and adds a new contrast in the spectrum's shape.

**So this data sits between the two cases from class.** Like the tumour data, its columns are redundant measurements of one quantity, which is why extraction wins at moderate budgets. But, like W11 D1's case A, the signal lives in low-variance directions, which is why the top components fail and narrow selection competes at the smallest budget.

## R6: One honest picture

| Map | Neighbours kept (10-NN) | Trustworthiness | Stability |
|---|---|---|---|
| PCA, 2 components | 0.918 | 0.998 | deterministic |
| t-SNE, perplexity 5 / 15 / 30 / 50 | 0.790 / 0.842 / 0.864 / 0.839 | 0.989 to 0.996 | seed-to-seed neighbour agreement 1.000 at every perplexity |

**PCA is chosen.**
- It keeps more of every sample's real neighbourhood than t-SNE at any perplexity.
- Its axes mean something.
- It is a fixed linear map, so new spectra can be placed on the same figure. **t-SNE cannot embed new data;** it would have to be re-run.

t-SNE's preservation moved with perplexity, from 0.79 to 0.86, and never caught up with PCA.

![Final figure](final_figure.png)

**Caption.** The 154 training samples projected onto the first two principal components of their standardised 100-channel spectra, coloured by laboratory fat content.
- **The horizontal axis** is PC1 (98.5% of the variance), on which every standardised channel loads almost equally: the spectrum's overall level.
- **The vertical axis** is PC2 (1.1%), whose loadings fall steadily with wavelength: the spectrum's tilt.
- **Distance** in this plane is Euclidean distance between standardised spectra after projection. It keeps 92% of each sample's 10 nearest neighbours. The axes are drawn at different scales (PC1's range is about eight times PC2's), so vertical gaps look larger than they are.
- **The reader must not conclude that samples close together have similar fat content, or that these two dominant directions measure fat.** The colour shows a weak trend at best (correlation 0.40 with PC1), and a model using only these two components misses fat by 11.5 pp on average.

## R7: The decision

**Reduce: PCA to 20 components before the linear calibration.** Never fit plain linear regression on all 100 channels.

**The constraint is a correlated-input problem in a model that cannot handle it, with d close to n.** Ordinary least squares on 100 channels that correlate at 0.96 to 0.99 has to separate 101 parameters using about 123 rows per training fold. The standardised input matrix has a condition number of about 3.2 million. The result:
- coefficients averaging 3,650 that swing by 2,880 between folds;
- a CV error whose fold-to-fold sd (3.09 pp) is larger than its typical value;
- on the untouched test set, one sample predicted 31.9 percentage points away from its lab value.

Twenty components cut the condition number to 25,000 and the coefficient swing to about 100. The CV error falls to 2.69 pp with sd 0.43. Unreduced OLS loses on 23 of 25 folds, and the worst test error falls to 4.1 pp.

**Why k = 20 and not the "95% of variance" answer.** k = 20 is the lowest CV error and the smallest k within one standard error of it, found on training folds alone. Variance is the wrong guide here. One component holds 95% of the variance and predicts fat almost not at all (11.65 pp against an sd of 12.7), because fat is read from small differences in the spectrum's shape, not from its overall level. Fewer components lose accuracy (3.07 at 15, 3.44 at 5), and more bring the instability back (4.57 at 40).

**What reduction is not.** It is not more accurate than the other remedy for the same constraint. Ridge regression on all 100 channels scores the same (a CV gap of 0.045 pp with sd 0.50; test 1.71 against 1.84), with no reduction step. If the calibration model were allowed to be ridge, I would not reduce. The decision to reduce is tied to the model the task specifies, and the constraint it relieves is that model's inability to cope with near-collinear inputs.

**What the week's work established regardless.** These 100 columns are essentially one measurement of how much light a sample scatters, plus a small amount of shape that carries the chemistry. The scree plot is right that the data is redundant, and wrong about which part of it matters.

## R8: Robustness

**Cross-validation seed 7 instead of 42:** k = 20 is again both the minimum and the one-standard-error choice (2.80 pp), and unreduced OLS is again unstable (5.12, sd 2.19) and loses on 23 of 25 folds. The decision does not move.

**No standardisation:** W11 D2 section 6 predicts that unscaled PCA follows the highest-variance columns. Here no column can dominate. Every channel is absorbance in the same units, and their sds span only 0.41 to 0.55. PC1 is almost unchanged (cosine similarity 0.996 with the standardised PC1), the scree counts are identical, and k = 20 scores 2.70 against 2.69. The decision does not move; standardising is harmless but not needed for these columns.

## R9: Stretch, the eigenvalue identity

For k = 1, 2, 5, 20 and 50, the reconstruction error (squared residuals summed over channels, divided by n - 1) equals the sum of the discarded eigenvalues to within 2e-14, asserted in the notebook. For example, at k = 2 both are 0.418947.

## What I could not do

- **Duplicates:** I could not tell whether the 22 duplicate rows are genuine repeat measurements or copies made when the dataset was assembled. I dropped them, which is the conservative choice for evaluation.
- **Test set size:** 39 samples are too few to separate models that differ by a tenth of a percentage point, so test comparisons are reported in samples, not as wins.
- **Partial least squares:** not tested. It is the field's standard supervised alternative to PCA here, but it is outside this week's material.
- **Timing:** not measured, because no claim in this report depends on speed.
