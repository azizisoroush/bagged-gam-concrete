# Bagged GAMs for Concrete Compressive Strength

Additive spline models (GAMs), bagged with **B = 100 members on random 80 %
subsamples** (drawn without replacement), applied to the classic
[Yeh (1998) concrete compressive strength data](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set)
(1,030 records; 8 continuous predictors: cement, blast furnace slag, fly ash,
water, superplasticizer, coarse & fine aggregate, age; response: strength in
MPa). The script fits the bagged GAM and produces **pointwise bands for every
component function f_j(x_j)** from the ensemble members.

## Results (held-out 20 %, whole mixes held out, seed 42)

| model | R² | RMSE | MAE |
|---|---|---|---|
| OLS, fully linear | 0.601 | 10.32 | 8.03 |
| OLS + engineered log(age) | 0.799 | 7.33 | 5.67 |
| GAM, single fit (natural cubic splines, 5 knots) | 0.789 | 7.50 | 5.88 |
| **Bagged GAM (B = 100, 80 % subsample)** | **0.789** | **7.51** | **5.88** |
| GBM (reference — fits interactions) | 0.858 | 6.15 | 4.53 |

Findings, stated plainly:

1. **Almost all additive nonlinearity is age.** Strength grows
   log-saturatingly with curing age (bivariate R²: linear 0.10 vs
   log 0.30; age is the only feature with a large Pearson–Spearman gap,
   +0.33 vs +0.60). Once log(age) is in the model, the remaining smooths
   are close to linear, and a single GAM and linear-OLS-with-log(age) are
   within seed noise of each other (±0.03 R² over three seeds).
2. **Bagging is predictively neutral here** (−0.001 to +0.004 R² across
   splits/knots/seeds). With a well-posed spline basis, member refit
   R² std is only 0.002–0.011 — a single GAM is already stable at
   N ≈ 820 training rows and 8 covariates. The value of the ensemble on
   this dataset is not accuracy; it is the **uncertainty bands** for the
   component functions.
3. **The "unpenalized splines are unstable" folklore is mostly a knot bug.**
   Our first implementation used quantile knots without deduplication; on
   zero-heavy covariates (slag, fly ash, superplasticizer) and on the 14
   discrete age levels, quantile knots coincide, the design matrix goes
   rank-deficient (rank 44 of 49 columns), and `lstsq` silently returns an
   arbitrary minimum-norm fit. Bootstrap refits then swung from R² −2.9 to
   +0.9. Deduplicating knots and switching to a natural (linear-tail) cubic
   basis fixed both: rank 28/28, condition number ≈ 7·10², member std
   0.007. If you fit unpenalized splines, check your knots.
4. **Bands widen where data are sparse, as they should.** The age curve's
   band is widest at 1 day (2 training rows) and tightest around 120 days;
   aggregate smooths widen at the mix-space boundaries (see
   `outputs/component_functions.png`).
5. **Split choice moves R² by ~0.08.** A naive row split puts the same mix
   in train and test at different ages (791 rows belong to a multi-age
   series; 303 rows share mix *and* age with another row). The default
   `--split mix` holds out whole mixes; `--split row` reproduces the
   optimistic numbers common in the literature (GAM 0.87–0.90, GBM 0.96).
   The GBM−GAM gap (~0.07 R²) is the size of the interaction structure
   (e.g. water/cement ratio) that an additive model cannot represent.

## Quick start

```bash
pip install -r requirements.txt        # numpy + pandas required; rest optional
python bagged_gam_concrete.py          # data auto-found beside the script
```

Reproduce the variants behind the numbers above:

```bash
python bagged_gam_concrete.py --split mix  --knots 5  --seed 42
python bagged_gam_concrete.py --split mix  --knots 12 --seed 42   # member std rises to 0.011
python bagged_gam_concrete.py --split row  --knots 5  --seed 42   # optimistic leakage split
python bagged_gam_concrete.py --split mix  --knots 5  --seed 7    # seed sensitivity
```

All settings (`--data --outdir --split --mix-tol --test-frac --knots
--n-boot --subsample-frac --seed`) are documented via `--help`.

## Outputs

| file | contents |
|---|---|
| `outputs/metrics.csv` | R² / RMSE / MAE for all fitted models |
| `outputs/component_bands.csv` | each f_j on a grid: bagged mean, 2.5–97.5 % member band, local training density |
| `outputs/component_functions.png` | 2×4 panel of the component functions with bands |

## Method notes

* **Basis.** Unpenalized natural cubic splines (Harrell's restricted cubic
  spline): K distinct knots → K−1 columns, cubic between boundary knots,
  linear outside. Verified against `scipy.interpolate.CubicSpline` to
  machine precision (52 automated checks cover basis math, rank,
  mix-labeling, split logic and bagging identities).
* **Knots** are training-quantiles, deduplicated; `fit_ols` refuses
  rank-deficient designs rather than failing silently.
* **Age** enters as `log1p(days)` (hydration kinetics), shown on a log
  axis in the figure; its smooth is evaluated at the 14 observed levels.
* **Bagging.** Each of the B members is an OLS fit on a random 80 %
  subsample of the training rows (no replacement); the bagged prediction
  is the coefficient average (identical to averaging member predictions).
* **Bands.** Pointwise 2.5/97.5 percentiles across the B member curves,
  each centred on its grid mean (an additive model identifies f_j only up
  to a constant). They describe ensemble spread; they are not calibrated
  confidence intervals.
* **Mix identity.** Two rows are the same mix when all seven proportions
  agree within `--mix-tol` (default 1.0 kg/m³; the empirical
  nearest-neighbour distance distribution is bimodal with a gap between
  0.8 and 52, so the tolerance is not delicate).

## Data

`concrete_data.csv` (Yeh 1998, via Kaggle / UCI, 1,030 × 9). The Kaggle file
pads every cell with spaces; the script strips and coerces it. Redistribution
terms for the data itself are set by Kaggle/UCI — verify before redistributing
the CSV; the code is MIT (see `LICENSE`).

## Requirements

Python ≥ 3.10, numpy, pandas. Optional: matplotlib (figure), scikit-learn
(GBM reference). Everything else is standard library.
