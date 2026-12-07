# Bagged Generalized Additive Models (GAM) for Concrete Compressive Strength

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](requirements.txt)
[![Tests: Passing](https://img.shields.io/badge/Tests-Passing-success.svg)](test_bagged_gam.py)
[![Dataset: Yeh (1998)](https://img.shields.io/badge/Dataset-UCI%2FKaggle-orange.svg)](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set)

An implementation of unpenalized natural cubic spline Generalized Additive Models (GAMs) combined with bootstrap aggregation (Bagging, $B = 100$ members on random 80% subsamples drawn without replacement), applied to the benchmark [Yeh (1998) Concrete Compressive Strength dataset](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set) (1,030 samples; 8 continuous predictors; response: compressive strength in MPa).

The pipeline fits the bagged GAM, evaluates out-of-sample performance against linear baselines and gradient boosted trees, produces **pointwise 95% epistemic uncertainty bands for every component function** $f_j(x_j)$, and rigorously evaluates the impact of **mix-grouped splits versus naive row splits**.

---

## Table of Contents

- [Benchmark Results](#benchmark-results)
- [In-Depth Assessment & Findings](#in-depth-assessment--findings)
  - [1. Data Leakage in Concrete Literature: Mix Split vs. Row Split](#1-data-leakage-in-concrete-literature-mix-split-vs-row-split)
  - [2. Hydration Kinetics: Age Accounts for Dominant Nonlinearity](#2-hydration-kinetics-age-accounts-for-dominant-nonlinearity)
  - [3. The Additive Ceiling vs. Gradient Boosting (Interaction Bottleneck)](#3-the-additive-ceiling-vs-gradient-boosting-interaction-bottleneck)
  - [4. Role of Bagging: Variance Reduction vs. Uncertainty Quantification](#4-role-of-bagging-variance-reduction-vs-uncertainty-quantification)
  - [5. Numerical Stability & Knot Deduplication in Unpenalized Splines](#5-numerical-stability--knot-deduplication-in-unpenalized-splines)
- [Component Functions & Physical Interpretation](#component-functions--physical-interpretation)
- [Mathematical Formulation](#mathematical-formulation)
- [Project Structure](#project-structure)
- [Quick Start & CLI Reference](#quick-start--cli-reference)
- [Running the Verification Suite](#running-the-verification-suite)
- [References](#references)

---

## Benchmark Results

Evaluation on held-out 20% test data (seed 42). We report performance under two evaluation protocols:
1. **Mix-Grouped Split (`--split mix`, Default & Honest)**: Holds out entire concrete batch formulations. Test rows represent completely unseen mix designs.
2. **Naive Row Split (`--split row`, Optimistic)**: Standard random train/test split commonly found in the ML literature, which inadvertently leaks mix recipes across splits.

### Held-Out Evaluation Comparison

| Model | Mix Split $R^2$ | Mix Split RMSE (MPa) | Mix Split MAE (MPa) | Row Split $R^2$ | Row Split RMSE (MPa) | Row Split MAE (MPa) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **OLS (Fully Linear)** | 0.601 | 10.32 | 8.03 | 0.651 | 9.69 | 8.06 |
| **OLS + Engineered $\log(1 + \text{age})$** | 0.799 | 7.33 | 5.67 | 0.834 | 6.69 | 5.18 |
| **GAM, Single Fit (Natural Cubic Splines, 5 knots)** | 0.789 | 7.50 | 5.88 | 0.869 | 5.92 | 4.68 |
| **Bagged GAM ($B = 100$, 80% subsample)** | **0.789** | **7.51** | **5.88** | **0.869** | **5.93** | **4.68** |
| **Gradient Boosted Trees (HistGBM Reference)** | **0.858** | **6.15** | **4.53** | **0.956** | **3.44** | **2.40** |

*Note: All spline bases are unpenalized natural cubic splines (Harrell's restricted cubic spline) with deduplicated knots fitted on training rows only.*

---

## In-Depth Assessment & Findings

### 1. Data Leakage in Concrete Literature: Mix Split vs. Row Split

A critical methodological finding is that **random row partitioning causes severe data leakage** on this benchmark:
- The 1,030 dataset records are not independent concrete mixes; they represent only **315 unique mix designs**.
- **791 records** belong to multi-age test series where the identical concrete batch was cast and crushed at multiple curing intervals (e.g., 3, 7, 14, 28, 56, 90, and 365 days).
- **303 records** share mix proportions *and* age with another record (57 exact duplicate rows; 246 differing only at rounding precision, including duplicate blocks).

**Consequence:** When rows are split randomly (`--split row`), nearly every test mix design has already been observed during training at another age. The model is merely performing *1D curing-age interpolation along an established mix curve*, inflating test $R^2$ to **0.87 for GAM** and **0.96 for GBM**.

By enforcing `--split mix`, whole concrete recipes are grouped and isolated via connected-component clustering (`mix_labels` + `connected_labels`, grouping rows whose 7 mix proportions agree within `--mix-tol 1.0`). The task then evaluates genuine *out-of-mix generalization* to newly designed formulations. As a result, test $R^2$ drops to **0.789 for GAM** and **0.858 for GBM**. Under a naive row split (seed 42), **183 of 206 test rows (89%)** belong to mixes already seen in the training set, whereas the mix-grouped split guarantees **0 of 210 test rows** overlap with training mixes. Studies claiming $R^2 > 0.92$ on this dataset without mix-grouping are reporting over-optimistic transductive performance.

![Mix-Grouped vs. Naive Row Split](outputs/split_leakage_comparison.png)

*Left: Out-of-sample $R^2$ inflation when switching from honest mix-grouped evaluation to naive random row splitting. Right: 89% of held-out rows in a random row split leak training mix recipes into the test set.*

### 2. Hydration Kinetics: Age Accounts for Dominant Nonlinearity

Comparing Pearson linear correlation ($r$) and Spearman rank correlation ($\rho$) across features reveals that non-linear additive effects are overwhelmingly concentrated in curing age:

| Feature | Pearson $r$ | Spearman $\rho$ | $|r - \rho|$ Gap | Linearity Assessment |
|---|:---:|:---:|:---:|---|
| **Cement** | +0.498 | +0.478 | 0.020 | Near-linear monotonic |
| **Blast Furnace Slag** | +0.135 | +0.164 | 0.029 | Weak positive, near-linear |
| **Fly Ash** | -0.106 | -0.078 | 0.028 | Weak negative / threshold |
| **Water** | -0.290 | -0.308 | 0.019 | Strong linear negative slope |
| **Superplasticizer** | +0.366 | +0.348 | 0.018 | Monotonic saturation |
| **Coarse Aggregate** | -0.165 | -0.184 | 0.019 | Mild curvature |
| **Fine Aggregate** | -0.167 | -0.180 | 0.013 | Mild curvature |
| **Age** | **+0.329** | **+0.596** | **0.267** | **Strongly non-linear (log-saturating)** |

A bivariate regression on training data underscores this behavior:
- Linear Age: $R^2 = 0.102$
- Log-Transformed Age $\log(1 + \text{age})$: $R^2 = 0.299$

Once $\log(1 + \text{age})$ is supplied, a standard linear OLS model achieves $R^2 = 0.799$, matching or slightly outperforming the 5-knot GAM ($R^2 = 0.789$). The non-age component functions in the GAM are remarkably close to linear slopes, confirming that curing kinetics—not complex 1D ingredient curvature—drive the linear baseline's shortfall.

![Hydration Kinetics and Feature Nonlinearity](outputs/age_hydration_nonlinearity.png)

*Left & Center: Bivariate training fits of compressive strength against raw age ($R^2 = 0.102$) versus $\log(1 + \text{age})$ ($R^2 = 0.299$). Right: $|r_{\text{Pearson}} - \rho_{\text{Spearman}}|$ across all eight features, isolating `age` (`0.267`) as the sole strongly nonlinear monotonic predictor.*

### 3. The Additive Ceiling vs. Gradient Boosting (Interaction Bottleneck)

On the honest mix-split, Gradient Boosted Trees outperform the Bagged GAM by **+0.069 $R^2$** and reduce RMSE by **1.36 MPa** (6.15 vs. 7.51 MPa). This performance gap is rooted in concrete physics:

1. **Abrams' Water-to-Binder Law**: Compressive strength is fundamentally governed by the water-to-cementitious binder ratio:
   $$f_c \approx \frac{A}{B^{\frac{w}{c + s + fa}}}$$
   This is a nonlinear quotient interaction between water, cement, slag, and fly ash.
2. **Superplasticizer-Water Interaction**: Chemical superplasticizers disperse flocculated cement grains, altering the effective rheology and enabling lower water content.

A strictly additive GAM $\hat{y} = \beta_0 + \sum_{j=1}^p f_j(x_j)$ cannot represent product or ratio interactions. The ~0.07 $R^2$ gap represents the empirical information bound of these cross-component interactions. Inspecting held-out residuals against the water-to-binder ratio $w / (c + s + fa)$ highlights where tree splits capture nonlinear mixture-ratio regimes (especially at low $w/b \approx 0.25\text{--}0.35$ high-strength mixes with superplasticizer) that additive curves systematically miss.

![Held-Out Residuals and Abrams' Law](outputs/residuals_and_abrams_law.png)

*Left: Predicted vs. actual strength on the held-out mix split (Bagged GAM RMSE $= 7.51\text{ MPa}$ vs. HistGBM RMSE $= 6.15\text{ MPa}$). Center: Residual distribution narrowing from $\text{std} = 7.51\text{ MPa}$ (GAM) to $6.14\text{ MPa}$ (HistGBM). Right: Error advantage $|e_{\text{GAM}}| - |e_{\text{GBM}}|$ versus water-to-binder ratio, colored by superplasticizer dosage.*

### 4. Role of Bagging: Variance Reduction vs. Uncertainty Quantification

In terms of point-prediction accuracy, bagging is predictively neutral ($R^2 = 0.7887$ vs. single GAM $0.7889$). 

- **Why bagging does not boost accuracy here**:
  Bootstrap aggregation reduces estimation variance ($\text{Var}(\bar{f}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$). Here, $N \approx 820$ training rows inform $p = 28$ spline basis parameters ($N/p \approx 30$). With well-placed knots, the condition number of the design matrix is $\kappa \approx 6.8 \times 10^2$. The single GAM is already in an asymptotic low-variance state (member test $R^2$ standard deviation is just $0.0071$). The remaining prediction error is dominated by structural bias (omitted interaction terms) and experimental measurement noise, neither of which bagging eliminates.
- **The true value of Bagging**:
  Bagging delivers **pointwise empirical epistemic uncertainty bands** across the covariate domain without requiring Gaussian residual assumptions, asymptotic Fisher information approximations, or MCMC sampling. Overlaying the 2.5th–97.5th percentile ensemble spread on local training density (`train_share`) shows that bands tighten in well-sampled regimes and widen reliably where training data are sparse—such as 1-day curing (`1.85 MPa` width, `0.2%` data), low water (`3.53 MPa` width, `2.1%` data), and high fly ash replacement (`2.55 MPa` width, `4.8%` data).

![Epistemic Uncertainty vs. Training Density](outputs/uncertainty_vs_density.png)

*Individual bootstrap member curves (thin lines), bagged mean (solid line), and 2.5th–97.5th percentile bands plotted alongside local training data share (`orange bars`) for `age`, `water`, `fly_ash`, and `superplasticizer`.*

### 5. Numerical Stability & Knot Deduplication in Unpenalized Splines

Common folklore holds that unpenalized splines fitted via ordinary least squares are unstable and prone to erratic oscillations. In practice, this instability is often caused by an unhandled knot bug:
- In zero-inflated predictors (blast furnace slag, fly ash, superplasticizer—where 38%–56% of samples are zero) and discrete predictors (the 14 discrete age levels), standard quantile knot algorithms generate duplicate knot values.
- Coinciding knots cause linear dependencies in the spline basis columns, collapsing design matrix rank (e.g., rank 44 for 49 requested columns).
- Standard solvers (`np.linalg.lstsq`) silently return arbitrary minimum-norm solutions. Under bootstrap subsampling, member fits swung wildly between $R^2 = -2.9$ and $+0.90$.

**The Solution:**
Deduplicating quantile knots and utilizing Harrell's restricted natural cubic spline basis (enforcing linear tails beyond outer boundary knots) restores full column rank ($28 / 28$), condition number $\kappa \approx 6.8 \times 10^2$, and tight member stability ($R^2$ spread $\pm 0.015$).

---

## Component Functions & Physical Interpretation

Below is the 2×4 panel generated by the ensemble (`outputs/component_functions.png`), displaying each centered component function $f_j(x_j)$ along with its 2.5th–97.5th percentile member band:

![Component Functions](outputs/component_functions.png)

### Domain-Specific Analysis of Curves

1. **Cement** ($x_1$):
   - Contributes an almost linear increase of +15 to +20 MPa across its 150–540 kg/m³ range.
   - Represents the primary binding matrix via hydration into calcium-silicate-hydrate (C-S-H) gel.
2. **Blast Furnace Slag** ($x_2$) & **Fly Ash** ($x_3$):
   - Supplementary cementitious materials (SCMs). Slag provides latent hydraulic properties, showing consistent strength gains up to ~200 kg/m³.
   - Fly ash acts via pozzolanic reaction (consuming calcium hydroxide over time); bands widen at higher replacement percentages due to lower sampling density.
3. **Water** ($x_4$):
   - Exhibits a steep downward slope between 150 and 220 kg/m³ (-15 MPa penalty).
   - Higher water volume creates larger capillary pore networks, reducing density and strength.
4. **Superplasticizer** ($x_5$):
   - Steep initial strength contribution up to ~8–10 kg/m³, followed by saturation.
   - Electrostatic and steric repulsion disperses agglomerated cement particles; excess dosage yields diminishing returns.
5. **Aggregates** ($x_6, x_7$):
   - Coarse and fine aggregates serve as structural skeletons. Fine aggregate displays a concave profile with an optimal packing range around 750–800 kg/m³.
6. **Age** ($x_8$, log scale):
   - Displays textbook hydration kinetics: rapid strength gain from day 1 to day 28 (-28.8 MPa centered at day 1 to -1.4 MPa at day 28), tapering to +12.1 MPa at 365 days.
   - **Bands widen where data are sparse**: The age band is widest at 1 day (only 2 training records, band width = 1.85 MPa) and narrowest at 120 days (tight convergence).

---

## Mathematical Formulation

The additive model is specified as:

$$y_i = \beta_0 + \sum_{j=1}^p f_j(x_{ij}) + \varepsilon_i, \quad \varepsilon_i \sim (0, \sigma^2)$$

### Restricted Natural Cubic Spline Basis

For each continuous predictor $x_j$ with $K$ unique sorted interior/boundary knots $\xi_1 < \xi_2 < \dots < \xi_K$, the component function $f_j(x)$ is parameterized on the standardized input $\tilde{x} = \frac{x - \mu_j}{\sigma_j}$ using Harrell's restricted cubic spline basis (linear tails beyond boundary knots $\xi_1$ and $\xi_K$):

$$f_j(x) = \beta_{j,1} \tilde{x} + \sum_{k=1}^{K-2} \beta_{j,k+1} \left[ d_k(\tilde{x}) - d_{K-1}(\tilde{x}) \right]$$

where the cubic basis functions $d_k(\tilde{x})$ are defined as:

$$d_k(\tilde{x}) = \frac{\max(\tilde{x} - \xi_k, 0)^3 - \max(\tilde{x} - \xi_K, 0)^3}{\xi_K - \xi_k}$$

This construction ensures:
- $C^2$ continuity (continuous function, first derivative, and second derivative) across the entire domain.
- Strictly linear behavior for $\tilde{x} \le \xi_1$ and $\tilde{x} \ge \xi_K$, preventing polynomial explosion in tail extrapolations.
- Exactly $K - 1$ degrees of freedom per feature.

### Bagging Aggregation Identity

For $B$ bootstrap members trained on random subsamples:

$$\hat{y}_{\text{bagged}}(x) = \frac{1}{B} \sum_{b=1}^B \left( \hat{\beta}_0^{(b)} + D(x) \hat{\beta}^{(b)} \right) = \bar{\beta}_0 + D(x) \left( \frac{1}{B} \sum_{b=1}^B \hat{\beta}^{(b)} \right)$$

Evaluating predictions using the mean coefficient vector $\bar{\beta}$ is mathematically equivalent to averaging individual member predictions, requiring only a single matrix multiplication at test time.

---

## Project Structure

```text
bagged-gam-concrete/
├── .gitignore                    # Python and OS ignore rules
├── LICENSE                       # MIT License
├── README.md                     # Comprehensive project documentation
├── requirements.txt              # Core and optional dependencies
├── concrete_data.csv             # Yeh (1998) concrete dataset (1,030 x 9)
├── bagged_gam_concrete.py        # Main execution script & model pipeline
├── test_bagged_gam.py            # Unit & verification test suite (11 test cases)
└── outputs/
    ├── age_hydration_nonlinearity.png  # Raw vs. log1p(age) fits & Pearson-Spearman gaps
    ├── component_bands.csv             # Pointwise f_j(x) values, 95% bands, and densities
    ├── component_functions.png         # 2x4 visual panel of component functions
    ├── metrics.csv                     # Test metrics for all evaluated models
    ├── residuals_and_abrams_law.png    # GAM vs. HistGBM parity, residuals & w/b ratio
    ├── split_leakage_comparison.png    # Mix-grouped vs. naive row split R2 & overlap
    └── uncertainty_vs_density.png      # Ensemble band widths vs. local training density
```

---

## Quick Start & CLI Reference

### 1. Installation

```bash
git clone https://github.com/azizisoroush/bagged-gam-concrete.git
cd bagged-gam-concrete
pip install -r requirements.txt
```

*Required: `numpy`, `pandas`. Optional: `matplotlib` (plotting), `scikit-learn` (GBM reference).*

### 2. Run Default Pipeline (Mix-Grouped Split)

```bash
python bagged_gam_concrete.py
```

### 3. CLI Options & Variants

```bash
# Honest mix-grouped split (default, recommended)
python bagged_gam_concrete.py --split mix --knots 5 --seed 42

# Naive row split (reproduces literature's data-leakage numbers)
python bagged_gam_concrete.py --split row --knots 5 --seed 42

# Higher knot resolution (12 knots)
python bagged_gam_concrete.py --split mix --knots 12 --n-boot 100

# Custom output directory or tolerance
python bagged_gam_concrete.py --outdir ./outputs --mix-tol 1.0 --test-frac 0.20
```

---

## Running the Verification Suite

A built-in test suite verifies spline basis algebra, linear tail constraints, connected-component mix labeling, zero train/test mix overlap, rank deficiency guards, and bagging identities:

```bash
python test_bagged_gam.py
```

All 11 test cases execute in `< 0.1` seconds using Python's standard `unittest` framework with no external test runners required.

---

## References

1. **Yeh, I-C.** (1998). *Modeling of strength of high-performance concrete using artificial neural networks.* Cement and Concrete Research, 28(12), 1797-1808.
2. **Hastie, T., Tibshirani, R., & Friedman, J.** (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction.* Springer, Chapter 5 (Basis Expansions and Regularization).
3. **Harrell, F. E.** (2015). *Regression Modeling Strategies: With Applications to Linear Models, Logistic and Ordinal Regression, and Survival Analysis.* Springer, Section 2.4 (Restricted Cubic Splines).
4. **Abrams, D. A.** (1918). *Design of Concrete Mixtures.* Structural Materials Research Laboratory, Lewis Institute, Bulletin 1.
