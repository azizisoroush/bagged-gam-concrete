#!/usr/bin/env python3
"""
bagged_gam_concrete.py
======================

Bagged unpenalized additive spline models (GAM) for concrete compressive
strength, with pointwise bands for every component function f_j(x_j).

Dataset
-------
Yeh (1998), "Concrete Compressive Strength" (UCI / Kaggle): 1,030 records of
mix proportions, age and the measured compressive strength (MPa).

    https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set
    expected file: concrete_data.csv

Model
-----
    strength = b0 + f1(cement) + ... + f8(age) + error

* Each f_j is an unpenalized natural cubic regression spline (Harrell's
  restricted cubic spline): K knots give K-1 columns, cubic between the
  boundary knots and linear beyond them. Age enters as log1p(days),
  following the saturating shape of hydration.
* Knots are quantiles of the TRAINING split with duplicates removed:
  quantile knots coincide on discrete or zero-heavy inputs, and repeated
  knots make the design rank-deficient.
* Bagging: B members, each fitted by least squares to a random subsample
  of the training rows drawn WITHOUT replacement (default 80 %). The
  bagged prediction is the member average.
* Component bands: for each f_j, the pointwise 2.5th-97.5th percentile of
  the B member curves, each centred because an additive model identifies
  f_j only up to a constant. The bands describe the spread of the
  ensemble; their coverage is not calibrated or verified.

Data handling
-------------
* The Kaggle CSV pads every cell with spaces; names and values are
  stripped and coerced to numeric.
* The data are a panel: 315 distinct mixes, most tested at several ages
  (791 rows); 303 rows share a mix and age with another row (57 with
  identical inputs, 246 differing only at rounding scale, including a
  contiguous block of 94 rows re-entered from an earlier block). A random
  row split therefore puts nearly every test mix into training at another
  age. The default split holds out whole mixes (two rows are the same mix
  when all seven proportions agree to within --mix-tol); `--split row`
  gives the conventional random split.

Usage
-----
    python bagged_gam_concrete.py --data /path/to/concrete_data.csv
    python bagged_gam_concrete.py --split row --knots 8 --n-boot 100

Outputs (in --outdir, default ./outputs beside this script)
----------------------------------------------------------
    metrics.csv               test-set comparison of all models
    component_bands.csv       f_j on a grid: mean, band limits, local density
    component_functions.png   2 x 4 panel of the component functions

Dependencies
------------
numpy and pandas are required. matplotlib (figure) and scikit-learn (GBM
reference model) are optional and skipped when absent.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "concrete_compressive_strength"
FEATURES = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]
# The seven proportions define a mix; age is the curing condition at test.
MIX_FEATURES = [f for f in FEATURES if f != "age"]
LOG_FEATURES = ("age",)
KAGGLE_URL = (
    "https://www.kaggle.com/datasets/"
    "elikplim/concrete-compressive-strength-data-set"
)


# --------------------------------------------------------------------------
# Data loading / cleaning
# --------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Read the CSV, with a helpful message if it is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            f"Download concrete_data.csv from Kaggle ({KAGGLE_URL})\n"
            "and pass its location via --data."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip whitespace from headers and cells, coerce to numeric, drop NA rows.

    The raw Kaggle file pads every cell with spaces ('540.0 '), which
    silently defeats dtype inference, so this must run before anything else.
    Returns (clean_df, n_missing_cells).
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        df = df.dropna().reset_index(drop=True)
    return df, n_missing


# --------------------------------------------------------------------------
# Mix identity and the train/test split
# --------------------------------------------------------------------------
def connected_labels(close: np.ndarray) -> np.ndarray:
    """Label the connected components of a boolean adjacency matrix."""
    labels = -np.ones(close.shape[0], dtype=int)
    for start in range(close.shape[0]):
        if labels[start] != -1:
            continue
        labels[start] = start
        frontier = [start]
        while frontier:
            found = np.nonzero(close[frontier] & (labels == -1))[1]
            labels[found] = start
            frontier = found.tolist()
    # renumber to 0..C-1 so that the number of groups is labels.max() + 1
    return np.unique(labels, return_inverse=True)[1]


def mix_labels(df: pd.DataFrame, tol: float) -> np.ndarray:
    """Label rows that describe the same mix.

    Two rows are the same mix when every proportion agrees within `tol`
    (rounding jitter). Age is ignored, so a mix's age series and any
    re-entered records share one label. Uses O(n^2) memory, fine at
    n ~ 1e3.
    """
    X = df[MIX_FEATURES].to_numpy(float)
    close = (np.abs(X[:, None, :] - X[None, :, :]) <= tol).all(axis=2)
    return connected_labels(close)


def split_rows(labels: np.ndarray | None, n: int, test_frac: float,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (train, test) row indices.

    With `labels`, whole groups are held out together (order of groups is
    shuffled, groups go to the test set until it reaches `test_frac`).
    Without, rows are split at random.
    """
    if labels is None:
        order = rng.permutation(n)
        n_test = int(round(test_frac * n))
        return order[n_test:], order[:n_test]
    is_test = np.zeros(n, dtype=bool)
    for g in rng.permutation(np.unique(labels)):
        if is_test.sum() >= round(test_frac * n):
            break
        is_test |= labels == g
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


# --------------------------------------------------------------------------
# Spline basis (unpenalized natural cubic, fitted on TRAIN only)
# --------------------------------------------------------------------------
@dataclass
class SplineBasis:
    """Natural cubic spline basis on standardised input.

    `knots` are sorted and distinct, in standardised units. K knots give
    K-1 columns: the linear term plus K-2 functions that are cubic between
    the boundary knots and linear outside them (Hastie, Tibshirani &
    Friedman, *The Elements of Statistical Learning*, eqs. 5.4-5.5).
    """
    mu: float
    sd: float
    knots: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.sd == 0.0:                       # constant input: no columns
            return np.empty((len(x), 0))
        xs = (np.asarray(x, dtype=float) - self.mu) / self.sd
        k = self.knots
        if k.size < 2:
            return xs[:, None]                   # linear
        tail = np.maximum(xs - k[-1], 0.0) ** 3
        d = (np.maximum(xs[:, None] - k[:-1], 0.0) ** 3 - tail[:, None]) / (k[-1] - k[:-1])
        return np.column_stack([xs, d[:, :-1] - d[:, -1:]])


def feature_values(df: pd.DataFrame, feature: str) -> np.ndarray:
    """Feature column in the units the spline sees (log1p for age)."""
    x = df[feature].to_numpy(float)
    return np.log1p(x) if feature in LOG_FEATURES else x


def fit_splines(df_tr: pd.DataFrame, n_knots: int) -> dict[str, SplineBasis]:
    """Knots at training quantiles; coinciding knots are kept once."""
    probs = np.linspace(0.05, 0.95, n_knots)
    bases = {}
    for f in FEATURES:
        x = feature_values(df_tr, f)
        mu, sd = float(x.mean()), float(x.std())
        if sd == 0.0:
            bases[f] = SplineBasis(mu, 0.0, np.array([]))
            continue
        knots = np.unique(np.round(np.quantile((x - mu) / sd, probs), 10))
        bases[f] = SplineBasis(mu, sd, knots)
    return bases


def design_matrix(df: pd.DataFrame, bases: dict[str, SplineBasis]
                  ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Intercept plus one spline block per feature.

    Returns (D, blocks); blocks[f] indexes the columns of D belonging to
    feature f, which is how the component functions are read back out.
    """
    cols = [np.ones((len(df), 1))]
    blocks, start = {}, 1
    for f in FEATURES:
        B = bases[f].transform(feature_values(df, f))
        blocks[f] = np.arange(start, start + B.shape[1])
        cols.append(B)
        start += B.shape[1]
    return np.hstack(cols), blocks


# --------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------
def fit_ols(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares; refuses a rank-deficient design instead of returning
    an arbitrary minimum-norm solution."""
    beta, _, rank, _ = np.linalg.lstsq(D, y, rcond=None)
    if rank < D.shape[1]:
        raise RuntimeError(
            "rank-deficient design matrix (coinciding spline knots?)")
    return beta


def bag_gam(D_tr: np.ndarray, y_tr: np.ndarray, n_boot: int, frac: float,
            rng: np.random.Generator) -> np.ndarray:
    """Fit B members on subsamples drawn without replacement.

    Returns a (n_columns, B) array of coefficient vectors.
    """
    n = len(y_tr)
    m = int(round(frac * n))
    coefs = np.zeros((D_tr.shape[1], n_boot))
    for b in range(n_boot):
        rows = rng.choice(n, size=m, replace=False)
        coefs[:, b] = fit_ols(D_tr[rows], y_tr[rows])
    return coefs


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": 1.0 - ss_res / ss_tot,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }


# --------------------------------------------------------------------------
# Component functions and their bands
# --------------------------------------------------------------------------
def component_grid(df_tr: pd.DataFrame, feature: str, n_points: int = 40
                   ) -> np.ndarray:
    """Evaluation grid in ORIGINAL units: the observed levels for age,
    40 points between the 2nd and 98th percentiles otherwise."""
    x = df_tr[feature].to_numpy(float)
    if feature in LOG_FEATURES:
        return np.unique(x)
    lo, hi = np.quantile(x, [0.02, 0.98])
    return np.linspace(lo, hi, n_points)


def local_density(x_tr: np.ndarray, grid: np.ndarray, exact: bool) -> np.ndarray:
    """Share of training rows 'near' each grid point: at the same level
    when `exact`, otherwise within +/-5 % of the training range."""
    if exact:
        return np.array([np.mean(x_tr == g) for g in grid])
    window = 0.05 * (x_tr.max() - x_tr.min())
    return np.array([np.mean(np.abs(x_tr - g) <= window) for g in grid])


def component_bands(df_tr: pd.DataFrame, coefs: np.ndarray,
                    blocks: dict[str, np.ndarray],
                    bases: dict[str, SplineBasis]) -> pd.DataFrame:
    """Centred f_j on a grid, with the 2.5th-97.5th percentile of the
    B member curves."""
    rows = []
    for f in FEATURES:
        grid = component_grid(df_tr, f)
        G = bases[f].transform(
            np.log1p(grid) if f in LOG_FEATURES else grid)
        comps = G @ coefs[blocks[f], :]            # (grid, B)
        comps = comps - comps.mean(axis=0)         # centre every member
        lo, hi = np.percentile(comps, [2.5, 97.5], axis=1)
        dens = local_density(df_tr[f].to_numpy(float), grid,
                             exact=f in LOG_FEATURES)
        rows.extend({
            "feature": f, "x": g, "f_mean": m, "f_lo": l, "f_hi": h,
            "band_width": h - l, "train_share": d,
        } for g, m, l, h, d in zip(grid, comps.mean(axis=1), lo, hi, dens))
    return pd.DataFrame(rows)


def plot_components(bands: pd.DataFrame, out_png: Path, title: str) -> None:
    """2 x 4 panel of component functions with member bands."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[skip] matplotlib not installed -- figure not written")
        return
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, f in zip(axes.ravel(), FEATURES):
        sub = bands[bands["feature"] == f]
        ax.fill_between(sub["x"], sub["f_lo"], sub["f_hi"],
                        alpha=0.25, color="tab:blue",
                        label="2.5-97.5% of members")
        ax.plot(sub["x"], sub["f_mean"], color="tab:blue", lw=2,
                label="bagged mean")
        if f in LOG_FEATURES:
            ax.set_xscale("log")
        ax.set_title(f, fontsize=10)
        ax.set_xlabel(f + (" (days, log scale)" if f in LOG_FEATURES else ""))
        ax.set_ylabel("f_j(x), centred (MPa)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[ok] figure  -> {out_png}")


# --------------------------------------------------------------------------
# Data report
# --------------------------------------------------------------------------
def eda_report(df: pd.DataFrame, labels: np.ndarray, tr: np.ndarray) -> None:
    y = df[TARGET].to_numpy(float)
    frame = pd.DataFrame({"mix": labels, "age": df["age"].to_numpy(float)})
    ages_per_mix = frame.groupby("mix")["age"].nunique()
    in_series = (ages_per_mix.reindex(labels).to_numpy() > 1)

    record = pd.Series(labels).astype(str) + "|" + frame["age"].astype(str)
    repeated = record.map(record.value_counts()).to_numpy() > 1
    exact = df[FEATURES].duplicated(keep=False).to_numpy()

    print("=" * 72)
    print("DATA REPORT")
    print("=" * 72)
    print(f"rows x columns          : {df.shape[0]} x {df.shape[1]}")
    print(f"distinct mixes          : {labels.max() + 1}   "
          f"(rows in a mix tested at more than one age: {int(in_series.sum())})")
    print(f"repeated records        : {int(repeated.sum())} rows share mix and "
          "age with another row")
    print(f"                          {int((repeated & exact).sum())} with identical "
          "inputs, "
          f"{int((repeated & ~exact).sum())} with inputs differing only at "
          "rounding scale")
    counts = df["age"].value_counts().sort_index()
    print("age levels (days: rows) : "
          + "  ".join(f"{int(a)}:{c}" for a, c in counts.items()))

    print("\nAssociation with strength (a large Pearson-Spearman gap is a "
          "nonlinear but monotone signal):")
    for f in FEATURES:
        p = df[f].corr(df[TARGET])
        s = df[f].corr(df[TARGET], method="spearman")
        flag = "   <- nonlinear" if abs(p - s) > 0.10 else ""
        print(f"  {f:20s} pearson={p:+.3f}  spearman={s:+.3f}  gap={abs(p - s):.3f}{flag}")

    # bivariate age check, training rows only
    def bivariate_r2(x: np.ndarray) -> float:
        Z = np.column_stack([np.ones(len(x)), x])
        return metrics(y_tr, Z @ fit_ols(Z, y_tr))["r2"]

    age_tr, y_tr = df["age"].to_numpy(float)[tr], y[tr]
    print(f"\nBivariate age effect on strength (train): "
          f"R2 linear={bivariate_r2(age_tr):.3f}   "
          f"R2 log1p={bivariate_r2(np.log1p(age_tr)):.3f}   -> log basis justified")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Bagged unpenalized-GAM analysis of concrete compressive "
                    "strength (Yeh 1998 data).")
    p.add_argument("--data", type=Path, default=here / "concrete_data.csv",
                   help="path to concrete_data.csv")
    p.add_argument("--outdir", type=Path, default=here / "outputs",
                   help="directory for the outputs")
    p.add_argument("--split", choices=["mix", "row"], default="mix",
                   help="'mix' holds out whole mixes (default); 'row' is a "
                        "random row split")
    p.add_argument("--mix-tol", type=float, default=1.0,
                   help="two rows are the same mix when every proportion "
                        "agrees within this (default 1.0)")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--knots", type=int, default=5,
                   help="spline knots per feature before coinciding knots "
                        "are merged (default 5)")
    p.add_argument("--n-boot", type=int, default=100,
                   help="number of bagging members B (default 100)")
    p.add_argument("--subsample-frac", type=float, default=0.8,
                   help="share of training rows per member, drawn without "
                        "replacement (default 0.8)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    df, n_missing = clean(load_data(args.data))
    absent = [c for c in [TARGET] + FEATURES if c not in df.columns]
    if absent:
        raise ValueError(f"missing expected columns: {absent}")
    n_missing_rows = len(load_data(args.data)) - len(df) if n_missing else 0
    print(f"[ok] loaded {len(df)} rows"
          + (f" ({n_missing} missing cells in {n_missing_rows} rows, dropped)"
             if n_missing else " (no missing values)"))

    labels = mix_labels(df, args.mix_tol)
    group = labels if args.split == "mix" else None
    tr, te = split_rows(group, len(df), args.test_frac, rng)
    if group is not None:
        assert not set(labels[tr]) & set(labels[te]), "a mix is on both sides"
    print(f"[ok] split ({args.split}): train={len(tr)}  test={len(te)}"
          + (f"  test mixes={len(set(labels[te]))} of {labels.max() + 1}, "
             "none in train" if group is not None else ""))

    eda_report(df, labels, tr)

    y = df[TARGET].to_numpy(float)
    y_tr, y_te = y[tr], y[te]

    # ---- spline bases (knots from training rows only) ----
    bases = fit_splines(df.iloc[tr], args.knots)
    D, blocks = design_matrix(df, bases)
    D_tr, D_te = D[tr], D[te]
    print(f"\n[ok] natural cubic bases, {args.knots} knots requested; distinct "
          "knots kept: "
          + ", ".join(f"{f} {bases[f].knots.size}" for f in FEATURES))
    print(f"[ok] design: {D.shape[1]} columns, "
          f"condition number {np.linalg.cond(D_tr):.1e}")

    # ---- reference designs ----
    X_raw = df[FEATURES].to_numpy(float)
    X_log = X_raw.copy()
    X_log[:, FEATURES.index("age")] = np.log1p(X_log[:, FEATURES.index("age")])
    ones = np.ones((len(df), 1))

    results: dict[str, dict[str, float]] = {}

    # 1) fully linear least squares
    Z = np.hstack([ones, X_raw])
    results["OLS linear"] = metrics(y_te, Z[te] @ fit_ols(Z[tr], y_tr))

    # 2) linear with log1p(age)
    Z = np.hstack([ones, X_log])
    results["OLS linear + log(age)"] = metrics(y_te, Z[te] @ fit_ols(Z[tr], y_tr))

    # 3) single GAM
    results["GAM single fit"] = metrics(y_te, D_te @ fit_ols(D_tr, y_tr))

    # 4) bagged GAM
    bag_name = (f"BAGGED GAM (B={args.n_boot}, "
                f"{args.subsample_frac:.0%} subsample)")
    coefs = bag_gam(D_tr, y_tr, args.n_boot, args.subsample_frac, rng)
    member_r2 = np.array([metrics(y_te, D_te @ coefs[:, b])["r2"]
                          for b in range(args.n_boot)])
    bagged = metrics(y_te, D_te @ coefs.mean(axis=1))
    results[bag_name] = bagged

    # 5) optional GBM reference
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        gbm = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, random_state=args.seed)
        gbm.fit(X_raw[tr], y_tr)
        results["GBM (reference, fits interactions)"] = metrics(
            y_te, gbm.predict(X_raw[te]))
    except ImportError:
        print("[skip] scikit-learn not installed -- GBM reference skipped")

    # ---- report ----
    print("\n" + "=" * 72)
    print(f"MODEL COMPARISON  (held-out rows: {len(te)})")
    print("=" * 72)
    table = pd.DataFrame(results).T
    print(table.round(4).to_string())
    print(f"\nbagging members, test R2: mean={member_r2.mean():.4f}  "
          f"std={member_r2.std():.4f}  min={member_r2.min():.4f}  "
          f"max={member_r2.max():.4f}")
    print(f"bagged minus mean member: {bagged['r2'] - member_r2.mean():+.4f} R2"
          f"   bagged minus single fit: "
          f"{bagged['r2'] - results['GAM single fit']['r2']:+.4f} R2")
    table.round(4).to_csv(args.outdir / "metrics.csv", index_label="model")
    print(f"[ok] metrics  -> {args.outdir / 'metrics.csv'}")

    # ---- component functions with member bands ----
    bands = component_bands(df.iloc[tr], coefs, blocks, bases)
    bands.round(4).to_csv(args.outdir / "component_bands.csv", index=False)
    print(f"[ok] bands    -> {args.outdir / 'component_bands.csv'}")

    print("\nband width by feature (MPa): narrowest -> widest point on the grid")
    for f in FEATURES:
        sub = bands[bands["feature"] == f]
        lo, hi = sub.loc[sub["band_width"].idxmin()], sub.loc[sub["band_width"].idxmax()]
        unit = "days" if f in LOG_FEATURES else ""
        print(f"  {f:20s} {lo['band_width']:6.2f} at x={lo['x']:.4g}{unit} "
              f"(train share {lo['train_share']:.1%})   ->   "
              f"{hi['band_width']:6.2f} at x={hi['x']:.4g}{unit} "
              f"(train share {hi['train_share']:.1%})")

    plot_components(
        bands, args.outdir / "component_functions.png",
        f"Bagged natural-spline GAM, B={args.n_boot}, "
        f"{args.subsample_frac:.0%} subsampling: component functions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
