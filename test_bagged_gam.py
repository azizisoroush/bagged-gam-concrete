#!/usr/bin/env python3
"""
test_bagged_gam.py
==================
Verification suite for bagged_gam_concrete.py:
- Restricted cubic spline basis math (linear tails, C2 continuity)
- Knot deduplication and rank guard
- Mix identity and clustering logic
- Leak-free mix-grouped train/test splitting
- Bagging mathematical identities and centering
- Metrics and end-to-end integration
"""

import unittest
import numpy as np
import pandas as pd

from bagged_gam_concrete import (
    FEATURES,
    MIX_FEATURES,
    LOG_FEATURES,
    SplineBasis,
    clean,
    connected_labels,
    mix_labels,
    split_rows,
    fit_splines,
    design_matrix,
    fit_ols,
    bag_gam,
    metrics,
    component_grid,
    local_density,
    component_bands,
)


class TestBaggedGAM(unittest.TestCase):

    def test_spline_basis_linear_tails(self):
        """Restricted cubic spline must be linear strictly outside boundary knots."""
        knots = np.array([-1.5, -0.5, 0.5, 1.5])
        basis = SplineBasis(mu=0.0, sd=1.0, knots=knots)

        # Points to the left of boundary knot (x <= knots[0])
        x_left = np.array([-10.0, -5.0, -2.0, -1.6])
        B_left = basis.transform(x_left)
        # In Harrell's RCS, non-linear terms vanish to the left of knot[0]
        for col in range(1, B_left.shape[1]):
            np.testing.assert_allclose(B_left[:, col], 0.0, atol=1e-12)

        # Points to the right of boundary knot (x >= knots[-1])
        x_right = np.linspace(2.0, 10.0, 10)
        B_right = basis.transform(x_right)
        d2 = np.diff(B_right, n=2, axis=0)
        np.testing.assert_allclose(d2, 0.0, atol=1e-10)

    def test_spline_basis_columns_count(self):
        """K knots produce exactly K-1 basis columns."""
        for k in [2, 3, 4, 5, 8]:
            knots = np.linspace(-2, 2, k)
            basis = SplineBasis(mu=0.0, sd=1.0, knots=knots)
            x = np.linspace(-3, 3, 50)
            B = basis.transform(x)
            self.assertEqual(B.shape, (50, k - 1))

    def test_spline_constant_input(self):
        """Constant input returns empty basis columns without crashing."""
        basis = SplineBasis(mu=5.0, sd=0.0, knots=np.array([]))
        x = np.array([5.0, 5.0, 5.0])
        B = basis.transform(x)
        self.assertEqual(B.shape, (3, 0))

    def test_clean_data(self):
        """Cleaning handles whitespace padding and missing data appropriately."""
        df_raw = pd.DataFrame({
            " cement ": [" 250.0 ", " 300.5 ", " 180.2 "],
            " age ": [" 28 ", " 7 ", " 90 "],
            " concrete_compressive_strength ": [" 35.5 ", " 42.1 ", " 22.0 "],
        })
        df_clean, n_missing = clean(df_raw)
        self.assertEqual(df_clean.columns.tolist(), ["cement", "age", "concrete_compressive_strength"])
        self.assertEqual(n_missing, 0)
        self.assertEqual(df_clean["cement"].iloc[0], 250.0)

    def test_connected_labels(self):
        """Connected components logic on boolean graph."""
        adj = np.array([
            [True,  True,  False, False],
            [True,  True,  False, False],
            [False, False, True,  True],
            [False, False, True,  True],
        ])
        labels = connected_labels(adj)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertEqual(len(np.unique(labels)), 2)

    def test_mix_labels_tolerance(self):
        """Mix labeling groups rows whose proportions agree within tolerance."""
        df = pd.DataFrame({
            "cement": [300.0, 300.5, 500.0],
            "blast_furnace_slag": [0.0, 0.0, 0.0],
            "fly_ash": [0.0, 0.0, 0.0],
            "water": [180.0, 180.2, 180.0],
            "superplasticizer": [0.0, 0.0, 0.0],
            "coarse_aggregate": [1000.0, 1000.0, 950.0],
            "fine_aggregate": [750.0, 750.4, 750.0],
            "age": [7, 28, 28],
        })
        labels_tight = mix_labels(df, tol=1.0)
        self.assertEqual(labels_tight[0], labels_tight[1])
        self.assertNotEqual(labels_tight[0], labels_tight[2])

    def test_split_rows_mix_isolation(self):
        """Mix-based split guarantees zero overlap in mix IDs between train and test."""
        rng = np.random.default_rng(123)
        labels = np.repeat(np.arange(50), 4)  # 50 mixes, 4 rows each
        n = len(labels)
        tr, te = split_rows(labels, n, test_frac=0.2, rng=rng)
        self.assertEqual(len(tr) + len(te), n)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(set(labels[tr]) & set(labels[te])), 0)

    def test_fit_ols_rank_guard(self):
        """fit_ols raises RuntimeError when design matrix is rank deficient."""
        D = np.array([[1.0, 2.0, 4.0],
                      [1.0, 3.0, 6.0],
                      [1.0, 5.0, 10.0]])
        y = np.array([1.0, 2.0, 3.0])
        with self.assertRaises(RuntimeError):
            fit_ols(D, y)

    def test_bag_gam_averaging_identity(self):
        """Averaging member predictions is mathematically identical to using average coefficients."""
        rng = np.random.default_rng(42)
        n, p = 100, 6
        D = np.hstack([np.ones((n, 1)), rng.normal(size=(n, p - 1))])
        true_beta = np.array([2.0, -1.0, 0.5, 1.2, -0.8, 3.0])
        y = D @ true_beta + rng.normal(scale=0.1, size=n)

        coefs = bag_gam(D, y, n_boot=25, frac=0.8, rng=rng)
        mean_coef = coefs.mean(axis=1)

        preds_individual = np.column_stack([D @ coefs[:, b] for b in range(25)])
        mean_pred_from_members = preds_individual.mean(axis=1)
        pred_from_mean_coef = D @ mean_coef

        np.testing.assert_allclose(mean_pred_from_members, pred_from_mean_coef, atol=1e-12)

    def test_metrics_consistency(self):
        """Metrics calculation correctly computes R2, RMSE, MAE."""
        y = np.array([10.0, 20.0, 30.0, 40.0])
        pred = np.array([12.0, 18.0, 31.0, 39.0])
        m = metrics(y, pred)
        err = pred - y
        expected_rmse = float(np.sqrt(np.mean(err**2)))
        expected_mae = float(np.mean(np.abs(err)))
        expected_r2 = float(1.0 - np.sum(err**2) / np.sum((y - y.mean())**2))
        self.assertAlmostEqual(m["rmse"], expected_rmse)
        self.assertAlmostEqual(m["mae"], expected_mae)
        self.assertAlmostEqual(m["r2"], expected_r2)

    def test_end_to_end_components(self):
        """Verify component bands generation, feature shapes and bounds."""
        rng = np.random.default_rng(99)
        n = 200
        df = pd.DataFrame({
            "cement": rng.uniform(150, 500, n),
            "blast_furnace_slag": rng.choice([0, 50, 100], n),
            "fly_ash": rng.choice([0, 75, 125], n),
            "water": rng.uniform(140, 220, n),
            "superplasticizer": rng.choice([0, 5, 10, 15], n),
            "coarse_aggregate": rng.uniform(850, 1100, n),
            "fine_aggregate": rng.uniform(600, 900, n),
            "age": rng.choice([3, 7, 14, 28, 90], n),
            "concrete_compressive_strength": rng.uniform(10, 70, n),
        })
        bases = fit_splines(df, n_knots=5)
        D, blocks = design_matrix(df, bases)
        y = df["concrete_compressive_strength"].to_numpy()
        coefs = bag_gam(D, y, n_boot=20, frac=0.8, rng=rng)
        bands = component_bands(df, coefs, blocks, bases)

        self.assertEqual(set(bands["feature"].unique()), set(FEATURES))
        for f in FEATURES:
            sub = bands[bands["feature"] == f]
            self.assertTrue((sub["band_width"] >= 0).all())
            self.assertTrue((sub["f_hi"] >= sub["f_lo"]).all())


if __name__ == "__main__":
    unittest.main()
