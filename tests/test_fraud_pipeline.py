"""Unit tests for leakage-safety and correctness in fraud_pipeline.py."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fraud_pipeline as fp


def make_synthetic_df(n=500, n_fraud=30, seed=42):
    rng = np.random.default_rng(seed)
    data = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    data["Time"] = np.sort(rng.uniform(0, 2 * fp.DAY, size=n))
    data["Amount"] = rng.exponential(scale=50.0, size=n)
    y = np.zeros(n, dtype=int)
    fraud_idx = rng.choice(n, size=n_fraud, replace=False)
    y[fraud_idx] = 1
    data["Class"] = y
    return pd.DataFrame(data)


class TestFraudPipeline(unittest.TestCase):
    def test_chronological_split_has_no_time_overlap(self):
        df = make_synthetic_df(n=600, n_fraud=40, seed=1)
        # Shuffle input rows to verify split sorts by Time first.
        df_shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        train, val, test = fp.split(df_shuffled, "chronological", seed=0)

        self.assertGreater(len(train), 0)
        self.assertGreater(len(val), 0)
        self.assertGreater(len(test), 0)
        self.assertEqual(len(train) + len(val) + len(test), len(df))

        # Strictly non-overlapping timestamps
        self.assertLess(train["Time"].max(), val["Time"].min())
        self.assertLess(val["Time"].max(), test["Time"].min())

        # Disjoint original indices
        self.assertTrue(set(train.index).isdisjoint(val.index))
        self.assertTrue(set(train.index).isdisjoint(test.index))
        self.assertTrue(set(val.index).isdisjoint(test.index))

    def test_chronological_split_handles_timestamp_ties(self):
        df = make_synthetic_df(n=100, n_fraud=20, seed=2)
        # Force many ties around the 60th and 80th percentile timestamps.
        df.loc[55:65, "Time"] = 1000.0
        df.loc[75:85, "Time"] = 2000.0
        train, val, test = fp.split(df, "chronological", seed=0)

        self.assertLess(train["Time"].max(), val["Time"].min())
        self.assertLess(val["Time"].max(), test["Time"].min())
        self.assertEqual(len(train) + len(val) + len(test), len(df))

    def test_random_split_is_disjoint(self):
        df = make_synthetic_df(n=500, n_fraud=30, seed=3)
        train, val, test = fp.split(df, "random", seed=0)

        self.assertEqual(len(train) + len(val) + len(test), len(df))
        self.assertTrue(set(train.index).isdisjoint(val.index))
        self.assertTrue(set(train.index).isdisjoint(test.index))
        self.assertTrue(set(val.index).isdisjoint(test.index))

    def test_smote_and_scaler_never_touch_val_or_test(self):
        df = make_synthetic_df(n=800, n_fraud=30, seed=4)
        # Give each split distinct Amount ranges so any leakage into SMOTE/scaler is obvious.
        train, val, test = fp.split(df, "chronological", seed=0)
        train = train.copy()
        val = val.copy()
        test = test.copy()
        train["V1"] = np.linspace(-1.0, 1.0, len(train))
        val["V1"] = np.linspace(100.0, 200.0, len(val))
        test["V1"] = np.linspace(1000.0, 2000.0, len(test))

        model = fp.build_models(train["Class"], seed=0)["xgb_smote"]
        # Use a tiny tree count for a fast test.
        model.named_steps["clf"].set_params(n_estimators=5)

        seen_scaler_rows = []
        seen_smote_rows = []
        orig_scaler_fit = StandardScaler.fit
        orig_smote_fit_resample = SMOTE.fit_resample

        def spy_scaler_fit(self_scaler, X, y=None, **kwargs):
            seen_scaler_rows.append(np.asarray(X))
            return orig_scaler_fit(self_scaler, X, y, **kwargs)

        def spy_smote_fit_resample(self_smote, X, y):
            seen_smote_rows.append(np.asarray(X))
            return orig_smote_fit_resample(self_smote, X, y)

        with patch.object(StandardScaler, "fit", spy_scaler_fit), \
             patch.object(SMOTE, "fit_resample", spy_smote_fit_resample):
            sv, st = fp.fit_and_score("xgb_smote", model, train, [val, test])

        self.assertEqual(len(sv), len(val))
        self.assertEqual(len(st), len(test))
        self.assertEqual(len(seen_scaler_rows), 1)
        self.assertEqual(len(seen_smote_rows), 1)
        self.assertEqual(seen_scaler_rows[0].shape[0], len(train))
        self.assertEqual(seen_smote_rows[0].shape[0], len(train))
        # V1 is column 0: confirm only training V1 range [-1, 1] reached scaler.
        self.assertLessEqual(seen_scaler_rows[0][:, 0].max(), 1.0)
        self.assertGreaterEqual(seen_scaler_rows[0][:, 0].min(), -1.0)

    def test_best_threshold_matches_bruteforce_with_ties(self):
        y = np.array([1, 0, 1, 0, 0, 1, 0])
        amount = np.array([100.0, 10.0, 20.0, 5.0, 15.0, 50.0, 30.0])
        # Intentional ties at 0.5 and 0.2
        score = np.array([0.9, 0.5, 0.5, 0.5, 0.2, 0.2, 0.1])
        review_cost = 12.0

        chosen = fp.best_threshold(y, amount, score, review_cost)
        chosen_cost = fp.cost(y, amount, score >= chosen, review_cost)

        candidates = list(np.unique(score)) + [np.inf]
        best_bf_cost = min(fp.cost(y, amount, score >= t, review_cost) for t in candidates)
        self.assertAlmostEqual(chosen_cost, best_bf_cost, places=9)

    def test_threshold_chosen_on_validation_only(self):
        df = make_synthetic_df(n=800, n_fraud=30, seed=5)
        _, val, test = fp.split(df, "chronological", seed=0)
        yv = val["Class"].to_numpy()
        av = val["Amount"].to_numpy()

        # Capture the exact threshold argument passed from run().
        thresholds = []
        orig_best_threshold = fp.best_threshold

        def spy_best_threshold(y, amount, score, review_cost):
            t = orig_best_threshold(y, amount, score, review_cost)
            thresholds.append((y.copy(), amount.copy(), score.copy(), t))
            return t

        df_modified = df.copy()
        test_idx = test.index
        df_modified.loc[test_idx, "Amount"] = df_modified.loc[test_idx, "Amount"] * 100.0 + 999.0

        with patch.object(fp, "best_threshold", spy_best_threshold):
            list(fp.run(df, "chronological", seed=0, review_cost=5.0, k=20, n_boot=10))
            list(fp.run(df_modified, "chronological", seed=0, review_cost=5.0, k=20, n_boot=10))

        # 6 models per run -> compare first 6 calls (original) vs next 6 (modified test amounts).
        self.assertEqual(len(thresholds), 12)
        for i in range(6):
            y1, a1, s1, t1 = thresholds[i]
            y2, a2, s2, t2 = thresholds[i + 6]
            np.testing.assert_array_equal(y1, yv)
            np.testing.assert_array_equal(a1, av)
            np.testing.assert_array_equal(y1, y2)
            np.testing.assert_array_equal(a1, a2)
            np.testing.assert_allclose(s1, s2)
            self.assertEqual(t1, t2)


if __name__ == "__main__":
    unittest.main()
