"""Independent checks of ridge algebra, grouping and reported statistics."""

import unittest

import numpy as np

from probe import GroupedProbe, metrics, ridge_maps


class ProbeChecks(unittest.TestCase):
    def test_ridge_matches_augmented_least_squares(self):
        rng = np.random.default_rng(1)
        x, q, y = rng.normal(size=(12, 5)), rng.normal(size=(7, 5)), rng.normal(size=12)
        x[:, -1] = 2  # constant feature, never divide by zero
        alpha = 3.5
        mean, scale = x.mean(0), x.std(0)
        scale[scale < 1e-8] = 1
        z = np.column_stack((np.ones(len(x)), (x - mean) / scale))
        penalty = np.diag([0] + [np.sqrt(alpha)] * x.shape[1])
        coef = np.linalg.lstsq(np.vstack((z, penalty)), np.r_[y, np.zeros(6)], rcond=None)[0]
        expected = np.column_stack((np.ones(len(q)), (q - mean) / scale)) @ coef
        np.testing.assert_allclose(ridge_maps(x, q, [alpha])[0] @ y, expected, atol=1e-12)

    def test_whole_configs_and_query_independence(self):
        rng = np.random.default_rng(2)
        groups = np.repeat(np.arange(5), 3)
        x = rng.normal(size=(15, 2, 7))
        y = np.repeat(rng.normal(size=(5, 2)), 3, axis=0)
        p = GroupedProbe(x, groups, x[:2])
        for fit, test, _ in p.cv:
            self.assertFalse(set(groups[fit]) & set(groups[test]))
            self.assertEqual(len(test), 3)
        pred, tuning = p.fit_predict(y)
        other = GroupedProbe(x, groups, np.concatenate((x[:2], 1e8 * x[:2])))
        pred_other, tuning_other = other.fit_predict(y)
        self.assertEqual(tuning["alpha"], tuning_other["alpha"])
        np.testing.assert_allclose(pred_other[:2], pred)

    def test_repeated_records_do_not_increase_config_weight(self):
        y = np.array([[1., 2.], [4., 8.]])
        pred = np.array([[0., 4.], [3., 5.]])
        a = metrics(y, pred, [0, 1])
        b = metrics(y[[0, 0, 0, 1]], pred[[0, 0, 0, 1]], [0, 0, 0, 1])
        self.assertEqual(a["mae"], b["mae"])
        self.assertEqual(a["config_mean_r2_per_output"], b["config_mean_r2_per_output"])
        self.assertEqual(metrics(y[:1], pred[:1], [0])["config_mean_r2_per_output"], [None, None])


if __name__ == "__main__":
    unittest.main()
