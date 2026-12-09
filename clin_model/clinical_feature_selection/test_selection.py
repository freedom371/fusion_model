"""Synthetic checks. No study data are needed to run these tests."""

import unittest

from run_selection import GAMMAS, design, fit_path, load_features, np, stratified_folds


class SelectionChecks(unittest.TestCase):
    def test_held_out_records_cannot_change_the_fitting_design(self):
        features = [
            {'variable': 'Age', 'kind': 'numeric', 'reference': None, 'fixed': False},
            {'variable': 'pT', 'kind': 'categorical', 'reference': 1, 'fixed': True},
            {'variable': 'Perineural invasion', 'kind': 'numeric', 'reference': None, 'fixed': False},
        ]
        fitting = np.array([[20, 1, 1], [40, 2, 0], [80, 2, 0], [np.nan, 1, np.nan]], dtype=float)
        first = design(fitting, np.array([[30, 1, np.nan]]), features)
        changed = design(fitting, np.array([[10000, 9, 1], [np.nan, 9, 1]]), features)
        np.testing.assert_array_equal(first[0], changed[0])
        np.testing.assert_array_equal(first[4], changed[4])
        np.testing.assert_array_equal(first[5], changed[5])
        self.assertEqual(first[3], changed[3])
        self.assertEqual(changed[6], {'pT': 2})
        self.assertEqual(changed[1][0, 2], first[1][0, 2])
        self.assertEqual(first[4][0], 45.0)  # Missing fitting age is filled with fitting median (40).
        self.assertEqual(first[4][2], 0.25)  # Missing PNI is filled with fitting mode (0).

    def test_penalties_leave_intercept_free_and_can_zero_only_the_l1_term(self):
        y = np.array([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0], dtype=float)
        signal = 0.2 * np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
        z = np.column_stack((np.ones(len(y)), signal, signal))
        ridge = np.array([False, True, False])
        b, kkt = next(fit_path(z, y, ridge, GAMMAS[-1]))
        self.assertLess(kkt, 1e-9)
        self.assertNotEqual(b[0], 0.0)
        self.assertGreater(b[1], 0.0)
        self.assertEqual(b[2], 0.0)
        self.assertAlmostEqual(np.exp(-np.logaddexp(0, -(z @ b))).mean(), y.mean(), places=8)

    def test_fixed_folds_are_disjoint_deterministic_and_stratified(self):
        y = np.r_[np.ones(154), np.zeros(266)]
        actual = stratified_folds(y)
        np.testing.assert_array_equal(actual, stratified_folds(y))
        self.assertEqual(np.bincount(actual).tolist(), [84]*5)
        self.assertEqual(np.bincount(actual, weights=y).tolist(), [31, 31, 31, 31, 30])
        self.assertEqual(len(load_features()), 33)


if __name__ == '__main__':
    unittest.main()
