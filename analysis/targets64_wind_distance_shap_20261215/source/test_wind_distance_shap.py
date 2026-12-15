import unittest
import numpy as np
import pandas as pd
import wind_distance_shap as m


class WindTests(unittest.TestCase):
    def test_wind_from_not_wind_to(self):
        # Wind FROM north: N is upwind and S is downwind, never reversed.
        member = m.relative_membership(np.array([0., 180., 359.9]))
        self.assertTrue(member[0, 0, 0]); self.assertTrue(member[0, 2, 4])
        self.assertTrue(member[1, 0, 4]); self.assertTrue(member[1, 2, 0])
        self.assertTrue(np.all(member.sum(1) == 1)); self.assertTrue(np.all(member.sum(2) == 2))

    def test_calm_and_missing_direction_never_become_upwind(self):
        codes = m.wind_codes([0., 1.499, 1.5, 3., np.nan], [np.nan, 90., 0., np.nan, 0.])
        np.testing.assert_array_equal(codes, [-1, -1, 0, -2, -2])

    def test_net_group_sum_and_missing_value_contribution(self):
        phi = np.zeros((1, 128)); phi[0, 0] = 3.; phi[0, 32] = -2.
        v = m.pm_metrics(phi, np.zeros_like(phi, bool), np.array([0.]), np.array([True]))
        # All-PM northern near cell: +3 current -2 history => net +1, activity 5.
        self.assertEqual(v[0, 64, 0], 1.); self.assertEqual(v[0, 64, 2], 5.)
        self.assertEqual(v[0, 64, 4], 0.)  # empty input, nonzero SHAP preserved
        self.assertAlmostEqual(v[0, 128:144, 1].sum(), 1.)

    def test_exact_cell_count_and_partition(self):
        d = m.dictionary()
        self.assertEqual(len(d), 144); self.assertTrue(d.key.eq(np.arange(144)).all())
        p = np.ones((2, 128)); a = np.ones_like(p, bool)
        v = m.pm_metrics(p, a, np.array([67., 231.]), np.ones(2, bool))
        self.assertTrue(np.all(v[:, :, 3] == 1.))
        self.assertTrue(np.all(v[:, 128:, 1] == 8.))

    def test_target_time_and_noncontiguous_winter(self):
        tau = pd.Series(pd.to_datetime(['2024-03-01', '2024-10-31', '2024-11-01', '2024-12-01']).tz_localize('Asia/Seoul'))
        two, four = m.seasons(tau)
        np.testing.assert_array_equal(two, [1, 0, 1, 1])
        np.testing.assert_array_equal(four, [0, 2, 2, 3])
        dates = pd.Series(pd.to_datetime(['2024-02-01', '2024-12-01']).tz_localize('Asia/Seoul'))
        blocks = ((dates - m.ANCHOR).dt.days // 7).to_numpy()
        self.assertGreater(blocks[1] - blocks[0], 40)

    def test_shared_bootstrap_keeps_sites_fixed(self):
        counts = np.array([[1., 1.], [1., 0.]])
        sums = np.zeros((2, 2, 1)); sums[:, :, 0] = counts * np.array([2., 10.])
        weights = np.array([[1., 1.], [0., 2.]])
        reps = m.bootstrap_sites(sums, counts, weights, min_blocks=1)
        self.assertEqual(reps[0].mean(), 6.)
        self.assertTrue(np.isnan(reps[1].mean()))  # not a surviving-site mean of 2


if __name__ == '__main__':
    unittest.main()
