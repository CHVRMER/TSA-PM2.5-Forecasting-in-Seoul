"""Offline counterexamples for the common-site estimator and calendar bootstrap."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import correction as C


def statistics(specification):
    rows = []
    for site, (value, n_blocks) in specification.items():
        for block in range(n_blocks):
            rows.append(dict(station_key=site, block_id=block, n=1,
                             sum_abs__g=abs(value), sum_signed__g=value))
    return pd.DataFrame(rows)


def bootstrap(specification, sites, seed=11):
    return C.bootstrap_season(statistics(specification), sites, ["g"], np.random.default_rng(seed))


class CorrectionTests(unittest.TestCase):
    def test_common_population_removes_composition_change(self):
        sites = ["A", "B", "C"]
        left = bootstrap({"A": (100, 5), "B": (2, 5)}, sites)
        right = bootstrap({"B": (5, 5), "C": (100, 5)}, sites)
        common = np.flatnonzero((left.n > 0) & (right.n > 0))
        result = C.evaluate_pair(left, right, common, 1)
        np.testing.assert_allclose(result["delta"], [-3, -3])
        self.assertEqual(result["valid_reps"], 1000)
        self.assertNotEqual(left.point[[0, 1], 0].mean() - right.point[[1, 2], 0].mean(), -3)

    def test_sparse_blocks_restrict_ci_only_not_point_population(self):
        left = bootstrap({"A": (2, 4)}, ["A"])
        right = bootstrap({"A": (5, 5)}, ["A"])
        result = C.evaluate_pair(left, right, [0], 1)
        np.testing.assert_allclose(result["delta"], [-3, -3])
        self.assertTrue(np.isnan(result["lo"]).all())
        self.assertEqual(result["status"], "insufficient_blocks")

    def test_missing_member_invalidates_entire_replicate(self):
        sites = ["A", "B"]
        left = bootstrap({"A": (2, 5), "B": (20, 5)}, sites)
        right = bootstrap({"A": (5, 5), "B": (50, 5)}, sites)
        left.values[1, 0, :] = np.nan
        result = C.evaluate_pair(left, right, [0, 1], 1)
        self.assertEqual(result["valid_reps"], 999)
        np.testing.assert_allclose(result["delta"], [-16.5, -16.5])

    def test_minimum_valid_replicate_rule(self):
        left = bootstrap({"A": (2, 5)}, ["A"])
        right = bootstrap({"A": (5, 5)}, ["A"])
        left.values[0, :101, :] = np.nan
        result = C.evaluate_pair(left, right, [0], 1)
        self.assertEqual(result["valid_reps"], 899)
        self.assertEqual(result["status"], "insufficient_replicates")
        self.assertTrue(np.isnan(result["lo"]).all())

    def test_site_equal_not_row_pooled(self):
        table = pd.DataFrame([
            dict(station_key=s, block_id=b, n=n, sum_abs__g=n*value, sum_signed__g=n*value)
            for s, value, n in [("A", 1, 300), ("B", 5, 1)] for b in range(5)])
        result = C.bootstrap_season(table, ["A", "B"], ["g"], np.random.default_rng(11))
        self.assertAlmostEqual(result.point[:, 0].mean(), 3)
        self.assertNotAlmostEqual(result.sums[:, :, 0].sum() / result.n.sum(), 3)

    def test_exact_legacy_rng_and_full_pool_block_union(self):
        table = statistics({"A": (2, 3), "B": (5, 7)})
        actual = C.bootstrap_season(table, ["A", "B"], ["g"], np.random.default_rng(11))
        # B contributes blocks absent from A: selecting A must not shrink the source pool.
        counts = np.zeros((2, 7)); totals = np.zeros((2, 7, 2))
        counts[0, :3] = 1; totals[0, :3] = 2
        counts[1, :] = 1; totals[1, :] = 5
        draws = np.random.default_rng(11).multinomial(7, np.ones(7)/7, size=1000)
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = (draws @ totals) / (counts @ draws.T)[:, :, None]
        np.testing.assert_allclose(actual.values, expected, rtol=0, atol=0, equal_nan=True)

    def test_target_season_and_calendar_gap(self):
        origin = pd.Series(pd.to_datetime(["2024-02-29 21:00", "2024-03-31 21:00",
                                           "2024-10-31 21:00", "2024-11-30 21:00"]).tz_localize("Asia/Seoul"))
        two, four = C.season_labels(origin + pd.Timedelta(hours=3))
        self.assertEqual(two.tolist(), ["cold", "warm", "cold", "cold"])
        self.assertEqual(four.tolist(), ["spring", "spring", "autumn", "winter"])
        dates = pd.Series(pd.to_datetime(["2024-02-29", "2024-12-01"]).tz_localize("Asia/Seoul"))
        self.assertGreater(C.block_ids(dates)[1] - C.block_ids(dates)[0], 35)

    def test_season_boundary_block_fragments_are_not_mixed(self):
        dates = pd.Series(pd.to_datetime(["2024-02-29", "2024-03-01"]).tz_localize("Asia/Seoul"))
        frame = pd.DataFrame({"tau": dates})
        frame["two"], frame["four"] = C.season_labels(dates)
        table = C.make_blocks(frame, np.array([[2.], [5.]]), ["g"])
        four = table[table.season_scheme == "four"]
        self.assertEqual(four.season_label.tolist(), ["spring", "winter"])
        self.assertEqual(four.n.tolist(), [1, 1])
        self.assertEqual(four.sum_abs__g.tolist(), [5, 2])

    def test_group_net_cancellation_is_not_activity(self):
        phi = np.array([[3., -2.], [2., -3.]])
        net = phi @ np.ones((2, 1))
        self.assertEqual(abs(net).mean(), 1)
        self.assertEqual(abs(phi).sum(axis=1).mean(), 5)
        self.assertEqual(net.mean(), 0)

    def test_no_common_site_is_not_zero_difference(self):
        left = bootstrap({"A": (2, 5)}, ["A", "B"])
        right = bootstrap({"B": (5, 5)}, ["A", "B"])
        result = C.evaluate_pair(left, right, [], 1)
        self.assertTrue(np.isnan(result["delta"]).all())
        self.assertEqual(result["status"], "no_common_sites")

    def test_archive_preferred_and_source_output_protected(self):
        with tempfile.TemporaryDirectory() as name:
            project = Path(name); source = project / "analysis/x"
            archive = source / "history/pre_common_sites_20261213/group_season_contrasts.csv"
            archive.parent.mkdir(parents=True); archive.touch()
            self.assertEqual(C.resolve_legacy(source), archive)
            for output in [source, source/"new", project/"models/b_wind_k64_common64/new"]:
                with self.assertRaises(ValueError):
                    C.validate_output(source, project, output)
            self.assertEqual(C.validate_output(source, project, project/"work/new"), (project/"work/new").resolve())


if __name__ == "__main__":
    unittest.main(verbosity=2)
