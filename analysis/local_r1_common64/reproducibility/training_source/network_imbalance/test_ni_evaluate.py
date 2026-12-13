"""Small deterministic statistical checks; no real experiment reads or fitting."""
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, 'C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA')

import numpy as np
import pandas as pd

from final.ablation_evaluate import calendar_blocks
from ni_evaluate import evaluate


def frame(stations, times, errors, y=None, h=0):
    y = np.full(len(stations), 20.) if y is None else np.asarray(y, float)
    return pd.DataFrame({'station_key': stations, 'time_kst': pd.DatetimeIndex(times),
                         'h': h, 'phase': 'final', 'seed': 11, 'y': y,
                         'y_hat': y+np.asarray(errors, float)})


def allrow(table, **more):
    mask = table.aggregation_level.eq('all_targets') & table.season_scheme.eq('annual') & table.filter_name.eq('all')
    for column, value in more.items():
        mask &= table[column].eq(value)
    selected = table.loc[mask]
    assert len(selected) == 1, selected
    return selected.iloc[0]


class EvaluateTests(unittest.TestCase):
    def test_macro_not_pooled_and_gain_ratio_of_macro(self):
        times = pd.date_range('2024-01-01', periods=3, freq='3h', tz='Asia/Seoul')
        ids = ['A', 'B', 'B', 'B']
        ts = [times[0], *times]
        result = evaluate({'R0': frame(ids, ts, [10, 1, 1, 1]),
                           'R1': frame(ids, ts, [8, 0, 0, 0])}, ['A', 'B'], n_boot=0)
        own = allrow(result['own_scores'], condition='R0')
        self.assertAlmostEqual(own.mae, 5.5)
        self.assertNotAlmostEqual(own.mae, 3.25)
        gain = allrow(result['cn_gains'], contrast='cn_R')
        self.assertAlmostEqual(gain.delta_cn, 1.5)
        self.assertAlmostEqual(gain.cn_gain_pct, 100*(1-4/5.5))
        self.assertEqual(gain.n_common, 4)

    def test_interaction_recalculates_four_way_common_sample(self):
        ts = pd.date_range('2024-01-01', periods=3, freq='3h', tz='Asia/Seoul')
        errors = {'R0': [10, 1, 1], 'R1': [0, 0, 0], 'S0': [5, 5, 5], 'S1': [np.nan, 4, 4]}
        result = evaluate({k: frame(['A']*3, ts, e) for k, e in errors.items()}, ['A'], n_boot=0)
        self.assertAlmostEqual(allrow(result['cn_gains'], contrast='cn_R').delta_cn, 4)
        interaction = allrow(result['interactions'], contrast='I_source')
        self.assertAlmostEqual(interaction.interaction, 0)
        self.assertAlmostEqual(interaction.delta_cn_reference_common4, 1)
        self.assertEqual(interaction.n_common, 2)

    def test_missing_R1_does_not_block_S_or_P_gain(self):
        ts = pd.date_range('2024-03-01', periods=2, freq='3h', tz='Asia/Seoul')
        result = evaluate({k: frame(['A']*2, ts, [e, e])
                           for k, e in {'R0': 4, 'S0': 3, 'S1': 1, 'P0': 5, 'P1': 2}.items()}, ['A'], n_boot=0)
        self.assertAlmostEqual(allrow(result['cn_gains'], contrast='cn_S').delta_cn, 2)
        self.assertAlmostEqual(allrow(result['cn_gains'], contrast='cn_P').delta_cn, 3)
        status = result['comparison_status']
        self.assertEqual(status.loc[status.contrast.eq('I_source'), 'status'].iloc[0], 'pending_reference')
        self.assertEqual(set(result['own_scores'].condition), {'R0', 'S0', 'S1', 'P0', 'P1'})

    def test_truth_mismatch_and_duplicate_keys_rejected(self):
        ts = pd.date_range('2024-01-01', periods=2, freq='3h', tz='Asia/Seoul')
        a = frame(['A']*2, ts, [1, 1])
        b = a.copy()
        b.loc[0, 'y'] = np.nan
        with self.assertRaisesRegex(ValueError, 'Truth values or missingness'):
            evaluate({'R0': a, 'R1': b}, ['A'], n_boot=0)
        with self.assertRaisesRegex(ValueError, 'Duplicate prediction keys'):
            evaluate({'R0': pd.concat([a, a])}, ['A'], n_boot=0)

    def test_zero_error_denominators_and_large_negative_values(self):
        ts = pd.date_range('2024-01-01', periods=2, freq='3h', tz='Asia/Seoul')
        zero = frame(['A']*2, ts, [0, 0])
        result = evaluate({'R0': zero, 'R1': zero.copy()}, ['A'], n_boot=0)
        row = allrow(result['cn_gains'], contrast='cn_R')
        self.assertEqual(row.delta_cn, 0)
        self.assertTrue(np.isnan(row.cn_gain_pct))
        self.assertTrue(np.isnan(row.ratio_without_with))
        unusual = frame(['A']*2, ts, [-120, 980])
        result = evaluate({'R0': unusual}, ['A'], n_boot=0)
        self.assertAlmostEqual(allrow(result['own_scores'], condition='R0').mae, 550)

    def test_target_season_and_year_boundary_for_us_ns(self):
        ts = pd.DatetimeIndex(['2024-02-29 21:00', '2024-12-31 21:00'], tz='Asia/Seoul')
        rows = []
        for unit in ['us', 'ns']:
            a = frame(['A']*2, ts.as_unit(unit), [1, 1], h=3)
            result = evaluate({'R0': a}, ['A'], n_boot=0)
            own = result['own_scores']
            spring = own.loc[own.aggregation_level.eq('all_targets') & own.season_scheme.eq('season4')
                             & own.season_label.eq('spring') & own.filter_name.eq('all')].iloc[0]
            self.assertEqual(spring.n_valid, 1)
            self.assertEqual(len(result['excluded_rows']), 1)
            self.assertEqual(allrow(own, condition='R0').n_expected_calendar, 2927)
            rows.append(allrow(own, condition='R0').mae)
        self.assertEqual(rows[0], rows[1])
        winter = pd.DatetimeIndex(['2024-02-01', '2024-12-01'], tz='Asia/Seoul')
        self.assertGreater(np.diff(calendar_blocks(winter))[0], 35)

    def test_date_bootstrap_constant_difference_and_fixed_population(self):
        ts = pd.date_range('2024-01-01', periods=12, freq='7D', tz='Asia/Seoul')
        ids = ['A']*12+['B']*12
        dates = list(ts)+list(ts)
        result = evaluate({'R0': frame(ids, dates, np.full(24, 3)),
                           'R1': frame(ids, dates, np.full(24, 1))}, ['A', 'B'], n_boot=1000)
        row = allrow(result['cn_gains'], contrast='cn_R')
        self.assertEqual(row.ci_status, 'ok_pointwise_fixed_sites_dates')
        self.assertGreaterEqual(row.n_boot_valid, 900)
        self.assertAlmostEqual(row.delta_cn_ci_lo, 2)
        self.assertAlmostEqual(row.delta_cn_ci_hi, 2)
        # A appears on only one block; empty-A replicates must be invalid rather
        # than silently averaging only B and claiming a two-site interval.
        ids = ['A']+['B']*6
        dates = [ts[0], *ts[1:7]]
        result = evaluate({'R0': frame(ids, dates, np.full(7, 3)),
                           'R1': frame(ids, dates, np.full(7, 1))}, ['A', 'B'], n_boot=1000)
        row = allrow(result['cn_gains'], contrast='cn_R')
        self.assertEqual(row.ci_status, 'insufficient_valid_resamples')
        self.assertLess(row.n_boot_valid, 900)
        self.assertTrue(np.isnan(row.delta_cn_ci_lo))

    def test_daily_and_wind_strata_use_real_daily_summary_and_origin(self):
        ts = pd.DatetimeIndex(['2024-01-01 00:00', '2024-01-02 00:00'], tz='Asia/Seoul')
        a = frame(['A']*2, ts, [1, 3], y=[40, 30])
        diagnostics = pd.DataFrame({'station_key': ['A', 'A'], 'time_kst': ts,
                                    'sel_wd': [225, 315], 'sel_ws': [2, 2], 'n_R': [40, 20], 'n_P_groups': [20, 20]})
        daily = pd.DataFrame({'station_key': ['A', 'A'], 'date_kst': ts,
                              'mean': [35, 40], 'valid_hours': [24, 18]})
        result = evaluate({'R0': a}, ['A'], n_boot=0, diagnostics=diagnostics, daily_pollution=daily)
        own = result['own_scores']
        select = lambda label: own.loc[own.aggregation_level.eq('all_targets') & own.filter_name.eq(label)].iloc[0]
        self.assertEqual(select('high_pollution').mae, 1)
        self.assertEqual(select('high_pollution_day').mae, 3)
        self.assertEqual(select('westerly').mae, 1)
        self.assertEqual(select('source_reduction_exposed').n_valid, 1)
        self.assertEqual(select('pooling_exposed').n_valid, 1)
        missing = evaluate({'R0': a}, ['A'], n_boot=0)
        self.assertIn('pending_hourly_truth_daily_summary', set(missing['comparison_status'].status))

    def test_metadata_scopes_and_missing_target_remain_visible(self):
        ts = pd.date_range('2024-01-01', periods=2, freq='3h', tz='Asia/Seoul')
        metadata = pd.DataFrame({'station_key': ['A', 'B'], 'region_group': ['Capital', 'Other'],
                                 'sido': ['Seoul', 'Other'], 'density_tier': ['dense', 'sparse'], 'coastal': [False, True]})
        result = evaluate({'R0': frame(['A']*2, ts, [1, 1])}, ['A', 'B'], metadata=metadata, n_boot=0)
        row = allrow(result['own_scores'], condition='R0')
        self.assertEqual(row.n_stations_expected, 2)
        self.assertEqual(row.n_stations_valid, 1)
        self.assertEqual(row.status, 'partial_target_coverage')
        self.assertTrue({'site', 'all_targets', 'region', 'sido', 'density', 'coastal'} <= set(result['own_scores'].aggregation_level))

    def test_A_baseline_validation_and_seed_independent_pairing(self):
        ts = pd.date_range('2024-01-01', periods=2, freq='3h', tz='Asia/Seoul')
        model = frame(['A']*2, ts, [1, 1])
        baseline = frame(['A']*2, ts, [2, 2]).assign(model='A_idw', setting='full', seed=7)
        result = evaluate({'R1': model}, ['A'], baseline=baseline, n_boot=0)
        row = allrow(result['baseline_skill'], condition='R1')
        self.assertEqual(row.mae_skill_pct, 50)
        with self.assertRaisesRegex(ValueError, 'Local-Full'):
            evaluate({'R1': model}, ['A'], baseline=baseline.assign(setting='wind_k64'), n_boot=0)


if __name__ == '__main__':
    unittest.main()
