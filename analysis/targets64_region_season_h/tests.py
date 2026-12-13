"""Small synthetic checks of the analysis logic (no project data). Run: python tests.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

TZ = "Asia/Seoul"


def test_expected_counts_leap_year():
    o = pd.date_range("2024-01-01 00:00", "2024-12-31 21:00", freq="3h", tz=TZ)
    g = L.expected_grid(o, 2024, ["S1"])
    assert g.groupby("h").size().to_dict() == {0: 2928, 3: 2927, 6: 2926, 12: 2924}
    assert (g.tau_kst - g.time_kst == pd.to_timedelta(g.h, unit="h")).all()
    assert (g.tau_kst.dt.year == 2024).all()


def test_season_by_target_time():
    t = pd.Timestamp("2024-02-29 21:00", tz=TZ)            # h3 target is 2024-03-01 00:00 -> spring
    tau = t + pd.Timedelta(hours=3)
    assert L.season4(np.array([tau.month]))[0] == "spring"
    assert L.season2(np.array([tau.month]))[0] == "cold"
    assert L.season4(np.array([12, 1, 2]))[0] == "winter" and L.season2(np.array([4]))[0] == "warm"


def test_week_blocks_use_calendar_not_rows():
    a = pd.DatetimeIndex(["1970-01-01 00:00", "1970-01-07 23:00", "1970-01-08 00:00"], tz=TZ)
    assert list(L.week_block(a)) == [0, 0, 1]
    us = pd.DatetimeIndex(pd.to_datetime(["2024-02-27 03:00", "2024-12-03 03:00"]).as_unit("us")).tz_localize(TZ)
    ns = us.as_unit("ns")
    assert list(L.week_block(us)) == list(L.week_block(ns))
    assert L.week_block(us)[1] - L.week_block(us)[0] > 30     # Feb and Dec are far apart, not adjacent blocks


def _frame():
    # station A: 1 row, |e_B|=1, |e_R|=2 ; station B: 3 rows, |e_B|=3, |e_R|=3
    rows = [("A", 10.0, 11.0, 12.0)] + [("B", 10.0, 13.0, 13.0)] * 3
    d = pd.DataFrame(rows, columns=["station_key", "y", "yhat_B", "yhat_ref"])
    d["h"], d["season_scheme"], d["season_label"] = 0, "four", "spring"
    d["tau_kst"] = pd.date_range("2024-03-01", periods=4, freq="D", tz=TZ)
    d["block"] = L.week_block(d.tau_kst)
    d["n_selected"] = 5
    d["common"] = True
    return d


def test_station_equal_weighting_and_skill_sign():
    d = _frame()
    keys = ["station_key", "season_scheme", "season_label", "h"]
    st = L.cell_table(d, keys)
    g = L.group_summary(st, ["A", "B"], ["season_scheme", "season_label", "h"]).iloc[0]
    assert np.isclose(g.mae_B_paired, (1 + 3) / 2) and np.isclose(g.mae_ref_paired, (2 + 3) / 2)
    assert np.isclose(g.skill_pct, 100 * (1 - 2 / 2.5)) and g.skill_pct > 0          # B better -> positive
    pooled = (1 + 9) / 4
    assert not np.isclose(g.mae_B_paired, pooled)                                       # not pooled


def test_empty_cell_is_nan_with_status():
    d = _frame()
    d.loc[d.station_key.eq("A"), "yhat_ref"] = np.nan
    d["common"] = np.isfinite(d.yhat_B) & np.isfinite(d.yhat_ref) & np.isfinite(d.y)
    st = L.cell_table(d, ["station_key", "season_scheme", "season_label", "h"]).set_index("station_key")
    assert st.loc["A", "n_common"] == 0 and np.isnan(st.loc["A", "skill_pct"])
    assert st.loc["A", "status"] == "no_common_cases" and st.loc["A", "n_model_valid"] == 1


def test_bootstrap_rules():
    bs = pd.DataFrame({"station_key": ["A"] * 4, "block": [1, 2, 3, 4], "sB": 1.0, "sR": 2.0, "n": 1})
    lo, hi, nb, nv, s = L.boot_ratio(bs)
    assert s == "too_few_blocks" and np.isnan(lo)
    bs = pd.DataFrame({"station_key": ["A"] * 6, "block": range(6), "sB": 1.0, "sR": 2.0, "n": 1})
    lo, hi, nb, nv, s = L.boot_ratio(bs)
    assert s == "ok" and np.isclose(lo, 0.5) and np.isclose(hi, 0.5) and nv == 1000
    lo_s, hi_s = L.ci_to_skill(0.9, 1.1)
    assert np.isclose(lo_s, -10) and np.isclose(hi_s, 10)
    # a station present in only one block makes replicates that miss it invalid (never dropped silently)
    bs2 = pd.concat([bs, pd.DataFrame({"station_key": ["B"], "block": [0], "sB": 1.0, "sR": 1.0, "n": 1})])
    _, _, _, nv2, s2 = L.boot_ratio(bs2)
    assert nv2 < 900 and s2 == "too_few_valid_replicates"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
