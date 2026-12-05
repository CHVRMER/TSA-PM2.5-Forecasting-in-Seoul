"""Self-check for final.hypotheses and importance.upwind_test on synthetic data. Run: python -m final.test_hypotheses"""
import numpy as np
import pandas as pd

from final import hypotheses as H
from final.importance import upwind_test

R = np.random.default_rng(0)
TIMES = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h", tz="Asia/Seoul")


def preds(err, stations=5, step=24):
    t = TIMES[::step]
    d = pd.DataFrame([(k, x) for k in range(stations) for x in t], columns=["station_key", "time_kst"])
    d["station_key"] = "S" + d.station_key.astype(str)
    d["h"], d["y"] = 0, 30.0
    d["y_hat"] = d.y + err(d) * R.choice([-1, 1], len(d))
    return d


def test_dropout():
    c0, c1 = preds(lambda d: 10.0), preds(lambda d: 11.0)          # C degrades 10 %
    b0, b1 = preds(lambda d: 10.0), preds(lambda d: 15.0)          # B degrades 50 %
    r = H.dropout(c0, c1, b0, b1, n_boot=200).iloc[0]
    assert abs(r.ratio_C_over_B - 1.1 / 1.5) < 1e-9 and r.ci_hi < 1


def test_trend():
    f = preds(lambda d: 5.0 + pd.DatetimeIndex(d.time_kst).month.to_numpy(float))     # +1 per month everywhere
    r = H.trend(f, near={"S0"}, n_boot=100)
    assert set(r.group) == {"near_network_change", "other"} and np.allclose(r.slope_per_month, 1.0)


def test_decay():
    rows = []
    for t in range(12):
        for s, slope in (("cold", -0.01), ("warm", -0.03)):
            for n, km in enumerate((3, 10, 20, 40)):
                rows.append({"target": t, "season": s, "neighbor": n, "dist_km": km,
                             "mean_abs_shap": 1 + slope * km + R.normal(0, 1e-3)})
    r = H.decay(pd.DataFrame(rows)).iloc[0]
    assert r.share_cold_flatter == 1 and r.p_wilcoxon < 0.01


def test_jaccard():
    opt = pd.DataFrame([dict(season=s, wind_sector="W", density_tier="mid", group=f"cell{c}", kept=c in keep)
                        for s, keep in (("cold", {1, 2}), ("warm", {2, 3})) for c in range(4)])
    assert abs(H.jaccard(opt).jaccard.iat[0] - 1 / 3) < 1e-9


def test_geometry():
    n = 120
    rows = pd.DataFrame({"station_key": np.arange(n), "fold": np.arange(n) % 6, "nearest_km": R.uniform(1, 30, n),
                         "n_within_20": R.integers(0, 15, n), "empty_dirs": R.integers(0, 6, n)})
    rows["mae"] = np.exp(0.1 * np.log1p(rows.nearest_km) + 0.3 * rows.empty_dirs + R.normal(0, 0.05, n))
    r = H.geometry(rows, n_boot=200).iloc[0]
    assert r.rho_geometry > r.rho_nearest_only and r.diff_ci_lo > 0


def test_upwind_holm():
    rows = [{"target": t, "dist_km": km, "season": "cold", "wind_rel": rel, "mean_abs_shap": v + R.normal(0, 0.01)}
            for t in range(15) for km in (3, 20) for rel, v in (("upwind", 1.0), ("downwind", 0.5))]
    r = upwind_test(pd.DataFrame(rows))
    assert len(r) == 2 and (r.median_diff > 0.4).all() and (r.p_holm >= r.p_wilcoxon).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("hypotheses self-check passed")
