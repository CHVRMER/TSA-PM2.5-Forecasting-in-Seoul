"""Self-check for final.alerts on synthetic data. Run: python -m final.test_alerts"""
import numpy as np
import pandas as pd

from final import alerts as A


def test_exceed_prob():
    q = np.array([[10, 20, 30, 40, 50.0]] * 4)
    p = A.exceed_prob(q, np.array([5, 30, 45, 80.0]))
    assert abs(p[1] - 0.5) < 1e-9 and np.all(np.diff(p) <= 0) and p[0] <= 1 and p[-1] >= 0
    assert abs(A.exceed_prob(q[:1], 25.0)[0] - 0.625) < 1e-9          # halfway between q25 and q50


def test_metrics_perfect_and_random():
    r = np.random.default_rng(0)
    y = r.random(20000) < 0.05
    m = A.metrics(y, y * 100.0, 50.0, False)
    assert m["roc_auc"] == 1 and m["f1"] == 1 and m["far"] == 0
    m = A.metrics(y, r.random(20000), 0.5, True)
    assert abs(m["roc_auc"] - 0.5) < 0.05 and "brier" in m
    assert A.metrics(y[:100] & False, np.zeros(100), 1, False)["status"] == "too_few_positives"


def test_advisory_needs_two_hours():
    lab = A.event_labels(np.array([80, 80, 80, np.nan, 40.0]), np.array([80, 60, np.nan, 80, 80.0]))
    assert lab["ADV"][:2].tolist() == [1, 0] and np.isnan(lab["ADV"][2]) and np.isnan(lab["ADV"][3])
    assert lab["E76"].tolist()[:3] == [1, 1, 1] and lab["E36"][4] == 1


def test_tuned_threshold_maximises_f1():
    y = np.r_[np.zeros(900), np.ones(100)].astype(bool)
    s = np.r_[np.linspace(0, 50, 900), np.linspace(40, 90, 100)]
    t = A.best_f1_threshold(y, s)
    assert A.metrics(y, s, t, False)["f1"] >= A.metrics(y, s, 76.0, False)["f1"]


def test_onset_lead():
    # one onset at 2023-01-01 12:00; model a warns 6 h ahead (h=6 hit, h=12 miss), model b only at h=0
    tau = pd.Timestamp("2023-01-01 12:00", tz="Asia/Seoul")
    hs = np.array([0, 3, 6, 12])
    base = pd.DataFrame({"model": "X", "station_key": "S", "h": hs, "time_kst": [tau - pd.Timedelta(hours=int(h)) for h in hs],
                         "lab_E76": 1.0})
    a = A.onsets(base.assign(y_hat=[90, 80, 77, 40.0]), prev=np.full(4, 50.0))
    b = A.onsets(base.assign(y_hat=[90, 40, 40, 40.0]), prev=np.full(4, 50.0))
    assert a.lead.tolist() == [6] and b.lead.tolist() == [0]
    assert A.onsets(base.assign(y_hat=90.0), prev=np.full(4, 80.0)).empty              # already high: no onset
    many = lambda x: pd.concat([x.assign(station_key=f"S{i}", tau=x.tau + pd.Timedelta(days=i)) for i in range(40)])
    r = A.lead_compare(many(a), many(b), n_boot=50)
    assert r["status"] == "ok" and r["mean_diff_h"] == 6 and r["ci_lo"] == 6


def test_wind_rel():
    from final.importance import wind_rel
    # wind from the west: a neighbour to the west (270) is upwind, east (90) downwind, north (0) side
    assert wind_rel([270, 90, 0, 300], ["W", "W", "W", "calm"]).tolist() == ["upwind", "downwind", "side", "calm"]


def test_block_ci_microsecond_timestamps():
    """7-day blocks must not collapse when time_kst is stored in microseconds (pandas default for parquet)."""
    rng = np.random.default_rng(0)
    t = pd.date_range("2024-01-01", periods=24 * 120, freq="h", tz="Asia/Seoul").as_unit("us")
    y = rng.random(len(t)) < 0.1
    s = y + rng.normal(0, 0.8, len(t))
    g = pd.DataFrame({"time_kst": t, "lab_E36": y.astype(float)})
    ci = A.block_ci(g, "E36", s, 0.5, False, 200)
    assert ci["roc_auc_lo"] < ci["roc_auc_hi"], ci


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("alerts self-check passed")
