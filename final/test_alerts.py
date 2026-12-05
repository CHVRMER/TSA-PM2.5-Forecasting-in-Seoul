"""Self-check for final.alerts on synthetic data. Run: python -m final.test_alerts"""
import numpy as np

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("alerts self-check passed")
