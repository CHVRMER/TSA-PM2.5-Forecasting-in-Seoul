"""Step 13: leakage checks on real data (run after s01_data and features --pairs).

1. target leak: shifting the target's own PM2.5 by +1000 changes no feature
2. future leak: changing every value after an origin changes no feature at or before it
3. round leak: no held-out station appears inside a training selection (LOSO by default)
Usage: python -m final.checks [--target KR:111121]
"""
import argparse

import numpy as np

from final import config as C
from final import data as D
from final import features as F


def numeric(a):
    return [c for c in a.columns if not c.startswith("y_") and a[c].dtype.kind in "fiub"]


def target_leak(t):
    keys, pm = F.panel()
    c = keys.index(t)
    a, _ = F.target_table(t)
    pm[:, c] += 1000.0
    try:
        b, _ = F.target_table(t)
    finally:
        pm[:, c] -= 1000.0
    return [x for x in numeric(a) if not np.allclose(np.nan_to_num(a[x].astype(float)), np.nan_to_num(b[x].astype(float)))]


def future_leak(t, at=3000):
    keys, pm = F.panel()
    a, _ = F.target_table(t)
    cut = C.HOURS.get_loc(C.origins()[at])
    keep = pm.copy()
    pm[cut + 1:] += 500.0
    try:
        b, _ = F.target_table(t)
    finally:
        pm[:] = keep
    o = (a.time_kst <= C.HOURS[cut]).to_numpy()
    return [x for x in numeric(a) if not np.allclose(np.nan_to_num(a.loc[o, x].astype(float)), np.nan_to_num(b.loc[o, x].astype(float)))]


def fold_leak(n_train=10, scheme="loso"):
    keys, _ = F.panel()
    held = D.rounds(scheme)[0]
    store = F.FeatureStore("nearest")
    bad = []
    for k in F.train_targets(held)[:n_train]:
        S = store.selection(k, exclude=held)
        used = {keys[i] for i in np.unique(S[S >= 0])}
        bad += sorted(used & set(held))
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="KR:111121")
    ap.add_argument("--scheme", choices=["loso", "fold"], default="loso")
    a = ap.parse_args()
    r = {"target_leak": target_leak(a.target), "future_leak": future_leak(a.target), "round_leak": fold_leak(scheme=a.scheme)}
    print(r)
    assert not any(r.values()), "leak found"
    print("all checks passed")
