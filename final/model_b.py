"""Model B: LightGBM, one model per horizon, on the target table of a spatial round.

Settings (experiments.py) choose the selection method / K / representation / dropped feature groups.
In phase 'val' the number of boosting rounds is chosen by early stopping on the held-out targets' 2023 rows;
in phase 'final' the model is refit on 2021-23 with that number of rounds x 1.1 and scored on 2024 once.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D

PARAMS = dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=0)


def fit_predict(tr, ev, cols, seed, phase, rounds=None, max_rounds=2000):
    out, used = [], {}
    for h in C.HORIZONS:
        y = f"y_h{h}"
        t = tr[np.isfinite(tr[y])]
        ds = lgb.Dataset(D.to_lgb(t, cols), t[y], free_raw_data=True)
        p = dict(PARAMS, seed=seed)
        if phase == "val":
            e = ev[np.isfinite(ev[y])]
            dv = lgb.Dataset(D.to_lgb(e, cols), e[y], reference=ds)
            b = lgb.train(p, ds, max_rounds, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
            used[h] = b.best_iteration
        else:
            b = lgb.train(p, ds, int((rounds or {}).get(h, 500) * 1.1))
            used[h] = b.current_iteration()
        yh = b.predict(D.to_lgb(ev, cols), num_iteration=used[h] if phase == "val" else None)
        out.append(pd.DataFrame({"station_key": ev.station_key.to_numpy(), "time_kst": ev.time_kst.to_numpy(),
                                 "h": h, "y_hat": np.clip(yh, 0, None)}))
    return pd.concat(out, ignore_index=True), used
