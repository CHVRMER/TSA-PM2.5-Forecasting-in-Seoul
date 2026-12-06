"""LightGBM with label-free outer prediction and explicit internal spatial validation.

val: tune rounds on unseen development stations in 2023; refit on outer training stations'
2021-22 rows; predict outer targets without consulting their labels.
final: require saved rounds, refit on 2021-23, predict 2024. No silent 500-round fallback.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D

PARAMS = dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=0)


def rounds_for(rounds, h, final=False):
    """JSON / in-memory horizon keys are interchangeable; missing validated rounds are an error."""
    value = (rounds or {}).get(str(h), (rounds or {}).get(h))
    if value is None or not np.isfinite(float(value)) or float(value) < 1:
        raise ValueError(f"Missing validated boosting rounds for h={h}; run validation with this configuration first")
    return max(1, int(float(value) * (1.1 if final else 1.0)))


def _training(df, y, years, role):
    if "year" in df and not set(df.year.dropna().astype(int)) <= set(years):
        raise ValueError(f"Unexpected years in {role}: allowed {years}")
    t = df[np.isfinite(df[y])]
    if t.empty:
        raise ValueError(f"No finite labels for {role}, {y}")
    return t


def fit_predict(tr, ev, cols, seed, phase, rounds=None, max_rounds=2000,
                validation=None, tuning_train=None, horizons=None, diagnostics=None):
    if phase not in D.PHASE:
        raise ValueError(phase)
    if set(tr.station_key) & set(ev.station_key):
        raise ValueError("Outer target labels must not occur in the training table")
    horizons = C.HORIZONS if horizons is None else tuple(horizons)
    out, used = [], {}
    p = dict(PARAMS, seed=seed, data_random_seed=seed, feature_fraction_seed=seed, bagging_seed=seed)
    # Categories contain no labels, and are stable across training / validation / inference.
    cat = {c: sorted(set(tr[c].dropna().astype(str)) | set(ev[c].dropna().astype(str)) |
                    (set(validation[c].dropna().astype(str)) if validation is not None and c in validation else set()))
           for c in cols if c in D.CAT_COLS}

    def x(df):
        z = D.to_lgb(df, cols)
        for c, levels in cat.items():
            z[c] = pd.Categorical(df[c].astype("string"), categories=levels)
        return z

    if phase == "val" and rounds is None:
        if validation is None or tuning_train is None:
            raise ValueError("Validation requires internal spatial validation and tuning_train, not outer target labels")
        if (set(validation.station_key) & set(tuning_train.station_key) or
                set(validation.station_key) & set(ev.station_key) or
                set(tuning_train.station_key) & set(ev.station_key)):
            raise ValueError("Internal validation, tuning training, and outer targets must be distinct stations")
    for h in horizons:
        y = f"y_h{h}"
        t = _training(tr, y, (2021, 2022) if phase == "val" else (2021, 2022, 2023), "outer training")
        if phase == "val":
            if rounds is not None:
                n_round = rounds_for(rounds, h)
            else:
                tt = _training(tuning_train, y, (2021, 2022), "tuning training")
                vv = _training(validation, y, (2023,), "internal validation")
                ds = lgb.Dataset(x(tt), tt[y], free_raw_data=True)
                dv = lgb.Dataset(x(vv), vv[y], reference=ds)
                from final.evaluate import station_equal_mean

                def validation_mae(predictions, dataset):
                    value = station_equal_mean(np.abs(np.maximum(predictions, 0) - dataset.get_label()), vv.station_key)
                    return "station_equal_mae", value, False

                tune = lgb.train(dict(p, metric="None"), ds, max_rounds, valid_sets=[dv], feval=validation_mae,
                                 callbacks=[lgb.early_stopping(min(100, max(2, max_rounds // 5)), verbose=False)])
                n_round = int(tune.best_iteration or tune.current_iteration())
                if diagnostics is not None:
                    pred = np.maximum(tune.predict(x(vv), num_iteration=n_round), 0)
                    diagnostics[str(h)] = {"mae_station_equal": station_equal_mean(np.abs(pred - vv[y]), vv.station_key),
                                           "n_stations": int(vv.station_key.nunique()), "n": len(vv),
                                           "role": "internal_2023_setting_selection"}
            used[h] = n_round
        else:
            n_round = rounds_for(rounds, h, final=True)
            used[h] = n_round
        b = lgb.train(p, lgb.Dataset(x(t), t[y], free_raw_data=True), n_round)
        yh = b.predict(x(ev), num_iteration=n_round)
        out.append(pd.DataFrame({"station_key": ev.station_key.to_numpy(), "time_kst": ev.time_kst.to_numpy(),
                                 "h": h, "y_hat": np.clip(yh, 0, None)}))
    return pd.concat(out, ignore_index=True), used
