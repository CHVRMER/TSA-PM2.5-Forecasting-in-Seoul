"""LightGBM with label-free outer prediction and explicit internal spatial validation.

val: tune rounds on unseen development stations in 2023; refit on outer training stations'
2021-22 rows; predict outer targets without consulting their labels.
final: require saved rounds, refit on 2021-23, predict 2024. No silent 500-round fallback.
"""
import gc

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
    valid = np.isfinite(df[y])
    t = df if valid.all() else df.loc[valid]
    if t.empty:
        raise ValueError(f"No finite labels for {role}, {y}")
    return t


def category_levels(frames, cols, initial=None):
    """Keep the original sorted category universe without retaining a large numeric table."""
    result = {c: set((initial or {}).get(c, ())) for c in cols if c in D.CAT_COLS}
    for frame in frames:
        if frame is not None:
            for c in result:
                if c in frame:
                    result[c].update(frame[c].dropna().astype(str).unique())
    return {c: sorted(values) for c, values in result.items()}


def _encode(frame, cols, categories):
    z = D.to_lgb(frame, cols)
    for c, levels in categories.items():
        z[c] = pd.Categorical(frame[c].astype("string"), categories=levels)
    return z


def _params(seed):
    return dict(PARAMS, seed=seed, data_random_seed=seed, feature_fraction_seed=seed, bagging_seed=seed)


def select_rounds(tuning_train, validation, cols, seed, max_rounds=2000, horizons=None,
                  diagnostics=None, categories=None):
    """Fit only internal tuning models; callers can free these tables before outer refitting."""
    if set(tuning_train.station_key) & set(validation.station_key):
        raise ValueError("Internal validation and tuning training must be distinct stations")
    horizons = C.HORIZONS if horizons is None else tuple(horizons)
    categories = category_levels((tuning_train, validation), cols, categories)
    used = {}
    from final.evaluate import station_equal_mean
    from final.runtime import DiskSpaceCallback

    for h in horizons:
        y = f"y_h{h}"
        tt = _training(tuning_train, y, (2021, 2022), "tuning training")
        vv = _training(validation, y, (2023,), "internal validation")
        ds = lgb.Dataset(_encode(tt, cols, categories), tt[y], free_raw_data=True)
        dv = lgb.Dataset(_encode(vv, cols, categories), vv[y], reference=ds)

        def validation_mae(predictions, dataset, stations=vv.station_key.to_numpy()):
            value = station_equal_mean(np.abs(np.maximum(predictions, 0) - dataset.get_label()), stations)
            return "station_equal_mae", value, False

        tune = lgb.train(dict(_params(seed), metric="None"), ds, max_rounds, valid_sets=[dv], feval=validation_mae,
                         callbacks=[DiskSpaceCallback(), lgb.early_stopping(min(100, max(2, max_rounds // 5)), verbose=False)])
        n_round = int(tune.best_iteration or tune.current_iteration())
        used[h] = n_round
        if diagnostics is not None:
            pred = np.maximum(tune.predict(_encode(vv, cols, categories), num_iteration=n_round), 0)
            diagnostics[str(h)] = {"mae_station_equal": station_equal_mean(np.abs(pred - vv[y]), vv.station_key),
                                   "n_stations": int(vv.station_key.nunique()), "n": len(vv),
                                   "role": "internal_2023_setting_selection"}
            del pred
        del tune, ds, dv, tt, vv
        gc.collect()
    return used


def fit_predict(tr, ev, cols, seed, phase, rounds=None, max_rounds=2000,
                validation=None, tuning_train=None, horizons=None, diagnostics=None, categories=None):
    if phase not in D.PHASE:
        raise ValueError(phase)
    if set(tr.station_key) & set(ev.station_key):
        raise ValueError("Outer target labels must not occur in the training table")
    horizons = C.HORIZONS if horizons is None else tuple(horizons)
    # Explicit categories preserve the former outer-train + evaluation + internal-validation universe.
    categories = category_levels((tr, ev, validation), cols, categories)
    if phase == "val" and rounds is None:
        if validation is None or tuning_train is None:
            raise ValueError("Validation requires internal spatial validation and tuning_train, not outer target labels")
        if (set(validation.station_key) & set(ev.station_key) or
                set(tuning_train.station_key) & set(ev.station_key)):
            raise ValueError("Internal validation, tuning training, and outer targets must be distinct stations")
        rounds = select_rounds(tuning_train, validation, cols, seed, max_rounds, horizons, diagnostics, categories)
    out, used = [], {}
    from final.runtime import DiskSpaceCallback
    for h in horizons:
        y = f"y_h{h}"
        t = _training(tr, y, (2021, 2022) if phase == "val" else (2021, 2022, 2023), "outer training")
        n_round = rounds_for(rounds, h, final=phase == "final")
        used[h] = n_round
        b = lgb.train(_params(seed), lgb.Dataset(_encode(t, cols, categories), t[y], free_raw_data=True), n_round,
                      callbacks=[DiskSpaceCallback()])
        yh = b.predict(_encode(ev, cols, categories), num_iteration=n_round)
        out.append(pd.DataFrame({"station_key": ev.station_key.to_numpy(), "time_kst": ev.time_kst.to_numpy(),
                                 "h": h, "y_hat": np.clip(yh, 0, None)}))
        del b, t, yh
        gc.collect()
    return pd.concat(out, ignore_index=True), used
