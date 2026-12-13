"""Common scoring and paired, station-equal comparisons.

Primary MAE: mean of individual stations' MAEs, not the mean of all rows.
Paired uncertainty (default, stations=True): each replicate resamples the evaluated
stations with replacement AND the same fixed seven-KST-day blocks for every drawn station,
then recomputes station MAEs and averages them with equal weight. The interval therefore
covers both "which dates" and "which unmonitored sites"; stations=False keeps dates only. Comparisons
with too few blocks, a perfect reference, or too few valid resamples are inconclusive.
Pass a single seed/configuration or an explicitly computed seed ensemble to compare();
duplicate (station, origin, horizon) rows are rejected rather than Cartesian-joined.

Usage: python -m final.evaluate FILE [FILE ...] [--by season wind_sector density_tier]
"""
import argparse

import numpy as np
import pandas as pd

from final import config as C
from final import features as F

PAIR_KEYS = ["station_key", "time_kst", "h"]


def _times(values):
    """Require an explicit time zone, never reinterpret UTC or double-add nine hours."""
    dates = pd.DatetimeIndex(values)
    if dates.hasnans or dates.tz is None:
        raise ValueError("time_kst must contain non-missing, timezone-aware timestamps")
    return dates.tz_convert(C.TZ)


def calendar_blocks(times, days=7):
    """Fixed KST calendar-day block IDs, independent of pandas storage units.

    The common anchor is 1970-01-01 KST. Dividing .asi8 by nanoseconds is unsafe:
    pandas can store DatetimeIndex in seconds or microseconds instead of nanoseconds.
    """
    if not isinstance(days, (int, np.integer)) or days < 1:
        raise ValueError("days must be a positive integer")
    dates = _times(times).normalize().tz_localize(None)
    return dates.to_numpy(dtype="datetime64[D]").astype(np.int64) // days


def truth(pred):
    """Join labels safely; cross-year or out-of-panel targets return NaN.

    In particular, 2024 origin labels never access 2025 observations. Unknown
    station IDs and invalid horizons fail clearly. Unknown origins cannot silently
    index the last panel row via -1.
    """
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    dates = _times(pred.time_kst)
    origin = C.HOURS.get_indexer(dates)
    h = pd.to_numeric(pred.h, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(h).all() or (h < 0).any() or (h != np.floor(h)).any():
        raise ValueError("h must be a finite, nonnegative integer number of hours")
    ci = pred.station_key.map(col)
    if ci.isna().any():
        raise ValueError(f"unknown station keys: {sorted(set(pred.station_key[ci.isna()]))}")
    target = origin + h.astype(np.int64)
    valid = (origin >= 0) & (target >= 0) & (target < min(len(C.HOURS), len(pm)))
    rows = np.flatnonzero(valid)
    if len(rows):
        valid[rows] &= C.HOURS[target[rows]].year.to_numpy() == dates.year.to_numpy()[rows]
    result = np.full(len(pred), np.nan)
    rows = np.flatnonzero(valid)
    result[rows] = pm[target[rows], ci.to_numpy(dtype=np.int64)[rows]]
    return result


def station_equal_mean(values, station_keys):
    """Mean of per-station finite means, useful for both MAE and MBE."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(station_keys)
    ok = np.isfinite(v)
    if not ok.any():
        return np.nan
    return float(pd.DataFrame({"station": s[ok], "value": v[ok]}).groupby("station", observed=True).value.mean().mean())


def _validate_unique(pred, label):
    missing = [k for k in PAIR_KEYS + ["y_hat"] if k not in pred]
    if missing:
        raise ValueError(f"{label}: required columns missing: {missing}")
    p = pred.copy()
    p["time_kst"] = _times(p.time_kst)
    if p[PAIR_KEYS].isna().any().any():
        raise ValueError(f"{label}: pairing keys must not be missing")
    if p.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{label}: duplicate station/time/h rows; choose one seed/configuration or explicitly average seeds first")
    return p


def paired_frame(a, b):
    """Join one prediction per key, retaining A's condition metadata and finite pairs.

    Returns y_hat_a, y_hat_b, y, ea, eb, blk. Attributes record requested/common
    row counts before discarding missing truth or failed predictions.
    """
    aa, bb = _validate_unique(a, "a"), _validate_unique(b, "b")
    j = aa.rename(columns={"y_hat": "y_hat_a"}).merge(
        bb[PAIR_KEYS + ["y_hat"]].rename(columns={"y_hat": "y_hat_b"}),
        on=PAIR_KEYS, how="inner", validate="one_to_one")
    attrs = {"n_requested_a": len(aa), "n_requested_b": len(bb), "n_common_keys": len(j)}
    j["y"] = truth(j)
    ok = np.isfinite(j[["y", "y_hat_a", "y_hat_b"]].to_numpy(dtype=float)).all(1)
    j = j.loc[ok].reset_index(drop=True)
    j["ea"] = (j.y_hat_a - j.y).abs()
    j["eb"] = (j.y_hat_b - j.y).abs()
    j["blk"] = calendar_blocks(j.time_kst) if len(j) else np.array([], dtype=np.int64)
    j.attrs.update(attrs)
    return j


def bootstrap_ratio(frame, error_a="ea", error_b="eb", n_boot=1000, seed=C.SEED,
                    min_blocks=5, tolerance=None, stations=True):
    """Station-equal MAE(a)/MAE(b), paired across common seven-day blocks.

    Blocks are drawn once per replicate and reused for ALL stations. Each replicate
    retains the same station population; if a sparse station has no sampled rows
    that replicate is discarded. A CI needs at least 90% valid replicates and at
    least 20 replicates. kept_within_tol=None means no decision was possible.
    stations=True also redraws the station cohort (two-way bootstrap), so the CI
    reflects generalisation to other sites; stations=False conditions on this cohort.
    """
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least two")
    d = frame.copy()
    ok = np.isfinite(d[[error_a, error_b]].to_numpy(dtype=float)).all(1)
    d = d.loc[ok].reset_index(drop=True)
    if (d[[error_a, error_b]] < 0).any().any():
        raise ValueError("MAE errors must be nonnegative")
    if "blk" not in d:
        d["blk"] = calendar_blocks(d.time_kst) if len(d) else np.array([], dtype=np.int64)
    ma = station_equal_mean(d[error_a], d.station_key)
    mb = station_equal_mean(d[error_b], d.station_key)
    ratio = ma / mb if mb > 0 else (np.inf if ma > 0 else np.nan)
    result = dict(mae_a=ma, mae_b=mb, mae_ratio=ratio, ci_lo=np.nan, ci_hi=np.nan,
                  n=len(d), n_stations=d.station_key.nunique(), n_blocks=d.blk.nunique(),
                  n_boot_valid=0, kept_within_tol=None, status="insufficient_blocks",
                  ci_scope="stations+dates" if stations else "dates")
    if result["n_blocks"] < min_blocks:
        return result
    if not np.isfinite(ratio):
        result["status"] = "undefined_reference_ratio"
        return result
    sites = pd.Index(sorted(d.station_key.unique()))
    blocks = pd.Index(sorted(d.blk.unique()))
    agg = d.groupby(["blk", "station_key"], observed=True).agg(
        sa=(error_a, "sum"), sb=(error_b, "sum"), n=(error_a, "size"))
    index = pd.MultiIndex.from_product([blocks, sites], names=["blk", "station_key"])
    agg = agg.reindex(index, fill_value=0)
    sa = agg.sa.to_numpy().reshape(len(blocks), len(sites))
    sb = agg.sb.to_numpy().reshape(len(blocks), len(sites))
    count = agg.n.to_numpy().reshape(len(blocks), len(sites))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        weights = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
        sw = (np.bincount(rng.integers(0, len(sites), len(sites)), minlength=len(sites))
              if stations else np.ones(len(sites), dtype=np.int64))
        ns = weights @ count
        if (ns[sw > 0] == 0).any():
            continue
        use = sw > 0
        a = np.average((weights @ sa)[use] / ns[use], weights=sw[use])
        b = np.average((weights @ sb)[use] / ns[use], weights=sw[use])
        if b > 0 and np.isfinite(a / b):
            boot.append(a / b)
    result["n_boot_valid"] = len(boot)
    if len(boot) < max(20, int(np.ceil(0.9 * n_boot))):
        result["status"] = "insufficient_resamples"
        return result
    lo, hi = np.percentile(boot, [2.5, 97.5])
    result.update(ci_lo=float(lo), ci_hi=float(hi), status="ok")
    if tolerance is not None:
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        result["kept_within_tol"] = bool(hi <= 1 + tolerance)
    return result


def score(pred, by=()):
    """Scores by configuration and seed, without silently pooling experiments.

    MAE, RMSE and MBE have explicit station-equal versions. rmse/mbe/r2 retain
    historical pooled definitions, so existing consumers keep their semantics.
    Map-facing metrics: grade_acc_station_equal (AirKorea 4-grade agreement, C.GRADE_BREAKS),
    nmae_station_equal (station MAE / station mean concentration, then equal-weighted),
    and pooled csi/far/pod for y >= C.BAD_PM25 (rare events: counts pooled over stations).
    """
    p = pred.assign(y=truth(pred))
    ok = np.isfinite(p[["y", "y_hat"]].to_numpy(dtype=float)).all(1)
    grouping = ["model", "setting", "scheme", "phase", "scenario", "network", "foreign", "seed", "h", *by]
    keys = list(dict.fromkeys(k for k in grouping if k in p))
    if not keys:
        raise ValueError("at least horizon h is required")
    if p.duplicated(list(dict.fromkeys(keys + PAIR_KEYS))).any():
        raise ValueError("duplicate predictions within one experiment; do not score repeated input files")
    requested = p.groupby(keys, dropna=False, observed=True).size().rename("n_requested")
    p = p.loc[ok].copy()
    if p.empty:
        out = requested.to_frame().reset_index()
        out["n"], out["coverage"] = 0, 0.0
        out["n_stations"] = 0
        for metric in ("rmse", "mbe", "r2", "mae_station_equal", "rmse_station_equal", "mbe_station_equal",
                       "nmae_station_equal", "grade_acc_station_equal", "csi_bad", "far_bad", "pod_bad"):
            out[metric] = np.nan
        return out
    p["e"] = p.y_hat - p.y
    p["ae"], p["se"] = p.e.abs(), p.e ** 2
    p["grade_hit"] = np.digitize(p.y_hat, C.GRADE_BREAKS) == np.digitize(p.y, C.GRADE_BREAKS)
    obs, fc = p.y >= C.BAD_PM25, p.y_hat >= C.BAD_PM25
    p["hit"], p["miss"], p["false_alarm"] = obs & fc, obs & ~fc, ~obs & fc
    st = p.groupby(keys + ["station_key"], dropna=False, observed=True).agg(
        mae=("ae", "mean"), mse=("se", "mean"), mbe=("e", "mean"), ymean=("y", "mean"), grade_acc=("grade_hit", "mean"))
    st["nmae"] = st.mae / st.ymean.where(st.ymean > 0)
    st["rmse"] = np.sqrt(st.mse)
    p["dev2"] = (p.y - p.groupby(keys, dropna=False, observed=True).y.transform("mean")) ** 2
    out = p.groupby(keys, dropna=False, observed=True).agg(
        se=("se", "sum"), mbe=("e", "mean"), dev2=("dev2", "sum"), n=("e", "size"),
        hit=("hit", "sum"), miss=("miss", "sum"), false_alarm=("false_alarm", "sum"))
    out["rmse"] = np.sqrt(out.se / out.n)
    out["r2"] = 1 - out.se / out.dev2.where(out.dev2 > 0)
    tp, fn, fp = out.hit, out.miss, out.false_alarm
    out["csi_bad"] = tp / (tp + fn + fp).where(tp + fn + fp > 0)
    out["far_bad"] = fp / (tp + fp).where(tp + fp > 0)
    out["pod_bad"] = tp / (tp + fn).where(tp + fn > 0)
    out["n_bad_obs"] = tp + fn
    for name in ("mae", "rmse", "mbe", "nmae", "grade_acc"):
        out[f"{name}_station_equal"] = st.groupby(level=list(range(len(keys))), dropna=False, observed=True)[name].mean()
    out["n_stations"] = st.groupby(level=list(range(len(keys))), dropna=False, observed=True).size()
    out = out.drop(columns=["se", "dev2", "hit", "miss", "false_alarm"]).join(requested, how="outer")
    out["n"] = out.n.fillna(0).astype(int)
    out["n_stations"] = out.n_stations.fillna(0).astype(int)
    out["coverage"] = out.n / out.n_requested
    return out.reset_index()


def compare(a, b, n_boot=1000, seed=C.SEED):
    """Station-equal MAE(a)/MAE(b), common valid rows only, per horizon.

    Output also reports each method's attempted prediction count and common valid
    coverage. Retained-accuracy decisions apply to those common rows only.
    """
    j = paired_frame(a, b)
    out = []
    horizons = sorted(set(a.h).union(set(b.h)))
    for h in horizons:
        d = j[j.h.eq(h)]
        row = bootstrap_ratio(d, n_boot=n_boot, seed=seed, tolerance=C.KEEP_TOL)
        na, nb = int(a.h.eq(h).sum()), int(b.h.eq(h).sum())
        row.update(h=h, n_requested_a=na, n_requested_b=nb,
                   coverage_a=len(d) / na if na else np.nan,
                   coverage_b=len(d) / nb if nb else np.nan)
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--by", nargs="*", default=[])
    a = ap.parse_args()
    pred = pd.concat([pd.read_parquet(f) for f in a.files], ignore_index=True)
    print(score(pred, a.by).round(3).to_string(index=False))
