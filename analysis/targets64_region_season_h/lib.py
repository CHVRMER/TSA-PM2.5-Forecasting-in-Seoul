"""Post-hoc 64-target analysis of B LightGBM Wind-K64 (seed 11) vs the main A baselines.

No training. Reads saved predictions, the PM panel of the prepared inputs, and the v3 roster.
Main reference: h0 A_idw/full (Local-Full 50 km IDW), h3/6/12 A_persist/full (spatial persistence).
Seasons are assigned by the KST month of the target time tau = origin + h.
"""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

H = (0, 3, 6, 12)
TWO = {11: "cold", 12: "cold", 1: "cold", 2: "cold", 3: "cold"}            # others: warm
FOUR = {3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer",
        9: "autumn", 10: "autumn", 11: "autumn", 12: "winter", 1: "winter", 2: "winter"}
SEASON_ORDER = {"two": ["cold", "warm"], "four": ["spring", "summer", "autumn", "winter"]}
REF = {0: ("A_idw", "full", "Local-Full(50km) IDW"),
       3: ("A_persist", "full", "Local-Full(50km) spatial persistence"),
       6: ("A_persist", "full", "Local-Full(50km) spatial persistence"),
       12: ("A_persist", "full", "Local-Full(50km) spatial persistence")}
HIGH = 36.0
N_BOOT, SEED, BLOCK_DAYS = 1000, 11, 7
MIN_BLOCKS, MIN_VALID_BOOT = 5, 900


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def season2(month):
    return np.where(np.isin(month, list(TWO)), "cold", "warm")


def season4(month):
    return pd.Series(month).map(FOUR).to_numpy()


def week_block(times):
    """Fixed 7-day KST calendar blocks anchored at 1970-01-01 KST, independent of storage units."""
    t = pd.DatetimeIndex(times)
    if t.tz is None:
        raise ValueError("timezone-aware times required")
    d = t.tz_convert("Asia/Seoul").normalize().tz_localize(None).to_numpy(dtype="datetime64[D]").astype(np.int64)
    return d // BLOCK_DAYS


def expected_grid(origins, year, stations):
    """All (station, origin, h) whose origin and target tau are both in `year`, independent of saved rows."""
    o = pd.DatetimeIndex(origins)
    o = o[o.year == year]
    rows = []
    for h in H:
        tau = o + pd.Timedelta(hours=h)
        keep = tau.year == year
        rows.append(pd.DataFrame({"time_kst": o[keep], "h": h, "tau_kst": tau[keep]}))
    g = pd.concat(rows, ignore_index=True)
    out = g.merge(pd.DataFrame({"station_key": sorted(stations)}), how="cross")
    return out[["station_key", "time_kst", "h", "tau_kst"]]


def own_stats(df, keys, yhat):
    """own_valid metrics of one method on rows where truth and that prediction are finite."""
    ok = np.isfinite(df["y"]) & np.isfinite(df[yhat])
    d = df.loc[ok, keys].copy()
    e = (df.loc[ok, yhat] - df.loc[ok, "y"]).to_numpy()
    d["ae"], d["se"], d["e"] = np.abs(e), e ** 2, e
    g = d.groupby(keys, observed=True, dropna=False)
    out = g.agg(n_valid=("e", "size"), mae=("ae", "mean"), mse=("se", "mean"), mbe=("e", "mean"))
    out["rmse"] = np.sqrt(out.pop("mse"))
    return out


def cell_table(df, keys):
    """Per cell: sample flow, own_valid B/reference metrics, paired metrics and concentration profile."""
    g = df.groupby(keys, observed=True, dropna=False)
    base = g.agg(n_expected=("h", "size"), n_truth=("y", lambda s: int(np.isfinite(s).sum())))
    tv = df[np.isfinite(df["y"])]
    prof = tv.groupby(keys, observed=True, dropna=False).agg(
        y_mean=("y", "mean"), y_std=("y", "std"), high_frac=("y", lambda s: float((s >= HIGH).mean())))
    b = own_stats(df, keys, "yhat_B").add_prefix("B_").rename(columns={"B_n_valid": "n_model_valid"})
    r = own_stats(df, keys, "yhat_ref").add_prefix("ref_").rename(columns={"ref_n_valid": "n_reference_valid"})
    cm = df[df["common"]]
    pc = cm.assign(aB=(cm.yhat_B - cm.y).abs(), aR=(cm.yhat_ref - cm.y).abs(),
                   eB=cm.yhat_B - cm.y, eR=cm.yhat_ref - cm.y, date=cm.tau_kst.dt.date)
    pg = pc.groupby(keys, observed=True, dropna=False)
    paired = pg.agg(n_common=("aB", "size"), mae_B_paired=("aB", "mean"), mae_ref_paired=("aR", "mean"),
                    mbe_B_paired=("eB", "mean"), mbe_ref_paired=("eR", "mean"),
                    n_dates=("date", "nunique"), n_blocks=("block", "nunique"),
                    neighbors_mean=("n_selected", "mean"))
    out = base.join([prof, b, r, paired], how="left")
    for c in ("n_truth", "n_model_valid", "n_reference_valid", "n_common", "n_dates", "n_blocks"):
        out[c] = out[c].fillna(0).astype(int)
    out["truth_availability"] = _div(out.n_truth, out.n_expected)
    out["model_output_rate"] = _div(out.n_model_valid, out.n_truth)
    out["reference_output_rate"] = _div(out.n_reference_valid, out.n_truth)
    out["common_rate"] = _div(out.n_common, out.n_expected)
    out["mae_reduction"] = out.mae_ref_paired - out.mae_B_paired
    out["skill_pct"] = 100 * (1 - _div(out.mae_B_paired, out.mae_ref_paired))
    out["status"] = np.select([out.n_expected.eq(0), out.n_truth.eq(0), out.n_common.eq(0),
                               out.mae_ref_paired.eq(0)],
                              ["no_expected_cases", "no_truth", "no_common_cases", "reference_mae_zero"], "ok")
    return out.reset_index()


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def block_sums(cm, keys):
    """Per (cell keys, station, block): sum|e_B|, sum|e_ref|, count on paired rows."""
    d = cm.assign(aB=(cm.yhat_B - cm.y).abs(), aR=(cm.yhat_ref - cm.y).abs())
    return d.groupby(list(keys) + ["station_key", "block"], observed=True).agg(
        sB=("aB", "sum"), sR=("aR", "sum"), n=("aB", "size")).reset_index()


def boot_ratio(bs, rng_seed=SEED, n_boot=N_BOOT):
    """Date-block bootstrap of the station-equal paired MAE ratio for one cell/group.

    bs: rows (station_key, block, sB, sR, n) for the member stations of one cell.
    Every replicate draws the cell's actual blocks with replacement; the same draw applies to all
    member stations and to both methods. A replicate where any member station gets zero cases is invalid
    (the station is never dropped). Returns lo, hi, n_blocks, n_valid, status.
    """
    blocks = np.sort(bs.block.unique())
    st = np.sort(bs.station_key.unique())
    nb = len(blocks)
    if nb < MIN_BLOCKS:
        return np.nan, np.nan, nb, 0, "too_few_blocks"
    bi = {b: i for i, b in enumerate(blocks)}
    si = {s: i for i, s in enumerate(st)}
    SB = np.zeros((len(st), nb)); SR = np.zeros_like(SB); N = np.zeros_like(SB)
    r, c = bs.station_key.map(si).to_numpy(), bs.block.map(bi).to_numpy()
    np.add.at(SB, (r, c), bs.sB.to_numpy()); np.add.at(SR, (r, c), bs.sR.to_numpy()); np.add.at(N, (r, c), bs.n.to_numpy())
    rng = np.random.default_rng(rng_seed)
    W = np.zeros((n_boot, nb))
    draws = rng.integers(0, nb, size=(n_boot, nb))
    for k in range(n_boot):
        W[k] = np.bincount(draws[k], minlength=nb)
    nW = W @ N.T
    with np.errstate(divide="ignore", invalid="ignore"):
        mB = (W @ SB.T) / nW
        mR = (W @ SR.T) / nW
    ok = (nW > 0).all(axis=1)
    ratio = mB[ok].mean(axis=1) / mR[ok].mean(axis=1)
    ratio = ratio[np.isfinite(ratio)]
    if len(ratio) < MIN_VALID_BOOT:
        return np.nan, np.nan, nb, len(ratio), "too_few_valid_replicates"
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    return lo, hi, nb, len(ratio), "ok"


def group_summary(station_cells, members, cell_keys):
    """Station-equal summary over member stations of station-level cells (point estimates only)."""
    s = station_cells[station_cells.station_key.isin(members)]
    g = s.groupby(cell_keys, observed=True)
    out = g.agg(n_sites_expected=("station_key", "size"),
                n_sites_with_common=("n_common", lambda x: int((x > 0).sum())),
                n_expected=("n_expected", "sum"), n_truth=("n_truth", "sum"),
                n_model_valid=("n_model_valid", "sum"), n_reference_valid=("n_reference_valid", "sum"),
                n_common=("n_common", "sum"),
                B_mae=("B_mae", "mean"), B_rmse_macro=("B_rmse", "mean"), B_mbe=("B_mbe", "mean"),
                ref_mae=("ref_mae", "mean"), ref_rmse_macro=("ref_rmse", "mean"), ref_mbe=("ref_mbe", "mean"),
                mae_B_paired=("mae_B_paired", "mean"), mae_ref_paired=("mae_ref_paired", "mean"),
                y_mean_station_equal=("y_mean", "mean"), high_frac_station_equal=("high_frac", "mean"))
    miss = s[s.n_common.eq(0)].groupby(cell_keys, observed=True).station_key.agg(lambda x: ";".join(sorted(x)))
    out["missing_sites"] = miss
    out["mae_reduction"] = out.mae_ref_paired - out.mae_B_paired
    out["skill_pct"] = 100 * (1 - _div(out.mae_B_paired, out.mae_ref_paired))
    out["truth_availability"] = _div(out.n_truth, out.n_expected)
    out["common_rate"] = _div(out.n_common, out.n_expected)
    return out.reset_index()


def ci_to_skill(lo, hi):
    """MAE ratio CI [lo, hi] -> improvement CI [100(1-hi), 100(1-lo)]."""
    return 100 * (1 - hi), 100 * (1 - lo)
