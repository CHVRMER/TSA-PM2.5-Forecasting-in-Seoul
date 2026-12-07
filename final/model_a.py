"""Model A: traditional baselines that never use the target's own history.

  idw        h=0: IDW of the selected neighbours (idw_k_l0) or of the whole 50 km pool (setting 'full')
  persist    h>0: spatial persistence - the IDW estimate at t carried to t+h
  kriging    h=0: ordinary kriging on the selected neighbours, correlogram rho(d) = (1-n) exp(-d/r) per season,
             fitted on 2021-22 hourly series of training stations (scale-free, so only n and r matter)
  sarima     h>0: per-neighbour SARIMA(1,0,1)(1,0,1,24) on log1p PM2.5, fitted once on 2022, filtered with fixed
             parameters, h-step forecast from the filtered state at t, combined with the selection's IDW weights.
             (Exogenous weather is left out: future weather would have to be assumed anyway.)
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from final import config as C
from final import features as F
from final.runtime import DiskSpaceCallback, atomic_numpy, ensure_disk_space


def idw_persist(ev, setting_full=False):
    check = DiskSpaceCallback()
    check(None)
    base = ev["idw_all_l0" if setting_full else "idw_k_l0"].to_numpy()
    out = []
    for h in C.HORIZONS:
        check(None)
        out.append(pd.DataFrame({"station_key": ev.station_key.to_numpy(), "time_kst": ev.time_kst.to_numpy(),
                                 "h": h, "y_hat": base, "model": "A_idw" if h == 0 else "A_persist"}))
    check(None)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------ kriging
def fit_correlogram(stations, season, phase="val"):
    check = DiskSpaceCallback()
    check(None)
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    hrs = (C.HOURS.year <= (2023 if phase == "final" else 2022)) & (C.HOURS.year >= 2021) & (C.season_of(C.HOURS.month) == season)
    p = F.pairs()
    p = p[p.target.isin(stations) & p.neighbor.isin(stations)]
    p = p.sample(min(4000, len(p)), random_state=C.SEED)
    X = pm[hrs]
    r = []
    for i, (a, b) in enumerate(zip(p.target, p.neighbor)):
        if i % 128 == 0:
            check(None)
        r.append(pd.Series(X[:, col[a]]).corr(pd.Series(X[:, col[b]])))
    ok = np.isfinite(r)

    def correlogram(d, n, r_):
        check(None)
        return (1 - n) * np.exp(-d / r_)

    (n, rng), _ = curve_fit(correlogram, p.dist_km.to_numpy()[ok], np.array(r)[ok],
                            p0=(0.1, 50.0), bounds=([0, 1], [0.99, 2000]))
    check(None)
    return n, rng


def kriging(ev, sel, correl):
    """sel: dict target -> selection matrix [all origins x K] of panel columns aligned with F.C.origins()."""
    check = DiskSpaceCallback()
    check(None)
    keys, pm = F.panel()
    xy = F.master().set_index("station_key").loc[keys, ["lon", "lat"]].to_numpy()
    o = C.origins()
    out = []
    for tkey, e in ev.groupby("station_key"):
        check(None)
        rows = o.get_indexer(pd.DatetimeIndex(e.time_kst))
        S = sel[tkey][rows]                                            # [n x K]
        has = S >= 0
        Sc = np.where(has, S, 0)
        oi = C.HOURS.get_indexer(pd.DatetimeIndex(e.time_kst))
        v = pm[oi[:, None], Sc].astype(float)
        has &= np.isfinite(v)
        t_xy = F.master().set_index("station_key").loc[tkey, ["lon", "lat"]].to_numpy(float)
        dn = C.haversine(xy[Sc][..., 0][:, :, None], xy[Sc][..., 1][:, :, None], xy[Sc][..., 0][:, None], xy[Sc][..., 1][:, None])
        d0 = C.haversine(t_xy[0], t_xy[1], xy[Sc][..., 0], xy[Sc][..., 1])
        seas = C.season_of(pd.DatetimeIndex(e.time_kst).month)
        n_, r_ = np.array([correl[s][0] for s in seas]), np.array([correl[s][1] for s in seas])
        Cm = (1 - n_)[:, None, None] * np.exp(-dn / r_[:, None, None]) + n_[:, None, None] * np.eye(S.shape[1])
        c0 = (1 - n_)[:, None] * np.exp(-d0 / r_[:, None])
        big = 1e6
        Cm = np.where(has[:, :, None] & has[:, None, :], Cm, 0.0) + np.eye(S.shape[1]) * np.where(has, 0.0, big)[:, :, None]
        c0 = np.where(has, c0, 0.0)
        k = S.shape[1]
        A = np.zeros((len(e), k + 1, k + 1))
        A[:, :k, :k], A[:, :k, k], A[:, k, :k] = Cm, 1.0, has.astype(float)
        A[:, k, k] = np.where(has.any(1), 0.0, 1.0)
        b = np.concatenate([c0, np.ones((len(e), 1))], 1)
        lam = np.linalg.solve(A, b[..., None])[..., 0][:, :k]
        check(None)
        est = np.where(has.any(1), (lam * np.nan_to_num(v)).sum(1), np.nan)
        out.append(pd.DataFrame({"station_key": tkey, "time_kst": e.time_kst.to_numpy(), "h": 0, "y_hat": np.clip(est, 0, None),
                                 "model": "A_kriging"}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------ SARIMA + IDW
def sarima_forecasts(stations, cache=None, phase="val"):
    """Per station: [origins x len(HORIZONS)] forecasts (h = 0 entry is the filtered level)."""
    import statsmodels.api as sm
    check = DiskSpaceCallback()
    check(None)
    cache = cache or C.work(f"sarima_{phase}_{F.inputs_fingerprint()}")
    ensure_disk_space(cache)
    cache.mkdir(exist_ok=True, parents=True)
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    oi = C.HOURS.get_indexer(C.origins())
    fit_rows = np.isin(C.HOURS.year, (2021, 2022, 2023) if phase == "final" else (2021, 2022))
    out = {}
    for s in stations:
        check(None)
        ensure_disk_space(cache)
        path = cache / f"{s.replace(':', '_')}.npy"
        if path.exists():
            try:
                saved = np.load(path, allow_pickle=False)
                if (isinstance(saved, np.ndarray) and saved.shape == (len(oi), len(C.HORIZONS))
                        and saved.dtype.kind in "fiu"):
                    out[s] = saved
                    continue
                if hasattr(saved, "close"):
                    saved.close()  # An unexpected NPZ file must not hold the replacement open on Windows.
            except (OSError, ValueError, EOFError):
                pass  # Interrupted/invalid derived forecasts are safely regenerated.
        y = np.log1p(pm[:, col[s]].astype(float))
        mod = sm.tsa.SARIMAX(y[fit_rows], order=(1, 0, 1), seasonal_order=(1, 0, 1, 24), trend="c")
        # statsmodels forwards this observational callback to its default L-BFGS
        # optimizer; it checks space without changing parameters or random state.
        res = mod.fit(disp=False, maxiter=50, callback=check)
        check(None)
        full = res.apply(y)
        check(None)
        fr = full.filter_results
        a = fr.filtered_state[:, oi]                                   # [states x origins]
        T, Z = fr.transition[..., 0], fr.design[0, :, 0]
        c = fr.state_intercept[:, 0]
        f = np.zeros((len(oi), len(C.HORIZONS)))
        for j, h in enumerate(C.HORIZONS):
            check(None)
            ah = a.copy()
            for _ in range(h):
                check(None)
                ah = T @ ah + c[:, None]
            f[:, j] = np.expm1(Z @ ah + fr.obs_intercept[0, 0])
        atomic_numpy(path, f)
        out[s] = f
    check(None)
    return out


def sarima_idw(ev, sel, fc):
    check = DiskSpaceCallback()
    check(None)
    keys, _ = F.panel()
    o = C.origins()
    xy = F.master().set_index("station_key").loc[keys, ["lon", "lat"]].to_numpy(float)
    allf = np.full((len(keys) + 1, len(o), len(C.HORIZONS)), np.nan)        # last row = empty slot
    for s, f in fc.items():
        check(None)
        allf[keys.index(s)] = f
    out = []
    for tkey, e in ev.groupby("station_key"):
        check(None)
        rows = o.get_indexer(pd.DatetimeIndex(e.time_kst))
        S = sel[tkey][rows]
        has = S >= 0
        Sc = np.where(has, S, len(keys))
        t_xy = xy[keys.index(tkey)]
        D = C.haversine(t_xy[0], t_xy[1], xy[np.where(has, S, 0), 0], xy[np.where(has, S, 0), 1])
        w = np.where(has, 1 / np.maximum(D, 0.1) ** C.IDW_POWER, 0.0)
        for j, h in enumerate(C.HORIZONS):
            check(None)
            if h == 0:
                continue
            V = allf[Sc, rows[:, None], j]
            ok = np.isfinite(V)
            den = (w * ok).sum(1)
            est = np.where(den > 0, (np.nan_to_num(V) * w).sum(1) / np.where(den > 0, den, 1), np.nan)
            out.append(pd.DataFrame({"station_key": tkey, "time_kst": e.time_kst.to_numpy(), "h": h,
                                     "y_hat": np.clip(est, 0, None), "model": "A_sarima_idw"}))
    return pd.concat(out, ignore_index=True)
