"""Common scorer: every model writes predictions [station_key, time_kst, h, y_hat, model, setting, scheme, phase,
scenario, seed]; this module joins the truth and reports the same metrics for all of them.

  station-equal MAE (MAE per station, then mean), RMSE, MBE, R2, per horizon and per breakdown column
  paired comparison: 7-day block bootstrap 95 % CI of the MAE ratio (setting / reference) on common rows;
  "kept" if the upper CI bound <= 1 + KEEP_TOL
Usage: python -m final.evaluate FILE [FILE ...] [--by season wind_sector density_tier]
"""
import argparse

import numpy as np
import pandas as pd

from final import config as C
from final import features as F


def truth(pred):
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    hi = C.HOURS.get_indexer(pd.DatetimeIndex(pred.time_kst)) + pred.h.to_numpy()
    return pm[hi, pred.station_key.map(col).to_numpy()].astype(float)


def score(pred, by=()):
    p = pred.assign(y=truth(pred)).dropna(subset=["y", "y_hat"])
    p["e"] = p.y_hat - p.y
    keys = ["model", "setting", "h", *by]
    keys = [k for k in keys if k in p]
    p["ae"], p["se"] = p.e.abs(), p.e ** 2
    st = p.groupby(keys + ["station_key"]).ae.mean().rename("mae").reset_index()
    p["dev2"] = (p.y - p.groupby(keys).y.transform("mean")) ** 2
    out = p.groupby(keys).agg(se=("se", "sum"), mbe=("e", "mean"), dev2=("dev2", "sum"), n=("e", "size"))
    out["rmse"] = np.sqrt(out.se / out.n)
    out["r2"] = 1 - out.se / out.dev2
    out["mae_station_equal"] = st.groupby(keys).mae.mean()
    out["n_stations"] = st.groupby(keys).station_key.nunique()
    return out.drop(columns=["se", "dev2"]).reset_index()


def compare(a, b, n_boot=1000, seed=C.SEED):
    """MAE(a)/MAE(b) on common (station, time, h) rows with a 7-day block bootstrap; per horizon."""
    k = ["station_key", "time_kst", "h"]
    j = a.merge(b, on=k, suffixes=("_a", "_b"))
    j["y"] = truth(j)
    j = j.dropna(subset=["y", "y_hat_a", "y_hat_b"])
    j["ea"], j["eb"] = (j.y_hat_a - j.y).abs(), (j.y_hat_b - j.y).abs()
    j["blk"] = (pd.DatetimeIndex(j.time_kst).tz_convert("UTC").view("int64") // (7 * 86400 * 10 ** 9))
    rng = np.random.default_rng(seed)
    out = []
    for h, d in j.groupby("h"):
        s = d.groupby("blk")[["ea", "eb"]].sum()
        ratio = s.ea.sum() / s.eb.sum()
        bs = [(lambda r: r.ea.sum() / r.eb.sum())(s.iloc[rng.integers(0, len(s), len(s))]) for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append({"h": h, "mae_ratio": ratio, "ci_lo": lo, "ci_hi": hi, "kept_within_tol": hi <= 1 + C.KEEP_TOL,
                    "n": len(d)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--by", nargs="*", default=[])
    a = ap.parse_args()
    pred = pd.concat([pd.read_parquet(f) for f in a.files], ignore_index=True)
    print(score(pred, a.by).round(3).to_string(index=False))
