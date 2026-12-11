"""Stage 5-1 diagnostic: do the largest 2024 errors coincide with China inputs outside the 2021-23 training range?

China input = hourly mean PM2.5 of the input stations of each C.CN_REGIONS region, at lags C.CN_LAGS before the
forecast origin (the same quantity the models see). A row is 'CN out of range' if any region-lag value exceeds the
region's 2021-23 maximum. Diagnostic only: official metrics are unchanged.
Run: TSA_WORK=work/asos_final_v3 python -X utf8 scripts/analysis_extreme_cn.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_common12 import OUT, frame, index  # noqa: E402
from final import config as C  # noqa: E402
from final import features as F  # noqa: E402
from final.evaluate import truth  # noqa: E402

CHOSEN = {"B_lgbm": "wind_k64", "C_gcngru": "wind_k32", "D": "nearest_k64"}


def cn_series():
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    m = F.master().set_index("station_key")
    cn = m[m.country.eq("CN")]
    if "is_input" in cn:
        cn = cn[cn.is_input]
    hours = C.HOURS[:len(pm)]
    out = {}
    for r in C.CN_REGIONS:
        ri = [col[s] for s in cn.index[cn.region_group.eq(r)] if s in col]
        out[r] = pd.Series(np.nanmean(pm[:, ri], 1), index=hours)
    return pd.DataFrame(out)


def main():
    cn = cn_series()
    train = cn[(cn.index.tz_convert(C.TZ).year >= 2021) & (cn.index.tz_convert(C.TZ).year <= 2023)]
    cap = train.max()
    print("2021-23 max of regional mean:", cap.round(0).to_dict())
    idx = index()
    rows, tops = [], []
    for m, s in CHOSEN.items():
        d = frame(idx, m, s, "final")
        d["y"] = truth(d)
        d = d[np.isfinite(d.y) & np.isfinite(d.y_hat)].copy()
        origin = pd.DatetimeIndex(d.time_kst).tz_convert("UTC")
        over = np.zeros(len(d), bool)
        for lag in C.CN_LAGS:
            v = cn.reindex(origin - pd.Timedelta(hours=lag)).to_numpy()
            over |= (v > cap.to_numpy()[None]).any(1)
        d["cn_over"] = over
        d["err"] = d.y_hat - d.y
        top = d.loc[d.err.abs().nlargest(100).index]
        rows.append(dict(model=m, setting=s, rows=len(d), share_rows_cn_over=over.mean(),
                         share_top100_cn_over=top.cn_over.mean(), max_overpred=d.err.max(),
                         mae_cn_over=d.err[over].abs().mean(), mae_other=d.err[~over].abs().mean(),
                         max_yhat_cn_over=d.y_hat[over].max(), max_yhat_other=d.y_hat[~over].max()))
        tops.append(top.nlargest(5, "err")[["station_key", "time_kst", "h", "y", "y_hat", "cn_over"]].assign(model=m))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "analysis_extreme_cn.csv", index=False)
    print(r.round(3).to_string(index=False))
    print(pd.concat(tops).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
