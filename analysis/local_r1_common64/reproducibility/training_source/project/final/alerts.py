"""High-concentration alert evaluation: does the model catch PM2.5 episodes, not just keep the MAE low?

Events (per station row and horizon h):
  E36   y(t+h) >= 36                       'bad' or worse (AirKorea grade)
  E76   y(t+h) >= 76                       'very bad' (advisory concentration)
  ADV   y(t+h) >= 75 and y(t+h+1) >= 75    advisory rule (75 sustained 2 h), approximated at the forecast hour
  E151  y(t+h) >= 151                      warning level; reported only with >= MIN_POS positives
Score: point predictions -> y_hat; quantile files (q10..q90) -> exceedance probability P(Y >= T) from the
piecewise-linear CDF through the quantiles (linear extrapolation in the tails, clipped to [0, 1]).
Metrics: ROC-AUC, PR-AUC (average precision, the honest one for rare events), base rate; at a decision threshold
F1, precision, POD (recall), FAR (false alarm ratio), CSI; Brier for probabilities.
Thresholds: 'plain' (y_hat >= T, or P >= 0.5) and 'tuned' (max F1 on a validation file; 2023 only, never the test),
kept per (model, setting); every table is split by model (model A files hold A_idw, A_persist, A_kriging, ...).
CI: 7-day block bootstrap (episodes last days) for the per-horizon table.
Onsets (hypothesis D-2): an onset is an hour tau with y(tau) >= T and y(tau-1) < T at a station. For each onset and
horizon h the forecast issued at tau-h is a hit if its score passes the threshold; lead = largest hit h (-1 = missed).
With two files --lead-compare (needs --tune-on) reports the paired lead difference (file 1 - file 2) with a 7-day
block bootstrap CI, next to each model's tuned FAR - a longer lead only counts if FAR is not worse.

Usage: python -m final.alerts PRED_FILE [...] [--tune-on VAL_FILE ...] [--by dbin season region_group] [--boot 200]
                              [--onset-event E76] [--lead-compare] [--model NAME]
Output: results/final/alerts/alerts__<file stem>.csv, onsets__<file stem>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from final import config as C
from final import features as F
from final.evaluate import calendar_blocks, truth
from final.unmonitored import DIST_BINS

EVENTS = {"E36": 36.0, "E76": 76.0, "ADV": 75.0, "E151": 151.0}
MIN_POS = 30
QS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
QC = ["q10", "q25", "q50", "q75", "q90"]
KEYS = ["station_key", "time_kst", "h"]


# ------------------------------------------------------------------------------------------ pieces
def exceed_prob(q, T):
    """q [n x 5] quantiles (QS levels, non-decreasing), T scalar or [n] -> P(Y >= T) per row."""
    T = np.asarray(T, float)
    k = (q <= (T[:, None] if T.ndim else T)).sum(1)
    j0 = np.clip(k - 1, 0, len(QS) - 2)
    r = np.arange(len(q))
    lo, hi = q[r, j0], q[r, j0 + 1]
    F = QS[j0] + (T - lo) * (QS[j0 + 1] - QS[j0]) / np.maximum(hi - lo, 1e-6)
    return 1 - np.clip(F, 0, 1)


def event_labels(y, y1):
    """Truth at t+h and t+h+1 -> {event: float array, NaN where the truth is missing}."""
    def lab(cond, ok):
        return np.where(ok, cond, np.nan)
    ok, ok2 = np.isfinite(y), np.isfinite(y) & np.isfinite(y1)
    out = {e: lab(y >= T, ok) for e, T in EVENTS.items() if e != "ADV"}
    out["ADV"] = lab((y >= 75) & (y1 >= 75), ok2)
    return out


def metrics(yb, s, thr, prob):
    yb = yb.astype(bool)
    pos = int(yb.sum())
    out = {"n": len(yb), "n_pos": pos, "base_rate": pos / max(len(yb), 1), "threshold": thr}
    if pos < MIN_POS or pos == len(yb):
        return {**out, "status": "too_few_positives"}
    a = s >= thr
    tp, fp, fn = (a & yb).sum(), (a & ~yb).sum(), (~a & yb).sum()
    out.update(status="ok", roc_auc=roc_auc_score(yb, s), pr_auc=average_precision_score(yb, s),
               pod=tp / (tp + fn), far=fp / (tp + fp) if tp + fp else np.nan,
               precision=tp / (tp + fp) if tp + fp else np.nan, csi=tp / (tp + fp + fn), f1=2 * tp / (2 * tp + fp + fn))
    if prob:
        out["brier"] = float(np.mean((s - yb) ** 2))
    return out


def best_f1_threshold(yb, s):
    p, r, t = precision_recall_curve(yb.astype(bool), s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.nanargmax(f1)])


# ------------------------------------------------------------------------------------------ data
def load(path):
    d = pd.read_parquet(path)
    if "y_hat" in d:                                              # failed predictions carry no score
        d = d[np.isfinite(d.y_hat.to_numpy(float))].reset_index(drop=True)
    if "seed" in d and d.seed.nunique() > 1:                      # average seeds into one prediction
        keep = [c for c in d.columns if c not in ("y_hat", "seed")]
        d = d.groupby(keep, dropna=False, observed=True).y_hat.mean().reset_index()
    if "model" not in d:
        d["model"] = "B_quantile" if all(c in d for c in QC) else Path(path).stem.split("__")[0]
    if "nearest_valid_km" in d:
        d["dbin"] = pd.cut(d.nearest_valid_km, DIST_BINS, include_lowest=True).astype(str)
    d["season"] = C.season_of(pd.DatetimeIndex(d.time_kst).month)
    y, y1 = truth(d), truth(d.assign(h=d.h + 1))
    for e, v in event_labels(y, y1).items():
        d[f"lab_{e}"] = v
    return d


def scores(d, event):
    """(score array, is_probability)"""
    if all(c in d for c in QC):
        return exceed_prob(d[QC].to_numpy(float), EVENTS[event]), True
    return d.y_hat.to_numpy(float), False


def plain_threshold(event, prob):
    return 0.5 if prob else EVENTS[event]


def model_key(g):
    """(model, setting) of a frame holding one model - thresholds are tuned and applied per model and setting."""
    return g.model.iat[0], g.setting.iat[0] if "setting" in g else ""


def tune(val):
    """{(model, setting, event, h): threshold maximising F1 on the validation rows}."""
    assert set(val.phase.unique()) == {"val"}, "thresholds may only be tuned on validation (2023) predictions"
    out = {}
    for e in EVENTS:
        for (_, h), g in val.groupby(["model", "h"]):
            g = g[np.isfinite(g[f"lab_{e}"])]
            if g[f"lab_{e}"].sum() >= MIN_POS:
                out[(*model_key(g), e, h)] = best_f1_threshold(g[f"lab_{e}"].to_numpy(), scores(g, e)[0])
    return out


def block_ci(g, e, s, thr, prob, n_boot, seed=C.SEED):
    """95 % CI of roc_auc / pr_auc / f1 by resampling 7-day blocks."""
    blk = calendar_blocks(g.time_kst)
    idx = list(pd.Series(np.arange(len(g))).groupby(blk).indices.values())
    yb = g[f"lab_{e}"].to_numpy().astype(bool)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        r = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        m = metrics(yb[r], s[r], thr, prob)
        if m["status"] == "ok":
            vals.append([m["roc_auc"], m["pr_auc"], m["f1"]])
    if len(vals) < n_boot // 2:
        return {}
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    return {f"{k}_lo": a for k, a in zip(("roc_auc", "pr_auc", "f1"), lo)} | \
           {f"{k}_hi": b for k, b in zip(("roc_auc", "pr_auc", "f1"), hi)}


def evaluate(d, tuned=None, by=(), n_boot=0):
    rows = []
    ident = {c: d[c].iat[0] for c in ("setting", "scheme", "phase", "scenario") if c in d}
    for e in EVENTS:
        sub = d[np.isfinite(d[f"lab_{e}"])]
        for keys, g in sub.groupby(["model", "h", *by], observed=True):
            s, prob = scores(g, e)
            yb = g[f"lab_{e}"].to_numpy()
            h = keys[1]
            modes = {"plain": plain_threshold(e, prob)}
            if tuned and (*model_key(g), e, h) in tuned:
                modes["tuned"] = tuned[(*model_key(g), e, h)]
            for mode, thr in modes.items():
                m = metrics(yb, s, thr, prob)
                if n_boot and not by and m["status"] == "ok":
                    m |= block_ci(g, e, s, thr, prob, n_boot)
                rows.append({**ident, "event": e, "mode": mode, **dict(zip(["model", "h", *by], keys)), **m})
    return pd.DataFrame(rows)


def prev_truth(d):
    """Truth one hour before the forecast target time t+h (NaN at the panel start)."""
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    hi = C.HOURS.get_indexer(pd.DatetimeIndex(d.time_kst)) + d.h.to_numpy() - 1
    return np.where(hi >= 0, pm[np.maximum(hi, 0), d.station_key.map(col).to_numpy()], np.nan).astype(float)


def onsets(d, event="E76", tuned=None, prev=None):
    """One row per model and onset (station, tau): hit_h<h> per horizon and lead (largest hit h, -1 if none)."""
    T = 75.0 if event == "ADV" else EVENTS[event]
    prev = prev_truth(d) if prev is None else prev
    d = d.assign(tau=pd.DatetimeIndex(d.time_kst) + pd.to_timedelta(d.h, "h"))
    d = d[(d[f"lab_{event}"] == 1) & (prev < T)]
    hits = []
    for (_, h), g in d.groupby(["model", "h"]):
        s, prob = scores(g, event)
        thr = (tuned or {}).get((*model_key(g), event, h), plain_threshold(event, prob))
        hits.append(g[["model", "station_key", "tau"]].assign(**{f"hit_h{h}": s >= thr}))
    if not hits:
        return pd.DataFrame(columns=["model", "station_key", "tau", "lead"])
    out = pd.concat([x.set_index(["model", "station_key", "tau"]) for x in hits], axis=1).groupby(level=[0, 1, 2]).max()
    out = out.reset_index()
    hc = sorted(c for c in out if c.startswith("hit_h"))
    out[hc] = out[hc].fillna(False).astype(bool)
    hs = np.array([int(c[5:]) for c in hc])
    out["lead"] = np.where(out[hc].any(axis=1), (out[hc].to_numpy() * (hs + 1)).max(1) - 1, -1)
    return out


def lead_compare(a, b, n_boot=1000, seed=C.SEED):
    """Paired lead difference a - b over the onsets both cover (one model each); mean, 7-day block bootstrap CI.
    Lead alone rewards over-warning: judge it only with tuned thresholds and next to each model's FAR."""
    for x in (a, b):
        if x.model.nunique() > 1:
            raise ValueError(f"lead_compare needs one model per side, got {sorted(x.model.unique())}")
    m = a.drop(columns="model").merge(b.drop(columns="model"), on=["station_key", "tau"], suffixes=("_a", "_b"))
    diff = (m.lead_a - m.lead_b).to_numpy(float)
    if len(m) < MIN_POS:
        return {"n_onsets": len(m), "status": "too_few_onsets"}
    blk = calendar_blocks(m.tau)
    idx = list(pd.Series(np.arange(len(m))).groupby(blk).indices.values())
    rng = np.random.default_rng(seed)
    bs = [np.mean(diff[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])]) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n_onsets": len(m), "status": "ok", "mean_diff_h": diff.mean(), "median_diff_h": np.median(diff),
            "ci_lo": lo, "ci_hi": hi, "share_earlier": (diff > 0).mean(), "share_later": (diff < 0).mean()}


def main(files, tune_on=(), by=(), n_boot=200, onset_event="E76", compare=False, model=None):
    if compare and not tune_on:
        raise SystemExit("--lead-compare needs --tune-on (2023 files of both models): with plain thresholds a model "
                         "that over-warns gets the longest lead")
    tuned = {}
    for v in tune_on or ():
        vd = load(v)
        tuned |= tune(vd if model is None else vd[vd.model.eq(model)])
    out_dir = C.RESULTS / "alerts"
    out_dir.mkdir(parents=True, exist_ok=True)
    ons, tops = [], []
    for f in files:
        d = load(f)
        if model is not None:
            d = d[d.model.eq(model)]
        top = evaluate(d, tuned, (), n_boot)
        res = pd.concat([top] + [evaluate(d, tuned, (b,)) for b in by if b in d], ignore_index=True)
        res.to_csv(out_dir / f"alerts__{Path(f).stem}.csv", index=False)
        cols = ["model", "event", "mode", "h", "n_pos", "base_rate", "roc_auc", "pr_auc", "f1", "pod", "far", "csi", "status"]
        print(Path(f).name)
        print(top[[c for c in cols if c in top]].round(3).to_string(index=False))
        tops.append(top)
        on = onsets(d, onset_event, tuned)
        on.to_csv(out_dir / f"onsets__{Path(f).stem}.csv", index=False)
        ons.append(on)
        hc = [c for c in on if c.startswith("hit_h")]
        print(f"{onset_event} onsets: {len(on)}, onset POD " + ", ".join(f"{c[4:]}={on[c].mean():.2f}" for c in hc))
    if compare and len(ons) == 2:
        print("lead difference (file 1 - file 2, hours):", lead_compare(*ons))
        for f, t in zip(files, tops):
            r = t[t.event.eq(onset_event) & t["mode"].eq("tuned")]
            print(Path(f).name, "tuned FAR by h:", dict(zip(r.h, r.far.round(3))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tune-on", nargs="*", default=[], help="2023 file(s); thresholds kept per model and setting")
    ap.add_argument("--model", help="evaluate only this model from files holding several (e.g. A_kriging)")
    ap.add_argument("--by", nargs="*", default=["dbin", "season", "region_group"])
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--onset-event", default="E76", choices=list(EVENTS))
    ap.add_argument("--lead-compare", action="store_true", help="two files: paired onset lead difference")
    a = ap.parse_args()
    main(a.files, a.tune_on, tuple(a.by), a.boot, a.onset_event, a.lead_compare, a.model)
