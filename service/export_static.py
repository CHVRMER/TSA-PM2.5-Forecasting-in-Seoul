"""Static copy of the map for Cloudflare Pages: the same page and the same API answers, as files.

    python -X utf8 -m service.export_static --out site        # after service.build (and service.live once)

Reads service/store through service.app, so every value matches the server. Layout under <out>/:
  index.html                 service/web/index.html with STATIC = true (same design; the what-if needs the server)
  data/meta.json             = /api/meta plus "static": true
  data/field/<origin>.bin    uint16 [len(horizons) * len(quantiles) + 1, grid]: value * 10, 65535 = missing;
                             rows h0 q10, h0 q50, h0 q90, h3 q10, ..., last row nearest-station km
  data/stations/<day>.json   {"t": [unix hours], "pm": [[per station]]} per UTC day (day = unix // 86400)
  data/stations_keys.json    {"keys", "lon", "lat"}
  data/r1.json, data/r1.bin  R1 sites and y_hat uint16 [origin, horizon, site] (same encoding)
  data/verify/...            /api/verify and /api/verify/site answers, if service.verify has run
  live/pm.parquet, live/status.json   the live history, so the next hourly run can continue it
Field and finished-day files are immutable and skipped when present; the newest origin and the last days are rewritten.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from service import app as A

MISSING = 65535
REWRITE_DAYS = 5                       # live days still filling up


def _u16(a):
    a = np.asarray(a, np.float32)
    out = np.full(a.shape, MISSING, np.uint16)
    ok = np.isfinite(a)
    out[ok] = np.clip(np.round(a[ok] * 10), 0, MISSING - 1)
    return out


def _json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def export(out):
    out = Path(out)
    s = A.store()
    m = A.meta()
    _json(out / "data" / "meta.json", {**m, "static": True})
    page = (A.HERE / "web" / "index.html").read_text(encoding="utf-8")
    assert page.count("const STATIC = false;") == 1
    (out / "index.html").write_text(page.replace("const STATIC = false;", "const STATIC = true;"), encoding="utf-8")
    (out / "_headers").write_text("/data/field/*\n  Cache-Control: public, max-age=31536000, immutable\n"
                                  "/data/meta.json\n  Cache-Control: no-cache\n/live/*\n  Cache-Control: no-cache\n")

    fdir = out / "data" / "field"
    fdir.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for i, o in enumerate(s["origins"]):
        p = fdir / f"{int(o)}.bin"
        if p.exists() and i < len(s["origins"]) - 1:
            continue
        q = s["q"][i].reshape(-1, s["q"].shape[-1])
        p.write_bytes(np.vstack([_u16(np.round(q.astype(np.float32), 1)), _u16(s["near"][i])[None]]).tobytes())
        n_new += 1

    _json(out / "data" / "stations_keys.json", {"keys": s["skeys"].tolist(), "lon": np.round(s["slon"], 4).tolist(),
                                                "lat": np.round(s["slat"], 4).tolist()})
    days = s["shours"] // 86400
    last = days.max()
    for d in np.unique(days):
        p = out / "data" / "stations" / f"{int(d)}.json"
        if p.exists() and d <= last - REWRITE_DAYS:
            continue
        j = days == d
        _json(p, {"t": s["shours"][j].tolist(), "pm": [A._clean(r) for r in s["spm"][j]]})

    if (A.STORE / "r1_points.npz").exists() and not (out / "data" / "r1.bin").exists():
        r = np.load(A.STORE / "r1_points.npz")
        _json(out / "data" / "r1.json", {"keys": r["keys"].tolist(), "names": r["names"].tolist(), "n": len(r["y_hat"]),
                                         "lon": np.round(r["lon"], 4).tolist(), "lat": np.round(r["lat"], 4).tolist()})
        (out / "data" / "r1.bin").write_bytes(_u16(np.round(r["y_hat"].astype(np.float32), 1)).tobytes())

    if A._verify_df() is not None:
        for h in m["horizons"]:
            v = A.verify(h)
            _json(out / "data" / "verify" / f"{h}.json", v)
            for k in v.get("sites", {}):
                _json(out / "data" / "verify" / "site" / f"{k.replace(':', '_')}_{h}.json", A.verify_site(k, h))

    for f in ("pm.parquet", "status.json"):
        if (A.STORE / "live" / f).exists():
            (out / "live").mkdir(parents=True, exist_ok=True)
            shutil.copy(A.STORE / "live" / f, out / "live" / f)
    print(f"static site: {len(s['origins'])} origins ({n_new} written), {len(np.unique(days))} station days -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site")
    export(ap.parse_args().out)
