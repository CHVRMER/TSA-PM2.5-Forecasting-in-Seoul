"""Live mode (phase 2, local demo): AirKorea + KMA ASOS each hour -> grid estimate/forecast for the latest hour.

    $env:AIRKOREA_KEY = "..."; $env:KMA_AUTH_KEY = "..."     # keys come only from env; never written or printed
    python -X utf8 -m service.live once      # one update
    python -X utf8 -m service.live loop      # every hour at :20 (run from the day before a demo: lags need 24 h)

Needs service/store/{model_kr.pkl, grid.parquet} from service.build and the static work files of TSA_WORK
(default work/shared_prepared_inputs). The map model drops the China block, so no foreign feed is needed.
Each update runs the existing feature code on a 72-hour window: final.config.HOURS / origins are replaced in
this process only (final/ is not modified). Output: service/store/live/{latest.npz, status.json, pm.parquet}.
ASOS rain is rebuilt from hourly RN (blank = no rain, as in the audited set); other fields follow the API as is.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
STORE = Path(os.environ.get("TSA_SERVICE_STORE", HERE / "store"))
LIVE = STORE / "live"
SRC_WORK = Path(os.environ.get("TSA_LIVE_SRC", os.environ.get("TSA_WORK", REPO / "work" / "shared_prepared_inputs")))
ASOS_META = REPO / "datasets" / "asos_national_2021_2024" / "metadata_snapshot" / "stations.csv"
WINDOW_H = 72
KEEP_H = 96
AK_URL = "https://apis.data.go.kr/B552584/ArpltnInforInqireSvc/getCtprvnRltmMesureDnsty?"
KMA_URL = "https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php?"
KMA_COLS = ["TM", "STN", "WD", "WS", "GST_WD", "GST_WS", "GST_TM", "PA", "PS", "PT", "PR", "TA", "TD", "HM", "PV", "RN"]
TZ = "Asia/Seoul"


# ------------------------------------------------------------------------------------------ fetch / parse
def _get(name, base, params):
    """GET without ever putting the key into an error message or log."""
    for attempt in range(3):
        try:
            return urllib.request.urlopen(base + urllib.parse.urlencode(params), timeout=180).read()
        except Exception as e:                                # str(e) may echo the URL: report the type only
            err = type(e).__name__
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{name} request failed ({err})")


def parse_airkorea(items):
    """AirKorea items -> [sido, station_name, time_kst, pm25]. '24:00' is next day 00:00; '-' and flags -> NaN."""
    d = pd.DataFrame(items)
    t = d.dataTime.str.replace(" 24:00", " 00:00")
    time_kst = pd.to_datetime(t, format="%Y-%m-%d %H:%M") + pd.to_timedelta(d.dataTime.str.endswith("24:00") * 1, unit="D")
    return pd.DataFrame({"sido": d.sidoName, "station_name": d.stationName,
                         "station_code": d.stationCode.astype(str) if "stationCode" in d else pd.NA,
                         "time_kst": time_kst.dt.tz_localize(TZ),
                         "pm25": pd.to_numeric(d.pm25Value, errors="coerce").where(lambda s: s >= 0)})


def airkorea():
    key = urllib.parse.unquote(os.environ["AIRKOREA_KEY"])    # portal gives encoded and decoded keys; use decoded
    raw = _get("AirKorea", AK_URL, {"serviceKey": key, "returnType": "json", "numOfRows": 1000, "pageNo": 1,
                                    "sidoName": "전국", "ver": "1.5"})   # 1.5 adds stationCode
    try:
        items = json.loads(raw)["response"]["body"]["items"]
    except (ValueError, KeyError):
        raise RuntimeError("AirKorea returned no items (key not approved yet, quota, or service error)") from None
    return parse_airkorea(items)


def map_keys(obs, master):
    """Attach station_key by AirKorea station code (= station_id), else by (sido, station_name); count the rest."""
    m = master[master.country.eq("KR")]
    by_code = dict(zip(m.station_id.astype(str), m.station_key))
    by_name = dict(zip(zip(m.sido, m.station_name), m.station_key))
    code = obs.station_code if "station_code" in obs else pd.Series(pd.NA, index=obs.index)
    out = obs.assign(station_key=[by_code.get(str(c)) or by_name.get((s, n))
                                  for c, s, n in zip(code, obs.sido, obs.station_name)])
    return out.dropna(subset=["station_key"]), int(out.station_key.isna().sum())


def parse_kma(text):
    """kma_sfctm3 text -> audited-style hourly columns that final.s03_met.normalize_asos reads."""
    rows = [l.split()[:16] for l in text.splitlines() if l.strip() and not l.startswith("#")]
    d = pd.DataFrame(rows, columns=KMA_COLS)
    num = lambda c: pd.to_numeric(d[c], errors="coerce").where(lambda s: s > -9)
    wd, ws = num("WD"), num("WS")
    wd = wd * 10 if wd.max() <= 36 else wd                  # some outputs give 36-point codes (x10 deg)
    out = pd.DataFrame({"station_id": d.STN.astype(int).astype(str),
                        "time_kst": pd.to_datetime(d.TM, format="%Y%m%d%H%M").dt.tz_localize(TZ),
                        "temperature_c": num("TA"), "relative_humidity_pct": num("HM"),
                        "station_pressure_hpa": num("PA"), "sea_level_pressure_hpa": num("PS"),
                        "wind_u_mps": np.where(ws.eq(0), 0.0, -ws * np.sin(np.radians(wd))),
                        "wind_v_mps": np.where(ws.eq(0), 0.0, -ws * np.cos(np.radians(wd))),
                        "rn": pd.to_numeric(d.RN, errors="coerce")})
    out = out.drop_duplicates(["station_id", "time_kst"]).sort_values(["station_id", "time_kst"])
    blank = ~(out.rn >= 0)
    out["rn"] = out.rn.where(~blank, 0.0)                   # blank hourly RN = no rain (audited rule)
    g = out.groupby("station_id")
    out["rain_3h_mm"] = g.rn.transform(lambda s: s.rolling(3, min_periods=3).sum())
    out["rain_6h_mm"] = g.rn.transform(lambda s: s.rolling(6, min_periods=6).sum())
    out["rain_3h_mm_strict"] = out.rain_3h_mm
    out["rain_3h_coverage_hours"] = g.rn.transform(lambda s: s.rolling(3, min_periods=1).count())
    out["rain_3h_complete"] = out.rain_3h_coverage_hours.eq(3).astype(float)
    out["rain_3h_assumed_zero_interval_count"] = blank.astype(float).groupby(out.station_id).transform(
        lambda s: s.rolling(3, min_periods=1).sum())
    return out.drop(columns="rn").reset_index(drop=True)


def kma(now):
    a = (now - pd.Timedelta(hours=WINDOW_H + 6)).strftime("%Y%m%d%H%M")
    raw = _get("KMA", KMA_URL, {"tm1": a, "tm2": now.strftime("%Y%m%d%H%M"), "stn": 0, "help": 0,
                                "authKey": os.environ["KMA_AUTH_KEY"]})
    if b"#START7777" not in raw:
        raise RuntimeError("KMA returned no data (key or service error)")
    return parse_kma(raw.decode("cp949", "replace"))


# ------------------------------------------------------------------------------------------ live work dir
def prepare(pm, asos, now, hours=None, work=LIVE / "work", adir=LIVE / "asos"):
    """Write the work dir (panel, ASOS) the unchanged feature code reads: the last 72 h, or the given hours."""
    work.mkdir(parents=True, exist_ok=True)
    adir.mkdir(parents=True, exist_ok=True)
    for f in ("stations_master.parquet", "pairs_kr.parquet", "terrain_station.parquet"):
        if not (work / f).exists():
            shutil.copy(SRC_WORK / f, work / f)
    keys = list(np.load(SRC_WORK / "panel.npz")["keys"])
    if hours is None:
        hours = pd.date_range(now - pd.Timedelta(hours=WINDOW_H - 1), now, freq="h")
    grid = pm.pivot_table(index="time_kst", columns="station_key", values="pm25").reindex(index=hours, columns=keys)
    np.savez(work / "panel.npz", keys=np.array(keys), pm25=grid.to_numpy(np.float32),
             hours_utc=(hours.tz_convert("UTC").asi8 // 3_600_000_000_000).astype(np.int64))
    # Any non-empty table switches the met branch on; grid points then get ASOS IDW from TSA_ASOS.
    pd.DataFrame({"station_key": ["__live__"], "time_kst": [now]}).to_parquet(work / "met_at_station.parquet")
    asos.to_parquet(adir / "asos_hourly_live.parquet", index=False)
    if not (adir / "asos_stations.csv").exists():
        shutil.copy(ASOS_META, adir / "asos_stations.csv")
    return hours


def predict(now_iso, workers):
    """Runs in a fresh process: env and final.config are set before final/ is imported."""
    os.environ["TSA_WORK"], os.environ["TSA_ASOS"] = str(LIVE / "work"), str(LIVE / "asos")
    now = _patch(now_iso)
    from final import config as C
    from multiprocessing import Pool
    from service import build as B
    g = pd.read_parquet(STORE / "grid.parquet")
    with Pool(workers, initializer=_child_init, initargs=(now_iso,)) as pool:
        out = pool.map(B._point, [(i, g.lon.iat[i], g.lat.iat[i], now, now) for i in range(len(g))], chunksize=32)
    q = np.full((len(C.HORIZONS), 3, len(g)), np.nan, np.float32)
    near = np.full(len(g), np.nan, np.float32)
    for i, t, qi, d in out:
        if len(t):
            q[:, :, i], near[i] = qi[-1], d[-1]
    np.savez_compressed(LIVE / "latest.npz", q=q.astype(np.float16), nearest_km=near.astype(np.float16),
                        origin=np.int64(now.tz_convert("UTC").value // 1_000_000_000))


def _patch(now_iso):
    """Replace the fixed 2021-24 time axis with the live window, in this process only."""
    from final import config as C
    now = pd.Timestamp(now_iso).tz_convert(TZ)
    C.HOURS = pd.date_range(now - pd.Timedelta(hours=WINDOW_H - 1), now, freq="h")
    C.origins = lambda: C.HOURS[-1:]
    return now


def _child_init(now_iso):                                   # spawn on Windows: redo the time patch per worker
    _patch(now_iso)


def once(workers=6):
    LIVE.mkdir(parents=True, exist_ok=True)
    obs = airkorea()
    now = obs.time_kst.max()
    master = pd.read_parquet(SRC_WORK / "stations_master.parquet")
    obs, unmatched = map_keys(obs, master)
    hist_path = LIVE / "pm.parquet"
    hist = pd.concat([pd.read_parquet(hist_path), obs[["station_key", "time_kst", "pm25"]]]) if hist_path.exists() \
        else obs[["station_key", "time_kst", "pm25"]]
    hist = hist.drop_duplicates(["station_key", "time_kst"], keep="last")
    hist = hist[hist.time_kst > now - pd.Timedelta(hours=KEEP_H)]
    hist.to_parquet(hist_path, index=False)
    prepare(hist, kma(now), now)
    env = {**os.environ, "TSA_WORK": str(LIVE / "work"), "TSA_ASOS": str(LIVE / "asos"), "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-X", "utf8", "-m", "service.live", "_predict", now.isoformat(), str(workers)],
                   check=True, cwd=REPO, env=env)
    hours_seen = hist.time_kst.nunique()
    status = {"origin": now.isoformat(), "updated_at": pd.Timestamp.now(tz=TZ).isoformat(timespec="seconds"),
              "stations_matched": int(obs.station_key.nunique()), "stations_unmatched": unmatched,
              "history_hours": int(hours_seen), "lags_complete": bool(hours_seen >= 25)}
    (LIVE / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"live update {status['origin']}: {status['stations_matched']} stations, "
          f"{unmatched} unmatched, {hours_seen} h history", flush=True)


def loop(workers=6):
    while True:
        try:
            once(workers)
        except Exception as e:                               # keep the last good map; the page shows the delay
            print(f"live update failed: {e}", flush=True)
        now = pd.Timestamp.now(tz=TZ)
        nxt = now.floor("h") + pd.Timedelta(minutes=20)
        nxt = nxt if nxt > now else nxt + pd.Timedelta(hours=1)
        time.sleep((nxt - now).total_seconds())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "once"
    if cmd == "_predict":
        predict(sys.argv[2], int(sys.argv[3]))
    elif cmd == "loop":
        loop()
    else:
        once()
