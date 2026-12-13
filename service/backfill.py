"""Backfill the last ~3 months of AirKorea PM2.5 and KMA ASOS for the post-2024 comparison.

    AIRKOREA_KEY=... KMA_AUTH_KEY=... python -X utf8 -m service.backfill            # resumable; rerun next day

AirKorea gives 3 months per station per call (getMsrstnAcctoRltmMesureDnsty, dataTerm=3MONTH); the development
quota is ~500 calls a day, so a run stops cleanly on the quota and the next run continues where it left off.
Output: service/store/live/history/ak/<station_id>.parquet and history/asos.parquet. Keys never reach files or logs.
"""
import json
import os
import urllib.parse

import pandas as pd

from final import features as F
from service.live import LIVE, TZ, KMA_URL, _get, parse_airkorea, parse_kma

AK_STATION_URL = "https://apis.data.go.kr/B552584/ArpltnInforInqireSvc/getMsrstnAcctoRltmMesureDnsty?"
HIST = LIVE / "history"


class Quota(Exception):
    pass


def ak_station(name, code):
    key = urllib.parse.unquote(os.environ["AIRKOREA_KEY"])
    raw = _get("AirKorea", AK_STATION_URL, {"serviceKey": key, "returnType": "json", "numOfRows": 3000, "pageNo": 1,
                                             "stationName": name, "dataTerm": "3MONTH", "ver": "1.5"})
    try:
        r = json.loads(raw)["response"]
    except ValueError:
        raise Quota("AirKorea answered without JSON (usually the daily quota)") from None
    if r["header"]["resultCode"] != "00":
        raise Quota(f"AirKorea resultCode {r['header']['resultCode']}")
    items = r["body"]["items"]
    if not items:
        return None
    d = parse_airkorea([dict(i, sidoName="") for i in items])
    return d[d.station_code.eq(str(code))]              # same name in two cities: keep the requested station


def airkorea():
    out = HIST / "ak"
    out.mkdir(parents=True, exist_ok=True)
    m = F.master()
    todo = m[m.country.eq("KR") & m.is_input]
    todo = todo[[not (out / f"{c}.parquet").exists() for c in todo.station_id.astype(str)]]
    print(f"AirKorea: {len(todo)} stations left", flush=True)
    for n, (name, code) in enumerate(zip(todo.station_name, todo.station_id.astype(str))):
        try:
            d = ak_station(name, code)
        except Quota as e:
            print(f"stopped after {n}: {e}; rerun tomorrow", flush=True)
            return False
        (d if d is not None else pd.DataFrame(columns=["station_code", "time_kst", "pm25"])).to_parquet(
            out / f"{code}.parquet")                       # empty file = asked, no data; not asked again
    return True


def kma(days=95):
    """ASOS hourly for the window, fetched in 10-day chunks and parsed once (rolling rain spans chunk joins)."""
    now = pd.Timestamp.now(TZ).floor("h")
    edges = pd.date_range(now - pd.Timedelta(days=days), now, freq="10D").append(pd.DatetimeIndex([now]))
    text = []
    for a, b in zip(edges[:-1], edges[1:]):
        raw = _get("KMA", KMA_URL, {"tm1": a.strftime("%Y%m%d%H%M"), "tm2": b.strftime("%Y%m%d%H%M"), "stn": 0,
                                    "help": 0, "authKey": os.environ["KMA_AUTH_KEY"]})
        if b"#START7777" not in raw:
            raise RuntimeError("KMA returned no data (key or service error)")
        text.append(raw.decode("cp949", "replace"))
    d = parse_kma("\n".join(text))
    HIST.mkdir(parents=True, exist_ok=True)
    d.to_parquet(HIST / "asos.parquet")
    print(f"KMA: {d.station_id.nunique()} stations, {d.time_kst.min()} .. {d.time_kst.max()}", flush=True)


if __name__ == "__main__":
    if not (HIST / "asos.parquet").exists():
        kma()
    airkorea()
