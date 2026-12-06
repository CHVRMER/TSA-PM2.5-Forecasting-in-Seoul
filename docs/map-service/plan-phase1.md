# PM₂.₅ 지도 서비스 1단계(데모) 구현 계획

> **역사적 구현 계획 — 아래 과거 지시는 실행하지 말 것**
> 이 문서는 당시 `map-service` 브랜치의 구현안을 보존한 참고 자료입니다. 체크박스·코드·커밋·푸시 명령은 현재 작업 지시가 아닙니다. 현재 기준은 [프로젝트 README](../../README.md), [팀·AI 인계 문서](../EXPERIMENT_HANDOFF.md), [파이프라인](../../final/PIPELINE.md), [검증 기록](../../final/VALIDATION_20261206.json)을 따릅니다.
> 현재 입력은 국내 504곳 + 중국 21곳(3권역), 평가는 2024 이전 정보로 고정한 120곳의 엄격한 LOSO, 기상은 감사된 ASOS 96지점입니다. 설정은 내부 개발 지점의 2023 holdout으로 선택하고 기본값은 3시간 기준 시각·h=0·3·6·12·공통 `cells` 표현입니다. GDAS/HYSPLIT/ERA5와 국외 입력 30% dropout은 현재 완료된 기능·성과가 아닙니다. 아래 서비스 재학습·배치는 전국 재학습의 새 성과를 뜻하지 않습니다.

> **무효화한 과거 도구 지시(인용):** "For agentic workers: REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task." 이 과거 도구·진행 방식 요구는 현재 효력이 없으며 실행하지 않습니다. 원안은 체크박스(`- [ ]`)로 단계를 기록했습니다.

**Goal:** 2024년을 재생 기간으로, 측정소 실측 + 미측정 지역 추정 + 3·6·12시간 예측을 Ventusky 같은 지도(색 레이어 + 시간 슬라이더 + 클릭 추정)로 보여 주는 로컬 데모를 만든다.

**Architecture (당시 확장안):** 기존 `final/` 파이프라인을 엔진으로 재사용한다(`location_table`, `unmonitored.fit_quantiles/predict_quantiles/apply_conformal`). 지도용 LightGBM 분위수 모델을 2021–2023년 모든 측정소로 학습하고, 2024년 3시간 기준 시각마다 5 km 격자 결과를 파일로 미리 계산한다. FastAPI가 격자·측정소·클릭 추정을 제공하고, MapLibre GL JS 화면이 WebGL로 격자를 부드럽게 그리며 인접 장면을 섞어 넘긴다.

**Tech Stack:** Python 3.13, numpy/pandas, LightGBM, FastAPI + uvicorn, pytest, MapLibre GL JS 4.7.1(CDN), 순수 JS(빌드 도구 없음)

**Spec:** `docs/map-service/design.md`

## Global Constraints (당시 설계 기록; 현재 실행 지시 아님)

- 인증키는 환경변수(`AIRKOREA_KEY`, `KMA_AUTH_KEY`)로만 읽는다. 저장소·파일·로그에 쓰지 않는다. 1단계는 인증키 없이 동작해야 한다.
- 지도용 모델은 2021–2023년 모든 측정소로 학습한다. 그 2024년 결과는 성능 수치로 쓰지 않는다.
- 계산·저장은 3시간 기준 시각(`C.origins()`, KST 00·03·…·21시). 보간 프레임은 화면에서 "보간 화면"으로 표시한다.
- 지평은 `C.HORIZONS` = (0, 3, 6, 12). 신뢰구간은 0.1·0.9 분위수를 conformal 보정표(있으면)로 넓힌 80% 구간이다. 보정표가 없으면 원 분위수를 쓰고 manifest에 `"conformal": null`을 기록한다.
- 격자는 5 km 정규 위경도 직사각형, 범위 밖 = NaN. 유효 칸은 입력 측정소 30 km 이내.
- 50 km 안에 유효 측정소가 없는 시각·지점은 값 대신 NaN("추정 불가").
- "지금" = 저장된 마지막 기준 시각(2024-12-31 21시 KST).
- 색 척도 경계: 0–15 좋음 / 16–35 보통 / 36–75 나쁨 / 76+ 매우나쁨.
- 경보 표시는 '주의보 가능'(75 µg/m³ 이상 2시간 확률 ≥ 2023 검증 F1 최대 기준선)이며, 범례 성능은 `final/` 평가 모델의 2024 테스트 결과만 쓰고 출처를 적는다.
- 시각 문자열은 ISO 8601(`Timestamp.isoformat()`, 예 `2024-12-31T21:00:00+09:00`).
- 무효화한 과거 커밋 예시(인용, 실행하지 말 것): `git -c user.name="dain77-d" -c user.email="149990219+dain77-d@users.noreply.github.com" commit -m "..."`. 원안의 고정 작성자·메시지·커밋 형식 요구는 현재 효력이 없으며 아래 명령의 작성자 설정을 복사하지 않는다.
- 당시 작업 브랜치 기록은 `map-service`이며 현재 브랜치 선택·생성·전환 지시가 아니다. 당시 서비스 저장소는 `TSA_STORE`(기본 `<repo>/work/store`)였고 `results/final/`, `work/`는 커밋하지 않도록 계획했다. 현재 작업 경로·게시 범위는 현재 인계 문서와 명시된 사용자 지시를 따른다.

## 파일 구조

| 파일 | 책임 |
|---|---|
| `final/s03_met.py` (수정) | ASOS를 정리된 parquet에서 읽기 |
| `final/features.py` (수정) | `location_table(..., origins=)` 일부 기준 시각 모드, 3시간 변화량을 기상표에서 직접 계산 |
| `service/grid.py` | 정규 격자(`Grid`), 유효 칸, 격자 점 목록, JSON 직렬화, 칸별 시도(`cell_regions`) |
| `service/store.py` | 파일 저장소: 기준 시각별 격자 배열, 측정소 실측, manifest, `STORE` 경로 |
| `service/model.py` | 모델 인터페이스(`LgbmQuantile`), 저장·불러오기, 레지스트리 |
| `service/engine.py` | 임의 지점 피처 + 예측 + conformal → 분위수·구간, 클릭 응답 |
| `service/batch.py` | 지도용 모델 학습, 2024년 격자 계산(병렬), 측정소 파일, manifest |
| `service/api.py` | FastAPI 앱: 네 API + 경보 목록(`/api/alerts`) + 정적 화면 |
| `service/web/` | `index.html`, `style.css`, `layer.js`(WebGL 색 레이어), `app.js`(슬라이더·팝업) |
| `service/tests/` | pytest |
| `service/README.md` | 실행 방법 |

---

### Task 1: 테스트 환경과 ASOS parquet 읽기

아래는 당시 legacy 단일 parquet 입력을 위한 코드 제안입니다. 현재 감사된 96지점 전처리 loader와 QC·강수 처리 대신 복사해 사용하지 않습니다.

**Files:**
- Modify: `final/s03_met.py:99-119` (`load_asos`), `requirements.txt`
- Create: `pytest.ini`, `service/__init__.py`, `service/tests/__init__.py`, `service/tests/test_asos.py`

**Interfaces:**
- Produces: `final.s03_met.load_asos() -> (meta[stn, lon, lat], obs[stn, time_kst(KST), u10, v10, t2m, rh2m, psfc, prcp])`. `C.RAW["asos"]/"asos_hourly_2021_2024.parquet"`가 있으면 그것을 읽고, 없으면 기존 CSV 경로.

- [ ] **Step 1: pytest 설치(사용자 승인 후)와 설정 파일**

```bash
python -m pip install pytest
printf "[pytest]\ntestpaths = service/tests\n" > pytest.ini
printf "fastapi\nuvicorn\nhttpx\npytest\n" >> requirements.txt
mkdir -p service/tests && touch service/__init__.py service/tests/__init__.py
```

- [ ] **Step 2: 실패하는 테스트** (`service/tests/test_asos.py`)

```python
import pandas as pd

from final import config as C
from final import s03_met as S


def test_load_asos_reads_parquet(tmp_path, monkeypatch):
    t = pd.date_range("2024-01-01 00:00", periods=2, freq="h")          # naive KST, as fetch_asos may write it
    pd.DataFrame({"stn": [108, 108], "time_kst": t, "u10": [1.0, 2.0], "v10": [0.0, 0.0], "t2m": [0.5, 1.0],
                  "rh2m": [50.0, 55.0], "psfc": [1010.0, 1011.0], "prcp": [0.0, None]}
                 ).to_parquet(tmp_path / "asos_hourly_2021_2024.parquet", index=False)
    pd.DataFrame({"지점": [108], "경도": [126.97], "위도": [37.57]}).to_csv(tmp_path / "asos_stations.csv",
                                                                       index=False, encoding="cp949")
    monkeypatch.setitem(C.RAW, "asos", tmp_path)
    monkeypatch.setitem(C.RAW, "asos_meta", tmp_path / "asos_stations.csv")
    meta, obs = S.load_asos()
    assert list(meta.columns) == ["stn", "lon", "lat"] and meta.lon.iat[0] == 126.97
    assert obs.u10.tolist() == [1.0, 2.0] and obs.prcp.tolist() == [0.0, 0.0]
    assert str(obs.time_kst.dt.tz) == C.TZ and obs.time_kst.iat[0].hour == 0
```

- [ ] **Step 3: 실패 확인**

Run: `python -m pytest service/tests/test_asos.py -v`
Expected: FAIL (`ValueError: No objects to concatenate` — CSV가 없어서)

- [ ] **Step 4: 구현** — `final/s03_met.py`의 `load_asos`에서 `frames = []` 바로 앞에 삽입

```python
    pq = C.RAW["asos"] / "asos_hourly_2021_2024.parquet"
    if pq.exists():
        obs = pd.read_parquet(pq)
        t = pd.DatetimeIndex(obs.time_kst)
        obs["time_kst"] = t.tz_localize(C.TZ) if t.tz is None else t.tz_convert(C.TZ)
        obs["prcp"] = obs.prcp.fillna(0.0)                         # KMA leaves RN blank (-9) when it did not rain
        return meta, obs[["stn", "time_kst", "u10", "v10", "t2m", "rh2m", "psfc", "prcp"]]
```

- [ ] **Step 5: 통과 확인**

Run: `python -m pytest service/tests/test_asos.py -v`
Expected: PASS

- [ ] **Step 6: 커밋**

```bash
git add pytest.ini requirements.txt service final/s03_met.py
git commit -m "Read ASOS from the normalised parquet; add pytest setup"
```

---

### Task 2: 일부 기준 시각만 계산하는 피처 모드

**Files:**
- Modify: `final/features.py:143-197` (`location_table`)
- Create: `service/tests/test_features_subset.py`

**Interfaces:**
- Consumes: `final.features.location_table(tkey, t_lon, t_lat, p, static, method, k, allowed_fn, label, values)`
- Produces: 같은 함수에 `origins=None` 추가. 주어지면 그 기준 시각들만 계산하며, 같은 시각에서 전체 계산과 값이 같다. 반환은 그대로 `(DataFrame, sel_cols[rows x k] | None)`.

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_features_subset.py`)

```python
import numpy as np
import pytest

from final import config as C
from final import features as F


@pytest.mark.skipif(not C.work("panel.npz").exists(), reason="needs the panel (python -m final.s01_data)")
def test_subset_equals_full():
    m = F.master().set_index("station_key")
    k = m.index[m.is_target][0]
    lon, lat = m.loc[k, ["lon", "lat"]].to_numpy(float)
    p, st = F.point_candidates(lon, lat, exclude={k}), F.point_static(lon, lat)
    full, sel_full = F.location_table(k, lon, lat, p, st)
    idx = [100, 5000, 9000]
    sub, sel_sub = F.location_table(k, lon, lat, p, st, origins=C.origins()[idx])
    num = [c for c in sub.columns if sub[c].dtype.kind in "fiub"]
    assert np.allclose(full.iloc[idx][num].to_numpy(float), sub[num].to_numpy(float), equal_nan=True)
    assert (sel_full[idx] == sel_sub).all()
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_features_subset.py -v`
Expected: FAIL with `TypeError: location_table() got an unexpected keyword argument 'origins'`

- [ ] **Step 3: 구현** — `final/features.py`

시그니처(143행):
```python
def location_table(tkey, t_lon, t_lat, p, static, method="nearest", k=C.K, allowed_fn=None, label=False, values=None,
                   origins=None):
```
153행 `o = C.origins()` 교체:
```python
    o = C.origins() if origins is None else pd.DatetimeIndex(origins).tz_convert(C.TZ)
```
185–195행(기상 조회 ~ `d3_*`) 교체 — 3시간 전 값을 기상표에서 직접 읽으므로 일부 시각 모드에서도 전체 계산과 같다:
```python
    if met is not None:
        mt_all = met[met.station_key.eq(tkey)].set_index("time_kst")
        if mt_all.u10.isna().all():                                        # grid point: interpolate on the fly
            from final.s03_met import met_at_points
            mt_all = met_at_points(pd.DataFrame({"key": [tkey], "lon": [t_lon], "lat": [t_lat]})).set_index("time_kst")
        mt, prev = mt_all.reindex(o), mt_all.reindex(o - pd.Timedelta(hours=3))
        for c_ in ("u10", "v10", "t2m", "rh2m", "pblh", "psfc", "prcp", "ws", "westerly"):
            if c_ in mt:
                f[c_] = mt[c_].to_numpy()
        for c_ in ("t2m", "psfc", "pblh"):
            if c_ in mt and mt[c_].notna().any():
                f[f"d3_{c_}"] = mt[c_].to_numpy() - prev[c_].to_numpy()
```
(196–197행 `calm`, `wind_sector`, `wind_from`는 그대로 `mt`에서 읽는다.)

- [ ] **Step 4: 통과 확인 + 누수 검사**

Run: `python -m pytest service/tests/test_features_subset.py -v && python -m final.checks`
Expected: PASS, `all checks passed`

- [ ] **Step 5: 커밋**

```bash
git add final/features.py service/tests/test_features_subset.py
git commit -m "Allow feature tables for a subset of origins"
```

---

### Task 3: 정규 격자 (`service/grid.py`)

**Files:**
- Create: `service/grid.py`, `service/tests/test_grid.py`

**Interfaces:**
- Produces:
  - `@dataclass Grid(lon0, lat0, dlon, dlat, nx, ny, valid: np.ndarray[bool, (ny, nx)])`, `.lonlat() -> (LO, LA)` 각 `(ny, nx)`, `.to_json() -> dict`, `Grid.from_json(d)`
  - `build_grid(stations: DataFrame[lon, lat], km=5.0, reach_km=30.0) -> Grid` (행 iy = 위도 오름차순)
  - `grid_points(g) -> DataFrame[key, lon, lat, iy, ix]` (유효 칸만, key = `G{iy:03d}{ix:03d}`)

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_grid.py`)

```python
import numpy as np
import pandas as pd

from service.grid import Grid, build_grid, grid_points


def test_grid_valid_cells_near_stations():
    g = build_grid(pd.DataFrame({"lon": [127.0, 127.5], "lat": [37.0, 37.5]}), km=5.0, reach_km=10.0)
    pts = grid_points(g)
    assert g.valid.shape == (g.ny, g.nx) and g.valid.sum() == len(pts) > 0
    assert np.hypot((pts.lon - 127.0) * 88.9, (pts.lat - 37.0) * 110.6).min() < 5.0
    assert pts.key.str.match(r"^G\d{6}$").all()


def test_grid_json_roundtrip():
    g = build_grid(pd.DataFrame({"lon": [127.0], "lat": [37.0]}), km=5.0, reach_km=10.0)
    h = Grid.from_json(g.to_json())
    assert (h.valid == g.valid).all() and (h.nx, h.lon0) == (g.nx, g.lon0)
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_grid.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'service.grid'`

- [ ] **Step 3: 구현** (`service/grid.py`)

```python
"""Regular lat-lon grid for the map: a rectangle plus a validity mask (cells within reach of an input station)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from final import config as C


@dataclass
class Grid:
    lon0: float
    lat0: float
    dlon: float
    dlat: float
    nx: int
    ny: int
    valid: np.ndarray

    def lonlat(self):
        return np.meshgrid(self.lon0 + self.dlon * np.arange(self.nx), self.lat0 + self.dlat * np.arange(self.ny))

    def to_json(self):
        return {"lon0": self.lon0, "lat0": self.lat0, "dlon": self.dlon, "dlat": self.dlat, "nx": self.nx, "ny": self.ny,
                "valid": self.valid.astype(int).ravel().tolist()}

    @classmethod
    def from_json(cls, d):
        return cls(d["lon0"], d["lat0"], d["dlon"], d["dlat"], d["nx"], d["ny"],
                   np.array(d["valid"], bool).reshape(d["ny"], d["nx"]))


def build_grid(stations, km=5.0, reach_km=30.0):
    dlat, dlon = km / 110.57, km / (111.32 * np.cos(np.radians(36.0)))
    lon0, lat0 = stations.lon.min() - 0.3, stations.lat.min() - 0.3
    nx = int(np.ceil((stations.lon.max() + 0.3 - lon0) / dlon)) + 1
    ny = int(np.ceil((stations.lat.max() + 0.3 - lat0) / dlat)) + 1
    g = Grid(float(lon0), float(lat0), dlon, dlat, nx, ny, np.zeros((ny, nx), bool))
    LO, LA = g.lonlat()
    d = C.haversine(LO.ravel()[:, None], LA.ravel()[:, None], stations.lon.to_numpy()[None], stations.lat.to_numpy()[None])
    g.valid = (d.min(1) <= reach_km).reshape(ny, nx)
    return g


def grid_points(g):
    LO, LA = g.lonlat()
    iy, ix = np.nonzero(g.valid)
    return pd.DataFrame({"key": [f"G{a:03d}{b:03d}" for a, b in zip(iy, ix)], "lon": LO[iy, ix], "lat": LA[iy, ix],
                         "iy": iy, "ix": ix})
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest service/tests/test_grid.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add service/grid.py service/tests/test_grid.py
git commit -m "Add regular map grid with validity mask"
```

---

### Task 4: 파일 저장소 (`service/store.py`)

**Files:**
- Create: `service/store.py`, `service/tests/test_store.py`

**Interfaces:**
- Consumes: `service.grid.Grid`
- Produces:
  - `STORE: Path` (`TSA_STORE` 또는 `<repo>/work/store`), `BANDS = {"lo": 0, "mid": 1, "hi": 2}`
  - `FileStore(root=STORE)`:
    `put_field(origin, arr[(len(HORIZONS), 3, ny, nx)])` (float16, `fields/YYYYMMDDHH.npz`, KST),
    `get_field(origin, h, band) -> ndarray[float16, (ny, nx)]` (없으면 `KeyError`),
    `origins() -> list[Timestamp]`, `put_grid(g)`, `get_grid() -> Grid`,
    `put_stations(df[station_key, lon, lat, time_kst, pm25])` (월별 parquet), `get_stations(time) -> DataFrame`,
    `write_manifest(d)`, `read_manifest() -> dict`

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_store.py`)

```python
import numpy as np
import pandas as pd
import pytest

from final import config as C
from service.grid import Grid
from service.store import FileStore


def test_field_roundtrip(tmp_path):
    s = FileStore(tmp_path)
    t = pd.Timestamp("2024-12-31 21:00", tz=C.TZ)
    arr = np.random.default_rng(0).uniform(0, 100, (len(C.HORIZONS), 3, 5, 6))
    arr[0, 1, 0, 0] = np.nan
    s.put_field(t, arr)
    assert np.allclose(s.get_field(t, 6, "hi"), arr[C.HORIZONS.index(6), 2], atol=0.1)
    assert np.isnan(s.get_field(t.tz_convert("UTC"), 0, "mid")[0, 0])
    assert s.origins() == [t]
    with pytest.raises(KeyError):
        s.get_field(t + pd.Timedelta(hours=3), 0, "mid")


def test_stations_grid_manifest(tmp_path):
    s = FileStore(tmp_path)
    t = pd.Timestamp("2024-03-01 05:00", tz=C.TZ)
    s.put_stations(pd.DataFrame({"station_key": ["KR:1", "KR:2"], "lon": [127.0, 127.1], "lat": [37.0, 37.1],
                                 "time_kst": [t, t], "pm25": [10.0, None]}))
    assert len(s.get_stations(t)) == 2 and len(s.get_stations(t + pd.Timedelta(hours=1))) == 0
    s.write_manifest({"now": t.isoformat()})
    assert s.read_manifest()["now"] == t.isoformat()
    s.put_grid(Grid(127.0, 37.0, 0.05, 0.05, 2, 2, np.ones((2, 2), bool)))
    assert s.get_grid().nx == 2
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_store.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'service.store'`

- [ ] **Step 3: 구현** (`service/store.py`)

```python
"""File result store: per-origin grid arrays, hourly station observations, manifest. Swap for a DB later."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from final import config as C
from service.grid import Grid

STORE = Path(os.environ.get("TSA_STORE", C.REPO / "work" / "store"))
BANDS = {"lo": 0, "mid": 1, "hi": 2}


def _key(t):
    return pd.Timestamp(t).tz_convert(C.TZ).strftime("%Y%m%d%H")


class FileStore:
    def __init__(self, root=STORE):
        self.root = Path(root)
        (self.root / "fields").mkdir(parents=True, exist_ok=True)
        (self.root / "stations").mkdir(exist_ok=True)

    def put_field(self, origin, arr):
        np.savez_compressed(self.root / "fields" / f"{_key(origin)}.npz", a=np.asarray(arr, np.float16))

    def get_field(self, origin, h, band):
        p = self.root / "fields" / f"{_key(origin)}.npz"
        if not p.exists():
            raise KeyError(_key(origin))
        return np.load(p)["a"][C.HORIZONS.index(h), BANDS[band]]

    def origins(self):
        return sorted(pd.to_datetime(p.stem, format="%Y%m%d%H").tz_localize(C.TZ)
                      for p in (self.root / "fields").glob("*.npz"))

    def put_grid(self, g):
        (self.root / "grid.json").write_text(json.dumps(g.to_json()))

    def get_grid(self):
        return Grid.from_json(json.loads((self.root / "grid.json").read_text()))

    def put_stations(self, df):
        month = pd.DatetimeIndex(df.time_kst).tz_convert(C.TZ).strftime("%Y%m")
        for m, d in df.groupby(month):
            d.to_parquet(self.root / "stations" / f"{m}.parquet", index=False)

    def get_stations(self, time):
        t = pd.Timestamp(time).tz_convert(C.TZ)
        p = self.root / "stations" / f"{t.strftime('%Y%m')}.parquet"
        if not p.exists():
            return pd.DataFrame(columns=["station_key", "lon", "lat", "time_kst", "pm25"])
        d = pd.read_parquet(p)
        return d[pd.DatetimeIndex(d.time_kst) == t]

    def write_manifest(self, d):
        (self.root / "manifest.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))

    def read_manifest(self):
        return json.loads((self.root / "manifest.json").read_text())
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest service/tests/test_store.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add service/store.py service/tests/test_store.py
git commit -m "Add file result store for grid fields, stations and manifest"
```

---

### Task 5: 모델 인터페이스 (`service/model.py`)

**Files:**
- Create: `service/model.py`, `service/tests/test_model.py`

**Interfaces:**
- Consumes: `final.unmonitored.fit_quantiles(tr, cols, seed, rounds) -> {(h, q): Booster}`, `predict_quantiles(models, ev, cols) -> DataFrame[station_key, time_kst, h, q10, q25, q50, q75, q90, y_hat]` (지평별 블록, 블록 안은 입력 행 순서)
- Produces:
  - `class LgbmQuantile`: `name = "lgbm_quantile"`, `feature_columns`, `LgbmQuantile.train(df, cols, rounds=500, seed=11)`, `.predict(df)`(위 형식), `.save(path)`, `LgbmQuantile.load(path)`
  - `MODELS = {"lgbm_quantile": LgbmQuantile}`, `load_model(name, path)`
  - 다른 모델도 `predict(df)`가 `station_key, time_kst, h, q10, q50, q90`을 같은 순서로 주면 교체 가능

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_model.py`)

```python
import numpy as np
import pandas as pd

from final import config as C
from service.model import LgbmQuantile, load_model


def _toy(n=600, seed=0):
    r = np.random.default_rng(seed)
    x = r.uniform(0, 50, n)
    d = pd.DataFrame({"station_key": "P", "time_kst": pd.date_range("2022-01-01", periods=n, freq="3h", tz=C.TZ), "x": x})
    for h in C.HORIZONS:
        d[f"y_h{h}"] = x + r.normal(0, 3, n)
    return d


def test_train_predict_save_load(tmp_path):
    d = _toy()
    m = LgbmQuantile.train(d, ["x"], rounds=30)
    p = m.predict(d.iloc[:10])
    assert len(p) == 10 * len(C.HORIZONS)
    assert (p.q10 <= p.q50).all() and (p.q50 <= p.q90).all()
    m.save(tmp_path / "m")
    assert np.allclose(load_model("lgbm_quantile", tmp_path / "m").predict(d.iloc[:10]).q50, p.q50)
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'service.model'`

- [ ] **Step 3: 구현** (`service/model.py`)

```python
"""Model interface for the map engine. A model needs .name, .feature_columns and .predict(df) returning
[station_key, time_kst, h, q10, q50, q90] per horizon x row. Swap implementations through MODELS."""
import pickle
from pathlib import Path

from final import unmonitored as U


class LgbmQuantile:
    name = "lgbm_quantile"

    def __init__(self, models, feature_columns):
        self.models, self.feature_columns = models, feature_columns

    @classmethod
    def train(cls, df, cols, rounds=500, seed=11):
        return cls(U.fit_quantiles(df, cols, seed, rounds), cols)

    def predict(self, df):
        return U.predict_quantiles(self.models, df, self.feature_columns)

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.pkl").write_bytes(pickle.dumps((self.models, self.feature_columns)))

    @classmethod
    def load(cls, path):
        return cls(*pickle.loads((Path(path) / "model.pkl").read_bytes()))


MODELS = {"lgbm_quantile": LgbmQuantile}


def load_model(name, path):
    return MODELS[name].load(path)
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest service/tests/test_model.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add service/model.py service/tests/test_model.py
git commit -m "Add swappable model interface with LightGBM quantile model"
```

---

### Task 6: 엔진 — 임의 지점 추정 (`service/engine.py`)

**Files:**
- Create: `service/engine.py`, `service/tests/test_engine.py`

**Interfaces:**
- Consumes: `F.location_table(..., origins=)`, `F.point_candidates`, `F.point_static`, `F.panel`, `U.apply_conformal(p, table)` (q10/q90 + `nearest_valid_km` → `pi_lo`, `pi_hi`)
- Produces:
  - `SETTING = {"method": "nearest", "k": 8}`
  - `point_features(key, lon, lat, origins=None) -> DataFrame`
  - `estimate(model, feats, conformal: DataFrame | None) -> DataFrame[time_kst, h, q10, q50, q90, pi_lo, pi_hi, nearest_valid_km]` (지평별 블록, 블록 안은 `feats` 행 순서; 유효 이웃이 없는 행은 값 NaN)
  - `click(model, conformal, lon, lat, origin) -> {"lon", "lat", "origin", "nearest_km": float|None, "estimates": [{"h", "q50", "pi_lo", "pi_hi"}], "neighbors": [{"station_key", "dist_km"}]}` (추정 불가면 `estimates = []`)

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_engine.py`)

```python
import numpy as np
import pandas as pd
import pytest

from final import config as C
from service import engine as E


class ConstModel:
    name, feature_columns = "const", []

    def predict(self, df):
        return pd.concat([pd.DataFrame({"station_key": df.station_key.to_numpy(), "time_kst": df.time_kst.to_numpy(), "h": h,
                                        "q10": 5.0, "q50": 10.0, "q90": 15.0}) for h in C.HORIZONS], ignore_index=True)


def test_estimate_without_conformal_and_no_neighbour():
    t = pd.date_range("2024-01-01", periods=2, freq="3h", tz=C.TZ)
    f = pd.DataFrame({"station_key": "P", "time_kst": t, "nearest_valid_km": [3.0, np.nan]})
    out = E.estimate(ConstModel(), f, None)
    assert len(out) == 2 * len(C.HORIZONS)
    ok = out[out.nearest_valid_km.notna()]
    assert (ok.pi_lo == 5.0).all() and (ok.pi_hi == 15.0).all()
    assert out[out.nearest_valid_km.isna()].q50.isna().all()


@pytest.mark.skipif(not C.work("panel.npz").exists(), reason="needs the panel")
def test_click_real_point():
    r = E.click(ConstModel(), None, 126.98, 37.57, C.origins()[1000])
    assert len(r["estimates"]) == len(C.HORIZONS) and 1 <= len(r["neighbors"]) <= 8
    assert all(n["dist_km"] <= C.RADIUS_KM for n in r["neighbors"])
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'service.engine'`

- [ ] **Step 3: 구현** (`service/engine.py`)

```python
"""Map engine: features for any coordinate (no own PM2.5) -> model quantiles -> conformal 80 % interval."""
import numpy as np
import pandas as pd

from final import features as F
from final import unmonitored as U

SETTING = {"method": "nearest", "k": 8}
VALS = ["q10", "q50", "q90", "pi_lo", "pi_hi"]


def _table(key, lon, lat, origins):
    p = F.point_candidates(lon, lat)
    f, sel = F.location_table(key, lon, lat, p, F.point_static(lon, lat), SETTING["method"], SETTING["k"],
                              origins=origins)
    return f, sel, p


def point_features(key, lon, lat, origins=None):
    return _table(key, lon, lat, origins)[0]


def estimate(model, feats, conformal):
    p = model.predict(feats).merge(feats[["time_kst", "nearest_valid_km"]], on="time_kst")
    p = U.apply_conformal(p, conformal) if conformal is not None else p.assign(pi_lo=p.q10, pi_hi=p.q90)
    p.loc[p.nearest_valid_km.isna(), VALS] = np.nan                     # no valid station within 50 km
    return p[["time_kst", "h", *VALS, "nearest_valid_km"]]


def click(model, conformal, lon, lat, origin):
    f, sel, p = _table("click", lon, lat, [pd.Timestamp(origin)])
    e = estimate(model, f, conformal)
    keys, _ = F.panel()
    dist = p.set_index("neighbor").dist_km
    near = f.nearest_valid_km.iat[0]
    return {"lon": lon, "lat": lat, "origin": pd.Timestamp(origin).isoformat(),
            "nearest_km": None if np.isnan(near) else float(near),
            "estimates": [] if np.isnan(near) else
            [{"h": int(r.h), "q50": float(r.q50), "pi_lo": float(r.pi_lo), "pi_hi": float(r.pi_hi)} for r in e.itertuples()],
            "neighbors": [{"station_key": keys[c], "dist_km": round(float(dist[keys[c]]), 1)} for c in sel[0] if c >= 0]}
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest service/tests/test_engine.py -v`
Expected: PASS (자료가 없으면 두 번째는 SKIPPED)

- [ ] **Step 5: 커밋**

```bash
git add service/engine.py service/tests/test_engine.py
git commit -m "Add map engine for arbitrary-point estimates"
```

---

### Task 7: 배치 — 지도용 모델 학습과 2024년 격자 계산 (`service/batch.py`)

아래 전 측정소 학습·배치는 서비스 확장 제안입니다. 코드 예시의 `slots`와 fold·matched 보정표는 당시 원안이며 현재 비교의 공통 기본 표현은 `cells`, 주 평가는 엄격한 LOSO입니다. 이 절의 실행 시간·출력 예시는 현재 전국 재학습의 측정 결과가 아닙니다.

**Files:**
- Create: `service/batch.py`, `service/tests/test_batch.py`

**Interfaces:**
- Consumes: `build_grid`, `grid_points`, `FileStore`, `LgbmQuantile`, `load_model`, `E.point_features`, `E.estimate`, `E.SETTING`, `D.train_table(store, held_out, phase)`, `D.model_columns(df, drop, rep)`, `F.FeatureStore(method, k)`
- Produces:
  - `MODEL_NAME = "lgbm_quantile"`, `CONFORMAL: Path` (`results/final/intervals/B_quantile__nearest_k8__fold__matched__conformal.csv`), `load_conformal() -> DataFrame | None`
  - `train_map_model(store) -> Path`
  - `compute_points(points, model, conformal, year) -> (times: DatetimeIndex, arr: float16[n_points, T, len(HORIZONS), 3])`
  - `assemble(store, grid, iy, ix, times, arr)` (기준 시각별 `(len(HORIZONS), 3, ny, nx)` 배열을 `put_field`)
  - `write_stations(store, year)`, `write_manifest(store)`
  - CLI: `python -m service.batch --year 2024 --workers 8 [--limit N]`

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_batch.py`)

```python
import numpy as np
import pandas as pd

from final import config as C
from service import batch as B
from service.grid import Grid
from service.store import FileStore


def test_assemble_and_manifest(tmp_path):
    g = Grid(127.0, 37.0, 0.05, 0.05, 3, 2, np.ones((2, 3), bool))
    t = pd.DatetimeIndex([pd.Timestamp("2024-01-01 09:00", tz=C.TZ)])
    arr = np.zeros((1, 1, len(C.HORIZONS), 3), np.float16)
    arr[0, 0, :, 1], arr[0, 0, :, 2] = 2.0, 3.0
    s = FileStore(tmp_path)
    B.assemble(s, g, np.array([1]), np.array([2]), t, arr)
    f = s.get_field(t[0], 6, "mid")
    assert f[1, 2] == 2.0 and np.isnan(f[0, 0])
    assert s.get_field(t[0], 12, "hi")[1, 2] == 3.0
    B.write_manifest(s)
    assert s.read_manifest()["now"] == t[0].isoformat()
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_batch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'service.batch'`

- [ ] **Step 3: 구현** (`service/batch.py`)

```python
"""Batch: train the map model (2021-23, every KR input station), estimate every grid cell at every origin of a year,
store per-origin arrays, hourly station observations and the manifest.
Usage: python -m service.batch --year 2024 --workers 8 [--limit 20]
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from service import engine as E
from service.grid import build_grid, grid_points
from service.model import LgbmQuantile, load_model
from service.store import FileStore

MODEL_NAME = "lgbm_quantile"
CONFORMAL = C.RESULTS / "intervals" / "B_quantile__nearest_k8__fold__matched__conformal.csv"
BANDCOLS = ("pi_lo", "q50", "pi_hi")


def load_conformal():
    return pd.read_csv(CONFORMAL) if CONFORMAL.exists() else None


def train_map_model(store):
    fs = F.FeatureStore(E.SETTING["method"], E.SETTING["k"])
    tr = D.train_table(fs, (), "final")                                  # 2021-2023, every KR input station
    path = store.root / "models" / MODEL_NAME
    LgbmQuantile.train(tr, D.model_columns(tr, (), "slots")).save(path)
    return path


def compute_points(points, model, conformal, year):
    arrs, times = [], None
    for r in points.itertuples():
        f = E.point_features(r.key, r.lon, r.lat)
        f = f[pd.DatetimeIndex(f.time_kst).year == year].reset_index(drop=True)
        e = E.estimate(model, f, conformal)
        times = pd.DatetimeIndex(f.time_kst)
        arrs.append(np.stack([np.stack([e.loc[e.h.eq(h), c].to_numpy() for c in BANDCOLS], -1)
                              for h in C.HORIZONS], 1).astype(np.float16))       # [T, H, 3]
    return times, np.stack(arrs)


def _worker(args):
    chunk, year, model_path = args
    return compute_points(chunk, load_model(MODEL_NAME, model_path), load_conformal(), year)[1]


def assemble(store, grid, iy, ix, times, arr):
    for j, t in enumerate(times):
        a = np.full((len(C.HORIZONS), 3, grid.ny, grid.nx), np.nan, np.float16)
        a[:, :, iy, ix] = arr[:, j].transpose(1, 2, 0)
        store.put_field(t, a)


def write_stations(store, year):
    keys, pm = F.panel()
    xy = F.master().set_index("station_key")[["lon", "lat"]]
    kr = [i for i, k in enumerate(keys) if k.startswith("KR:")]
    hours = C.HOURS[:len(pm)]                                            # the panel may end before C.HOURS
    rows = hours.year == year
    t, v = hours[rows], pm[rows][:, kr]
    df = pd.DataFrame({"station_key": np.tile(np.array(keys)[kr], len(t)), "time_kst": np.repeat(t, len(kr)),
                       "pm25": v.ravel()})
    store.put_stations(df.join(xy, on="station_key"))


def write_manifest(store):
    o = store.origins()
    store.write_manifest({"origins": [t.isoformat() for t in o], "now": o[-1].isoformat() if o else None,
                          "horizons": list(C.HORIZONS), "color_breaks": [15, 35, 75],
                          "model": {"name": MODEL_NAME, "trained_on": "2021-2023, all KR input stations"},
                          "conformal": CONFORMAL.name if CONFORMAL.exists() else None})


def main(year, workers, limit):
    store = FileStore()
    m = F.master()
    grid = build_grid(m[m.country.eq("KR") & m.is_input])
    store.put_grid(grid)
    path = store.root / "models" / MODEL_NAME
    if not (path / "model.pkl").exists():
        train_map_model(store)
    pts = grid_points(grid)
    pts = pts.iloc[:limit] if limit else pts
    chunks = [c for c in np.array_split(pts, max(1, workers * 4)) if len(c)]
    with Pool(workers) as pool:                    # ponytail: whole year in RAM (~1 GB float16); stream per chunk if it grows
        arr = np.concatenate(pool.map(_worker, [(c, year, path) for c in chunks]))
    times = C.origins()[C.origins().year == year]
    assemble(store, grid, pts.iy.to_numpy(), pts.ix.to_numpy(), times, arr)
    write_stations(store, year)
    write_manifest(store)
    print(f"{len(pts)} cells x {len(times)} origins written to {store.root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    main(a.year, a.workers, a.limit)
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest service/tests/test_batch.py -v`
Expected: PASS

- [ ] **Step 5: 작은 실제 실행** (모델 학습 포함, 기본 저장소 `work/store`)

Run: `python -m service.batch --year 2024 --workers 2 --limit 20`
Expected: `20 cells x 2928 origins written to ...work\store`

- [ ] **Step 6: 커밋**

```bash
git add service/batch.py service/tests/test_batch.py
git commit -m "Add batch job: map model training and per-origin grid fields"
```

---

### Task 8: API 서버 (`service/api.py`)

**Files:**
- Create: `service/api.py`, `service/tests/test_api.py`

**Interfaces:**
- Consumes: `FileStore`, `STORE`, `load_model`, `MODEL_NAME`, `load_conformal`, `E.click`
- Produces: `create_app(store, point_fn) -> FastAPI`, 모듈 변수 `app`(저장소에 manifest가 있을 때만)
  - `GET /api/meta` → manifest + `"grid"`
  - `GET /api/field?origin=&h=&band=mid|lo|hi` → little-endian float16 바이트, 헤더 `X-Shape: ny,nx`, 없으면 404
  - `GET /api/stations?time=` → `[{"station_key", "lon", "lat", "pm25"(결측 null)}]`
  - `GET /api/point?lon=&lat=&origin=` → `E.click` 결과, (0.01° 반올림 좌표, 기준 시각) 단위 메모리 캐시
  - `/` → `service/web/` 정적 파일

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_api.py`)

```python
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from final import config as C
from service.api import create_app
from service.grid import Grid
from service.store import FileStore

T = pd.Timestamp("2024-12-31 21:00", tz=C.TZ)


def _store(tmp_path):
    s = FileStore(tmp_path)
    s.put_grid(Grid(127.0, 37.0, 0.05, 0.05, 3, 2, np.ones((2, 3), bool)))
    s.put_field(T, np.full((len(C.HORIZONS), 3, 2, 3), 20.0))
    s.put_stations(pd.DataFrame({"station_key": ["KR:1"], "lon": [127.0], "lat": [37.0], "time_kst": [T], "pm25": [np.nan]}))
    s.write_manifest({"origins": [T.isoformat()], "now": T.isoformat(), "horizons": list(C.HORIZONS),
                      "color_breaks": [15, 35, 75], "conformal": None})
    return s


def test_endpoints(tmp_path):
    calls = []

    def fake_point(lon, lat, origin):
        calls.append((lon, lat))
        return {"lon": lon, "lat": lat, "origin": origin, "nearest_km": 3.2, "neighbors": [],
                "estimates": [{"h": h, "q50": 10.0, "pi_lo": 5.0, "pi_hi": 15.0} for h in C.HORIZONS]}

    c = TestClient(create_app(_store(tmp_path), fake_point))
    m = c.get("/api/meta").json()
    assert m["now"] == T.isoformat() and m["grid"]["nx"] == 3
    r = c.get("/api/field", params={"origin": T.isoformat(), "h": 6, "band": "mid"})
    assert r.status_code == 200 and r.headers["x-shape"] == "2,3"
    assert np.allclose(np.frombuffer(r.content, "<f2"), 20.0)
    assert c.get("/api/field", params={"origin": "2024-01-01T00:00:00+09:00", "h": 0}).status_code == 404
    assert c.get("/api/stations", params={"time": T.isoformat()}).json()[0]["pm25"] is None
    for lon in (127.011, 127.012):                                   # same 0.01 deg cell -> cached
        assert len(c.get("/api/point", params={"lon": lon, "lat": 37.01, "origin": T.isoformat()}).json()["estimates"]) == 4
    assert calls == [(127.01, 37.01)]
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'service.api'`

- [ ] **Step 3: 구현** (`service/api.py`)

```python
"""FastAPI server for the map. Run `python -m service.batch` first, then: uvicorn service.api:app --port 8000"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles

from service.store import STORE, FileStore

WEB = Path(__file__).parent / "web"


def create_app(store, point_fn):
    app = FastAPI(title="PM2.5 map")
    grid = store.get_grid().to_json()
    cached = lru_cache(maxsize=4096)(point_fn)

    @app.get("/api/meta")
    def meta():
        return {**store.read_manifest(), "grid": grid}

    @app.get("/api/field")
    def field(origin: str, h: int, band: str = "mid"):
        try:
            a = store.get_field(pd.Timestamp(origin), h, band)
        except KeyError:
            raise HTTPException(404, "no field for this origin")
        return Response(np.asarray(a, "<f2").tobytes(), media_type="application/octet-stream",
                        headers={"X-Shape": f"{a.shape[0]},{a.shape[1]}"})

    @app.get("/api/stations")
    def stations(time: str):
        return [{"station_key": r.station_key, "lon": r.lon, "lat": r.lat, "pm25": None if pd.isna(r.pm25) else float(r.pm25)}
                for r in store.get_stations(pd.Timestamp(time)).itertuples()]

    @app.get("/api/point")
    def point(lon: float, lat: float, origin: str):
        return cached(round(lon, 2), round(lat, 2), pd.Timestamp(origin).isoformat())

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def _default_app():
    from service import engine as E
    from service.batch import MODEL_NAME, load_conformal
    from service.model import load_model
    s = FileStore()
    model, conf = load_model(MODEL_NAME, s.root / "models" / MODEL_NAME), load_conformal()
    return create_app(s, lambda lon, lat, origin: E.click(model, conf, lon, lat, origin))


app = _default_app() if (STORE / "manifest.json").exists() else None
```

- [ ] **Step 4: 통과 확인**

Run: `python -m pytest service/tests/test_api.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add service/api.py service/tests/test_api.py
git commit -m "Add FastAPI endpoints for meta, fields, stations and point estimates"
```

---

### Task 9: 지도 화면 (`service/web/`)

**Files:**
- Create: `service/web/index.html`, `service/web/style.css`, `service/web/layer.js`, `service/web/app.js`, `.claude/launch.json`

**Interfaces:**
- Consumes: Task 8 API (`X-Shape`, float16 LE, ISO 시각)
- Produces: `layer.js`의 `createPmLayer(grid) -> {layer, setFrames(a: Float32Array, b: Float32Array, f: number), setMode("mid"|"spread")}`

- [ ] **Step 1: `index.html`, `style.css`**

```html
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PM2.5 지도</title>
  <link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet">
  <link href="style.css" rel="stylesheet">
</head>
<body>
  <div id="map"></div>
  <div id="panel">
    <div>PM2.5 <b id="stamp"></b>
      <span id="interp" class="tag" hidden>보간 화면</span><span id="future" class="tag" hidden>예측</span>
      <span id="missing" class="tag" hidden>계산 결과 없음</span></div>
    <input id="slider" type="range" min="0" max="1000" value="700">
    <div id="ticks"></div>
    <div class="row">
      <button id="play">▶</button>
      <select id="mode"><option value="mid">중앙값</option><option value="spread">불확실성(구간 폭)</option></select>
      <input id="date" type="datetime-local" step="10800">
    </div>
  </div>
  <script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
  <script src="layer.js"></script>
  <script src="app.js"></script>
</body>
</html>
```

```css
html, body, #map { margin: 0; height: 100%; }
#panel { position: absolute; left: 12px; right: 12px; bottom: 12px; background: rgba(20,24,32,.85); color: #eee;
  font: 13px/1.4 sans-serif; padding: 10px 12px; border-radius: 8px; display: grid; gap: 6px; }
#slider { width: 100%; }
#ticks { display: flex; justify-content: space-between; font-size: 11px; color: #aaa; }
#ticks .future { color: #ffd166; }
.row { display: flex; gap: 8px; }
.tag { padding: 1px 6px; border-radius: 4px; margin-left: 6px; background: #555; }
#future { background: #b5651d; }
.maplibregl-popup-content { font: 12px sans-serif; }
```

- [ ] **Step 2: `layer.js` — WebGL 색 레이어(공간 쌍선형 보간 + 두 장면 혼합)**

```javascript
// Grid values go up as 8-bit LUMINANCE_ALPHA textures (L = value/vmax, 0 where invalid; A = valid). LINEAR filtering
// interpolates in space; L/A undoes the zero-weighting at the edges. The shader mixes frame A and B by f.
const PM_STOPS = [[0, [0, 128, 255]], [15, [0, 200, 120]], [35, [255, 215, 0]], [75, [255, 90, 30]], [150, [150, 0, 60]]];
const SPREAD_STOPS = [[0, [240, 240, 255]], [20, [120, 120, 255]], [60, [60, 0, 140]]];
const VMAX = { mid: 250, spread: 100 };

function texParams(gl) {
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
    gl.texParameteri(gl.TEXTURE_2D, k, v);
}

function rampTexture(gl, stops, vmax) {
  const px = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const v = i / 255 * vmax;
    let j = 0; while (j < stops.length - 2 && v > stops[j + 1][0]) j++;
    const [v0, c0] = stops[j], [v1, c1] = stops[j + 1], t = Math.min(1, Math.max(0, (v - v0) / (v1 - v0)));
    for (let k = 0; k < 3; k++) px[i * 4 + k] = c0[k] + (c1[k] - c0[k]) * t;
    px[i * 4 + 3] = 255;
  }
  const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
  texParams(gl);
  return tex;
}

function createPmLayer(grid) {
  let gl, prog, buf, texA, texB, ramps, map, mode = "mid", f = 0;
  // texture box: half a cell beyond the outer cell centres, so cell centres sit at texel centres
  const box = [grid.lon0 - grid.dlon / 2, grid.lat0 - grid.dlat / 2,
               grid.lon0 + grid.dlon * (grid.nx - 0.5), grid.lat0 + grid.dlat * (grid.ny - 0.5)];

  function upload(tex, values) {
    const px = new Uint8Array(grid.nx * grid.ny * 2);
    for (let i = 0; i < values.length; i++) {
      const ok = Number.isFinite(values[i]);
      px[2 * i] = ok ? Math.min(255, Math.max(0, values[i]) / VMAX[mode] * 255) : 0;
      px[2 * i + 1] = ok ? 255 : 0;
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE_ALPHA, grid.nx, grid.ny, 0, gl.LUMINANCE_ALPHA, gl.UNSIGNED_BYTE, px);
    texParams(gl);
  }

  const layer = {
    id: "pm25", type: "custom", renderingMode: "2d",
    onAdd(m, g) {
      map = m; gl = g;
      const vs = `attribute vec2 a_merc; uniform mat4 u_matrix; varying vec2 v_merc;
        void main(){ v_merc = a_merc; gl_Position = u_matrix * vec4(a_merc, 0.0, 1.0); }`;
      // mercator y -> latitude (GLSL ES 1.0 has no sinh), then latitude -> texture row (rows are regular in latitude)
      const fs = `precision highp float; varying vec2 v_merc;
        uniform sampler2D u_a, u_b, u_ramp; uniform float u_f; uniform vec4 u_box;
        void main(){
          float lon = v_merc.x * 360.0 - 180.0;
          float lat = degrees(2.0 * atan(exp(3.14159265 * (1.0 - 2.0 * v_merc.y))) - 1.57079633);
          vec2 uv = vec2((lon - u_box.x) / (u_box.z - u_box.x), (lat - u_box.y) / (u_box.w - u_box.y));
          vec4 a = texture2D(u_a, uv), b = texture2D(u_b, uv);
          if (mix(a.a, b.a, u_f) < 0.5) discard;
          float v = mix(a.r / max(a.a, 1e-3), b.r / max(b.a, 1e-3), u_f);
          gl_FragColor = vec4(texture2D(u_ramp, vec2(v, 0.5)).rgb, 0.65);
        }`;
      const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o);
        if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); return o; };
      prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(prog);
      const p0 = maplibregl.MercatorCoordinate.fromLngLat([box[0], box[1]]);
      const p1 = maplibregl.MercatorCoordinate.fromLngLat([box[2], box[3]]);
      buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([p0.x, p0.y, p1.x, p0.y, p0.x, p1.y, p1.x, p1.y]), gl.STATIC_DRAW);
      texA = gl.createTexture(); texB = gl.createTexture();
      ramps = { mid: rampTexture(gl, PM_STOPS, VMAX.mid), spread: rampTexture(gl, SPREAD_STOPS, VMAX.spread) };
    },
    render(g, matrix) {
      gl.useProgram(prog);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, "u_matrix"), false, matrix);
      gl.uniform4f(gl.getUniformLocation(prog, "u_box"), ...box);
      gl.uniform1f(gl.getUniformLocation(prog, "u_f"), f);
      [[texA, "u_a"], [texB, "u_b"], [ramps[mode], "u_ramp"]].forEach(([t, n], i) => {
        gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.uniform1i(gl.getUniformLocation(prog, n), i);
      });
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      const loc = gl.getAttribLocation(prog, "a_merc");
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
  return {
    layer,
    setFrames(a, b, ff) { upload(texA, a); upload(texB, b); f = ff; map && map.triggerRepaint(); },
    setMode(m) { mode = m; },
  };
}
```

- [ ] **Step 3: `app.js` — 슬라이더, 장면 조회, 측정소 점, 클릭 팝업**

```javascript
const $ = id => document.getElementById(id);
const fmt = t => new Date(t).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit" });
function f16(buf) {                                   // little-endian float16 -> Float32Array (NaN kept)
  const u = new Uint16Array(buf), out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}
const gradeColor = ["step", ["get", "pm25"], "#0080ff", 16, "#00c878", 36, "#ffd700", 76, "#ff5a1e"];

(async function () {
  const meta = await (await fetch("/api/meta")).json();
  const grid = meta.grid, H = 3600e3;
  const map = new maplibregl.Map({ container: "map", style: "https://tiles.openfreemap.org/styles/positron",
    center: [127.8, 36.3], zoom: 6.3 });
  const pm = createPmLayer(grid);
  const cache = new Map();
  let now = meta.now, ticks = [], playing = false, hover = null;

  function buildTicks() {                             // past 24 h (8 origins, h=0) + now's +3/+6/+12
    const t0 = new Date(now).getTime();
    ticks = [];
    for (let k = 7; k >= 0; k--) ticks.push({ origin: new Date(t0 - 3 * k * H).toISOString(), h: 0, time: t0 - 3 * k * H });
    for (const h of [3, 6, 12]) ticks.push({ origin: now, h, time: t0 + h * H });
    $("ticks").innerHTML = ticks.map(t => `<span class="${t.h ? "future" : ""}">${t.h ? "+" + t.h + "h" : fmt(t.time)}</span>`).join("");
  }

  async function frame(t, band) {                     // null = no stored result for this origin
    const key = `${t.origin}|${t.h}|${band}`;
    if (!cache.has(key)) {
      const r = await fetch(`/api/field?origin=${encodeURIComponent(t.origin)}&h=${t.h}&band=${band}`);
      cache.set(key, r.ok ? f16(await r.arrayBuffer()) : null);
    }
    return cache.get(key);
  }

  async function values(t) {
    if ($("mode").value === "mid") return frame(t, "mid");
    const [lo, hi] = await Promise.all([frame(t, "lo"), frame(t, "hi")]);
    return lo && hi ? hi.map((v, i) => v - lo[i]) : null;
  }

  async function show() {
    const x = $("slider").value / 1000 * (ticks.length - 1);
    const i = Math.min(ticks.length - 2, Math.floor(x)), f = x - i;
    const [a, b] = await Promise.all([values(ticks[i]), values(ticks[i + 1])]);
    const empty = new Float32Array(grid.nx * grid.ny).fill(NaN);
    pm.setFrames(a || empty, b || empty, f);
    const t = f < 0.5 ? ticks[i] : ticks[i + 1];
    $("stamp").textContent = fmt(t.time);
    $("interp").hidden = f < 0.01 || f > 0.99;
    $("future").hidden = !t.h;
    $("missing").hidden = !!(f < 0.5 ? a : b);
    if (!t.h) {
      const st = await (await fetch(`/api/stations?time=${encodeURIComponent(new Date(t.time).toISOString())}`)).json();
      map.getSource("stations").setData({ type: "FeatureCollection", features: st.filter(s => s.pm25 !== null).map(s =>
        ({ type: "Feature", geometry: { type: "Point", coordinates: [s.lon, s.lat] }, properties: s })) });
    }
  }

  map.on("load", () => {
    map.addLayer(pm.layer);
    map.addSource("stations", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    map.addLayer({ id: "stations", type: "circle", source: "stations",
      paint: { "circle-radius": 4, "circle-stroke-width": 1, "circle-stroke-color": "#222", "circle-color": gradeColor } });
    map.on("mouseenter", "stations", e => {
      const s = e.features[0].properties;
      hover = new maplibregl.Popup({ closeButton: false }).setLngLat(e.lngLat)
        .setHTML(`측정소 ${s.station_key}<br>실측 ${Number(s.pm25).toFixed(0)} µg/m³`).addTo(map);
    });
    map.on("mouseleave", "stations", () => hover && hover.remove());
    buildTicks(); show();
  });

  $("slider").oninput = show;
  $("mode").onchange = () => { pm.setMode($("mode").value); show(); };
  $("play").onclick = () => {
    playing = !playing; $("play").textContent = playing ? "❚❚" : "▶";
    const step = () => { if (!playing) return; $("slider").value = (Number($("slider").value) + 4) % 1001; show();
      setTimeout(step, 50); };
    step();
  };
  $("date").min = meta.origins[0].slice(0, 16); $("date").max = meta.now.slice(0, 16);
  $("date").onchange = () => {                        // jump: nearest stored origin becomes "now"
    const want = new Date($("date").value).getTime();
    now = meta.origins.reduce((a, b) => Math.abs(new Date(b) - want) < Math.abs(new Date(a) - want) ? b : a);
    buildTicks(); show();
  };

  map.on("click", async e => {
    if (map.queryRenderedFeatures(e.point, { layers: ["stations"] }).length) return;
    const t = ticks[Math.round($("slider").value / 1000 * (ticks.length - 1))];
    const p = await (await fetch(`/api/point?lon=${e.lngLat.lng}&lat=${e.lngLat.lat}&origin=${encodeURIComponent(t.origin)}`)).json();
    let html;
    if (!p.estimates.length) html = "<b>추정 불가</b><p>50 km 안에 유효 측정소가 없습니다.</p>";
    else {
      const rows = p.estimates.map(r => `<tr><td>${r.h ? "+" + r.h + "h 예측" : "현재 추정"}</td><td>${r.q50.toFixed(1)}</td>
        <td>${r.pi_lo.toFixed(1)}–${r.pi_hi.toFixed(1)}</td></tr>`).join("");
      const warn = p.nearest_km > 30 ? "<p style='color:#c00'>신뢰도 낮음(측정소에서 30 km 넘게 떨어짐)</p>" : "";
      html = `<b>추정 PM2.5 (µg/m³) · 기준 ${fmt(p.origin)}</b><table><tr><th></th><th>중앙</th><th>80% 구간</th></tr>${rows}</table>
        <p>최근접 유효 측정소 ${p.nearest_km.toFixed(1)} km · 사용한 이웃 ${p.neighbors.length}곳</p>${warn}`;
    }
    new maplibregl.Popup().setLngLat(e.lngLat).setHTML(html).addTo(map);
  });
})();
```

- [ ] **Step 4: 실행 설정** (`.claude/launch.json`)

```json
{
  "version": "0.0.1",
  "configurations": [
    {"name": "pm25-map", "runtimeExecutable": "python", "runtimeArgs": ["-m", "uvicorn", "service.api:app", "--port", "8000"], "port": 8000}
  ]
}
```

- [ ] **Step 5: 브라우저 확인** (Task 7 Step 5의 작은 저장소로)

`preview_start`(name `pm25-map`)로 연다. 확인할 것:
- 색 레이어가 계산된 칸에만 그려지고 나머지는 투명한지
- 슬라이더를 눈금 사이에 두면 "보간 화면", 미래 칸에서 "예측"이 뜨는지
- 측정소 점이 과거 칸에서만 바뀌고, 마우스를 올리면 값이 보이는지
- 지도 클릭 시 지평 4개 값·구간 팝업이 2초 안에 뜨는지
- 날짜 선택이 동작하는지, 콘솔 오류(셰이더 컴파일 포함)가 없는지

- [ ] **Step 6: 커밋**

```bash
git add service/web .claude/launch.json
git commit -m "Add map front end with WebGL layer, time slider and click popup"
```

---

### Task 10: 고농도 경보 표시 (주의보 가능 칸·목록·확률·성능 범례)

**Files:**
- Modify: `service/engine.py` (`p75` 추가), `service/store.py` (`BANDS`), `service/grid.py` (`cell_regions`), `service/batch.py` (`BANDCOLS`, `assemble`, `alert_config`, manifest), `service/api.py` (`/api/alerts`), `service/web/index.html`, `service/web/app.js`
- Test: `service/tests/test_alerts_display.py`

**Interfaces:**
- Consumes: `final.alerts.exceed_prob(q[n x 5], T)`, `final.alerts.QC`, `final.alerts.tune(load(val_file)) -> {(event, h): 확률 기준선}`, 경보 평가 CSV(`results/final/alerts/alerts__…__final.csv`)
- Produces:
  - `estimate(...)` 출력에 `p75` = P(Y ≥ 75) 열(분위수 5개가 없으면 NaN). `click(...)`의 `estimates[i]`에 `"p75"`.
  - `BANDS = {"lo": 0, "mid": 1, "hi": 2, "p75": 3}`. 배치 배열은 `(len(HORIZONS), 4, ny, nx)`.
  - `cell_regions(grid, stations[lon, lat, sido]) -> ndarray[str, (ny, nx)]` (칸마다 가장 가까운 입력 측정소의 시도)
  - manifest `"alert"`: `{"event": "ADV", "level": 75, "thresholds": {"0": p, "3": p, ...}, "test_skill": {"6": {"pod", "far"}, ...} | null, "skill_source": "..."}` 또는 `null`
  - `create_app(store, point_fn, regions=None)`, `GET /api/alerts?origin=&h=` → `{"threshold": p | null, "regions": [{"sido", "n_cells", "max_p"}]}` (최고 확률 내림차순)

**결정:**
- 경보 사건은 경보 평가의 `ADV`: 75 µg/m³ 이상이 2시간 이어지는 주의보 조건을 예측 시각 기준으로 근사한다.
- 기준선은 2023 검증 분위수 결과에서 F1이 최대인 확률값이다(`final.alerts.tune`). 지평별로 따로 정한다.
- 범례의 적중률·오경보율은 `final/` 평가 모델(측정소 가리기, matched)의 2024 테스트 결과다. 지도용 모델의 2024 결과는 쓰지 않는다(Global Constraints). 범례에 출처를 적는다.
- `p75`는 conformal로 넓히기 전 분위수에서 계산한다. 기준선도 같은 분위수에서 골랐으므로 서로 일관된다.

- [ ] **Step 1: 실패하는 테스트** (`service/tests/test_alerts_display.py`)

```python
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from final import config as C
from service import engine as E
from service.api import create_app
from service.grid import Grid, cell_regions
from service.store import FileStore

T = pd.Timestamp("2024-12-31 21:00", tz=C.TZ)


class QuantModel:
    name, feature_columns = "q5", []

    def predict(self, df):
        return pd.concat([pd.DataFrame({"station_key": df.station_key.to_numpy(), "time_kst": df.time_kst.to_numpy(), "h": h,
                                        "q10": 40.0, "q25": 55.0, "q50": 75.0, "q75": 90.0, "q90": 100.0})
                          for h in C.HORIZONS], ignore_index=True)


def test_estimate_has_p75():
    f = pd.DataFrame({"station_key": "P", "time_kst": [T], "nearest_valid_km": [3.0]})
    out = E.estimate(QuantModel(), f, None)
    assert np.allclose(out.p75, 0.5)


def test_cell_regions_nearest_sido():
    g = Grid(127.0, 37.0, 0.5, 0.5, 2, 1, np.ones((1, 2), bool))
    st = pd.DataFrame({"lon": [127.0, 127.5], "lat": [37.0, 37.0], "sido": ["A", "B"]})
    assert cell_regions(g, st).tolist() == [["A", "B"]]


def test_alerts_endpoint(tmp_path):
    s = FileStore(tmp_path)
    s.put_grid(Grid(127.0, 37.0, 0.05, 0.05, 3, 1, np.ones((1, 3), bool)))
    a = np.zeros((len(C.HORIZONS), 4, 1, 3))
    a[C.HORIZONS.index(6), 3] = [[0.9, 0.2, 0.6]]
    s.put_field(T, a)
    s.write_manifest({"origins": [T.isoformat()], "now": T.isoformat(),
                      "alert": {"event": "ADV", "level": 75, "thresholds": {"6": 0.5}, "test_skill": None}})
    c = TestClient(create_app(s, lambda *a: {}, regions=np.array([["서울", "서울", "인천"]])))
    r = c.get("/api/alerts", params={"origin": T.isoformat(), "h": 6}).json()
    assert r["threshold"] == 0.5
    assert [(x["sido"], x["n_cells"]) for x in r["regions"]] == [("서울", 1), ("인천", 1)]
    assert c.get("/api/alerts", params={"origin": T.isoformat(), "h": 3}).json()["threshold"] is None
```

- [ ] **Step 2: 실패 확인**

Run: `python -m pytest service/tests/test_alerts_display.py -v`
Expected: FAIL (`ImportError: cannot import name 'cell_regions'`)

- [ ] **Step 3: 엔진** — `service/engine.py`

```python
from final import alerts as A                                       # import 블록에 추가

VALS = ["q10", "q50", "q90", "pi_lo", "pi_hi", "p75"]                  # 기존 VALS 교체


def estimate(model, feats, conformal):
    p = model.predict(feats).merge(feats[["time_kst", "nearest_valid_km"]], on="time_kst")
    p["p75"] = A.exceed_prob(p[A.QC].to_numpy(float), 75.0) if set(A.QC) <= set(p) else np.nan
    p = U.apply_conformal(p, conformal) if conformal is not None else p.assign(pi_lo=p.q10, pi_hi=p.q90)
    p.loc[p.nearest_valid_km.isna(), VALS] = np.nan
    return p[["time_kst", "h", *VALS, "nearest_valid_km"]]
```
`click`의 `estimates` 항목에 `"p75": None if np.isnan(r.p75) else float(r.p75)`를 추가한다.

- [ ] **Step 4: 저장소·격자·배치**

`service/store.py`: `BANDS = {"lo": 0, "mid": 1, "hi": 2, "p75": 3}`

`service/grid.py` 끝에 추가:
```python
def cell_regions(g, stations):
    """Sido of the nearest input station for every cell -> [ny x nx] str (alert list grouping)."""
    LO, LA = g.lonlat()
    d = C.haversine(LO.ravel()[:, None], LA.ravel()[:, None], stations.lon.to_numpy()[None], stations.lat.to_numpy()[None])
    return stations.sido.to_numpy()[d.argmin(1)].reshape(g.ny, g.nx)
```

`service/batch.py`:
```python
BANDCOLS = ("pi_lo", "q50", "pi_hi", "p75")
VAL_Q = C.RESULTS / "intervals" / "B_quantile__nearest_k8__fold__matched__val.parquet"
TEST_ALERTS = C.RESULTS / "alerts" / "alerts__B_quantile__nearest_k8__fold__matched__final.csv"
ALERT_EVENT = "ADV"


def alert_config():
    """Probability thresholds tuned on 2023 (max F1) + 2024 test skill of the evaluation model, or None."""
    if not VAL_Q.exists():
        return None
    from final import alerts as A
    thr = A.tune(A.load(VAL_Q))
    out = {"event": ALERT_EVENT, "level": 75, "test_skill": None,
           "thresholds": {str(h): thr.get((ALERT_EVENT, h)) for h in C.HORIZONS},
           "skill_source": "final/ quantile LightGBM, held-out stations (matched), 2024 test"}
    if TEST_ALERTS.exists():
        t = pd.read_csv(TEST_ALERTS)
        t = t[t.event.eq(ALERT_EVENT) & t["mode"].eq("tuned") & t.status.eq("ok")]
        t = t[t[[c for c in ("dbin", "season", "region_group") if c in t]].isna().all(1)]
        out["test_skill"] = {str(int(r.h)): {"pod": float(r.pod), "far": float(r.far)} for r in t.itertuples()}
    return out
```
`assemble`의 배열 생성 줄을 띠 개수에 맞춘다:
```python
        a = np.full((len(C.HORIZONS), arr.shape[-1], grid.ny, grid.nx), np.nan, np.float16)
```
`write_manifest`의 딕셔너리에 `"alert": alert_config(),`를 추가한다.

- [ ] **Step 5: API** — `service/api.py`

시그니처를 `def create_app(store, point_fn, regions=None):`로 바꾸고 `point` 엔드포인트 뒤에 추가:
```python
    @app.get("/api/alerts")
    def alerts(origin: str, h: int):
        thr = ((store.read_manifest().get("alert") or {}).get("thresholds") or {}).get(str(h))
        if thr is None or regions is None:
            return {"threshold": None, "regions": []}
        try:
            p = store.get_field(pd.Timestamp(origin), h, "p75").astype(float)
        except (KeyError, IndexError):
            raise HTTPException(404, "no alert field for this origin")
        hit = np.isfinite(p) & (p >= thr)
        g = pd.DataFrame({"sido": regions[hit], "p": p[hit]}).groupby("sido").p.agg(["size", "max"])
        return {"threshold": thr, "regions": [{"sido": s, "n_cells": int(r["size"]), "max_p": float(r["max"])}
                                              for s, r in g.sort_values("max", ascending=False).iterrows()]}
```
`_default_app()`에서 지역표를 만들어 넘긴다:
```python
    from final import features as F
    from service.grid import cell_regions
    m = F.master()
    regions = cell_regions(s.get_grid(), m[m.country.eq("KR") & m.is_input])
    return create_app(s, lambda lon, lat, origin: E.click(model, conf, lon, lat, origin), regions)
```

- [ ] **Step 6: 통과 확인**

Run: `python -m pytest service/tests -v`
Expected: 모두 PASS (Task 4·7·8 테스트는 3띠 배열을 그대로 써도 통과해야 한다)

- [ ] **Step 7: 화면** — `index.html` 패널의 `.row` 안과 아래에 추가

```html
      <label><input id="alertOn" type="checkbox" checked> 주의보 가능 칸</label>
    </div>
    <div id="alertList"></div>
    <div id="alertLegend" style="font-size:11px;color:#bbb"></div>
```
(기존 `.row`의 닫는 `</div>`를 위 블록의 `</div>`로 대신한다.)

`app.js` — `cache` 선언 아래에 추가:
```javascript
  const alertCfg = meta.alert;                         // null until thresholds were tuned on 2023
  const pct = v => Math.round(v * 100) + "%";
  function cellSquares(p, thr) {                       // flagged cells -> GeoJSON squares
    const out = [], a = grid.dlon / 2, b = grid.dlat / 2;
    for (let iy = 0; iy < grid.ny; iy++) for (let ix = 0; ix < grid.nx; ix++) {
      const v = p[iy * grid.nx + ix];
      if (!(v >= thr)) continue;
      const x = grid.lon0 + ix * grid.dlon, y = grid.lat0 + iy * grid.dlat;
      out.push({ type: "Feature", properties: { p: v }, geometry: { type: "Polygon",
        coordinates: [[[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b], [x - a, y - b]]] } });
    }
    return { type: "FeatureCollection", features: out };
  }
  async function showAlerts(t) {
    const thr = alertCfg && alertCfg.thresholds[String(t.h)];
    const on = $("alertOn").checked && thr != null;
    const p = on ? await frame(t, "p75") : null;
    map.getSource("alerts").setData(p ? cellSquares(p, thr) : { type: "FeatureCollection", features: [] });
    if (!on) { $("alertList").textContent = thr == null ? "경보 기준 미설정" : ""; return; }
    const r = await (await fetch(`/api/alerts?origin=${encodeURIComponent(t.origin)}&h=${t.h}`)).json();
    $("alertList").textContent = `${t.h ? "+" + t.h + "h" : "현재"} 주의보 가능 지역: ` + (r.regions.length
      ? r.regions.map(x => `${x.sido}(${x.n_cells}칸, 최고 ${pct(x.max_p)})`).join(", ") : "없음");
  }
  $("alertLegend").textContent = !alertCfg ? "경보 기준 미설정" :
    "주의보 가능 = 75 µg/m³ 이상 2시간 확률이 기준선 이상(2023 검증 F1 최대). " + (alertCfg.test_skill
      ? Object.entries(alertCfg.test_skill).map(([h, s]) => `${h === "0" ? "현재" : "+" + h + "h"} 적중률 ${pct(s.pod)}·오경보율 ${pct(s.far)}`).join(" / ")
        + " (2024 테스트, 측정소 가리기 평가)"
      : "2024 테스트 성능 미산출");
```
`show()` 끝에 `showAlerts(t);`, `$("alertOn").onchange = show;`.
`map.on("load")` 안 `stations` 레이어 앞에 빗금 무늬와 레이어를 추가:
```javascript
    const cv = document.createElement("canvas"); cv.width = cv.height = 8;
    const cx = cv.getContext("2d"); cx.strokeStyle = "rgba(200,0,0,.8)"; cx.beginPath(); cx.moveTo(0, 8); cx.lineTo(8, 0); cx.stroke();
    map.addImage("hatch", cx.getImageData(0, 0, 8, 8));
    map.addSource("alerts", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    map.addLayer({ id: "alerts-fill", type: "fill", source: "alerts", paint: { "fill-pattern": "hatch" } });
    map.addLayer({ id: "alerts-line", type: "line", source: "alerts", paint: { "line-color": "#c00", "line-width": 1 } });
```
클릭 팝업 표에 열을 추가한다. 머리글에 `<th>75 초과 확률</th>`, 행마다:
```javascript
<td>${r.p75 == null ? "–" : pct(r.p75)}${alertCfg && r.p75 >= alertCfg.thresholds[String(r.h)] ? " ⚠" : ""}</td>
```

- [ ] **Step 8: 브라우저 확인** (Task 9 Step 5 목록에 더해)
- 기준선이 없을 때(검증 분위수 파일 없음) "경보 기준 미설정"이 뜨고 빗금이 없는지
- 기준선이 있을 때 빗금 칸과 목록의 시도·칸 수가 맞는지, 체크 해제 시 사라지는지
- 팝업에 지평별 75 초과 확률과 ⚠가 뜨는지, 범례에 2024 테스트 적중률·오경보율과 출처가 보이는지

- [ ] **Step 9: 커밋**

```bash
git add service/engine.py service/store.py service/grid.py service/batch.py service/api.py service/web service/tests/test_alerts_display.py
git commit -m "Show advisory-likely cells, region list, exceedance probability and test skill on the map"
```

---

### Task 11: 전체 실행과 문서

**Files:**
- Create: `service/README.md`

- [ ] **Step 1: conformal 보정표·경보 기준선 자료 생성 (2023년 검증 자료만 사용, 선택)**

Run: `python -m final.unmonitored grid --km 5` 후 `python -m final.unmonitored intervals --setting nearest_k8 --scheme fold --scenario matched --phase val`
Expected:
- `results/final/intervals/B_quantile__nearest_k8__fold__matched__conformal.csv`가 생성된다.
- `results/final/intervals/B_quantile__nearest_k8__fold__matched__val.parquet`가 생성된다(경보 기준선용).
- 실패하면 건너뛴다(manifest `conformal: null`, `alert: null`).

- [ ] **Step 1b: 경보 성능(2024 테스트, 한 번만)**

Run: `python -m final.unmonitored intervals --setting nearest_k8 --scheme fold --scenario matched --phase final` 후 `python -m final.alerts results/final/intervals/B_quantile__nearest_k8__fold__matched__final.parquet --tune-on results/final/intervals/B_quantile__nearest_k8__fold__matched__val.parquet`
Expected: `results/final/alerts/alerts__B_quantile__nearest_k8__fold__matched__final.csv`가 생성되고, 범례에 쓰인다. 건너뛰면 범례에 "2024 테스트 성능 미산출"이 표시된다.

- [ ] **Step 2: 2024년 전체 배치 (16코어 서버 권장, 1–2시간)**

Run: `python -m service.batch --year 2024 --workers 16`
Expected: 약 5,000 cells × 2928 origins, `work/store/manifest.json`의 `now`가 `2024-12-31T21:00:00+09:00`

- [ ] **Step 3: 전체 테스트**

Run: `python -m pytest -v && python -m final.checks`
Expected: 모두 PASS, `all checks passed`

- [ ] **Step 4: README** (`service/README.md`)

```markdown
# PM2.5 지도 (1단계 데모)

측정소 실측 + 미측정 지역 추정 + 3·6·12시간 예측을 지도로 보여 줍니다. 재생 기간은 2024년, "지금" = 2024-12-31 21시.

1. 자료: `python -m final.s01_data` (ASOS: `data/asos_national/asos_hourly_2021_2024.parquet` + `asos_stations.csv`)
2. 기상: `python -m final.s03_met`
3. (선택) 보정표: `python -m final.unmonitored grid` → `python -m final.unmonitored intervals --scenario matched --phase val`
4. 배치: `python -m service.batch --year 2024 --workers 16`
5. 서버: `uvicorn service.api:app --port 8000` → http://127.0.0.1:8000

- 지도용 모델은 2021–2023년 모든 측정소로 학습합니다. 성능 수치는 `final/`의 LOSO·matched 평가만 인용합니다.
- 빗금 칸은 '주의보 가능'(75 µg/m³ 이상 2시간 확률이 2023 검증 기준선 이상)입니다. 범례의 적중률·오경보율은 측정소 가리기 평가의 2024 테스트 결과입니다.
- 눈금 사이 장면은 화면 보간이며 "보간 화면"으로 표시됩니다. 미래 칸은 "예측"으로 표시됩니다.
- 인증키는 1단계에 필요 없습니다. 2단계 실시간 모드에서 `AIRKOREA_KEY`, `KMA_AUTH_KEY` 환경변수로만 읽습니다.
```

- [ ] **Step 5: 브라우저 최종 확인** (Task 9 Step 5 목록을 전체 저장소로 반복, 스크린샷 1장)

- [ ] **Step 6: 커밋과 푸시**

```bash
git add service/README.md
git commit -m "Document running the phase-1 map demo"
git push origin map-service
```

---

## 설계 대비 차이 (의도적)

- 실시간 리더(`AirKoreaAPI`, `KmaAsosAPI`)와 스케줄러, 설계의 `service/sources.py`는 2단계 범위라 넣지 않았다. 1단계 저장 자료는 `final/`의 `panel()`과 `load_asos()`를 그대로 쓴다.
- AOA 빗금 레이어 대신 클릭 팝업의 "신뢰도 낮음"(최근접 유효 측정소 > 30 km)으로 대신한다.
- 배경 지도는 로컬 PMTiles 대신 OpenFreeMap 스타일 URL을 쓴다. 발표장에 인터넷이 없으면 PMTiles 파일(다운로드 승인 필요)로 바꾼다.
