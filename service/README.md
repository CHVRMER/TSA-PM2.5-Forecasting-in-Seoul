# PM2.5 지도 서비스 (1단계 데모)

측정소 실측(점)과 미측정 지역의 모델 추정·예측(10 km 격자 칸)을 한 지도에 보여 줍니다. 시간 슬라이더로 기준 시각을 옮기고, 현재 / +3h / +6h / +12h를 고릅니다. 지도를 클릭하면 그 위치의 지평별 중앙값과 80% 구간(q10–q90), 최근접 측정소 거리를 보여 줍니다.

설계 원안은 [docs/map-service/design.md](../docs/map-service/design.md)입니다. 이 구현은 그중 1단계를 가장 작게 만든 것입니다.

| 항목 | 이 구현 |
|---|---|
| 지도 모델 | LightGBM 분위수(q10·q50·q90) × 지평 0·3·6·12, `nearest_k8` cells 피처. 2021–23년 국내 입력 측정소 504곳 전부로 학습(학습 기준 시각은 6시간 간격) |
| 격자 | `final.unmonitored.make_grid` 10 km, 측정소에서 30 km 넘게 떨어진 칸은 제외 |
| 기간 | 2024-12-18 00시 – 2024-12-31 21시, 3시간 간격 기준 시각 (`--start`, `--end`로 변경) |
| 측정소 점 | `panel.npz`의 1시간 실측 |
| 화면 | Leaflet + OpenStreetMap 타일(인터넷 필요). 칸 색은 에어코리아 등급 경계(15 / 35 / 75)를 잇는 연속 색 |
| 실시간 | 2단계. 에어코리아·기상청 키는 `AIRKOREA_KEY`, `KMA_AUTH_KEY` 환경변수로만 읽게 할 예정이며 아직 구현하지 않았습니다 |

**정직성 주의:** 지도 모델은 2024 이전 모든 측정소로 학습했으므로 2024 화면은 성능 평가가 아닙니다. 성능은 [12곳 공통 방식 분석](../docs/ANALYSIS_COMMON12_20261211.md)을 보세요. 격자 칸에는 측정소용 지형 값이 없어 결측으로 들어갑니다(0으로 채우지 않음). 50 km 안에 측정소가 없으면 값을 비웁니다.

## 만들기

저장소(`service/store/`, 커밋하지 않음)는 모델·격자·예측장·측정소 값을 담습니다.

```bash
# Modal (권장: 피처 캐시 약 3 GB, 메모리 30 GB 이상 필요)
modal run --detach scripts/modal_c.py::map_store --start 2024-12-18 --end 2024-12-31 --km 10
modal volume get tsa-c service_store service/store

# 로컬 (디스크·메모리가 충분할 때)
TSA_WORK=work/asos_final_v3 python -X utf8 -m service.build all --workers 3
```

## 실행

```bash
python -m uvicorn service.app:app --port 8000
# 브라우저에서 http://localhost:8000
```

API: `/api/meta`, `/api/field?origin=&h=`, `/api/stations?time=`, `/api/point?lon=&lat=&origin=` (설명은 `service/app.py` 머리말).

테스트: `python -m unittest service.test_app` (합성 저장소로 네 요청 확인).
