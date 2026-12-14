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
# 실제로 만든 방법: RunPod CPU Pod (vCPU 16, RAM 32 GB, Python 3.11), 전체 약 40분
#   모델 학습 시 메모리 최대 약 27 GB. RAM 32 GB 미만이면 강제 종료됨
TSA_WORK=work/shared_prepared_inputs python -X utf8 -m service.build model --workers 6
TSA_WORK=work/shared_prepared_inputs python -X utf8 -m service.build grid --km 10
TSA_WORK=work/shared_prepared_inputs OMP_NUM_THREADS=1 python -X utf8 -m service.build fields --workers 10
TSA_WORK=work/shared_prepared_inputs python -X utf8 -m service.build merge
TSA_WORK=work/shared_prepared_inputs python -X utf8 -m service.build stations
TSA_WORK=work/shared_prepared_inputs python -X utf8 -m service.build r1      # 팀 공식 R1 예측(평가 64곳)을 ■ 지점으로

# 격자 예측을 여러 기계에 나누려면 fields --part i/n 을 n번 돌린 뒤 merge
# (Modal: modal run scripts/modal_c.py::map_store. 선점 회수가 잦아 이번에는 쓰지 않음)
```

`work/shared_prepared_inputs`는 [공유 준비 입력 ZIP](https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul/releases/download/lightgbm-handoff-20261210/lightgbm_prepared_inputs_20261210.zip)을 푼 폴더입니다. 저장소 크기는 약 34 MB(model.pkl 30 MB 포함)입니다.

## 실시간 갱신 (2단계, 로컬)

`service/live.py`가 매시 20분에 에어코리아(전국 실시간 1회 호출)와 기상청 ASOS(최근 78시간 1회 호출)를 받아, 최신 시각 하나의 격자 추정·예측을 `service/store/live/latest.npz`에 씁니다. 인증키는 환경변수로만 읽습니다.

```powershell
$env:AIRKOREA_KEY = "<공공데이터포털 일반 인증키>"; $env:KMA_AUTH_KEY = "<API허브 인증키>"
$env:TSA_LIVE_SRC = "work/shared_prepared_inputs"     # stations_master·pairs_kr·terrain·panel 키를 복사해 올 폴더
python -X utf8 -m service.live loop
```

- 기존 피처 코드(`final/`)를 고치지 않고, 이 프로세스 안에서만 시간축을 최근 72시간으로 바꿔 씁니다.
- 지연 특징(최대 24시간)이 차려면 하루 동안 수집해야 하므로 발표 전날부터 켜 둡니다. `status.json`의 `lags_complete`로 확인합니다.
- 강수는 시간별 RN으로 3·6시간 누적을 다시 만듭니다(빈칸 = 강수 없음, 감사 자료와 같은 규칙). 감사 자료의 QC 플래그는 실시간 자료에 없습니다.
- 오프라인 점검(2024-12-31 21시를 저장 자료로 재현, 10 km 격자): 6 프로세스로 약 3분, 같은 시각 배치 결과와 중앙값 10.5 대 10.6 µg/m³.

## 실행

```bash
python -m uvicorn service.app:app --port 8000
# 브라우저에서 http://localhost:8000
```

API: `/api/meta`, `/api/field?origin=&h=&band=q10|q50|q90`, `/api/stations?time=`, `/api/point?lon=&lat=&origin=` (설명은 `service/app.py` 머리말).

테스트: `python -m unittest service.test_app` (합성 저장소로 네 요청 확인).

### KR 지도 모델 점검 (2024, 평가 64곳, 학습 제외)

`model_kr.pkl`(중국 입력 없음, R1과 같은 440곳 학습)을 2024 평가 64곳에서 채점한 결과입니다. 측정소 균등 MAE이고, 기준선은 IDW(h0)와 공간 지속(h3–12)입니다.

| h | KR 모델 | 기준선 | KR/기준선 | R1 | KR/R1 | 80% 구간 포함률 |
|---|---|---|---|---|---|---|
| 0 | 4.10 | 4.05 | 1.013 | 4.06 | 1.010 | 0.73 |
| 3 | 4.74 | 5.01 | 0.946 | 4.67 | 1.016 | 0.75 |
| 6 | 5.51 | 6.03 | 0.913 | 5.50 | 1.002 | 0.75 |
| 12 | 6.48 | 7.28 | 0.890 | 6.56 | 0.988 | 0.73 |

중국 입력을 빼도 R1과 1–2% 안에서 같아, 실시간 지도에 써도 정확도 손해가 거의 없습니다. 80% 구간은 실제로 73–75%만 덮으므로 조금 좁습니다.

### 공개 링크로 띄우기 (이 PC + Cloudflare 임시 터널)

```powershell
$env:AIRKOREA_KEY = "<에어코리아 키>"; $env:KMA_AUTH_KEY = "<기상청 키>"   # 이 창에서만, 파일에 쓰지 않음
powershell -ExecutionPolicy Bypass -File service\start_demo.ps1            # 실시간 갱신 없이: -NoLive
```

서버(127.0.0.1:8000), 매시 실시간 갱신, `cloudflared` 임시 터널을 함께 켜고 `https://….trycloudflare.com` 주소를 출력합니다. 창을 닫으면 모두 멈추고, 주소는 켤 때마다 바뀝니다. 계정 없는 임시 터널이라 가동 보장이 없고, 429가 나면 스크립트가 기다렸다 다시 시도합니다. 켜 둔 동안 PC 절전을 끄세요. 로그는 `service/store/demo_logs/`.

### Cloudflare Pages 배포 (켜 둘 기계 없이, 매시 실시간)

GitHub Actions가 매시 25분에 실시간 시각 하나를 계산하고(`service.live once`), 지도 전체를 정적 파일로 내보내(`service.export_static`) Cloudflare Pages에 다시 올립니다. 화면 디자인은 서버판과 같고 값도 같은 API 함수에서 나옵니다. 워크플로: [`.github/workflows/map-pages.yml`](../.github/workflows/map-pages.yml).

- **빠지는 기능:** 센서 끄기 비교(서버 계산 필요). 정적판에서는 버튼과 차이 레이어를 숨깁니다.
- **저장소 자료:** `service/store/`는 커밋하지 않고, 릴리스 `map-store-20261214`의 `map_store.zip`(약 390 MB: `fields.npz`, `stations.npz`, `grid.parquet`, `meta.json`, `model_kr.pkl`, `r1_points.npz`, `inputs/` 실시간용 측정소 표·키)으로 받습니다. 첫 실행에서만 내려받고 이후는 Actions 캐시를 씁니다. 저장소를 다시 만들면 새 태그로 올리고 `MAP_STORE_TAG` 변수를 바꿉니다.
- **실측 이력(최근 96시간):** 직전 배포본의 `live/pm.parquet`를 내려받아 이어 갑니다. 처음 하루는 지연 특징이 비어 화면에 경고가 뜹니다.

팀원(도메인 소유자) 설정 순서:

1. Cloudflare 대시보드 → Workers & Pages → Pages 프로젝트를 만들거나, 로컬에서 `npx wrangler pages project create <이름> --production-branch main`.
2. Cloudflare API 토큰 만들기(권한: Account → Cloudflare Pages → Edit)와 Account ID 확인.
3. GitHub 저장소 Settings → Secrets and variables → Actions
   - Secrets: `AIRKOREA_KEY`(공공데이터포털 일반 인증키), `KMA_AUTH_KEY`(기상청 API허브), `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`
   - Variables: `PAGES_PROJECT`(1의 이름, 없으면 워크플로가 건너뜀), `SITE_URL`(사용자 도메인을 붙였으면 `https://지도.팀도메인`, 기본 `https://<이름>.pages.dev`)
4. Actions 탭 → map-pages → Run workflow로 첫 배포(지도 2,929장 파일 업로드 포함 약 20–30분). 이후 매시 자동.
5. Pages 프로젝트 → Custom domains에서 팀 도메인(예: `pm25.팀도메인`)을 연결.

주의: 예약 실행은 정각보다 몇 분–수십 분 늦을 수 있고, 저장소에 60일간 활동이 없으면 GitHub가 예약 실행을 끕니다(Actions 탭에서 다시 켜기). 실시간 계산(5 km 격자 6,538칸)은 Actions 러너에서 15–20분쯤 걸립니다. 키는 Secrets에만 두고 파일·로그에 쓰지 않습니다. 로컬 확인: `python -X utf8 -m service.export_static --out site` 후 `python -m http.server -d site`.
