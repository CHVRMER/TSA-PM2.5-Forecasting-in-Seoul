# 측정소별 정적 지형·토지피복·해안 자료

`final/s04_terrain.py`가 쓰는 시간에 따라 변하지 않는 측정소 특성입니다. 원시 래스터(약 0.8 GB)는 저장소에 넣지 않고, 그 래스터로 **한 번 계산한 측정소별 표**만 포함합니다. 원시 타일 없이 `python -m final.s04_terrain`을 실행하면 이 표를 그대로 사용합니다(래스터로 다시 계산한 결과와 동일함을 확인).

| 파일 | 내용 |
|---|---|
| `terrain_station_kr.parquet` | 국내 568곳(고정 명부 전체) × `elev, relief_1km, relief_5km, slope_deg, urban_1km, green_1km, urban_3km, green_3km, coast_km` |
| `coastline_ne10m_korea.csv` | 한반도 주변(동경 122–133°, 북위 32–40°) 해안선 점 48,560개, 0.25 km 간격으로 보간. `config.RAW["coast"]` 기본값 |
| `make_coastline.py` | Natural Earth GeoJSON → 위 CSV 변환 |

| 열 | 정의 |
|---|---|
| `elev` | 측정소 좌표의 고도(m), DEM 최근접 화소 |
| `relief_1km`, `relief_5km` | 반경 1·5 km 원 안 격자점 고도의 표준편차(m) |
| `slope_deg` | 좌표 주변 ±약 50 m 고도차로 구한 경사(도) |
| `urban_*km`, `green_*km` | 반경 1·3 km 안 WorldCover 화소 중 건물지역(50) / 수목·관목·초지(10·20·30) 비율 |
| `coast_km` | 가장 가까운 해안선 점까지 거리(km). 10 km 이하이면 `stations_master.coastal = True` (568곳 중 235곳, 평가 120곳 중 44곳) |

요약(568곳): 고도 중앙값 38 m(최대 694 m), 경사 중앙값 2.6°, 반경 1 km 도시 비율 중앙값 0.52, 해안 거리 중앙값 15 km.

`coastal`은 명부를 고정한 뒤 붙인 설명 변수이며 평가 대상을 다시 뽑는 데 쓰지 않습니다. 좌표는 명부의 대표 좌표(2022년까지의 마지막 공식 스냅샷)입니다.

## 다시 만들기

```bash
# 원시 자료(저장소 밖)
#  DEM: https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N{lat}_00_E{lon}_00_DEM/...tif  (1°×1° 27장, 약 590 MB)
#  WorldCover: https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{N33,N36}{E123,E126,E129}_Map.tif (6장, 약 175 MB)
#  해안선: https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_coastline.geojson
pip install rasterio
python datasets/station_static/make_coastline.py path/to/ne_10m_coastline.geojson
TSA_DEM=path/to/dem TSA_LC=path/to/worldcover python -m final.s04_terrain
cp "$TSA_WORK/terrain_station.parquet" datasets/station_static/terrain_station_kr.parquet
```

## 출처·이용 조건

- **Copernicus DEM GLO-30**: © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved. 무료 이용, 출처 표시.
- **ESA WorldCover 10 m 2021 v200**: © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. CC BY 4.0.
- **Natural Earth 10m coastline**: 퍼블릭 도메인.
