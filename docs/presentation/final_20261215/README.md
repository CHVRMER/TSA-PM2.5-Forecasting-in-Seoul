# 최종 발표 자료 — 2026-12-15

사용자가 지정한 최종 [TEAM06 Final sample.pptx](<TEAM06 Final sample.pptx>) 원본 44장을 그대로 보관합니다.
이전에 언급한 TEAM06 Final.pptx 및 이전 sample 사본은 이 묶음의 입력이 아닙니다.
PPT의 원문은 발표 기록이며, 엄밀한 해석·범위는 아래 연구 해석 메모와 확정 실험 계약을 함께 확인하세요.

## 바로 보기

| 자료 | 경로 |
|---|---|
| 최종 PPT | [44장 원본](<TEAM06 Final sample.pptx>) |
| 준비한 영어 대본 15–25 | [대본](SPEAKER_NOTES_15_25_EN.md) |
| 발표 해석·질의응답 핵심 | [연구 해석 메모](RESEARCH_INTERPRETATION_KO.md) |
| 최종 Arial 지역·두 계절 히트맵 | [PNG](artifacts/R1_Region_Season_Arial_20pt_20261214/region_season_Arial_20pt.png) · [SVG](artifacts/R1_Region_Season_Arial_20pt_20261214/region_season_Arial_20pt.svg) |
| Standard IDW 기준선 비교 — 왼쪽 여백 축소 최종본 | [PNG](artifacts/IDW_Baseline_Comparison_Arial_20261215/modified_idw_comparison_Arial_baseline_top_compact.png) · [SVG](artifacts/IDW_Baseline_Comparison_Arial_20261215/modified_idw_comparison_Arial_baseline_top_compact.svg) |
| 30–50km 풍상·풍하, 추운/따뜻한 계절 | [PNG](../../../analysis/targets64_wind_distance_shap_20261215/figures/cold_warm/upwind_downwind_30_50km_cold_warm_Arial.png) · [SVG](../../../analysis/targets64_wind_distance_shap_20261215/figures/cold_warm/upwind_downwind_30_50km_cold_warm_Arial.svg) |
| 네 거리대 풍상−풍하 차이와 구간 | [PNG](../../../analysis/targets64_wind_distance_shap_20261215/figures/distance_cold_warm/SHAP_difference_distances_cold_warm_Arial.png) · [SVG](../../../analysis/targets64_wind_distance_shap_20261215/figures/distance_cold_warm/SHAP_difference_distances_cold_warm_Arial.svg) |
| 64곳 영문 권역별 표 | [명부](artifacts/Targets64_English_Regional_Tables_20261215/targets64_regional_EN.md) |
| 사계절·SHAP·제거 연결 대안 그림 | [자료](artifacts/R1_FourSeason_ThreeCharts_20261214/README.md) |
| 국내외 불균형 발표 대안 그림 | [자료](artifacts/R1_Network_Imbalance_PPT_20261214/README.md) |
| h0/h12 개별 사계절 히트맵 | [자료](artifacts/R1_Separate_Heatmaps_20261214/README.md) |
| 새 SHAP 집계 원수치·완료 증거·원 실행 코드 | [분석 묶음](../../../analysis/targets64_wind_distance_shap_20261215/README.md) |

## 원본 수치와 구분

- [Common12 공통 2024 test 전체 모델 비교](../../../analysis/common12_model_comparison_20261214/README.md)
- [Common64 로컬 R1 세 후속 실험](../../../analysis/local_r1_common64/README.md)
- [SHAP 공통 지점 계절 대조 보정](../../../analysis/targets64_shap_20261213/local_R1/common_sites/README.md)
- [실험 통제 조건](../../EXPERIMENT_CONTROLS_COMMON64_R1_20261213.md)

## 보존·재현 범위

`artifacts/`에는 최종 그림, 대응 숫자·감사 기록, 생성 당시 스크립트를 보존합니다.
생성 스크립트와 원 감사 JSON은 원 실행 기록으로, 당시 Windows 절대 경로·폰트 위치·형제 output 폴더 배치를 포함할 수 있습니다.
모든 스크립트가 다른 OS에서 즉시 실행된다는 뜻은 아닙니다. 경로를 조정할 때는 별도 작업 사본에서 수행하세요.
특히 IDW 최종 그림을 재생성할 때는 `make_chart.py --compact`를 사용한 기록입니다.

기존 모델·예측·SHAP 원표와 완료 계약은 변경하지 않았습니다.
로컬 `service/` 코드, `service/store/`, 지도 배포 설정, 인증 정보, 학습 캐시·파일럿·중복 ZIP은 이 추가 게시에서 제외합니다.
지도 관련 스크린샷과 설명은 사용자 지정 PPT 안의 발표 기록으로만 포함합니다.
`archive_manifest.json`은 이 묶음 및 새 SHAP 묶음의 파일 SHA-256과 출처를 기록합니다.
