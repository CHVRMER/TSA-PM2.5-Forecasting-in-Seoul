# PPT용 풍향·거리별 SHAP 비교

두 그림 모두 Arial, 전체 제목·해설·각주를 그림 안에 넣지 않았습니다.
기존 공식 R1의 검증된 결과 CSV만 읽고 원자료는 변경하지 않았습니다.

## 1. 전체 거리대·지평을 한 그림에: 차이의 forest plot

`wind_relative_SHAP_difference_all_distances_Arial.png` / `.svg` / `.pdf`

- 행: 목표와의 거리 0–5 / 5–15 / 15–30 / 30–50km.
- 색: h=0(회색), 3(하늘색), 6(녹색), 12(주황색).
- 가로축: 풍상측 I_net − 풍하측 I_net. SHAP 단위 µg/m³.
- 오른쪽은 풍상측 PM 셀에 대한 모델 의존도가 더 크다는 뜻입니다.
- 점별 95% 대응 CI. 빈 점은 CI가 0을 포함합니다.
- 두 SHAP의 CI를 서로 빼서 만든 구간이 아니라, 공식 결과의
  동일 날짜 블록 재표집을 사용한 **차이의 대응 CI**입니다.
- 비교량이 ΔMAE가 아니므로 오른쪽을 정확도 개선/입력의 실제 유용성으로
  해석하면 안 됩니다. 다른 제거 실험 그래프와 축 이름을 구분하세요.

## 2. 30–50km의 두 절대값을 비교

`upwind_downwind_30_50km_SHAP_Arial.png` / `.svg` / `.pdf`

- 행: h=0/3/6/12.
- 파랑: 풍상측, 회색: 풍하측. 각 점은 해당 그룹 I_net, 막대는 개별 CI입니다.
- 숫자는 I_net의 소수점 셋째 자리 반올림입니다.
- 두 값과 그 차이는 1번 그래프의 30–50km 행에 대응합니다.

## 공통 조건

- 2024 test, 최종 64곳, 연간, 지점 동일 가중.
- 원점 풍속 >=1.5m/s인 비약풍 사례. 원래 전체 평가 사례의 약 43.9%.
- 현재(lag0)·과거(lag1/3/6) PM을 그룹 안에서 먼저 합하고 절댓값을 취한 I_net.
- 기상학적 FROM 풍향에 대해 45° 셀의 중심을 기준으로 상대방향을 분류.
- 국내 PM 셀만 분석하며 중국 권역 입력은 포함하지 않습니다.
- 선택된 입력의 가용성·거리대 면적이 다르므로 이를 통제한 인과효과가 아닙니다.
- 1000회, 실제 정답 날짜의 7일 블록, 같은 날짜를 모든 지점·방향에 대응 재표집.
  CI는 다중 비교 보정 없는 점별 구간입니다.

발표 문구 예시:

> At three to six hours, upwind cells 30–50 kilometres away had higher SHAP
> importance than downwind cells. This describes model reliance, not an error reduction.

`plot_numbers.csv`에 그림의 원수치와 대응 CI, `audit.json`에 검산·원본 보존·폰트
정보를 기록했습니다. 새 학습·예측·SHAP 계산은 수행하지 않았습니다.
