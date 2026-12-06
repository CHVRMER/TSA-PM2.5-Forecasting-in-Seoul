# ASOS 데이터 사전

정식 위치·실행 방법은 [README](README.md), **전체 183열의 정확한 순서와 Arrow 자료형**은 [schema.json](schema.json)을 따릅니다. 아래는 현재 학습과 품질 판단에 필요한 열을 설명합니다.

## 키·운영 이력

| 열 | 의미 |
|---|---|
| `time_kst` | 시간대가 내장된 KST 시각; 시간당 한 행 |
| `station_id` | 기상청 ASOS 지점 코드 문자열 |
| `source_row_present` | 원천 시간자료 행이 실제 존재하는지; false이면 관측값을 생성하지 않음 |
| `station_operating` | 해당 시각을 포괄하는 관측소 메타데이터 이력이 있는지 |
| `station_metadata_unknown` | 해당 시각의 운영·위치 이력을 확인하지 못했는지 |
| `longitude`, `latitude`, `elevation_m` | 당시 이력에 매핑한 경도·위도(도)·고도(m); 최신 좌표로 과거를 역채우지 않음 |
| `station_history_id` | 원본 관측소 이력의 레코드 식별 번호 |
| `metadata_valid_from`, `metadata_valid_to`, `metadata_station_name` | 적용한 이력의 유효기간·관측소명 |
| `raw_*` | 원래 문자열·QC·원본 월/파일/SHA-256; 감사용 보존 |

`metadata_snapshot/stations.csv`는 96개 지점의 대표 목록입니다. 과거 위치를 확인할 때는 99개 기록의 `stations_history.csv`와 행별 좌표를 사용합니다. 운영 이력의 시작일은 실제 최초 시간관측일과 같다고 보장하지 않습니다.

## 기상 수치

| 정리한 열 | 원천 약어 | 단위 | 전처리 기본 허용 범위 |
|---|---|---|---|
| `temperature_c` | ta | °C | −80–60 |
| `dewpoint_c` | td | °C | −100–60 |
| `relative_humidity_pct` | hm | % | 0–100 |
| `wind_speed_mps` | ws | m/s | 0–150 |
| `wind_direction_deg` | wd | 도, 불어오는 방향 | 0–360, 정온 코드 별도 처리 |
| `station_pressure_hpa` | pa | hPa | 300–1,100 |
| `sea_level_pressure_hpa` | ps | hPa | 800–1,100 |
| `rain_reported_mm` | rn | mm, 원래 보고 구간 | 0–2,000 |

명시적 결측 코드·비수치·무한값·범위 밖 값은 NaN으로 표시합니다. 표의 범위는 보수적 입력 검사이며 기후학적 극값 판정이나 이상치 절단 기준이 아닙니다. 강수의 보고 구간은 모든 행에서 1시간이 아닙니다.

`final.s03_met`의 현재 연결은 `t2m`, `rh2m`, `psfc`, `mslp`, `u10`, `v10`, `prcp`(과거 3시간), `prcp6h`(과거 6시간)입니다. 이슬점 등 보존된 열이 모두 최종 피처로 사용되는 것은 아닙니다.

## QC와 값 상태

각 원천 약어 `ta/td/hm/ws/wd/pa/ps/rn`마다 다음 상태 열을 함께 저장합니다.

| 열 접미사 | 의미 |
|---|---|
| `*_valid` | 유한한 수치·범위 검사와 QC 거절 검사를 통과했는지; QC 0만 의미하지 않음 |
| `*_unverified` | 사용 가능한 값이지만 QC 공란 또는 QC 필드 미제공인지 |
| `*_raw_missing` | 원행과 값 열은 있으나 값이 공란인지 |
| `*_source_field_absent` | 원자료에 해당 값 필드 자체가 없는지 |
| `*_qc_field_absent` | QC 별칭 두 열 모두 없거나 미제공으로 표시됐는지 |
| `*_qc_code` | `Qcflag`/`Qcflg` 별칭에서 읽고 정규화한 코드 |
| `*_qc_alias_conflict` | 두 QC 별칭에 서로 다른 비공란 코드가 있는지 |
| `*_qc_status`, `*_value_status` | 사용·거절·결측의 상세 사유 문자열 |

QC 숫자 0은 `passed_0`, 공란은 `blank_unverified`, QC 필드 없음은 `field_absent_unverified`로 구분합니다. QC 1·9·알 수 없는 코드·별칭 충돌은 해당 변수만 NaN 처리합니다. 공란 QC의 수치를 사용할 수는 있지만 **정상 확인과 동일하게 해석하지 않습니다**. 이 배포에서 이슬점 QC는 전량 미제공이며 대부분의 다른 유효값도 QC 공란입니다.

`*_value_status`에는 `valid_qc0`, `valid_unverified`, `valid_qc_field_absent`, `value_missing`, `value_field_absent`, `row_absent`, `qc_rejected`, `sentinel`, `outside_domain`, `non_numeric_or_non_finite` 등이 있습니다. 풍향에는 정온 코드 불일치 사유도 있습니다.

## 바람 파생값

| 열 | 정의 |
|---|---|
| `wind_u_mps` | 동쪽 양수, `−풍속×sin(불어오는 풍향)` |
| `wind_v_mps` | 북쪽 양수, `−풍속×cos(불어오는 풍향)` |
| `westerly_component_mps` | `+u`; 양수이면 서→동 성분 |
| `wind_calm` | 전처리 기준 풍속 0.4 m/s 이하; 이때 u/v=0 |
| `wind_direction_calm_code` | 원천 풍향의 정온 코드 여부 |
| `wind_direction_inconsistent` | 정온이 아닌 풍속에 정온 풍향 코드 등 불일치 |
| `wind_vector_unknown` | 유효한 바람 벡터를 만들 수 없는지 |

현재 파이프라인은 u/v 성분을 보간한 뒤 풍향을 계산합니다. 359°와 1°를 단순 평균하여 180°로 만들지 않습니다.

## 강수 보고 구간과 조건부 0

이 배포의 정책은 `conditional_zero`입니다. 정규 보고 시각·원행 존재·운영 이력·강수 QC 공란 필드 존재·다른 기상변수의 유효성 조건을 **모두** 만족한 공란만 무강수 0으로 가정합니다. 기온·습도·풍속·현지기압 중 3개 이상이 유효해야 하며 겨울 3시간 구간은 해당 과거 3개 시간 모두 조건을 만족해야 합니다. 미래 보고값을 사용하지 않습니다.

전처리 규칙상 11–3월은 정규 3시간 보고, 4–10월은 1시간 보고입니다. 00시는 전 관측일 24시에 해당하므로 계절 경계도 관측일 기준입니다. 겨울 3시간량을 세 개의 시간별 양으로 나누거나 복사하지 않습니다. 정규 시각 밖 강수 숫자 33건은 원본을 보존하되 구간 미확정으로 표시합니다.

| 열·패턴 | 의미 |
|---|---|
| `rain_observational_date` | 보고 구간 판정에 사용한 관측일 |
| `rain_expected_interval_hours`, `rain_native_interval_hours` | 예정/채택한 원래 보고 구간 길이 |
| `rain_scheduled_time`, `rain_interval_unknown`, `rain_numeric_off_schedule` | 정규 보고·구간 미확정·비정규 숫자 구분 |
| `rain_reported_zero` | 원자료에 유효 숫자 0이 명시됐는지 |
| `rain_assumed_zero_eligible`, `rain_assumed_zero` | 조건부 0 적격/실제 적용 여부 |
| `rain_other_weather_valid_count`, `rain_interval_context_supported` | 조건부 0을 지지한 다른 변수·과거 구간 상태 |
| `rain_native_mm` | 원래 보고 구간의 양; 조건부 0 포함 |
| `rain_native_mm_strict` | 조건부 0을 넣지 않은 원래 구간의 양 |
| `rain_3h_mm`, `rain_6h_mm` | 시각 t에서 끝나는 과거 3·6시간 **완전 합계**; 불완전 구간은 NaN |
| `rain_*h_mm_strict` | 조건부 0을 제외한 완전 합계 |
| `rain_*h_coverage_hours`, `rain_*h_complete` | 확보된 구간 시간 수·완전성; strict 대응 열 별도 존재 |
| `rain_*h_partial_native_sum_mm`, `rain_*h_partial_reported_sum_mm` | 일부 구간만 확보된 부분합; 완전 합계 대신 사용하지 않음 |
| `rain_*h_assumed_zero_interval_count` | 합계에 포함된 조건부 0의 보고 구간 수 |
| `rain_*h_unknown_interval` | 해당 과거 집계 구간 안에 미확정 보고 구간이 있는지 |

요청 시작부에는 앞선 자료가 없어 완전 누적량을 보수적으로 비웁니다. 조건부 0의 가정 여부를 비교할 때는 `*_mm_strict`뿐 아니라 strict coverage·complete도 함께 사용하십시오. 파일의 NaN을 새로 일괄 0으로 채우지 않습니다. 수치 0은 유효값이며 LightGBM에서 결측으로 설정하지 않습니다.
