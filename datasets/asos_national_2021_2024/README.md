# 전국 ASOS 2021–2024 전처리 데이터

이 폴더는 모델에서 실제로 읽는 **버전 관리된 기상 입력**입니다. 저장소를 clone/pull하면 Parquet 데이터와 메타데이터를 함께 받습니다. 별도 API 요청이나 인증키가 필요하지 않습니다. PM₂.₅ 원자료는 별도로 준비해야 합니다.

## 저장 위치와 구성

정식 저장소 상대 경로는 **`datasets/asos_national_2021_2024/`**입니다. 현재 학습 코드는 [`final/config.py`](../../final/config.py)의 `BUNDLED_ASOS`와 `RAW["asos"]`에서 이 위치를 기본으로 사용하며, [`final/s03_met.py`](../../final/s03_met.py)가 읽습니다. 작업 디렉터리를 옮겨도 저장소 위치를 기준으로 찾습니다.

```text
datasets/asos_national_2021_2024/
  stations/ASOS_<지점번호>_20210101_20241231.parquet  # 96개
  metadata_snapshot/stations.csv                     # 대표 메타데이터 96행
  metadata_snapshot/stations_history.csv             # 기간별 메타데이터 99행
  metadata_snapshot/source_metadata/                 # 당시 CSV·공식 페이지 사본
  metadata_snapshot/stations_source.json
  metadata_snapshot/source_run_manifest.json
  preprocessing_manifest.json                       # 원래 전처리 설정·코드 해시
  preprocessing_run_summary.json                    # 원래 생성 당시 집계
  quality_audit_20261206.json                        # 전체 파일 새 검증 결과
  schema.json                                       # 183열 이름·자료형
  DATA_DICTIONARY.md                                 # 변수·QC·강수 처리 설명
  dataset_manifest.json                             # 배포 파일별 크기·SHA-256
  verify_dataset.py                                 # 읽기 전용 무결성 검사
```

| 항목 | 값 |
|---|---|
| 기상 지점 수 | **96곳**; PM 평가 대상 120곳과는 다른 목록 |
| 기간 | KST 2021-01-01 00:00–2024-12-31 23:00 |
| 시간 간격 | 1시간; `time_kst`에 `Asia/Seoul` 시간대 내장 |
| 행 수 | 지점당 **35,064행**, 전체 **3,366,144행** |
| 열 수 | 지점마다 동일한 **183열**; 원본·QC·출처·파생 열 포함 |
| Parquet 합계 | **148,177,113바이트**(약 148 MB); 일반 Git 파일로 공유 |
| 원천 | 관측은 공공데이터포털 기상청 ASOS 시간자료 API, 관측소 이력은 기상자료개방포털 CSV |

행은 **지점×시각**입니다. 시간 격자를 맞추기 위해 만든 결측 행도 포함하므로 3,366,144개가 모두 유효 관측이라는 뜻은 아닙니다. `station_id`는 문자열이며, 모든 기상 변수를 한 지점 파일에 함께 저장합니다.

## 실행 연결 — Git Bash

저장소 루트에서 실행합니다. 기존 셸에 외부 경로 설정이 남아 있으면 해제하여 동봉 자료를 사용합니다.

```bash
unset TSA_ASOS TSA_ASOS_META
python -X utf8 datasets/asos_national_2021_2024/verify_dataset.py
python -X utf8 datasets/asos_national_2021_2024/verify_dataset.py --full

# PM 원자료 등 다른 입력은 별도 준비합니다. 전체 절차는 final/README.md 참조.
export TSA_DATA="C:/path/to/Revised_Project"
python -m final.s03_met
```

기본 해시 검사는 Python 표준 라이브러리만 사용하며, `--full`과 모델 로더에는 pandas·pyarrow가 필요합니다. 패키지는 [`requirements-local.txt`](../../requirements-local.txt)로 설치합니다.

다른 전처리 사본을 사용할 때만 `TSA_ASOS`를 지정합니다. `TSA_ASOS_META`를 생략하면 그 사본의 `metadata_snapshot/stations.csv`를 사용합니다. 외부 사본에 메타데이터가 없으면 경로를 명시하십시오. 외부 값에 동봉 메타데이터를 조용히 섞지 않습니다.

```bash
export TSA_ASOS="C:/path/to/ASOS_National_2021_2024_Training_20261205"
# 필요한 경우에만:
export TSA_ASOS_META="C:/path/to/stations.csv"
```

## 전처리와 모델에서의 사용

원본 문자열과 QC를 보존하고, 유효성 검사 뒤의 기온·습도·기압·풍속·풍향·강수·바람 성분을 별도 열로 저장했습니다. **QC 공란을 정상 코드 0으로 바꾸지 않습니다.** 값은 사용할 수 있어도 `*_unverified` 상태를 유지합니다. 강수 공란도 일괄 0이 아니라 조건을 만족한 경우에만 0으로 가정하고 표시합니다. 세부 기준은 [데이터 사전](DATA_DICTIONARY.md)을 따릅니다.

현재 `load_asos`는 필요한 열을 골라 읽고 원행 부재·운영 이력 공백 등을 마스킹합니다. 기온·습도·기압과 u/v 바람, 과거 3·6시간 강수를 정규화된 이름으로 연결합니다. **183열 모두가 모델 피처가 되는 것은 아닙니다.** `raw_*`·원본 경로·QC 상태 문자열은 감사용입니다.

전국 ASOS를 그대로 목표 지점의 센서로 사용하는 것이 아닙니다. 후속 기상 보간에서 목표 위치 1km 이내의 ASOS를 제외하며, 예측 원점 이후의 자료를 입력하지 않습니다. PM 관측소 LOSO와 ASOS 96곳 목록은 별개입니다. 2021–2022 학습·2023 설정 선택·2024 평가 규칙은 후속 모델 단계에 적용합니다.

이 파일의 전처리 정온 기준(0.4 m/s 이하)과 Wind-K의 약풍 선택 기준(현재 제안 1.5 m/s)은 서로 다른 용도입니다. 동봉 자료에는 ASOS에서 관측하지 않은 경계층 높이를 만들어 넣지 않았습니다.

## 확인한 품질과 재현 기록

2026-12-06 전체 96개를 다시 읽어 **원래 체크포인트의 SHA-256 일치, KST 시간 격자·중복·지점 코드·183열 스키마·역사적 좌표 매핑**을 검사했습니다. 결과는 [전체 감사](quality_audit_20261206.json)에 있습니다.

| 상태 | 개수 |
|---|---:|
| 원자료에 존재하는 행 | 3,356,832 |
| 원행이 없어 추가된 결측 시간 | 9,312 |
| 당시 메타데이터 이력 미확인 행 | 9,240 |
| 조건부 무강수 가정 0 | 1,715,136 |
| 원자료 숫자 0 | 103,139 |
| 정규 보고 시각 밖의 강수 숫자 | 33 |

원행 누락·이력 미확인 행은 지점 **181**에 있습니다. 강수 관련 집계는 원래 보고 구간의 기록 수이며, 3시간·6시간 완전 누적량의 유효 개수와 다릅니다.

`preprocessing_run_summary.json`의 `checksum_verified=false`는 **생성 당시** 기록을 그대로 보존한 값입니다. 이번 새 감사에서는 `checksum_verified_fresh=true`이며 배포 검사도 별도로 실행했습니다. 원본 요약을 사후 수정하지 않았습니다.

배포 manifest의 경로는 모두 이 폴더 기준 상대 경로입니다. 원래 전처리 manifest·API 실행 기록의 로컬 절대 경로는 **과거 생성 이력**이며 현재 읽기 경로가 아닙니다. 원본은 다음 위치에 보존하고, Parquet 바이트는 변경하지 않았습니다.

```text
C:/Users/kimjy/Desktop/Time Series Analysis/Project/Revised_Project/Dataset/ASOS_National_2021_2024_Training_20261205
```

원본 API 월별 압축 파일·인증키·실행 잠금·관측소별 재개 체크포인트는 이 배포에 포함하지 않습니다. 동봉 manifest로 배포된 입력의 무결성을 검증할 수 있으며, 원천 파일부터의 전처리 재개는 별도 원본 폴더와 전처리 도구가 필요합니다.

## 출처

관측·메타데이터의 제공자는 **기상청**입니다. 이 저장소는 팀의 전처리 산출물을 공유하며 기상청 원자료의 이용 조건을 대체하지 않습니다. 수집 당시 출처·분류·이력 기준은 [`stations_source.json`](metadata_snapshot/stations_source.json)에 보존했습니다.

- [공공데이터포털 ASOS 시간자료 API](https://www.data.go.kr/data/15057210/openapi.do)
- [기상자료개방포털 ASOS 설명](https://data.kma.go.kr/data/grnd/selectAsosRltmList.do?pgmNo=36)
- [기상자료개방포털 관측소 정보](https://data.kma.go.kr/tmeta/stn/selectStnList.do?pgmNo=123)
