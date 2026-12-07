# PM₂.₅ 원자료 2021–2024 (국내 + 중국)

`final/s01_data.py`와 `final/cohort.py`가 읽는 PM₂.₅ 가공 자료입니다. 팀 공유 폴더 `data_v5`(2026-11-08 가공본)에서 **필요한 폴더만 바이트 그대로** 복사했습니다. `final/config.py`의 `DATA` 기본값이 이 폴더이므로 `TSA_DATA`를 지정하지 않아도 됩니다. 다른 사본을 쓸 때만 `TSA_DATA`로 바꿉니다.

| 경로 | 내용 | 크기 |
|---|---|---|
| `Dataset/Korea_National_2021_2024/` | 에어코리아 도시대기·교외대기·국가배경 **573곳**, 시간별 19,400,865행(유효 94.7%), 연도별 공식 측정소 스냅샷 | 약 20 MB |
| `Dataset/China/` | 중국 48곳 후보, 시간별 1,683,072행 | 약 19 MB |
| `Dataset/China_Border_Proxy/` | 접경 도시 13곳, 455,832행 | 약 2 MB |
| `Dataset/China_East/` | 동부 도시 30곳, 1,051,920행 | 약 3 MB |
| `Model/Common/Regional_Experiments_20261107/` | `station_registry.csv`·`regions.json`(중국 3권역 정의) | 0.2 MB |

`s01_data`는 이 가운데 고정 명부의 국내 568곳과 서울 기준 거리 안의 중국 **21곳**(랴오닝 14·산둥 5·지린 2)을 패널로 만듭니다. 각 폴더의 README에 열 정의·품질 플래그(`pm25_flag`: 0 유효, 1 공란, 5 음수 …)·변환 규칙이 있습니다. 결측 대체는 하지 않았습니다.

## 무결성

`dataset_manifest.json`에 파일별 크기·SHA-256이 있습니다. `.gitattributes`로 줄바꿈 변환을 막았습니다.

```bash
python - <<'EOF'
import hashlib, json, pathlib
r = pathlib.Path("datasets/pm25_2021_2024")
bad = [f["path"] for f in json.load(open(r / "dataset_manifest.json", encoding="utf-8"))["files"]
       if hashlib.sha256((r / f["path"]).read_bytes()).hexdigest() != f["sha256"]]
print("OK" if not bad else bad)
EOF
```

`source_registry.csv`·`sources.json`의 로컬 절대 경로는 원 가공자의 생성 기록이며 현재 읽기 경로가 아닙니다.

## 출처

- 국내: 한국환경공단 **에어코리아** 확정 측정자료(연간 ZIP). 공공누리 제1유형, 출처 표시.
- 중국: 중국 환경감측총참(CNEMC) 공개 실시간 자료를 모은 [quotsoft.net](https://quotsoft.net/air/) 아카이브. 원 제공자의 재배포 조건이 명시돼 있지 않으므로 연구·교육 목적으로만 사용하고, 문제가 되면 이 폴더(중국 3종)를 저장소에서 빼고 `TSA_DATA`로 연결합니다.
