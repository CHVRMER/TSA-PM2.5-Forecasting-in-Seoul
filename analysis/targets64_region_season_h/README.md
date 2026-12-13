# 과거 팀원 Common64 모델의 지역·계절 분석

기존 `outputs/`와 `RESULTS.md`는 교체 전 팀원 모델의 분석입니다. 현재 로컬 R1 결과가 아닙니다. [현재 R1 모델·계약](../../docs/LIGHTGBM_COMMON64_LOCAL_R1_20261213.md)을 우선 확인해 주세요. 기존 결과는 보존하며, 새 분석은 다른 결과 폴더에 저장합니다. 과거 전체 재현 기준은 커밋 `6a4ff14b94a1b4eef36cca0e4cf0b1de5f8dfb47`입니다.

현재 모델을 읽는 `run.py`의 R1 기본 출력은 `outputs_local_r1/`이며 `--out-dir`로 별도 경로를 지정할 수 있습니다. 과거 `outputs/`와 상위 `RESULTS.md`는 덮어쓰지 않습니다. `figs.py`는 과거 `outputs/`를 읽는 기존 그림 도구이므로 새 R1 그림 생성기로 간주하지 않습니다.
