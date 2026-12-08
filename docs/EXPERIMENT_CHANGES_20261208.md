# 2026-12-08 확정 변경 — 팀원·AI용 요약

현재 전국 LOSO 전체 실행은 완료되지 않았습니다. 아래 변경은 실용성과 계산량을 위한 실험 설계/코드 변경이며, 완료된 LOSO 대비 성능 개선 결과가 아닙니다.

| 요청 | 반영 문서/자료 | 실제 구현 |
|---|---|---|
| 평가 대상 12곳과 선정 이유 | [선정 설명](EVALUATION_TARGETS_12_20261208.md), [고정 CSV](../cohorts/evaluation-subsets/common12-gangdong-20261208/evaluation_targets_12.csv) | [기본 대상](../final/common_protocol.py), CSV/코드 일치 회귀 |
| 반복 내부 검증의 효율화 | [이유·방법·기대 효과](DCRNN_EFFICIENCY_20261208.md) | [선택 결과 공유](../final/shared_graph_epochs.py) |
| LOSO 반복 대신 공통 DCRNN | [전환 이유·작동 방식·한계](DCRNN_COMMON_MODEL_20261208.md) | [학습](../final/experiments.py), [공통 순차 실행](../scripts/run_dcrnn_common_sequence.py) |

## 유지 사항

- 고정 120곳은 부모 명부이며 새 주 평가 12곳은 별도 부분집합입니다. 국내 입력 후보 504곳과 원자료는 유지합니다.
- DCRNN 학습에는 12곳을 라벨/PM 이웃에서 모두 제외합니다. 평가에서는 현재 목표만 제외하며 다른 11곳은 사용 가능합니다.
- 2021–2022 train → 내부 2023 검증에서 설정/epoch 선택 → 2021–2023 최종 재학습 → 2024 재평가. 목표 12곳의 정답으로 epoch를 고르지 않습니다.
- K64 전체 validation/test/Drive ZIP 검증 → K32, Local-Full 한 번, seed 11, h=0/3/6/12, patience=5.
- model/optimizer/epoch/RNG 재개, 검증된 Drive 백업·오류 보고·디스크 보호를 유지합니다. Optimized-K는 보류합니다.
- A/B/C의 기본 실행 방식을 자동 변경하지 않았습니다. 모델 간 직접 비교 전 프로토콜을 맞춥니다.

## 실행 진입점

새 Vast 서버는 PyTorch/CUDA·필수 패키지·rclone 인증을 준비한 후 [실행 안내](../final/README.md)의 새 공통 결과/Drive 경로를 설정합니다.

```bash
# 새 서버: 준비 입력 생성까지 포함
python -u -X utf8 scripts/run_dcrnn_common_sequence.py --ks 64 32 --prepare

# 같은 서버에서 준비 완료 후 중단 재개
bash scripts/run_common12_gangdong.sh
```

LOSO용 `scripts/run_dcrnn_sequence.py`는 이전 실행 방식으로 남아 있습니다. 새 주 실험에는 common 실행 진입점을 사용합니다. 실제 성능 결과는 아직 이 변경에 포함하지 않습니다. [코드 검증 범위](../final/VALIDATION_COMMON12_20261208.json)는 CPU·오프라인 Drive 회귀이며 실제 Vast GPU/개인 Drive 실험과 구분합니다.
