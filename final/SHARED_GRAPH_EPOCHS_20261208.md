# DCRNN 내부 epoch 선택 공유 — 2026-12-08

이 문서는 공통 모델 전환 전 LOSO 반복의 내부 선택을 효율화한 구현 기록입니다. 현재 DCRNN 주 실행은 [공통 모델](COMMON_DCRNN_20261208.md)이며, [기대 효과와 중복 계산 주의](../docs/DCRNN_EFFICIENCY_20261208.md)를 확인합니다. 아래 LOSO 유지 설명은 이전 요청 단계의 범위이며 완료된 LOSO 실험 결과가 있다는 뜻이 아닙니다.

엄격한 LOSO, K=32·64, 시드 11, h=0/3/6/12, 2021–2022 학습·2023 내부 검증·2021–2023 최종 재학습·2024 평가를 유지합니다. **patience=5**, 최대 내부 학습 30 epoch, batch size 256, 학습률·모델·48시간 창·드롭아웃은 바꾸지 않습니다. 이 기능은 C/D의 내부 epoch 선택에만 적용하며 A/B와 s08을 변경하지 않습니다.

## 공유하는 것과 공유하지 않는 것

- 공유: 설정·K·시드·지평·내부 학습/검증/제외 지점·입력 파일 내용·특징 서명·모델 설정·fit 인수·소프트웨어 버전이 같은 **내부 검증의 최적 epoch 수**.
- 별도 유지: 각 목표의 LOSO 학습 자료, 외부 val/final 모델 가중치·optimizer·epoch 체크포인트·예측·성능 평가. 중랑구 가중치를 강동구에 쓰지 않습니다.
- 평가 지점 수를 줄여도 고정 120곳 명부와 내부 공간 검증은 다시 뽑지 않습니다. 같은 내부 분할이면 선택한 12곳 모두 한 선택 결과를 사용합니다. 분할이 다르면 자동으로 분리합니다.
- 기존 지점별 검증 기록이 있으면 그 기록을 우선 보존합니다. 다른 지점의 신규 선택에는 같은 내부 분할에서 나온 검토된 기존 선택을 공유할 수 있습니다. GPU 비결정성 등으로 과거 지점별 선택이 다르더라도 이미 완료한 모델·예측을 덮어써서 통일하지 않습니다.

현재 고정 명부의 12개 지점을 확인했을 때 내부 학습 307곳·검증 77곳·제외 197곳이 모두 같았습니다. 다섯 설정에 같은 구조가 적용되므로 내부 선택 학습은 최대 60번에서 5번으로 줄일 수 있습니다. 외부 재학습은 목표마다 유지합니다. 180→125는 이론적 fit 횟수이며 실제 시간 감소율이나 GPU 성능 측정 결과가 아닙니다.

## 저장과 백업

`TSA_RESULTS/checkpoints/shared_graph_epochs/<identity>.json`에 입력·분할·선택 결과·출처와 SHA-256 검증값을 원자적으로 저장합니다. 준비된 원본/캐시는 수정하지 않습니다. 이 디렉터리는 기존 Drive 백업의 checkpoints 범위에 포함되며, 새 공유 기록을 게시하면 백업 검증을 요청합니다. 실패하면 기존처럼 중단합니다.

관측소별 validation 기록도 유지하므로 `final`은 일치하는 validation 선택을 요구합니다. `--no-resume`에서는 기존 공유 결과/기존 관측소 선택의 자동 가져오기를 끕니다. 중단된 epoch 복원, optimizer·스케일러·난수·최적 상태, 오류 보고와 디스크 보호를 유지합니다.

## 이전 배포본 호환

기준 배포본은 `TSA_DCRNN_Vast_K64_227606c.zip`, runtime SHA-256 `afb032b79f3fd9bb3c55268199f3c4da3e611c69364a52f8f32f9dda30a72ce4`입니다. `resume_compatibility.json`은 정확히 검토한 코드 전환만 허용합니다. 임의의 다른 코드 버전은 허용하지 않습니다.

- 완료 예측·지점별 검증 기록: 기존 입력/실험 문맥과 체크섬을 검증해 새 namespace로 가져오며 원본을 남깁니다.
- 진행 중/완료 graph fit: code 필드를 제외한 **모든 identity가 정확히 같은 경우만** 새 namespace로 이관합니다. 목표·val/final·내부/외부 역할·학습/검증 tensor 해시·panel·좌표·시간축·seed·patience·batch size·software가 달라지면 재사용하지 않습니다.
- 이전 epoch `.pt`와 JSON은 덮어쓰거나 삭제하지 않습니다. 새 코드 identity로 저장한 복원본과 `reports/checkpoint_migrations/` 감사 기록을 남깁니다. 기존 파일의 checksum 검사를 우회하지 않습니다.
- 해당 코드 전환의 원본 최적 모델은 `Runner.load_checkpoint`로 추론할 수도 있으며 기존 자료/변수 검사는 유지합니다.
- 새 서버에서 경로가 달라지면 먼저 같은 설정의 val을 재개하여 경로 기반 validation 메타데이터를 다시 준비합니다. 내용 기반 graph fit이 일치하면 저장된 epoch부터 복원합니다.

## Vast 적용 및 실행

1. 학습 프로세스가 없는 상태에서 작은 코드 패치를 기존 프로젝트 폴더에 적용합니다. 패치 도구가 정확한 기준 코드·파일별 해시를 확인하고 원본 소스를 `.code_update_backups/`에 보존합니다. 입력·캐시·결과·인증 설정은 패치 대상으로 삼지 않습니다.
2. 이전 `TSA_WORK`, `TSA_RESULTS`, `TSA_DRIVE_REMOTE`, rclone 인증 파일을 그대로 사용합니다. 이번 변경을 위해 `--prepare`, 원자료 재업로드, 새로운 결과 폴더, `--no-resume`를 사용하지 않습니다.
3. 강동구 포함 12곳 실행 파일을 사용하거나 기존 sequence에 같은 12개 `--targets`를 전달합니다. `--ks 64 32`는 K64 val→final→Drive 결과 ZIP 검증 후 K32 val→final 순서입니다. Optimized-K는 제외합니다.
4. `saved shared D internal epochs=...; patience=5`, `reused shared D internal epochs=...`, `imported existing internal epoch choice`, `imported reviewed graph checkpoint` 등의 로그로 재사용 경로를 확인합니다. 이 문구가 모두 반드시 나타나는 것은 아니며 남아 있는 저장본에 따라 다릅니다.

실제 Google Drive 인증/업로드나 Vast GPU 학습은 이 로컬 구현 검증과 구분합니다. 배포 패치의 검증 보고서를 확인하십시오. 현 단계에서는 GitHub commit/push를 수행하지 않습니다.
