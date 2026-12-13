# 평가 대상 64곳 v3 (2026-12-13)

팀 전달본 v2(`TARGETS64_HANDOFF_v2.md`)에서 **속초 금호동 KR:632461 → 강릉 옥천동 KR:632132** 한 곳만 바꿨습니다(같은 강원·희소·해안 유형, 50 km 내 입력 5곳).
정식 목록은 `target_keys64.json` = `final.common_protocol.TARGETS64`입니다. `selected_targets63_from_v2.csv`는 v2 명부에서 속초를 뺀 63곳 메타데이터입니다.

실행: `python -m final.experiments --model B --setting wind_k64 --scheme common --scenario loso --phase val --targets <TARGETS64>`
64곳 모두 학습 라벨·PM 이웃에서 제외되고, 평가는 현재 목표만 가립니다.
