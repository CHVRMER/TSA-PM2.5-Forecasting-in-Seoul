# Common64 R1 SHAP 원표

분석 ID는 `e54f74205ddc09ac64e53e0dd49d5a04746442848ec84b45693242f9a9a2d98e`입니다. 이 폴더를 기준으로 [파일 명세](raw_artifact_manifest.json)에 상대 경로와 바이트 수, SHA-256을 기록했습니다. 명세 자체는 516개에 포함되지 않습니다.

- [원표](shap_parts/e54f74205ddc09ac64e53e0dd49d5a04746442848ec84b45693242f9a9a2d98e/)에는 64지점 × 4지평의 Parquet 256개와 같은 이름의 완료 JSON 256개가 있습니다. 총 700,568행입니다.
- [평가 명세](shap_sample_manifest.parquet)에는 749,120건의 키, 정답, 가중치, 분석 포함 여부와 기준선 공통 여부가 있습니다. 지점·원점 KST·지평으로 연결합니다.
- 같은 실행의 [분석 설정](analysis_manifest.json), [입력 감사](model_input_audit.json), [검산 결과](verification_report.json)를 포함합니다.

다운로드 후 이 폴더에서 `python3 verify_raw.py`를 실행하면 516개 파일의 누락·크기·해시를 검사합니다. Python 3.9 이상에서 추가 설치 없이 동작합니다. 검증 전에 분석 코드를 다시 실행하면 생성 파일의 해시가 달라질 수 있습니다.

이 자료는 기존 분석의 원표입니다. 공통 지점을 고정한 계절 차이와 신뢰구간 재계산을 완료했습니다. [수정된 비교표](group_season_contrasts.csv)와 [방법·검산·이력](common_sites/README.md)을 확인해주세요. 원표와 기존 분석 감사 파일의 바이트는 유지합니다.
