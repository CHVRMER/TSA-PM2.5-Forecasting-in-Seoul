# P20 평가 지점별 정적 군집 구성

`metadata.json`의 `keys` 순서가 `station_0000.groups.json` 등의 지점 순서입니다. 원본 파일을 바이트 그대로 보존했으므로 계산하지 않은 진단에 Python JSON의 `NaN`이 남을 수 있습니다. 이 진단은 모델 입력이 아닙니다. 평가 지점의 기존 R64 물리 관측소를 셀·측정망 종류 안에서 지름20km·최대8곳으로 묶습니다. 시간별 실제 선택 수는 `../../diagnostics/evaluation_source_P.parquet`를 확인해 주세요. 원본 선택 행렬과 대용량 입력 캐시는 게시하지 않습니다.
