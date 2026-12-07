권역별 26개 공통 입력 조건
========================
버전: regional-pm25-inputs-v1.0.0 / 2026-11-07

이 폴더의 experiments.json + feature_sets.json을 새 권역 실험의 기준으로 사용한다.
Dataset 아래의 과거 feature_sets.json은 보존했으며, 그 파일의 M1/M3/M4를 새26조건으로
해석하지 않는다. 데이터 읽기는 상위 Common/regional_data.py로 통일한다.
기존 score.py와 DCRNN 구조/그래프/노트북은 변경하지 않았다.

1. 실제 선택 범위
- 중구 자체 이력17 + 서울·백령도 ASOS46 + 달력7 = 공통70열.
- 외부 관측600계열: 국내514 + 중국61 + 일본균형판24 + 몽골1.
- 국내514 = 기존67 보존 + 학습2021–22 실측>=80% 신규447.
  보유 전국 자료573곳(중구포함) 전체와 주 입력참고514곳을 구분한다. 도로변은 제외한다.
- 국내7권역: 수도162, 강원30, 충청85, 호남86, 대경60, 동남82, 제주9.
- 국외8권역: 산둥7, 징진지9, 랴오닝18, 지린9, 헤이룽장6, 내몽골12, 일본24, 몽골1.
- 지린9는 측정소8+옌볜도시평균1, 헤이룽장6은 모두도시평균, 내몽골12는 측정소6+도시평균6.
  중국 국경 도시평균13은 중국 자료다. 러시아 실측이나 러시아·몽골 국가기여 자료가 아니다.
- 일본은 원본/매칭188곳이 아닌 기존균형판24곳(주고쿠10+규슈14)만 쓴다.
- 몽골은 울란바토르1곳으로 전국을 대표하지 않으며 2023 장기결측 한계가 있다.

2. 조건 ID와 재학습
D67: 공통70 + 기존국내67 =1142열.
DN: 공통70 + 국내514 =8294열.
F: 공통70 + 국내514+국외86 =9670열.
ADD_<국외권역ID>: 항상 DN에서 시작해 해당국외권역만 추가,8조건.
DROP_<권역ID>: 항상 F에서 시작해 해당국내/국외권역을 제외,15조건.
합계26조건. DROP은 해당조건으로 모델을 새로학습한다. 예측시점에서만 값을가리는 실험과 다르다.
조건별 관측소·열 수·자료원별 열 수는 condition_summary.csv에 있다.

국내권역은 DN에 이미 있으므로 DN+국내권역 같은조건은 만들지 않았다.
DROP_KR_CAPITAL도 중구자체이력과 공통ASOS를 유지한다. DROP이 제외하는 것은 해당권역의
외부PM2.5관측16개특징 전부다. 그지역의 모든기상정보까지 제외한다는 뜻이 아니다.

3. 입력 열과 숨은정보 차단
관측소별 동일16개: now, lag01h/03h/06h/12h/24h, mean6h/std6h/coverage6h,
mean24h/std24h/coverage24h, change3h/6h, age_since_valid_h, missing_now.
선택은 열이름 추측이 아니라 기존 변수사전 parameters_json.station_key/stat 출처와 대조했다.
제외권역의 농도뿐 아니라 해당관측소 coverage/age/missing 특징도 전부 제외된다.
주26조건에는 역궤적 농도·가용성·경로기상·고도 요약, PM10/NO2/SO2/O3/CO, 정답·미래정보·
출처ID·메타데이터 열을 넣지 않는다. 기존 HYSPLIT 자료는 그대로 보존했다.
경로특징 추가(H1c/RQ2)는 참조관측범위를 명시하는 별도 입력실험이며 이26조건과 혼합하지 않는다.

4. 파일
experiments.json:26조건별 실제station_key목록·추가/제외권역·예상열수·원자료위치·공통70열.
feature_sets.json:26조건별 실제X열의 순서있는 allowlist.
station_registry.csv:선택600계열의 코드·지리권역·자료유형·기존메타데이터.
feature_registry.csv:전체9670후보열의 자료원v3/national·관측소소유자·통계종류·단위·정의.
regions.json:국내7/국외8권역의 실제관측소목록과구성.
condition_summary.csv:공유용26조건요약.
comparisons.json:사전24비교쌍(국내확대1,개별추가8,제외15),주6시간·전체3/6/12/24시간.
  better/reference는 검증할 방향의 이름이며 실제로 better라고 확인됐다는 뜻은 아니다.
source_manifest.json:원자료·사전·관측소목록SHA256와 생성검증.
Codes/build_experiment_configs.py:기존자료를읽어위설정만재생성하는코드.
Codes/example_load.py:모델학습없는1주입력읽기예제.
Codes/Verification/:독립적인관측소/feature집합·행·혼입·시간정렬검사.
Results/Verification/:실제실행검증과보존기록. 예측성능결과가아니다.

5. Python/Colab에서 읽기
아래 TSA_ROOT는 Dataset과 Model을 함께 담는 상위폴더다.

from pathlib import Path
import sys
TSA_ROOT = Path('/content/drive/MyDrive/Colab_Notebooks/TSA')
sys.path.insert(0, str(TSA_ROOT / 'Model' / 'Common'))
from regional_data import RegionalDataLoader

loader = RegionalDataLoader(project_root=TSA_ROOT, strict_hashes=True)
print(loader.list_experiments())
X_train, y_train, rows_train = loader.load_xy('ADD_CN_SHANDONG', horizon=6, split='train')
X_valid, y_valid, rows_valid = loader.load_xy('ADD_CN_SHANDONG', horizon=6, split='validation')
# 설정을 동결한 뒤 명시적으로 시험 구간을 읽을 때:
X_test, y_test, rows_test = loader.load_xy('ADD_CN_SHANDONG', horizon=6, split='test', allow_test=True)

로더는 값을 변환/보간/정규화하지 않는다. LightGBM은결측유지,다른모델전처리는훈련자료로만적합한다.
rows_*는 정답·기준선·조건별채점용메타데이터이며 모델에합쳐넣지않는다. X에만모델을적합한다.
eligible_only=True가기본이다. 입력결측때문에평가행을제거하지않으며 정답은채우지않는다.
예측시점은KST3시간격자,타깃은정확히t+3/6/12/24시간값이다.

반복조건실험에서IO를줄이려면:
loader.prepare(start='2021-01-01', end='2023-01-01')
for condition in loader.list_experiments():
    X, y, rows = loader.load_xy(condition, horizon=6, split='train')
    # 한조건의학습/결과저장후 X를해제한다.26개X를모두동시에보관하지않는다.
loader.clear_cache()

prepare()는 특징전용캐시이며시험정답을반환하지않는다.캐시범위밖의load는오류이므로
clear_cache후읽거나새범위로prepare한다. 전체4년캐시는수백MB이상메모리를사용할수있다.
처음공유자료를확인할때strict_hashes=True로세런타임Parquet의SHA256를검사하는것을권장한다.

6. 업로드할 최소 데이터
런타임에는다음3개Parquet와Model/Common/regional_data.py및이버전폴더가필요하다.
Dataset/Origin_Features_2021_2024_v3/origin_features_2021_2024_kst.parquet
Dataset/National_Station_History_2021_2024/national_additional_station_history.parquet
Dataset/Evaluation_Contract_20261107/evaluation_grid.parquet
원자료대기질·궤적전체는이로더실행에는필요없다. 설정재생성/독립출처대조에는source_manifest의
원래사전·관측소목록이추가로필요하다. 팀공통채점에는기존Common/score.py와grid.py도공유한다.
Colab모델결과는TSA/Result/<모델>/<조건>/<시드>/로구분한다.

7. 점수판과연결
각예측파일에origin_time_kst,horizon,model,y_hat,input_condition,seed,data_version,split을기록한다.
input_condition은26개조건ID를그대로쓴다. data_version에는regional-pm25-inputs-v1.0.0을기록하고
실험meta.json에source_manifest와선택설정·시드를함께보관한다.
model명은알고리즘명(예LightGBM),input_condition은입력조건으로구분해기록한다.
시드별점수와µg/m³예측의시드앙상블을구분한다.공통score.py의고정eligible행·시간블록규칙을유지한다.
comparisons.json의쌍을score.py --pairs로옮길때동일model에여러조건이있으므로정확한run_id를쓴다.
예: 'LightGBM|ADD_CN_SHANDONG|ensemble:LightGBM|DN|ensemble'
앙상블이없는단일실험이면실제run_id의kind/seed를맞춘다. 결과를보고비교쌍을고르지않는다.
2024는기존일부결과가확인된재평가구간이며새최초블라인드시험으로설명하지않는다.

8. DCRNN을유지하는방법
기존DCRNN파일은변경하지않았다. loader.station_keys(condition)으로공통선택목록을읽을수있다.
loader.node_observation_mask(condition, existing_nodes.station_key.tolist())는기존노드순서에맞는
관측사용True/False를반환한다. 노드/간선/정규화/encoder/decoder를바꾸지않는다.
이를실험에적용한다면제외관측을원시PM단계부터비가용으로두고,기존의훈련정규화·결측인코딩을
일관되게사용하여재학습해야한다. 예측때만0처리하거나관측mask를유효로남겨두지않는다.
DN/F조건은기존national_v3의601노드구성이필요하다.116/154노드는누락선택을오류로알린다.
현재원형그래프에서몽골은서울에도달하지못하므로DCRNN의몽골무효과를정보부재로해석하지않는다.

9. Git Bash에서1주입력검사
PROJECT="C:/Users/kimjy/Desktop/Time Series Analysis/Project/Revised_Project"
REGIONAL="$PROJECT/Model/Common/Regional_Experiments_20261107"
python -m pip install -r "$REGIONAL/Codes/requirements.txt"
python "$REGIONAL/Codes/example_load.py" --project-root "$PROJECT" --condition ADD_CN_SHANDONG --horizon 6

전체설정재생성은Codes/build_experiment_configs.py --project-root "$PROJECT" --out "$REGIONAL".
같은버전설정을바꿀때는백업·새버전·변경이력을먼저정리한다. 원자료와DCRNN은재생성대상이아니다.
