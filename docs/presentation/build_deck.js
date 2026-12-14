// Team 06 final deck. Numbers come from deck_data.json (extract_numbers.py), never typed by hand.
// Run from the repo root:
//   python -X utf8 docs/presentation/extract_numbers.py
//   NODE_PATH=<dir with pptxgenjs> node docs/presentation/build_deck.js
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const DIR = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(DIR, "deck_data.json"), "utf8"));
const IMG = (f) => path.join(DIR, "img", f);
const OUT = path.join(DIR, "TSA_final_team06.pptx");
const APPLY_THEME = process.env.APPLY_THEME;   // path to the pptx skill's scripts/apply_theme.js

const THEME = {
  name: "Team06 Haze",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: "1F2A37", lt1: "FFFFFF", dk2: "1E3247", lt2: "EEF2F6",
    accent1: "D9772B", accent2: "2A9D8F", accent3: "6B7A8C", accent4: "C2483B",
    accent5: "4C78A8", accent6: "E9C46A", hlink: "2A6FDB", folHlink: "7A5CC4",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "센서 없는 지점의 PM2.5 추정·예측 — Team 06";
pres.author = "Team 06";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.6, fontSize: 18, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.4, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.8, fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "src", type: "body", x: 0.6, y: 6.95, w: 11.2, h: 0.35, fontSize: 10, color: C.accent3, align: "left", valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.35, fontSize: 10, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.5, w: 11.7, h: 1.0, fontSize: 36, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.8, w: 11.7, h: 1.2, fontSize: 36, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.0, fontSize: 16, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});

// ---------- helpers ----------
const f = (x, n = 2) => (x === "" || x == null ? "—" : Number(x).toFixed(n));
const sg = (x, n = 2) => (Number(x) > 0 ? "+" : "") + f(x, n);
const H = [0, 3, 6, 12];
const HL = ["h0", "h3", "h6", "h12"];
let section = "본문";

function slide(title, src, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (src) s.addText("출처: " + src, { placeholder: "src" });
  if (notes) s.addNotes(notes);
  return s;
}
function text(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0.05 }, o)); }
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0.05 }, o));
}
function card(s, x, y, w, h, head, body, tint) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: tint || C.background2 }, line: { color: tint || C.background2 }, objectName: "card " + head });
  s.addText(head, { isTextBox: true, x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.45, fontSize: 16, bold: true, color: C.text2, margin: 0 });
  s.addText(body, { isTextBox: true, x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.7, fontSize: 14, color: C.text1, valign: "top", margin: 0 });
}
function stat(s, x, y, w, big, label, color) {
  s.addText(big, { isTextBox: true, x, y, w, h: 0.9, fontSize: 40, bold: true, color: color || C.accent1, margin: 0 });
  s.addText(label, { isTextBox: true, x, y: y + 0.9, w, h: 0.6, fontSize: 13, color: C.accent3, margin: 0 });
}
const HEAD = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "center" } });
function table(s, rows, o) {
  s.addTable(rows, Object.assign({ fontSize: 13, color: C.text1, border: { type: "solid", pt: 0.5, color: "D5DCE4" }, valign: "middle", margin: 0.05 }, o));
}
function pngSize(f) { const b = fs.readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function fig(s, file, x, y, maxW, maxH, alt) {
  const [pw, ph] = pngSize(IMG(file)); const r = pw / ph;
  let w = maxW, h = maxW / r; if (h > maxH) { h = maxH; w = maxH * r; }
  s.addImage({ path: IMG(file), x: x + (maxW - w) / 2, y, w, h, altText: alt || file });
  return h;
}
// cell shaded by skill sign: improvement teal, worsening red
function skillCell(v, n = 1) {
  const fill = v >= 5 ? "CFEDEA" : v > 0 ? "E8F5F3" : v <= -5 ? "F4D3CF" : "FBEAE8";
  return { text: sg(v, n), options: { align: "center", fill: { color: fill } } };
}
const chartBase = (title) => ({
  showTitle: true, title, titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.accent3, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E3E8EE", size: 0.5 }, catGridLine: { style: "none" },
  dataLabelFontSize: 11, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
});

// ---------- data shorthands ----------
const NAME = { Baseline: "기준선 · IDW / 공간 지속 (Local-Full)", A: "A 크리깅 / SARIMA+IDW · Wind-K64", B: "B LightGBM · Wind-K64", C: "C GCN-GRU · Wind-K32", D: "D DCRNN · Nearest-K64" };
const mae = D.c12.mae, rmse = D.c12.rmse, mbe = D.c12.mbe;
const fam = (rows, k) => rows.find((r) => r.family === k);
const r1 = D.r1_annual;
const full36 = D.c12_full;                    // header + 36 rows, strings as published
const row36 = (model, sel) => full36.find((r) => r[0].startsWith(model) && r[1] === sel);
const bOpt = row36("B LightGBM", "Optimized-K64"), bWind = row36("B LightGBM", "Wind-K64");
const imb = (c, h) => D.imbalance[`${c}|${h}`];
const cn = (p, h) => +(imb(p + "0", h) - imb(p + "1", h)).toFixed(3);   // gain from adding China
const abl = (g, h) => D.ablation.find((x) => x.g === g && x.h === h);
const shapRow = (h, season) => D.shap.find((r) => r[0] === String(h) && r[1] === season);

// sanity checks on what the slides claim in words
if (fam(mae, "B").mean_improvement_pct < fam(mae, "D").mean_improvement_pct) throw new Error("B is not the best mean MAE");
if (!(fam(mae, "D").h12 < fam(mae, "B").h12)) throw new Error("D h12 claim changed");
if (!(fam(rmse, "C").mean_improvement_pct < 0)) throw new Error("C RMSE claim changed");
if (!(r1[0].skill_lo < 0 && r1[0].skill_hi > 0)) throw new Error("h0 CI no longer spans 0");
if (!(abl("G5", 12).d > abl("G1", 12).d)) throw new Error("ablation ordering changed");

// =====================================================================
// 1. Title
pres.addSection({ title: "본문" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
  s.addText("센서 없는 지점의 PM2.5 추정·예측", { placeholder: "title" });
  s.addText("주변 관측망·기상으로 지금(h0)과 3·6·12시간 뒤를 맞힌다\nTeam 06 · 시계열데이터분석및실습 · 2026-12", { placeholder: "body" });
  s.addNotes("팀 전체 결과(Common12 모델 비교, Common64 R1 심층 분석, SHAP)와 지도 서비스를 종합한 발표입니다.");
}

// 2. Problem and questions
{
  const s = slide("측정소가 없는 곳의 농도를 알 수 있을까", "저장소 README (연구 질문·과제 정의)",
    "목표 지점의 PM2.5와 현지 기상 관측은 입력에서 뺍니다. 주변 관측소와 ASOS만으로 같은 시각과 미래를 맞힙니다.");
  card(s, 0.6, 1.4, 5.9, 2.4, "과제 정의",
    "목표 지점에는 PM2.5·기상 센서가 모두 없다고 가정\n· h0: 같은 시각 농도 추정\n· h3·h6·h12: 미래 농도 예측\n입력은 다른 관측소와 ASOS의 t 시점까지 자료");
  card(s, 0.6, 4.1, 5.9, 2.5, "주 기준선",
    "· h0: 거리 IDW(t)\n· h>0: IDW(t)를 미래에도 유지하는 공간 지속\n목표 자신의 과거 PM과 미래 기상은 쓰지 않음");
  const q = [
    ["Q1", "단순 보간·지속 기준선보다 유용하게 추정·예측할 수 있는가?"],
    ["Q2", "어느 방향·거리의 관측소가 어떤 바람·계절·지평에서 돕는가?"],
    ["Q3", "관측소 선택·압축으로 오차와 계산량이 어떻게 달라지는가?"],
  ];
  q.forEach(([k, t], i) => {
    const y = 1.4 + i * 1.75;
    s.addShape(pres.shapes.OVAL, { x: 7.0, y: y + 0.15, w: 0.9, h: 0.9, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "q" + k });
    s.addText(k, { isTextBox: true, x: 7.0, y: y + 0.15, w: 0.9, h: 0.9, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText(t, { isTextBox: true, x: 8.1, y, w: 4.6, h: 1.2, fontSize: 16, color: C.text1, valign: "middle", margin: 0 });
  });
}

// 2b. Professor feedback and how it was applied
{
  const s = slide("교수님 피드백 (12월 1일)과 반영 내용", "2026-12-01 중간 피드백 (팀 기록) · 반영 근거는 각 슬라이드 출처 참고",
    "중간 발표 뒤 받은 일곱 가지 피드백과 이번 최종 결과에서 어떻게 반영했는지입니다.");
  const rows = [[HEAD("#"), HEAD("피드백"), HEAD("반영 내용")],
    ["1", "연구 질문을 '서울 중구 예측'에서 '센서 없는 지점 추정'으로 바꿀 것", "과제를 미측정 지점의 h0 추정 + h3·6·12 예측으로 재정의 (2장)"],
    ["2", "한 지점이 아니라 여러 지점을 하나씩 가리고 검증할 것", "평가 12곳 → 64곳, 평가 지점은 학습 정답과 이웃 입력에서 모두 제외 (9·12장)"],
    ["3", "센서 없는 곳에도 있는 입력만 쓸 것", "목표 자신의 PM·현지 기상 제외, 기상은 주변 ASOS 보간 (1 km 이내 제외) (6–8장)"],
    ["4", "바람·기압으로 입력 관측소를 고르고, 정확도 대비 계산 절감을 보일 것", "Wind-K 선택, Optimized-K(s08) 규칙과 Full 비교, 이웃 수 대비 MAE (7·11장)"],
    ["5", "국가 평균이 아니라 어떤 조건에서 어느 방향·거리가 도왔는지 설명할 것", "권역×계절×지평 분석, 피처 제거, SHAP, s08 풍상·거리 칸 (13–15장)"],
    ["6", "고농도 경보는 별도 과제가 아니라 추정값의 응용", "지도 서비스의 고농도 가능성 레이어로 구현, 경보 성능 평가 (17·19장)"],
    ["7", "국가를 차례로 더하는 비교 대신 조건부 유용성을 볼 것", "일본 단계 제거, 국내 입력 예산을 바꾼 국내외 불균형 실험 (16장)"]];
  table(s, rows.map((r, i) => i === 0 ? r : [{ text: r[0], options: { align: "center", bold: true, color: C.accent1 } }, r[1], r[2]]),
    { x: 0.6, y: 1.3, w: 12.1, colW: [0.5, 5.4, 6.2], fontSize: 13, rowH: 0.66 });
}

// 3. Data and evaluation design


{
  const s = slide("데이터와 평가 설계", "README · docs/EXPERIMENT_CONTROLS_COMMON64_R1_20261213.md",
    "2024년은 마지막 한 번의 평가에만 씁니다. 평가 지점은 학습 정답과 이웃 입력에서 모두 뺍니다.");
  stat(s, 0.6, 1.4, 2.9, "504곳", "국내 PM2.5 입력 관측소 (2021–24, 시간별)");
  stat(s, 3.6, 1.4, 2.9, "96곳", "ASOS 기상 관측소");
  stat(s, 6.6, 1.4, 2.9, "21곳", "중국 측정소 (3권역 평균·이력)");
  stat(s, 9.6, 1.4, 3.1, "12 → 64곳", "평가 지점 (학습에서 제외)", C.accent2);
  const steps = [["2021–22", "학습"], ["2023", "검증 · 설정 선택"], ["2021–23", "재학습"], ["2024", "최종 평가 1회"]];
  steps.forEach(([y, t], i) => {
    const x = 0.6 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.6, w: 2.7, h: 1.2, rectRadius: 0.08, fill: { color: i === 3 ? C.accent2 : C.background2 }, line: { color: i === 3 ? C.accent2 : C.background2 }, objectName: "step " + y });
    s.addText([{ text: y, options: { bold: true, fontSize: 18, breakLine: true } }, { text: t, options: { fontSize: 14 } }],
      { isTextBox: true, x, y: 3.6, w: 2.7, h: 1.2, align: "center", valign: "middle", color: i === 3 ? C.background1 : C.text2, margin: 0 });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.75, y: 4.0, w: 0.3, h: 0.4, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "arrow" + i });
  });
  bullets(s, [
    "원점은 3시간 간격, 원자료는 시간별. 원점과 정답 모두 같은 연도 안",
    "점수는 지점별로 낸 뒤 지점 동일 가중. 신뢰구간은 7일 블록 부트스트랩 1,000회",
  ], { x: 0.6, y: 5.2, w: 12.1, h: 1.5 });
}

// 4. Models and neighbour policies
{
  const s = slide("기준선과 모델 4종, 이웃 선택 정책", "README · final/PIPELINE.md",
    "A는 통계 기준선 계열, B는 표 형태 트리 모델, C·D는 그래프 신경망입니다. 네 모델 모두 같은 이웃 선택 정책을 시험했습니다.");
  const m = [
    ["A", "크리깅 · SARIMA+IDW", "통계적 공간 보간에 시간 모형을 더한 강한 기준선"],
    ["B", "LightGBM", "이웃 PM·바람·기상·지형·중국 특징으로 지평별 학습"],
    ["C", "GCN-GRU", "그래프 합성곱 + 순환 신경망"],
    ["D", "DCRNN", "확산 합성곱 순환 신경망, 4지평 동시 출력"],
  ];
  m.forEach(([k, n, d], i) => {
    const x = 0.6 + i * 3.1;
    s.addShape(pres.shapes.OVAL, { x: x + 0.05, y: 1.45, w: 0.7, h: 0.7, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "model" + k });
    s.addText(k, { isTextBox: true, x: x + 0.05, y: 1.45, w: 0.7, h: 0.7, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText(n, { isTextBox: true, x, y: 2.3, w: 2.8, h: 0.5, fontSize: 17, bold: true, color: C.text2, margin: 0 });
    s.addText(d, { isTextBox: true, x, y: 2.8, w: 2.8, h: 1.2, fontSize: 14, color: C.text1, valign: "top", margin: 0 });
  });
  table(s, [
    [HEAD("이웃 선택 정책"), HEAD("어떤 관측소를 입력으로 쓰나")],
    ["Local-Full", "50 km 안의 모든 관측소"],
    ["Nearest-K (32·64)", "가까운 순서로 K곳"],
    ["Wind-K (32·64)", "바람이 불어오는 쪽을 우선해 K곳"],
    ["Optimized-K (32·64)", "s08 규칙으로 고른 거리·방위 칸만"],
  ], { x: 0.6, y: 4.3, w: 12.1, colW: [3.2, 8.9], fontSize: 14 });
}

// 4b. Feature engineering: overview
{
  const s = slide("피처 엔지니어링 ① 287개 입력의 구성", "models/b_wind_k64_common64/final/inputs.parquet (R1 실제 입력 열) · final/features.py",
    "LightGBM 최종 모델 R1이 실제로 쓰는 287개 입력입니다. 이웃 PM을 32개 공간 칸으로 요약한 값이 절반 이상을 차지합니다.");
  fig(s, "fig_budget.png", 0.5, 1.3, 7.0, 4.6, "피처 그룹별 개수");
  bullets(s, [
    "이웃 PM 셀 값 128: 32칸 × 지연 0·1·3·6시간. 칸 안의 선택된 관측소를 거리 역제곱(IDW, p=2)으로 평균",
    "셀별 관측소 수 32: 그 칸에 실제로 값이 있는 관측소 수 → 희소 지역을 모델이 알도록",
    "셀 지형 64: 목표와 이웃의 고도차 평균, 두 지점 사이 능선 높이(장벽)의 최댓값",
    "목표 기상 21: 바람 u·v·풍속·풍향·서풍 성분·무풍 여부, 기온·습도·기압과 3시간 변화, 강수와 품질 표시",
    "중국 21: 랴오닝·산둥·지린 3권역 평균의 0·6·12·24시간 전 값, 측정소 수, 거리·방위",
    "시간 9 · 목표 지형 9 · 범주 3: 연중·하루 주기 sin/cos, 고도·기복·경사·도시/녹지 비율·해안 거리",
  ], { x: 7.7, y: 1.35, w: 5.0, h: 5.4, fontSize: 13 });
}

// 4c. Feature engineering: spatial cells and Wind-K
{
  const s = slide("피처 엔지니어링 ② 바람을 따라 이웃을 고르고 32칸으로 요약", "final/features.py (select, cell 집계) · final/config.py (RADIUS_KM, DIST_BANDS, WIND_LAMBDA, CALM_MS)",
    "왼쪽 그림의 점은 예시입니다. 바람이 불어오는 쪽(풍상) 관측소는 거리 그대로, 반대쪽은 최대 3배 멀게 취급해 K곳을 고릅니다.");
  fig(s, "fig_cells.png", 0.5, 1.3, 12.3, 4.1, "32칸 구조와 Wind-K 점수");
  const steps = [
    ["1", "후보", "반경 50 km 안에서 값이 있는 가까운 3K곳"],
    ["2", "선택", "점수 d·(1+λ(1−cos Δθ)), λ=1로 K=64곳. 풍속 1.5 m/s 미만이면 가까운 순"],
    ["3", "요약", "8방위 × 거리대 0–5·5–15·15–30·30–50 km = 32칸, 칸마다 IDW 평균"],
    ["4", "고정 위치", "칸 번호가 방향·거리를 뜻하므로 모델이 '어느 쪽 이웃이 중요한지' 학습"],
  ];
  steps.forEach(([n, h, t], i) => {
    const x = 0.6 + i * 3.1;
    s.addShape(pres.shapes.OVAL, { x, y: 5.55, w: 0.45, h: 0.45, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "fe" + n });
    s.addText(n, { isTextBox: true, x, y: 5.55, w: 0.45, h: 0.45, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText([{ text: h, options: { bold: true, breakLine: true } }, { text: t }], { isTextBox: true, x: x + 0.55, y: 5.45, w: 2.45, h: 1.4, fontSize: 12, color: C.text1, valign: "top", margin: 0 });
  });
}

// 4d. Feature engineering: leakage rules and model settings
{
  const s = slide("피처 엔지니어링 ③ 센서 없는 지점에서도 만들 수 있는 입력만", "README · AGENTS.md (현재 실험 계약) · models/b_wind_k64_common64/final/meta.json",
    "누출을 막는 규칙이 결과의 신뢰성을 좌우합니다. 미래 기상과 목표 자신의 관측은 어떤 형태로도 쓰지 않았습니다.");
  card(s, 0.6, 1.3, 5.9, 2.6, "쓰지 않는 것",
    "· 목표 지점 자신의 현재·과거 PM2.5\n· 목표 1 km 안의 ASOS (현지 기상 관측과 같음)\n· 미래 기상, 역궤적(HYSPLIT) 같은 사후 정보\n· 평가 64곳의 정답과 이웃 값 (학습 단계)", "FBEAE8");
  card(s, 0.6, 4.1, 5.9, 2.6, "목표 지점에서 만드는 것",
    "· 기상: 주변 ASOS를 기준 시각 t에 보간\n· 바람 방향은 t 시점 보간값으로만 이웃 선택\n· 강수: 빈 값을 0으로 두지 않고 품질 표시와 함께\n· 지형: 좌표만으로 계산 (DEM·토지피복·해안선)", "E8F5F3");
  table(s, [[HEAD("LightGBM R1 설정"), HEAD("값")],
    ["목적함수 · 학습률", "L2 · 0.05"], ["잎 수 · 잎 최소 표본", "63 · 200"], ["피처·행 표본 비율", "0.8 · 0.8 (매 반복)"], ["L2 정규화", "1.0"],
    ["트리 수 (h0/h3/h6/h12)", "1609 / 975 / 588 / 167"], ["트리 수 선택", "2023 내부 검증 77곳에서 조기 종료"], ["최종 학습", "2021–23, 440곳, seed 11"]],
    { x: 6.9, y: 1.3, w: 5.8, colW: [2.9, 2.9], fontSize: 13, rowH: 0.52 });
}


// 5. Common12 MAE (core)
{
  const s = slide("Common12: LightGBM이 평균 MAE를 9.5% 줄였다",
    "analysis/common12_model_comparison_20261214/PPT_MAE.md · PPT_RMSE.md · 2024 test, 12지점, 지평별 전 방법 공통 사례, seed 11",
    "대표 설정은 2023 검증에서 정했습니다. 평균은 네 지평의 동일 가중입니다. 단일 시드·12지점이라 유의성 검정은 하지 않았습니다. 수치 표는 부록 A2.");
  fig(s, "fig_c12.png", 0.6, 1.25, 12.1, 4.5, "Common12 지평별 MAE와 개선율");
  bullets(s, [
    `B LightGBM: h0 ${f(fam(mae, "B").h0, 3)} → h12 ${f(fam(mae, "B").h12, 3)}, 네 지평 평균 ${f(fam(mae, "B").mean, 3)}로 가장 낮음`,
    "h0에서는 A·B 모두 기준선과 차이가 작다. 같은 시각 보간은 IDW가 이미 강함. 지평이 길수록 학습 모델의 이득이 커진다",
  ], { x: 0.6, y: 5.85, w: 12.1, h: 1.0, fontSize: 14 });
}

// 6. RMSE and bias
{
  const s = slide("RMSE와 편향으로 보면 순위가 달라진다",
    "analysis/common12_model_comparison_20261214/PPT_RMSE.md · PPT_MBE.md (MBE = 예측 − 실측)",
    "MAE만 보면 놓치는 차이입니다. B는 큰 오차도 줄였지만 먼 미래를 과대 예측하는 경향이 있습니다.");
  fig(s, "fig_bias.png", 0.6, 1.3, 7.0, 5.4, "지평별 MBE");
  const B = fam(rmse, "B"), Cc = fam(rmse, "C"), Dd = fam(rmse, "D");
  card(s, 7.9, 1.35, 4.8, 1.65, "B LightGBM", `평균 RMSE ${sg(B.mean_improvement_pct, 1)}%로 큰 오차까지 줄임.\nh12 MBE ${sg(fam(mbe, "B").h12, 2)} — 미래를 높게 예측`);
  card(s, 7.9, 3.15, 4.8, 1.65, "C GCN-GRU", `MAE ${sg(fam(mae, "C").mean_improvement_pct, 1)}% 개선, RMSE ${sg(Cc.mean_improvement_pct, 1)}% 악화.\n가끔 크게 빗나가는 예측이 있음`);
  card(s, 7.9, 4.95, 4.8, 1.65, "D DCRNN", `h12 MAE ${f(fam(mae, "D").h12, 3)}로 가장 낮음.\nh12 RMSE는 B(${f(B.h12, 2)})가 D(${f(Dd.h12, 2)})보다 낮음`);
}

// 7. Neighbour policies
{
  const s = slide("이웃은 많이 줄이면 손해, Optimized-K는 개선 없음",
    "docs/ANALYSIS_COMMON12_S3_S6_20261211.md · analysis/common12_model_comparison_20261214/TEST_COMMON_FULL_36.md",
    "이웃 수를 22곳에서 43곳으로 늘려도 MAE는 거의 그대로였습니다. 11–16곳으로 줄인 Optimized-K는 네 모델 모두 나빠졌습니다.");
  fig(s, "fig_policy.png", 0.5, 1.3, 7.0, 5.4, "모델 × 이웃 정책별 평균 MAE");
  bullets(s, [
    `Full·Nearest·Wind-K 사이 차이는 작다 (B 평균 MAE 4.84–4.91). 예외: D는 Full에서 ${row36("D DCRNN", "Local-Full(50km)")[6]}로 크게 나빠짐`,
    `Optimized-K는 이웃 11–16곳으로 계산은 가볍지만 오차가 6–13% 증가. 예: B ${bOpt[6]} vs Wind-K64 ${bWind[6]}`,
    "s08 규칙은 지평이 길수록 먼(30–50 km) 풍상 칸을 남겼다 — 물리적으로는 그럴듯함",
    "결론: 이웃을 고르는 규칙보다 충분한 이웃 수가 더 중요",
  ], { x: 7.5, y: 1.45, w: 5.2, h: 5.3 });
}

// 8. Common64 R1
{
  const s = slide("Common64 (최종 모델 R1): 예측에서 6–10% 개선",
    "analysis/local_r1_common64/README.md · annual_summary_verified.csv · 64지점, 7일 블록 부트스트랩 1,000회 95% 구간",
    "평가 지점을 64곳으로 늘려 신뢰구간이 좁아졌습니다. h0은 구간이 0을 포함해 기준선과 구분되지 않습니다.");
  fig(s, "fig_r1.png", 0.6, 1.25, 12.1, 4.5, "R1 대응 MAE와 개선율");
  bullets(s, [
    `h0: ${sg(r1[0].skill_pct)}% [${sg(r1[0].skill_lo)}, ${sg(r1[0].skill_hi)}] — IDW와 구분되지 않음.  h3–h12: 구간 전체가 양수, 예측에서는 확실한 이득`,
    "R1: 학습 440곳 / 내부 검증 77곳, 평가 64곳은 학습·이웃 입력에서 제외. 팀 공통 통제 규칙으로 고정",
  ], { x: 0.6, y: 5.85, w: 12.1, h: 1.0, fontSize: 14 });
}

// 9. Region x season
{
  const s = slide("지역·계절별: 겨울 h0과 제주가 약점",
    "analysis/local_r1_common64/region_season_horizon/results/region_season_h_scores.csv · all64_season_h_scores.csv",
    "칸 값은 기준선 대비 MAE 개선율(%)입니다. 파란색이 개선, 빨간색이 악화입니다. 제주는 평가 지점이 2곳뿐입니다.");
  fig(s, "fig_region.png", 0.5, 1.3, 8.3, 5.4, "권역 × 계절 × 지평 개선율");
  bullets(s, [
    `추운 계절 h0 ${sg(D.season["cold|0"])}% — 겨울 보간이 약점`,
    "미래 예측은 두 계절 모두 개선, h12는 추운 계절에서 더 큼",
    "영남은 h0에서 계절과 무관하게 악화, h12에서는 개선",
    "강원은 따뜻한 계절 h0–h6에서 가장 큰 개선",
    "제주는 따뜻한 계절 전 지평 악화. 지점이 2곳뿐이라 불확실",
  ], { x: 9.0, y: 1.45, w: 3.7, h: 5.3, fontSize: 13 });
}

// 10. Ablation
{
  const s = slide("무엇이 예측을 돕나: 피처 그룹 제거 실험",
    "analysis/local_r1_common64/ablation/annual_comparison.csv · 그룹마다 같은 절차로 재학습, 95% 블록 부트스트랩 구간",
    "그룹을 하나씩 빼고 다시 학습했습니다. 그룹별 값을 더해 총 기여로 해석하면 안 됩니다. 전체 수치는 부록 A5.");
  fig(s, "fig_ablation.png", 0.5, 1.3, 8.0, 5.4, "피처 그룹 제거 ΔMAE 포레스트 플롯");
  const g5 = abl("G5", 12);
  bullets(s, [
    `중국 정보가 h12에서 가장 크게 기여: ${sg(g5.d, 3)} [${f(g5.lo, 3)}, ${f(g5.hi, 3)}]`,
    "바람·기온·습도는 h3–h6에서 기여",
    "지형은 h3–h6에서 기여, h12에는 영향 없음",
    "h0에서는 대부분 그룹을 빼도 오히려 조금 좋아짐 — 현재 이웃 농도가 핵심",
  ], { x: 8.8, y: 1.45, w: 3.9, h: 5.3, fontSize: 13 });
}

// 11. SHAP
{
  const s = slide("SHAP: 멀리 볼수록 중국 입력의 비중이 커진다",
    "analysis/targets64_shap_20261213/local_R1/SHAP_RESULTS.md · 64지점 동일 가중 |그룹 SHAP| 평균, 2024",
    "SHAP 크기는 예측에 대한 기여의 크기이며 오염원의 인과적 기여량이 아닙니다.");
  fig(s, "fig_shap.png", 0.6, 1.25, 12.1, 4.5, "계절별 그룹 SHAP");
  bullets(s, [
    `추운 계절: 국내 현재 농도 h3 ${shapRow(3, "추운")[2]} → h12 ${shapRow(12, "추운")[2]}, 중국 입력 h3 ${shapRow(3, "추운")[4]} → h12 ${shapRow(12, "추운")[4]}. h12 중국 기여는 추운 계절이 +0.96 [0.11, 2.13] 큼`,
    "그래도 h12 전체 1위는 국내 현재 농도. 강원·제주 일부 계절만 중국이 1위",
  ], { x: 0.6, y: 5.85, w: 12.1, h: 1.0, fontSize: 14 });
}

// 12. Network imbalance
{
  const s = slide("국내 입력을 줄여도 중국 이득이 일관되게 커지진 않는다",
    "analysis/local_r1_common64/network_imbalance/tables/cn_gains.csv · own_scores.csv · 95% 블록 부트스트랩 구간",
    "R64는 원래 Wind-K64, S32는 그 순위의 앞 32곳, P20은 같은 정보를 20 km·8곳 단위로 평균한 압축입니다.");
  fig(s, "fig_cn.png", 0.5, 1.3, 7.6, 5.4, "정책별 중국 추가 이득");
  bullets(s, [
    "세 정책 모두 중국 추가 이득은 h0에서 거의 0, h6–h12에서 커짐",
    `국내를 32곳으로 줄인 S1의 h12 MAE ${f(imb("S1", 12), 3)} — R1(${f(imb("R1", 12), 3)})보다 나쁨`,
    "국내가 많아서 중국 효과가 가려졌다는 보편적 결론은 내릴 수 없음",
    "국내 504곳 대 중국 21곳의 순수 개수 효과를 잰 실험은 아님",
  ], { x: 8.4, y: 1.45, w: 4.3, h: 5.3, fontSize: 13 });
}

// 12b. High concentration
{
  const s = slide("고농도(≥36): 오경보는 줄였지만 높은 농도는 여전히 낮게 본다",
    "analysis/local_r1_common64/region_season_horizon/results/canonical_predictions.parquet에서 계산 (extract_numbers.py) · 64지점 공통 사례, ΔCSI는 7일 블록 부트스트랩 1,000회",
    "기준은 에어코리아 '나쁨' 경계 36 µg/m³입니다. 2024년 평가 사례의 6.4%가 고농도입니다. 지점·시각을 모두 합친(pooled) 값입니다.");
  fig(s, "fig_alerts.png", 0.5, 1.3, 12.3, 3.9, "고농도 CSI·POD·FAR·편향");
  const al = (h) => D.alerts.find(r => r.h === h);
  bullets(s, [
    `h3 CSI ${f(al(3).csi_A, 3)} → ${f(al(3).csi_B, 3)} (차이 ${sg(al(3).dcsi, 3)} [${f(al(3).dcsi_lo, 3)}, ${f(al(3).dcsi_hi, 3)}]) — 확실한 개선은 h3뿐. h0은 IDW와 같음`,
    `오경보율 FAR: h12 ${f(al(12).far_A, 2)} → ${f(al(12).far_B, 2)}. 대신 탐지율 POD는 h6–12에서 조금 낮음 — 경보를 더 신중하게 낸다`,
    `실측 ≥36인 시각에서 두 방법 모두 크게 과소 예측 (h0 ${f(al(0).mbe_hi_B, 1)}, h12 ${f(al(12).mbe_hi_B, 1)} µg/m³). 고농도 전용 보정은 다음 과제`,
  ], { x: 0.6, y: 5.3, w: 12.1, h: 1.5, fontSize: 13 });
}

// 12c. Compared with prior work: design and coverage
{
  const s = slide("기존 연구와 비교 ① 범위와 과제가 넓어졌다",
    "Choi & Chong (2022), Atmosphere 13(5):846 · O, Yoon & Park (2025), Atmos. Meas. Tech. 18:1471 · 본 연구 r은 canonical_predictions.parquet에서 계산",
    "가장 가까운 국내 시간별 선행 연구 두 편과 비교했습니다. 검증 방식이 달라 논문의 수치를 그대로 비교할 수는 없습니다.");
  const al = (h) => D.alerts.find(r => r.h === h);
  table(s, [[HEAD("항목"), HEAD("Choi & Chong (2022)"), HEAD("O, Yoon & Park (2025)"), HEAD("본 연구")],
    ["공간 범위", "서울·경기, 관측소 100곳", "전국 도시 관측소 499곳", "전국 입력 504곳, 평가 64곳 (6개 권역), 5 km 격자 6,538칸"],
    ["입력", "주변 PM만 (거리 가중)", "GEMS 위성 AOD + 기상, 낮 시간만", "주변 PM + ASOS 기상 + 지형 + 중국, 24시간"],
    ["과제", "같은 시각 보간", "같은 시각 추정", "같은 시각 추정 + 3·6·12시간 예측"],
    ["검증", "관측소 70곳으로 30곳 추정", "무작위 5-fold (같은 지점의 다른 시각이 학습에 섞임)", "평가 64곳을 학습·이웃 입력에서 완전히 제외"],
    ["보고 지표", "RMSE·MAPE (IDW보다 MAPE 2.5–4.1% 낮음)", "r 0.70 (측정소 가스 입력 시 0.85)", `MAE·RMSE·CSI, r h0 ${f(al(0).r_B, 2)} · h12 ${f(al(12).r_B, 2)}`],
    ["바람 반영", "없음 (관측소별 오차로 가중치 보정)", "기상 변수로만", "바람 방향으로 이웃 선택 (Wind-K) + 32칸 방향·거리"],
    ["결과물", "추정값", "추정 지도", "분위수 구간·고농도 가능성·실시간 지도·센서 끄기 비교"]],
    { x: 0.5, y: 1.3, w: 12.3, colW: [1.3, 3.3, 3.4, 4.3], fontSize: 12, rowH: 0.62 });
  s.addText("한계 공통점: 두 선행 연구 모두 미래 예측은 다루지 않으며, Choi & Chong은 관측 범위 밖의 값을 추정하지 못한다고 밝힘",
    { isTextBox: true, x: 0.5, y: 6.35, w: 12.3, h: 0.4, fontSize: 12, italic: true, color: C.text2, margin: 0 });
}

// 12d. Compared with prior work: same-protocol numbers
{
  const s = slide("기존 연구와 비교 ② 같은 조건에서 재현하면",
    "analysis/common12_model_comparison_20261214/TEST_COMMON_FULL_36.md (Modified IDW는 논문 수식을 본 자료에 적용한 h0 보조 기준선) · r: canonical_predictions.parquet",
    "Modified IDW는 논문 발표 수치를 옮긴 것이 아니라, 우리 자료와 평가 지점에 논문 수식을 그대로 적용해 다시 계산한 값입니다.");
  fig(s, "fig_prior.png", 0.5, 1.35, 6.6, 4.3, "같은 조건 h0 MAE 비교");
  const al = (h) => D.alerts.find(r => r.h === h);
  bullets(s, [
    "Modified IDW를 우리 자료에 적용하면 표준 IDW보다 오히려 조금 나쁨 (3.853 vs 3.781). 관측소별 교차검증 오차로 가중치를 키우는 보정이 우리 평가 지점에서는 이득이 없었음",
    "LightGBM은 같은 사례에서 h0 MAE 3.598로 가장 낮음 (표준 IDW 대비 4.8%)",
    `더 큰 차이는 예측 지평: 선행 연구는 같은 시각만 다루지만, 본 연구는 h12 상관 ${f(al(12).r_A, 2)} → ${f(al(12).r_B, 2)}, MAE 9.7% 개선 (64곳)`,
    "위성 AOD 방식은 같은 검증으로 재현해야 공정 비교 가능 — GEMS 자료 신청이 필요해 보류 (README 계획 10번)",
  ], { x: 7.4, y: 1.4, w: 5.4, h: 5.3, fontSize: 13 });
}

// 13. Map service
{
  const s = slide("지도 서비스: 전국 5 km 격자로 보여 준다",
    "service/ (FastAPI + Leaflet) · 화면: 2024-03-29 00시 재생",
    "발표 때 공개 링크로 실시간 화면을 시연합니다. 격자는 중국 입력 없이 학습한 국내 전용 모델이고, ■는 R1 공식 모델의 평가 64곳 예측입니다.");
  s.addImage({ path: IMG("map_median.jpg"), x: 0.6, y: 1.35, w: 6.0, h: 3.75, altText: "중앙값 지도" });
  s.addImage({ path: IMG("map_uncertainty.jpg"), x: 6.75, y: 1.35, w: 6.0, h: 3.75, altText: "불확실성 지도" });
  text(s, "중앙값 추정 (●: 측정소 실측, ■: R1 평가 64곳)", { x: 0.6, y: 5.12, w: 6.0, h: 0.35, fontSize: 12, color: C.accent3 });
  text(s, "불확실성 (80% 구간 폭 q90 − q10)", { x: 6.75, y: 5.12, w: 6.0, h: 0.35, fontSize: 12, color: C.accent3 });
  bullets(s, [
    "6,538칸 × 2024년 2,928개 시각(3시간 간격) 재생, h0·+3·+6·+12h 전환",
    "에어코리아·기상청 API로 매시 실시간 갱신, 고농도 가능성 레이어",
    "국내 전용 모델은 64곳 MAE가 R1과 1–2% 이내 (실시간엔 중국 자료가 없어서)",
  ], { x: 0.6, y: 5.55, w: 12.1, h: 1.35, fontSize: 14 });
}

// 14. What-if + verification
{
  const s = slide("센서를 끄면 무엇이 달라지나",
    "service/whatif.py · 화면: 2024-03-29 00시, 서울 중구 측정소를 끈 경우",
    "측정소를 눌러 끄면 그 측정소 없이 다시 계산해 주변 30 km 격자의 차이를 보여 줍니다. 2025년 이후 실측 대비 검증은 자료 수집이 끝나는 대로 채웁니다.");
  s.addImage({ path: IMG("map_whatif.jpg"), x: 0.6, y: 1.35, w: 7.2, h: 4.5, altText: "센서 끄기 차이 지도" });
  card(s, 8.1, 1.35, 4.6, 2.3, "센서 끄기 비교",
    "서울 중구: 실측 22 / 센서 없이 추정 28.4\n오차 +6.4 µg/m³, 주변 114칸에 차이 표시\n최대 5곳까지 동시에 끌 수 있음");
  card(s, 8.1, 3.85, 4.6, 2.0, "2025년 이후 실측 검증 (진행 중)",
    "에어코리아 최근 3개월 실측과 모델을 비교하는 검증 탭 구현 완료. 측정소 자료 수집이 끝나면 결과를 넣음", "FBF3E6");
  text(s, "발표 시연: 공개 링크 (start_demo.ps1 실행 시 새 주소 발급)", { x: 0.6, y: 6.05, w: 12.1, h: 0.5, fontSize: 14, color: C.text2, bold: true });
}

// 15. Conclusion
{
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: section });
  s.addText("결론", { placeholder: "title" });
  s.addNotes("세 연구 질문에 대한 답과 한계, 다음 과제입니다.");
  const cols = [
    ["답", ["Q1: h0은 IDW 수준, h3–12는 6–10% 개선", "Q2: 짧게는 국내 현재 농도, 길게는 중국·바람·기상", "Q3: 이웃을 너무 줄이면 손해, Optimized-K 이득 없음"]],
    ["한계", ["단일 시드, 평가 2024년 한 해", "평가 지점 64곳, 제주·강원은 지점 수 적음", "B는 먼 미래 과대 예측, 80% 구간이 조금 좁음", "고농도(≥36)는 6–16 µg/m³ 과소 예측"]],
    ["다음 과제", ["이웃 드롭아웃으로 희소 상황 학습", "관측망 솎아내기 실험과 센서 추가 효과 지도", "2025년 이후 실측 검증 완료", "고농도 구간 가중·보정 학습"]],
  ];
  cols.forEach(([h, items], i) => {
    const x = 0.8 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: 3.8, h: 4.8, rectRadius: 0.08, fill: { color: "2B4560" }, line: { color: "2B4560" }, objectName: "closing " + h });
    s.addText(h, { isTextBox: true, x: x + 0.25, y: 2.1, w: 3.3, h: 0.6, fontSize: 22, bold: true, color: C.accent6, margin: 0 });
    s.addText(items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1, paraSpaceAfter: 10 } })),
      { isTextBox: true, x: x + 0.25, y: 2.85, w: 3.3, h: 3.7, fontSize: 15, color: C.background1, valign: "top", margin: 0 });
  });
}

// ====================== Appendix ======================
section = "부록";
pres.addSection({ title: "부록" });
{
  const s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: section });
  s.addText("부록", { placeholder: "title" });
  s.addText("전체 성능표 · 지표 상세 · 실험 세부", { placeholder: "body" });
}
// A1: 36 systems, split by model family
{
  const hdr = full36[0].map(HEAD);
  const groups = [["A1-1. 전체 MAE — 기준선 계열", (r) => /^(시간|A |Modified)/.test(r[0])], ["A1-2. 전체 MAE — LightGBM · GCN-GRU", (r) => /^(B |C )/.test(r[0])], ["A1-3. 전체 MAE — DCRNN", (r) => /^D /.test(r[0])]];
  for (const [t, keep] of groups) {
    const s = slide(t, "analysis/common12_model_comparison_20261214/TEST_COMMON_FULL_36.md · †시간 지속은 진단용(목표 자신의 실측 사용)");
    const rows = [hdr, ...full36.slice(1).filter(keep).map((r) => r.map((c, j) => ({ text: c, options: { align: j > 1 ? "center" : "left" } })))];
    table(s, rows, { x: 0.6, y: 1.2, w: 12.1, colW: [3.6, 2.6, 1.1, 1.1, 1.1, 1.1, 1.5], fontSize: 11, rowH: 0.33, margin: 0.03 });
  }
}
// A2: RMSE and MBE
{
  const s = slide("A2. MAE · RMSE · MBE 상세 (대표 5개 시스템)", "analysis/common12_model_comparison_20261214/PPT_MAE.md · PPT_RMSE.md · PPT_MBE.md");
  for (const [k, met, y, extra] of [["MAE", mae, 1.2, true], ["RMSE", rmse, 3.05, true], ["MBE (예측 − 실측)", mbe, 4.9, false]]) {
    const rows = [[HEAD(k), ...HL.map(HEAD), HEAD("평균"), ...(extra ? [HEAD("기준선 대비")] : [])]];
    for (const fk of ["Baseline", "A", "B", "C", "D"]) {
      const r = fam(met, fk);
      rows.push([NAME[fk], ...H.map((h) => ({ text: extra ? f(r["h" + h], 3) : sg(r["h" + h], 3), options: { align: "center" } })),
        { text: extra ? f(r.mean, 3) : sg(r.mean, 3), options: { align: "center" } }, ...(extra ? [{ text: fk === "Baseline" ? "—" : sg(r.mean_improvement_pct, 2) + "%", options: { align: "center" } }] : [])]);
    }
    table(s, rows, { x: 0.6, y, w: 12.1, colW: extra ? [4.3, 1.25, 1.25, 1.25, 1.25, 1.4, 1.4] : [4.3, 1.5, 1.5, 1.5, 1.5, 1.8], fontSize: 11, rowH: 0.29, margin: 0.03 });
  }
}
// A3: case counts
{
  const s = slide("A3. 공통 평가 사례 수 (Common12, 2024)", "analysis/common12_model_comparison_20261214/TEST_COMMON_COUNTS.csv");
  const rows = [[HEAD("지평"), HEAD("달력상 사례"), HEAD("정답 있음"), HEAD("전 방법 공통 사례"), HEAD("공통 비율")]];
  D.c12_counts.forEach((c) => rows.push(["h" + c.h, c.calendar_expected.toLocaleString(), c.truth_valid.toLocaleString(), c.all_methods_common.toLocaleString(), f((100 * c.all_methods_common) / c.calendar_expected, 1) + "%"].map((t) => ({ text: String(t), options: { align: "center" } }))));
  table(s, rows, { x: 0.6, y: 1.3, w: 9.0, fontSize: 14, rowH: 0.48 });
  bullets(s, ["모든 방법이 예측을 낸 시각만 비교해 표본 차이를 없앰", "h12는 일부 방법의 예측이 빠진 시각이 많아 전 방법 공통 사례가 크게 줄어듦"], { x: 0.6, y: 4.2, w: 12.1, h: 1.5 });
}
// A4: four-season heatmap
{
  const s = slide("A4. 사계절별 개선율 (기준선 대비 MAE, %)", "analysis/local_r1_common64/region_season_horizon/results/all64_season_h_scores.csv");
  fig(s, "fig_season4.png", 0.6, 1.3, 6.8, 4.6, "사계절 × 지평 개선율");
  bullets(s, ["사계절로 나눠도 h0 약점과 h12 개선이라는 큰 그림은 같음", "겨울 h0이 가장 나쁨", "제주 h12는 여름 악화·가을 개선으로 부호가 반대", "여름 장흥읍·가을 대부동은 정답이 없어 유효 63곳 평균"], { x: 7.8, y: 1.4, w: 4.9, h: 5.0 });
}
// A5: ablation full table with CI
{
  const s = slide("A5. 피처 그룹 제거 전체 (ΔMAE [95% 구간])", "analysis/local_r1_common64/ablation/annual_comparison.csv");
  const G = [...new Set(D.ablation.map((x) => x.g))];
  const rows = [[HEAD("제거 그룹"), ...HL.map(HEAD)]];
  G.forEach((g) => rows.push([`${g} ${D.ablation.find((x) => x.g === g).name}`, ...H.map((h) => { const a = abl(g, h); return { text: `${sg(a.d, 3)}\n[${f(a.lo, 3)}, ${f(a.hi, 3)}]`, options: { align: "center", fill: { color: a.lo > 0 ? "FBEAE8" : a.hi < 0 ? "E8F5F3" : "FFFFFF" } } }; })]));
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [3.7, 2.1, 2.1, 2.1, 2.1], fontSize: 12, rowH: 0.62 });
  text(s, "붉은 칸: 구간 전체가 양수(제거하면 확실히 나빠짐) · 초록 칸: 구간 전체가 음수(제거하면 오히려 좋아짐)", { x: 0.6, y: 6.25, w: 12.1, h: 0.5, fontSize: 12, color: C.accent3 });
}
// A6: imbalance raw table
{
  const s = slide("A6. 국내외 불균형 정책별 MAE (64지점 자체 평가)", "analysis/local_r1_common64/network_imbalance/tables/own_scores.csv");
  const N = { R0: "R64 기존 · 중국 없음", R1: "R64 기존 · 중국 포함 (R1)", S0: "S32 상위 32곳 · 중국 없음", S1: "S32 상위 32곳 · 중국 포함", P0: "P20 압축 · 중국 없음", P1: "P20 압축 · 중국 포함" };
  const rows = [[HEAD("정책"), ...HL.map(HEAD)]];
  Object.keys(N).forEach((c) => rows.push([{ text: N[c], options: c === "R1" ? { bold: true } : {} }, ...H.map((h) => ({ text: f(imb(c, h), 3), options: Object.assign({ align: "center" }, c === "R1" ? { bold: true, fill: { color: "E8F5F3" } } : {}) }))]));
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [4.5, 1.9, 1.9, 1.9, 1.9], fontSize: 13, rowH: 0.48 });
}
// A7: s08 rule
{
  const s = slide("A7. Optimized-K의 s08 규칙이 남긴 칸", "docs/ANALYSIS_COMMON12_S3_S6_20261211.md · docs/common12_figures/s08_kept_rate.png");
  s.addImage({ path: IMG("s08_kept_rate.png"), x: 0.6, y: 1.3, w: 12.1, h: 12.1 * 510 / 1350, altText: "s08 규칙의 칸 유지 비율" });
  bullets(s, ["지평이 길수록 가까운 칸을 버리고 30–50 km 칸을 남김", "풍하보다 풍상 칸을 더 남김 (h3 0.34 대 0.12)", "규칙은 그럴듯했지만 이웃 수가 줄어 오차가 커짐"], { x: 0.6, y: 6.0, w: 12.1, h: 0.9, fontSize: 13 });
}
// A8: map service architecture
{
  const s = slide("A8. 지도 서비스 구성", "service/README.md");
  const box = [["에어코리아 · 기상청 API", 0.6], ["service/live.py\n매시 수집·특징 계산", 3.7], ["국내 전용 LightGBM\n분위수 q10·q50·q90", 6.8], ["FastAPI + Leaflet\n공개 링크 (Cloudflare)", 9.9]];
  box.forEach(([t, x], i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.0, w: 2.8, h: 1.4, rectRadius: 0.08, fill: { color: i === 2 ? C.accent2 : C.background2 }, line: { color: i === 2 ? C.accent2 : C.background2 }, objectName: "arch" + i });
    s.addText(t, { isTextBox: true, x, y: 2.0, w: 2.8, h: 1.4, fontSize: 14, bold: true, color: i === 2 ? C.background1 : C.text2, align: "center", valign: "middle", margin: 0.05 });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.82, y: 2.5, w: 0.28, h: 0.4, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "archArrow" + i });
  });
  bullets(s, [
    "2024 재생: Pod에서 미리 계산한 5 km 격자 2,928개 시각을 저장해 바로 표시",
    "센서 끄기: 요청 시 해당 측정소를 입력에서 빼고 주변 30 km 칸만 다시 계산",
    "검증 탭: 2025년 이후 64곳에서 모델 vs 실측 vs IDW, 80% 구간 포함률",
    "API 키는 환경변수로만 전달하고 파일·저장소에 남기지 않음",
  ], { x: 0.6, y: 4.0, w: 12.1, h: 2.7 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT, APPLY_THEME ? "(theme applied)" : "(theme NOT applied)");
})();
