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
const APPLY_THEME = process.env.APPLY_THEME;
const MAP_URL = process.env.MAP_URL || "https://consecutive-suggested-shoes-noble.trycloudflare.com";   // path to the pptx skill's scripts/apply_theme.js

const THEME = {
  name: "Team06 Haze",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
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
pres.title = "PM2.5 estimation and forecasting at unmonitored sites, Team 06";
pres.author = "Team 06";
const C = pres.SchemeColor;

// ---------- layouts (all white, like the content slides) ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 6.4, h: 2.0, fontSize: 38, bold: true, color: C.text2, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 6.4, h: 1.8, fontSize: 17, color: C.accent3, align: "left", valign: "top" }, text: "" } },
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
  title: "SECTION",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.8, w: 11.7, h: 1.2, fontSize: 36, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.0, fontSize: 16, color: C.accent3, align: "left", valign: "top" }, text: "" } },
  ],
});

// ---------- helpers ----------
const f = (x, n = 2) => (x === "" || x == null ? "—" : Number(x).toFixed(n));
const sg = (x, n = 2) => (Number(x) > 0 ? "+" : "") + f(x, n);
const H = [0, 3, 6, 12];
const HL = ["h0", "h3", "h6", "h12"];
let section = "Main";

function slide(title, src, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (src) s.addText("Source: " + src, { placeholder: "src" });
  if (notes) s.addNotes(notes);
  return s;
}
// **x** = bold navy keyword, !!x!! = bold orange number
function rich(t, base) {
  const out = []; const re = /(\*\*[^*]+\*\*|!![^!]+!!)/g; let last = 0, m;
  while ((m = re.exec(t))) {
    if (m.index > last) out.push({ text: t.slice(last, m.index), options: Object.assign({}, base) });
    const hot = m[0].startsWith("!!");
    out.push({ text: m[0].slice(2, -2), options: Object.assign({}, base, { bold: true, color: hot ? C.accent1 : C.text2 }) });
    last = m.index + m[0].length;
  }
  if (last < t.length) out.push({ text: t.slice(last), options: Object.assign({}, base) });
  return out;
}
// multi-line text: split on \n first so highlighted runs stay on their line
function richLines(t, base) {
  const lines = t.split("\n"), out = [];
  lines.forEach((ln, i) => { const r = rich(ln || " ", base); if (i < lines.length - 1) r[r.length - 1].options.breakLine = true; out.push(...r); });
  return out;
}
function text(s, t, o) { s.addText(richLines(t), Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0.05 }, o)); }
function bullets(s, items, o) {
  const runs = [];
  items.forEach((t, i) => {
    const r = rich(t);
    Object.assign(r[0].options, { bullet: true, paraSpaceAfter: 6 });
    if (i < items.length - 1) r[r.length - 1].options.breakLine = true;
    runs.push(...r);
  });
  s.addText(runs, Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0.05 }, o));
}
function card(s, x, y, w, h, head, body, tint) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: tint || C.background2 }, line: { color: tint || C.background2 }, objectName: "card " + head });
  s.addText(head, { isTextBox: true, x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.45, fontSize: 16, bold: true, color: C.text2, margin: 0 });
  s.addText(richLines(body), { isTextBox: true, x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.7, fontSize: 14, color: C.text1, valign: "top", margin: 0 });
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

// ---------- data shorthands ----------
const NAME = { Baseline: "Baseline · IDW / persistence (Local-Full)", A: "A Kriging / SARIMA+IDW · Wind-K64", B: "B LightGBM · Wind-K64", C: "C GCN-GRU · Wind-K32", D: "D DCRNN · Nearest-K64" };
const mae = D.c12.mae, rmse = D.c12.rmse, mbe = D.c12.mbe;
const fam = (rows, k) => rows.find((r) => r.family === k);
const r1 = D.r1_annual;
const full36 = D.c12_full;                    // header + 36 rows, strings as published
const row36 = (model, sel) => full36.find((r) => r[0].startsWith(model) && r[1] === sel);
const bOpt = row36("B LightGBM", "Optimized-K64"), bWind = row36("B LightGBM", "Wind-K64");
const imb = (c, h) => D.imbalance[`${c}|${h}`];
const abl = (g, h) => D.ablation.find((x) => x.g === g && x.h === h);
const shapRow = (h, season) => D.shap.find((r) => r[0] === String(h) && r[1] === season);
const al = (h) => D.alerts.find((r) => r.h === h);
// published row labels are Korean; translate for display only
const SEL_EN = { "목표 현재 실측 유지†": "Hold target obs.†" };
const MODEL_EN = [[/^시간 지속/, "Temporal persistence†"], [/^A 일반 IDW \/ 공간 지속/, "A plain IDW / spatial persistence"], [/^A 크리깅 \/ SARIMA\+IDW/, "A Kriging / SARIMA+IDW"],
  [/^Modified IDW — Choi·Chong/, "Modified IDW (Choi & Chong)"]];
const enModel = (t) => { for (const [re, en] of MODEL_EN) if (re.test(t)) return en; return t; };
const HDR_EN = { "모델": "Model", "입력 선택": "Selection", "2024 평균 MAE": "2024 mean MAE" };

// sanity checks on what the slides claim in words
if (fam(mae, "B").mean_improvement_pct < fam(mae, "D").mean_improvement_pct) throw new Error("B is not the best mean MAE");
if (!(fam(mae, "D").h12 < fam(mae, "B").h12)) throw new Error("D h12 claim changed");
if (!(fam(rmse, "C").mean_improvement_pct < 0)) throw new Error("C RMSE claim changed");
if (!(r1[0].skill_lo < 0 && r1[0].skill_hi > 0)) throw new Error("h0 CI no longer spans 0");
if (!(abl("G5", 12).d > abl("G1", 12).d)) throw new Error("ablation ordering changed");

// =====================================================================
// 1. Title
pres.addSection({ title: "Main" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
  s.addText("PM2.5 estimation and forecasting at unmonitored sites", { placeholder: "title" });
  s.addText([{ text: "Current estimate (h0) and 3, 6, 12 h forecasts from surrounding stations and weather", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Kim Juyoung, Jang Seowon, Jeon Dain, Jeon Hyerin", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Team 06, Time Series Data Analysis, December 2026" }], { placeholder: "body" });
  s.addImage({ path: IMG("map_median.jpg"), x: 7.6, y: 1.6, w: 5.2, h: 3.25, altText: "Nationwide 5 km PM2.5 map" });
  s.addText([{ text: "Live map: ", options: { bold: true, color: C.text2 } }, { text: MAP_URL, options: { hyperlink: { url: MAP_URL }, color: C.accent5 } }], { isTextBox: true, x: 7.6, y: 4.95, w: 5.7, h: 0.4, fontSize: 10.5, margin: 0 });
  s.addNotes("Combines the team's results (Common12 model comparison, Common64 R1 analysis, SHAP) and the map service.");
}

// 17. Prior work: design and coverage
{
  const s = slide("Related work: coverage and tasks",
    "Choi & Chong (2022), Atmosphere 13(5):846 · O, Yoon & Park (2025), Atmos. Meas. Tech. 18:1471 · our r from canonical_predictions.parquet",
    "Compared with the two closest Korean hourly studies. Validation designs differ, so published numbers are not directly comparable.");
  table(s, [[HEAD("Item"), HEAD("Choi & Chong (2022)"), HEAD("O, Yoon & Park (2025)"), HEAD("This study")],
    ["Coverage", "Seoul · Gyeonggi, 100 stations", "Nationwide urban, 499 stations", "Nationwide 504 inputs, 64 test sites (6 regions), 5 km grid of 6,538 cells"],
    ["Inputs", "Surrounding PM only (distance-weighted)", "GEMS satellite AOD + weather, daytime only", "Surrounding PM + ASOS weather + terrain + China, 24 h"],
    ["Task", "Same-time interpolation", "Same-time estimation", "Same-time estimation + 3/6/12 h forecasts"],
    ["Validation", "70 stations predict 30", "Random 5-fold (other times of a site in training)", "64 test sites fully excluded from training and neighbours"],
    ["Reported", "RMSE · MAPE (MAPE 2.5–4.1% below IDW)", "r 0.70 (0.85 with station gases)", `MAE · RMSE · CSI; r h0 ${f(al(0).r_B, 2)} · h12 ${f(al(12).r_B, 2)}`],
    ["Wind", "None (weights tuned by per-station error)", "As weather covariates only", "Neighbours chosen by wind (Wind-K) + 32 direction-distance cells"],
    ["Output", "Point estimates", "Estimate map", "Quantile intervals · exceedance · live map · sensor what-if"]],
    { x: 0.5, y: 1.3, w: 12.3, colW: [1.3, 3.3, 3.4, 4.3], fontSize: 12, rowH: 0.62 });
  s.addText("Shared limits: neither study forecasts ahead; Choi & Chong note they cannot estimate values outside the observed range",
    { isTextBox: true, x: 0.5, y: 6.35, w: 12.3, h: 0.4, fontSize: 12, italic: true, color: C.text2, margin: 0 });
}

// 3. Feedback and changes made
{
  const s = slide("Feedback & Changes Made", "mid-term feedback, 2026-12-01 (team notes)",
    "Seven points from the mid-term feedback and where each is addressed in this deck.");
  const rows = [[HEAD("#"), HEAD("Feedback"), HEAD("Change made")],
    ["1", "Focus on sites with no monitor", "**h0 estimate + 3/6/12 h forecast** at sensor-free sites"],
    ["2", "Validate on many held-out sites, using only inputs such a site would have", "**64 held-out sites**, removed from labels and neighbours; no on-site PM or weather"],
    ["3", "Show which stations help, when, and at what cost", "**Wind-K** selection, neighbour count vs. MAE, region and season, ablation, SHAP"],
    ["4", "Treat alerts and foreign inputs as conditions, not separate tasks", "**High-PM scores**, exceedance map layer, domestic vs. China test"]];
  table(s, rows.map((r, i) => i === 0 ? r : [{ text: r[0], options: { align: "center", bold: true, color: C.accent1 } }, r[1], { text: rich(r[2]) }]),
    { x: 0.6, y: 1.3, w: 12.1, colW: [0.5, 5.0, 6.6], fontSize: 14, rowH: 0.66 });
  s.addText("Gaps in prior work", { isTextBox: true, x: 0.6, y: 4.85, w: 12.1, h: 0.4, fontSize: 16, bold: true, color: C.text2, margin: 0 });
  const gaps = [
    ["Same time only", "No study forecasts ahead; we add **3, 6, 12 h** forecasts"],
    ["Leaky validation", "Random folds put other times of the same site in training; we hold out **whole sites**"],
    ["Wind barely used", "Wind is ignored or only a covariate; we pick neighbours **by wind direction**"],
  ];
  gaps.forEach(([h, t], i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.3, w: 3.9, h: 1.45, rectRadius: 0.08, fill: { color: "FBEAE8" }, line: { color: "FBEAE8" }, objectName: "gap" + i });
    s.addText([{ text: h, options: { bold: true, color: C.accent4, breakLine: true } }, ...rich(t)], { isTextBox: true, x: x + 0.2, y: 5.4, w: 3.5, h: 1.25, fontSize: 13, color: C.text1, valign: "top", margin: 0 });
  });
}

// 2. Problem and questions
{
  const s = slide("Can we know PM2.5 where there is no monitor?", "repository README (research questions, task definition)",
    "The target's own PM2.5 and on-site weather are excluded. Only surrounding stations and ASOS are used.");
  card(s, 0.6, 1.4, 5.9, 2.4, "Task",
    "The target has **no PM2.5 or weather sensor**\n· h0: estimate the current value\n· h3, h6, h12: forecast ahead\nInputs: other stations and ASOS up to time t");
  card(s, 0.6, 4.1, 5.9, 2.5, "Main baselines",
    "· h0: **distance IDW** at t\n· h>0: **spatial persistence** (IDW at t held constant)\nNo target PM history, no future weather");
  const q = [
    ["Q1", "Can we estimate and forecast better than simple interpolation and persistence?"],
    ["Q2", "Which stations (direction, distance) help, under which wind, season and horizon?"],
    ["Q3", "How do station selection and compression change error and compute?"],
  ];
  q.forEach(([k, t], i) => {
    const y = 1.4 + i * 1.75;
    s.addShape(pres.shapes.OVAL, { x: 7.0, y: y + 0.15, w: 0.9, h: 0.9, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "q" + k });
    s.addText(k, { isTextBox: true, x: 7.0, y: y + 0.15, w: 0.9, h: 0.9, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText(t, { isTextBox: true, x: 8.1, y, w: 4.6, h: 1.2, fontSize: 16, color: C.text1, valign: "middle", margin: 0 });
  });
}

// 4. Data and evaluation design
{
  const s = slide("Data and evaluation design", "README · docs/EXPERIMENT_CONTROLS_COMMON64_R1_20261213.md",
    "2024 is used once, for the final test. Evaluation sites are removed from both training labels and neighbour inputs.");
  stat(s, 0.6, 1.4, 2.9, "504", "domestic PM2.5 input stations (2021–24, hourly)");
  stat(s, 3.6, 1.4, 2.9, "96", "ASOS weather stations");
  stat(s, 6.6, 1.4, 2.9, "21", "Chinese stations (3 regional means, lags)");
  stat(s, 9.6, 1.4, 3.1, "12 → 64", "evaluation sites (held out of training)", C.accent2);
  const steps = [["2021–22", "train"], ["2023", "validate · choose settings"], ["2021–23", "refit"], ["2024", "single final test"]];
  steps.forEach(([y, t], i) => {
    const x = 0.6 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.6, w: 2.7, h: 1.2, rectRadius: 0.08, fill: { color: i === 3 ? C.accent2 : C.background2 }, line: { color: i === 3 ? C.accent2 : C.background2 }, objectName: "step " + y });
    s.addText([{ text: y, options: { bold: true, fontSize: 18, breakLine: true } }, { text: t, options: { fontSize: 14 } }],
      { isTextBox: true, x, y: 3.6, w: 2.7, h: 1.2, align: "center", valign: "middle", color: i === 3 ? C.background1 : C.text2, margin: 0 });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.75, y: 4.0, w: 0.3, h: 0.4, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "arrow" + i });
  });
  bullets(s, [
    "Forecast origins **every 3 h** on hourly data; origin and label in the same year",
    "Scored per site, then **site-equal mean**; 95% CI from a **7-day block bootstrap** (1,000 draws)",
  ], { x: 0.6, y: 5.2, w: 12.1, h: 1.5 });
}

// 5. Models and neighbour policies
{
  const s = slide("Baselines, four models and neighbour selection", "README · final/PIPELINE.md",
    "A is the statistical baseline family, B a tree model on tabular features, C and D graph neural networks. All four use the same selection policies.");
  const m = [
    ["A", "Kriging · SARIMA+IDW", "Strong statistical baseline: spatial interpolation plus a time model"],
    ["B", "LightGBM", "One model per horizon on neighbour PM, wind, weather, terrain and China features"],
    ["C", "GCN-GRU", "Graph convolution + recurrent network"],
    ["D", "DCRNN", "Diffusion-convolutional recurrent network, four horizons jointly"],
  ];
  m.forEach(([k, n, d], i) => {
    const x = 0.6 + i * 3.1;
    s.addShape(pres.shapes.OVAL, { x: x + 0.05, y: 1.45, w: 0.7, h: 0.7, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "model" + k });
    s.addText(k, { isTextBox: true, x: x + 0.05, y: 1.45, w: 0.7, h: 0.7, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText(n, { isTextBox: true, x, y: 2.3, w: 2.8, h: 0.5, fontSize: 17, bold: true, color: C.text2, margin: 0 });
    s.addText(d, { isTextBox: true, x, y: 2.8, w: 2.8, h: 1.2, fontSize: 14, color: C.text1, valign: "top", margin: 0 });
  });
  table(s, [
    [HEAD("Selection policy"), HEAD("Which stations become inputs")],
    ["Local-Full", "All stations within 50 km"],
    ["Nearest-K (32 · 64)", "The K closest stations"],
    ["Wind-K (32 · 64)", "K stations, upwind first"],
    ["Optimized-K (32 · 64)", "Only the distance-direction cells kept by a data-driven selection rule"],
  ], { x: 0.6, y: 4.3, w: 12.1, colW: [3.2, 8.9], fontSize: 14 });
}

// 6. Feature engineering ①: inputs + Wind-K cells
{
  const s = slide("Feature engineering (1/2): 287 model inputs",
    "models/b_wind_k64_common64/final/inputs.parquet (R1 input columns) · final/features.py · final/config.py",
    "Neighbour PM summarised into 32 fixed cells makes up more than half of the inputs. Dots in the right figure are an illustration.");
  fig(s, "fig_budget.png", 0.5, 1.3, 6.0, 3.3, "Feature counts by group");
  bullets(s, [
    "**Cell value**: inverse-distance (p = 2) mean of the selected stations in that cell",
    "**Cell terrain**: mean height gap and highest ridge between target and neighbours",
    "**Target weather** interpolated from ASOS; **China** as 3 regional means with lags",
  ], { x: 0.5, y: 4.75, w: 6.0, h: 2.0, fontSize: 13 });
  fig(s, "fig_cells.png", 6.8, 1.3, 6.0, 3.2, "32-cell layout and Wind-K score");
  const steps = [
    ["1 Candidates", "3K nearest stations with data within 50 km"],
    ["2 Select", "rank by d·(1+λ(1−cos Δθ)), λ=1, keep K=64; calm (<1.5 m/s) → nearest"],
    ["3 Summarise", "8 directions × 0–5·5–15·15–30·30–50 km = 32 cells"],
    ["4 Fixed slots", "cell index = direction and distance, so the model learns which side matters"],
  ];
  steps.forEach(([h, t], i) => {
    const x = 6.8 + (i % 2) * 3.0, y = 4.75 + Math.floor(i / 2) * 1.0;
    s.addText([{ text: h, options: { bold: true, color: C.accent1, breakLine: true } }, { text: t }],
      { isTextBox: true, x, y, w: 2.9, h: 0.95, fontSize: 12, color: C.text1, valign: "top", margin: 0 });
  });
}

// 7. Feature engineering ②: leakage rules and model settings
{
  const s = slide("Feature engineering (2/2): inputs an unmonitored site can have", "README · AGENTS.md (experiment contract) · models/b_wind_k64_common64/final/meta.json",
    "Leakage rules decide whether the results can be trusted. Future weather and the target's own observations are never used.");
  card(s, 0.6, 1.3, 5.9, 2.6, "Never used",
    "· Target's **own PM2.5**, current or past\n· ASOS **within 1 km** of the target (on-site weather)\n· **Future weather**, back-trajectories (HYSPLIT)\n· Labels and neighbour values of the **64 test sites** during training", "FBEAE8");
  card(s, 0.6, 4.1, 5.9, 2.6, "Built at the target",
    "· Weather: ASOS **interpolated at time t**\n· Neighbours chosen with **wind at t** only\n· Rain: missing is not zero, kept with a **quality flag**\n· Terrain from coordinates (DEM, land cover, coast)", "E8F5F3");
  table(s, [[HEAD("LightGBM R1 setting"), HEAD("Value")],
    ["Objective · learning rate", "L2 · 0.05"], ["Leaves · min samples per leaf", "63 · 200"], ["Feature · row subsampling", "0.8 · 0.8 (every iteration)"], ["L2 regularisation", "1.0"],
    ["Trees (h0/h3/h6/h12)", "1609 / 975 / 588 / 167"], ["Tree count chosen by", "early stopping, 77 internal 2023 sites"], ["Final fit", "2021–23, 440 sites, seed 11"]],
    { x: 6.9, y: 1.3, w: 5.8, colW: [2.9, 2.9], fontSize: 13, rowH: 0.52 });
}

// 8. Common12 MAE (core)
{
  const s = slide("Common12: LightGBM cuts mean MAE by 9.5%",
    "analysis/common12_model_comparison_20261214/PPT_MAE.md · PPT_RMSE.md · 2024 test, 12 sites, cases common to all methods per horizon, seed 11",
    "Representative settings were chosen on 2023 validation. Mean = equal weight over four horizons. Single seed and 12 sites, so no significance test. Table in appendix A2.");
  fig(s, "fig_c12.png", 0.6, 1.25, 12.1, 4.5, "Common12 MAE by horizon and improvement");
  bullets(s, [
    `**B LightGBM** has the lowest four-horizon mean, !!${f(fam(mae, "B").mean, 3)}!! (h0 ${f(fam(mae, "B").h0, 3)}, h12 ${f(fam(mae, "B").h12, 3)})`,
    "At h0 every model is close to the baseline, since **IDW is already strong** for same-time values; the gap widens with horizon",
  ], { x: 0.6, y: 5.85, w: 12.1, h: 1.0, fontSize: 14 });
}

// 9. RMSE and bias
{
  const s = slide("RMSE and bias change the ranking",
    "analysis/common12_model_comparison_20261214/PPT_RMSE.md · PPT_MBE.md (MBE = predicted − observed)",
    "Differences that MAE alone hides. B also reduces large errors but over-predicts at long horizons.");
  fig(s, "fig_bias.png", 0.6, 1.3, 7.0, 5.4, "MBE by horizon");
  const B = fam(rmse, "B"), Cc = fam(rmse, "C"), Dd = fam(rmse, "D");
  card(s, 7.9, 1.35, 4.8, 1.65, "B LightGBM", `Mean RMSE !!${sg(B.mean_improvement_pct, 1)}%!!, so large errors shrink too.\nh12 MBE ${sg(fam(mbe, "B").h12, 2)}: **over-predicts** far ahead`);
  card(s, 7.9, 3.15, 4.8, 1.65, "C GCN-GRU", `MAE ${sg(fam(mae, "C").mean_improvement_pct, 1)}% better, but RMSE !!${sg(Cc.mean_improvement_pct, 1)}%!!.\nOccasional large misses`);
  card(s, 7.9, 4.95, 4.8, 1.65, "D DCRNN", `**Lowest h12 MAE**, !!${f(fam(mae, "D").h12, 3)}!!.\nh12 RMSE is still lower for B (${f(B.h12, 2)}) than D (${f(Dd.h12, 2)})`);
}

// 10. Neighbour policies
{
  const s = slide("Too few neighbours hurts; Optimized-K brings no gain",
    "docs/ANALYSIS_COMMON12_S3_S6_20261211.md · analysis/common12_model_comparison_20261214/TEST_COMMON_FULL_36.md",
    "Going from 22 to 43 neighbours barely changes MAE. Optimized-K, with 11–16 neighbours, is worse for all four models.");
  fig(s, "fig_policy.png", 0.5, 1.3, 7.0, 5.4, "Mean MAE by model and policy");
  bullets(s, [
    `**Full, Nearest and Wind-K** differ little (B mean MAE 4.84–4.91); only D gets worse under Full (${row36("D DCRNN", "Local-Full(50km)")[6]})`,
    `**Optimized-K** keeps 11–16 neighbours: cheaper, but error rises !!6–13%!! (B ${bOpt[6]} vs. ${bWind[6]} with Wind-K64)`,
    "At longer horizons the selection rule keeps **far upwind cells** (30–50 km), which is physically plausible",
    "Having **enough neighbours** matters more than how they are picked",
  ], { x: 7.5, y: 1.45, w: 5.2, h: 5.3 });
}

// 11. Common64 R1
{
  const s = slide("Common64 (final model R1): 6–10% better forecasts",
    "analysis/local_r1_common64/README.md · annual_summary_verified.csv · 64 sites, 95% CI from 7-day block bootstrap (1,000 draws)",
    "64 evaluation sites narrow the intervals. At h0 the interval includes 0, so R1 is indistinguishable from the baseline.");
  fig(s, "fig_r1.png", 0.6, 1.25, 12.1, 4.5, "R1 paired MAE and improvement");
  bullets(s, [
    `**h0**: ${sg(r1[0].skill_pct)}% [${sg(r1[0].skill_lo)}, ${sg(r1[0].skill_hi)}], no different from IDW.  **h3–h12**: the whole interval is above zero, !!+6.4 to +9.7%!!`,
    "R1 trains on 440 sites with 77 for internal validation; the **64 test sites** never enter training or neighbour inputs",
  ], { x: 0.6, y: 5.85, w: 12.1, h: 1.0, fontSize: 14 });
}

// 12. Region x season (bigger figure)
{
  const s = slide("By region and season: winter h0 and Jeju are weak spots",
    "analysis/local_r1_common64/region_season_horizon/results/region_season_h_scores.csv · all64_season_h_scores.csv",
    "Cells show MAE improvement over the baseline (%). Blue = better, red = worse. Jeju has only two evaluation sites.");
  fig(s, "fig_region.png", 0.5, 1.2, 12.3, 4.55, "Improvement by region × season × horizon");
  bullets(s, [
    `**Cold-season h0** is the weak spot (!!${sg(D.season["cold|0"])}%!!); forecasts improve in both seasons`,
    "**Yeongnam** is worse at h0 in both seasons but better at h12",
  ], { x: 0.6, y: 5.85, w: 6.0, h: 1.0, fontSize: 13 });
  bullets(s, [
    "**Gangwon** gains most, in the warm season at h0–h6",
    "**Jeju** is worse at every horizon in the warm season (only 2 sites)",
  ], { x: 6.8, y: 5.85, w: 5.9, h: 1.0, fontSize: 13 });
}

// 13. Ablation (slightly bigger figure)
{
  const s = slide("What helps the forecast: feature-group ablation",
    "analysis/local_r1_common64/ablation/annual_comparison.csv · each group removed and retrained with the same procedure, 95% block-bootstrap CI",
    "Each group was removed and the model retrained. Group values must not be summed into a total contribution. Full numbers in appendix A5.");
  fig(s, "fig_ablation.png", 0.4, 1.25, 9.2, 5.5, "Ablation ΔMAE forest plot");
  const g5 = abl("G5", 12);
  bullets(s, [
    `**China** helps most at h12: !!${sg(g5.d, 3)}!! [${f(g5.lo, 3)}, ${f(g5.hi, 3)}]`,
    "**Wind, temperature, humidity** help at h3–h6",
    "**Terrain** helps at h3–h6, not at h12",
    "At h0 dropping most groups slightly helps; **current neighbour PM** carries the estimate",
  ], { x: 9.8, y: 1.45, w: 3.0, h: 5.3, fontSize: 13 });
}

// 14. SHAP
{
  const s = slide("SHAP: the further ahead, the more China matters",
    "analysis/targets64_shap_20261213/local_R1/SHAP_RESULTS.md · site-equal mean |group SHAP| over 64 sites, 2024",
    "SHAP size is the contribution to the prediction, not the causal source contribution.");
  fig(s, "fig_shap.png", 0.6, 1.25, 12.1, 4.5, "Group SHAP by season");
  bullets(s, [
    `Cold season: **current domestic PM** falls ${shapRow(3, "추운")[2]} → ${shapRow(12, "추운")[2]} from h3 to h12 while **China** rises ${shapRow(3, "추운")[4]} → ${shapRow(12, "추운")[4]}; at h12 China counts !!+0.96 [0.11, 2.13]!! more in the cold season`,
    "Current domestic PM is still the largest group at h12; China ranks first only for some Gangwon and Jeju seasons",
  ], { x: 0.6, y: 5.85, w: 12.1, h: 1.0, fontSize: 14 });
}

// 15. Network imbalance
{
  const s = slide("Fewer domestic inputs do not consistently raise the China gain",
    "analysis/local_r1_common64/network_imbalance/tables/cn_gains.csv · own_scores.csv · 95% block-bootstrap CI",
    "R64 is the original Wind-K64, S32 its top 32 stations, P20 the same information averaged in 20 km / 8-station units.");
  fig(s, "fig_cn.png", 0.5, 1.3, 7.6, 5.4, "China gain by policy");
  bullets(s, [
    "In all three policies the **China gain** is about zero at h0 and **grows at h6–h12**",
    `With 32 domestic stations (S1) h12 MAE is ${f(imb("S1", 12), 3)}, **worse** than R1 (${f(imb("R1", 12), 3)})`,
    "So there is **no general masking effect** from the large domestic network",
    "This does not isolate the count effect of 504 domestic vs. 21 Chinese stations",
  ], { x: 8.4, y: 1.45, w: 4.3, h: 5.3, fontSize: 13 });
}

// 16. High concentration
{
  const s = slide("High PM (≥36): fewer false alarms, peaks under-predicted",
    "computed from analysis/local_r1_common64/region_season_horizon/results/canonical_predictions.parquet (extract_numbers.py) · 64 sites, common cases; ΔCSI with 7-day block bootstrap (1,000 draws)",
    "Threshold = AirKorea 'bad' boundary 36 µg/m³. 6.4% of 2024 test cases exceed it. Pooled over sites and times.");
  fig(s, "fig_alerts.png", 0.5, 1.3, 12.3, 3.9, "High-PM CSI, POD, FAR and bias");
  bullets(s, [
    `**CSI** rises clearly only at h3: ${f(al(3).csi_A, 3)} → ${f(al(3).csi_B, 3)} (!!${sg(al(3).dcsi, 3)}!! [${f(al(3).dcsi_lo, 3)}, ${f(al(3).dcsi_hi, 3)}]); h0 matches IDW`,
    `**False alarms** drop at h12 (FAR ${f(al(12).far_A, 2)} → ${f(al(12).far_B, 2)}), at the cost of a slightly lower hit rate at h6–12`,
    `When observed ≥36, both methods **under-predict** (h0 !!${f(al(0).mbe_hi_B, 1)}!!, h12 !!${f(al(12).mbe_hi_B, 1)}!! µg/m³)`,
  ], { x: 0.6, y: 5.3, w: 12.1, h: 1.5, fontSize: 13 });
}

// 18. Prior work: same protocol
{
  const s = slide("Comparison with other studies",
    "analysis/common12_model_comparison_20261214/TEST_COMMON_FULL_36.md (Modified IDW = paper's formula applied to our data, h0 auxiliary baseline) · r: canonical_predictions.parquet",
    "Modified IDW is recomputed by applying the paper's formula to our data and test sites, not copied from the paper.");
  fig(s, "fig_prior.png", 0.5, 1.35, 6.6, 4.3, "Same-protocol h0 MAE");
  bullets(s, [
    "**Modified IDW** on our data is slightly worse than standard IDW (3.853 vs. 3.781); its per-station error weighting does not carry over",
    "**LightGBM** has the lowest h0 MAE on the same cases, !!3.598!! (4.8% below standard IDW)",
    `The larger gap is in **forecasting**, which neither study covers: h12 correlation ${f(al(12).r_A, 2)} → ${f(al(12).r_B, 2)}, MAE !!−9.7%!! (64 sites)`,
    "A fair satellite-AOD comparison needs the same validation and GEMS data access, so it is on hold",
  ], { x: 7.4, y: 1.4, w: 5.4, h: 5.3, fontSize: 13 });
}

// 19. Map service
{
  const s = slide("Map service: a nationwide 5 km grid",
    "service/ (FastAPI + Leaflet) · screen: 2024-03-29 00:00 replay",
    "Live demo via a public link. The grid uses a domestic-only model trained without China inputs; squares are R1 predictions at the 64 test sites.");
  s.addImage({ path: IMG("map_median.jpg"), x: 0.6, y: 1.35, w: 6.0, h: 3.75, altText: "Median map" });
  s.addImage({ path: IMG("map_uncertainty.jpg"), x: 6.75, y: 1.35, w: 6.0, h: 3.75, altText: "Uncertainty map" });
  text(s, "Median estimate (●: station observations, ■: R1 at 64 test sites)", { x: 0.6, y: 5.12, w: 6.0, h: 0.35, fontSize: 12, color: C.accent3 });
  text(s, "Uncertainty (80% interval width, q90 − q10)", { x: 6.75, y: 5.12, w: 6.0, h: 0.35, fontSize: 12, color: C.accent3 });
  bullets(s, [
    "**6,538 cells × 2,928 times** in 2024 (every 3 h), switchable between h0, +3, +6 and +12 h",
    "**Hourly live updates** from AirKorea and KMA, plus a high-PM probability layer",
    "The live grid uses a **domestic-only model**, within 1–2% of R1 MAE at the 64 sites",
  ], { x: 0.6, y: 5.55, w: 12.1, h: 1.35, fontSize: 14 });
}

// 20. What-if
{
  const s = slide("What changes when a sensor is switched off?",
    "service/whatif.py · screen: 2024-03-29 00:00, Seoul Jung-gu station switched off",
    "Clicking a station recomputes without it and shows the difference over grid cells within 30 km. The 2025+ validation will be filled in once data collection finishes.");
  s.addImage({ path: IMG("map_whatif.jpg"), x: 0.6, y: 1.35, w: 7.2, h: 4.5, altText: "Sensor what-if difference map" });
  card(s, 8.1, 1.35, 4.6, 2.3, "Sensor what-if",
    "Seoul Jung-gu: observed **22**, estimated without the station **28.4**\nError !!+6.4 µg/m³!!, changes shown in 114 cells\nUp to 5 stations at once");
  card(s, 8.1, 3.85, 4.6, 2.0, "Validation from 2025 (in progress)",
    "A validation tab compares the model with the **last 3 months of AirKorea data**. Numbers will be added when collection finishes", "FBF3E6");
  s.addText([{ text: "Live demo: ", options: { bold: true, color: C.text2 } }, { text: MAP_URL, options: { hyperlink: { url: MAP_URL }, color: C.accent5 } }], { isTextBox: true, x: 0.6, y: 6.05, w: 12.1, h: 0.5, fontSize: 15, margin: 0 });
}

// 21. Conclusion (white, like content slides)
{
  const s = slide("Conclusion", null, "Answers to the three research questions, limits and next steps.");
  const cols = [
    ["Answers", ["Q1: h0 matches IDW; h3–12 improve 6–10%", "Q2: current domestic PM near term; China, wind and weather further ahead", "Q3: too few neighbours hurts; Optimized-K did not help"]],
    ["Limits", ["Single seed, one test year (2024)", "64 test sites; few in Jeju and Gangwon", "B over-predicts far ahead; 80% intervals slightly narrow", "High PM (≥36) under-predicted by 6–16 µg/m³"]],
    ["Next steps", ["Neighbour dropout to learn sparse settings", "Network thinning and a sensor-value map", "Finish the 2025+ validation", "Weighting or correction for high PM"]],
  ];
  cols.forEach(([h, items], i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.4, w: 3.9, h: 5.3, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "closing " + h });
    s.addText(h, { isTextBox: true, x: x + 0.25, y: 1.6, w: 3.4, h: 0.6, fontSize: 22, bold: true, color: C.accent1, margin: 0 });
    s.addText(items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1, paraSpaceAfter: 10 } })),
      { isTextBox: true, x: x + 0.25, y: 2.35, w: 3.4, h: 4.2, fontSize: 16, color: C.text1, valign: "top", margin: 0 });
  });
}

// ====================== Appendix ======================
section = "Appendix";
pres.addSection({ title: "Appendix" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: section });
  s.addText("Appendix", { placeholder: "title" });
  s.addText("Full results · metric details · experiment details", { placeholder: "body" });
}
// A1: 36 systems, split by model family
{
  const hdr = full36[0].map((c) => HEAD(HDR_EN[c] || c));
  const groups = [["A1-1. Full MAE: baseline family", (r) => /^(시간|A |Modified)/.test(r[0])], ["A1-2. Full MAE: LightGBM, GCN-GRU", (r) => /^(B |C )/.test(r[0])], ["A1-3. Full MAE: DCRNN", (r) => /^D /.test(r[0])]];
  for (const [t, keep] of groups) {
    const s = slide(t, "analysis/common12_model_comparison_20261214/TEST_COMMON_FULL_36.md · †temporal persistence is diagnostic only (uses the target's own observations)");
    const rows = [hdr, ...full36.slice(1).filter(keep).map((r) => r.map((c, j) => ({ text: j === 0 ? enModel(c) : (SEL_EN[c] || c), options: { align: j > 1 ? "center" : "left" } })))];
    table(s, rows, { x: 0.6, y: 1.2, w: 12.1, colW: [3.6, 2.6, 1.1, 1.1, 1.1, 1.1, 1.5], fontSize: 11, rowH: 0.33, margin: 0.03 });
  }
}
// A2: RMSE and MBE
{
  const s = slide("A2. MAE · RMSE · MBE detail (five representative systems)", "analysis/common12_model_comparison_20261214/PPT_MAE.md · PPT_RMSE.md · PPT_MBE.md");
  for (const [k, met, y, extra] of [["MAE", mae, 1.2, true], ["RMSE", rmse, 3.05, true], ["MBE (predicted − observed)", mbe, 4.9, false]]) {
    const rows = [[HEAD(k), ...HL.map(HEAD), HEAD("Mean"), ...(extra ? [HEAD("vs. baseline")] : [])]];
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
  const s = slide("A3. Common evaluation cases (Common12, 2024)", "analysis/common12_model_comparison_20261214/TEST_COMMON_COUNTS.csv");
  const rows = [[HEAD("Horizon"), HEAD("Calendar cases"), HEAD("With label"), HEAD("Common to all methods"), HEAD("Common share")]];
  D.c12_counts.forEach((c) => rows.push(["h" + c.h, c.calendar_expected.toLocaleString("en-US"), c.truth_valid.toLocaleString("en-US"), c.all_methods_common.toLocaleString("en-US"), f((100 * c.all_methods_common) / c.calendar_expected, 1) + "%"].map((t) => ({ text: String(t), options: { align: "center" } }))));
  table(s, rows, { x: 0.6, y: 1.3, w: 9.0, fontSize: 14, rowH: 0.48 });
  bullets(s, ["Only times where every method produced a prediction are compared, removing sample differences", "At h12 many times lack some method's prediction, so common cases drop sharply"], { x: 0.6, y: 4.2, w: 12.1, h: 1.5 });
}
// A4: four-season heatmap
{
  const s = slide("A4. Improvement by season (MAE vs. baseline, %)", "analysis/local_r1_common64/region_season_horizon/results/all64_season_h_scores.csv");
  fig(s, "fig_season4.png", 0.6, 1.3, 6.8, 4.6, "Season × horizon improvement");
  bullets(s, ["Four seasons show the same picture: weak h0, better h12", "Winter h0 is the worst", "Jeju h12 flips sign: worse in summer, better in autumn", "Summer Jangheung and autumn Daebu lack labels: mean over 63 valid sites"], { x: 7.8, y: 1.4, w: 4.9, h: 5.0 });
}
// A5: ablation full table with CI
{
  const s = slide("A5. Full feature-group ablation (ΔMAE [95% CI])", "analysis/local_r1_common64/ablation/annual_comparison.csv");
  const GEN = { G1: "Domestic PM history", G2: "Wind", G3: "Pressure", G4: "Temp · humidity · rain", G5: "China", G6: "Terrain · land cover" };
  const G = [...new Set(D.ablation.map((x) => x.g))];
  const rows = [[HEAD("Removed group"), ...HL.map(HEAD)]];
  G.forEach((g) => rows.push([`${g} ${GEN[g] || D.ablation.find((x) => x.g === g).name}`, ...H.map((h) => { const a = abl(g, h); return { text: `${sg(a.d, 3)}\n[${f(a.lo, 3)}, ${f(a.hi, 3)}]`, options: { align: "center", fill: { color: a.lo > 0 ? "FBEAE8" : a.hi < 0 ? "E8F5F3" : "FFFFFF" } } }; })]));
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [3.7, 2.1, 2.1, 2.1, 2.1], fontSize: 12, rowH: 0.62 });
  text(s, "Red: whole interval positive (removing it clearly hurts) · Green: whole interval negative (removing it helps)", { x: 0.6, y: 6.25, w: 12.1, h: 0.5, fontSize: 12, color: C.accent3 });
}
// A6: imbalance raw table
{
  const s = slide("A6. MAE by domestic-vs-China policy (64 sites)", "analysis/local_r1_common64/network_imbalance/tables/own_scores.csv");
  const N = { R0: "R64 original · no China", R1: "R64 original · with China (R1)", S0: "S32 top 32 · no China", S1: "S32 top 32 · with China", P0: "P20 compressed · no China", P1: "P20 compressed · with China" };
  const rows = [[HEAD("Policy"), ...HL.map(HEAD)]];
  Object.keys(N).forEach((c) => rows.push([{ text: N[c], options: c === "R1" ? { bold: true } : {} }, ...H.map((h) => ({ text: f(imb(c, h), 3), options: Object.assign({ align: "center" }, c === "R1" ? { bold: true, fill: { color: "E8F5F3" } } : {}) }))]));
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [4.5, 1.9, 1.9, 1.9, 1.9], fontSize: 13, rowH: 0.48 });
}
// A7: s08 rule
{
  const s = slide("A7. Cells kept by the Optimized-K s08 rule", "docs/ANALYSIS_COMMON12_S3_S6_20261211.md · docs/common12_figures/s08_kept_rate.png");
  s.addImage({ path: IMG("s08_kept_rate.png"), x: 0.6, y: 1.3, w: 12.1, h: 12.1 * 510 / 1350, altText: "Share of cells kept by the s08 rule" });
  bullets(s, ["Longer horizons drop near cells and keep 30–50 km cells", "More upwind than downwind cells kept (h3 0.34 vs. 0.12)", "Plausible rule, but fewer neighbours raised the error"], { x: 0.6, y: 6.0, w: 12.1, h: 0.9, fontSize: 13 });
}
// A8: map service architecture
{
  const s = slide("A8. Map service architecture", "service/README.md");
  const box = [["AirKorea · KMA APIs", 0.6], ["service/live.py\nhourly fetch · features", 3.7], ["Domestic LightGBM\nquantiles q10 · q50 · q90", 6.8], ["FastAPI + Leaflet\npublic link (Cloudflare)", 9.9]];
  box.forEach(([t, x], i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.0, w: 2.8, h: 1.4, rectRadius: 0.08, fill: { color: i === 2 ? C.accent2 : C.background2 }, line: { color: i === 2 ? C.accent2 : C.background2 }, objectName: "arch" + i });
    s.addText(t, { isTextBox: true, x, y: 2.0, w: 2.8, h: 1.4, fontSize: 14, bold: true, color: i === 2 ? C.background1 : C.text2, align: "center", valign: "middle", margin: 0.05 });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.82, y: 2.5, w: 0.28, h: 0.4, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "archArrow" + i });
  });
  bullets(s, [
    "2024 replay: 5 km grid for 2,928 times precomputed on a pod and served directly",
    "Sensor what-if: on request, drop the station and recompute only cells within 30 km",
    "Validation tab: model vs. observed vs. IDW at the 64 sites from 2025, 80% interval coverage",
    "API keys passed only as environment variables, never stored in files or the repo",
  ], { x: 0.6, y: 4.0, w: 12.1, h: 2.7 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  // pptxgenjs writes an <a:pPr> before every run; only the first one in a paragraph is valid,
  // and the later ones (buNone) wipe the bullet. Keep the first, drop the rest.
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/slides\/slide\d+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    const fixed = xml.replace(/<a:p>([\s\S]*?)<\/a:p>/g, (m, inner) => {
      let seen = false;
      return "<a:p>" + inner.replace(/<a:pPr\b[^>]*?(?:\/>|>[\s\S]*?<\/a:pPr>)/g, (pp) => (seen ? "" : ((seen = true), pp))) + "</a:p>";
    });
    zip.file(name, fixed);
  }
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT, APPLY_THEME ? "(theme applied)" : "(theme NOT applied)");
})();
