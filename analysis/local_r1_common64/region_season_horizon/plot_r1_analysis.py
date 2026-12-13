"""Build standalone SVG figures and an interactive table from completed R1 CSVs.

This helper uses only the Python standard library. It never runs a model or
writes to the source results/CSV files. A canonical local_R1 manifest is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
from xml.etree import ElementTree

HORIZONS = (0, 3, 6, 12)
SEASONS = {"two": ("cold", "warm"), "four": ("spring", "summer", "autumn", "winter")}
SEASON_KO = {"cold": "추운 계절", "warm": "따뜻한 계절", "spring": "봄", "summer": "여름", "autumn": "가을", "winter": "겨울"}
REGIONS = ("수도권", "충청", "강원", "호남", "영남", "제주")
COLORS = {"spring": "#2563af", "summer": "#d76a28", "autumn": "#128774", "winter": "#a27b00"}
FONT = '"Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif'


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return math.nan


def finite(value):
    return math.isfinite(number(value))


def text(value):
    return html.escape(str(value), quote=True)


def fmt(value, places=2, signed=False):
    value = number(value)
    return format(value, f"{('+' if signed else '')}.{places}f") if math.isfinite(value) else "—"


def low_quality(row):
    return (number(row.get("n_common")) < 200 or number(row.get("common_rate")) < 0.8
            or number(row.get("n_dates")) < 30)


def interp(a, b, fraction):
    fraction = max(0.0, min(1.0, fraction))
    aa, bb = tuple(int(a[i:i+2], 16) for i in (1,3,5)), tuple(int(b[i:i+2], 16) for i in (1,3,5))
    return "#" + "".join(f"{round(x + (y-x)*fraction):02x}" for x,y in zip(aa,bb))


def cell_color(value, metric, maximum):
    if not math.isfinite(value):
        return "#f3f5f7"
    if metric == "skill_pct":
        return interp("#f4f5f6", "#1a6094" if value >= 0 else "#bf493f", abs(value)/30)
    return interp("#eef5fc", "#15558c", value/maximum)


class SVG:
    def __init__(self, width, height, title):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
                      f'<title>{text(title)}</title>', f'<rect width="{width}" height="{height}" fill="white"/>',
                      f'<g font-family="{text(FONT)}" fill="#1d2938">']

    def label(self, x, y, label, size=13, fill="#1d2938", anchor="start", weight="normal"):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}" pointer-events="none">{text(label)}</text>')

    def line(self, x1,y1,x2,y2, stroke="#dce2e8", width=1):
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}"/>')

    def rect(self, x,y,w,h, fill, title=None, stroke="white"):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}">')
        if title:
            self.parts.append(f'<title>{text(title)}</title>')
        self.parts.append('</rect>')

    def save(self, path):
        content = "".join(self.parts) + "</g></svg>"
        ElementTree.fromstring(content)  # Fail before publishing malformed SVG.
        Path(path).write_text(content, encoding="utf-8")


def draw_heatmap(rows, own, metric, scheme, destination, mae_maximum):
    seasons = SEASONS[scheme]
    site_meta = {}
    for row in rows:
        site_meta.setdefault(row["station_key"], row)
    keys = sorted(site_meta, key=lambda key: (
        REGIONS.index(site_meta[key]["region_ko"]), site_meta[key]["sido"], site_meta[key]["station_name"]))
    lookup = {(r["station_key"],r["season_label"],int(r["h"])): r for r in rows if r["season_scheme"] == scheme}
    own_lookup = {(r["station_key"],r["season_label"],int(r["h"])): r for r in own if r["season_scheme"] == scheme}
    cell_w, row_h, left, top, gap = 76, 24, 275, 185, 30
    panel_w = len(seasons)*cell_w
    width, height = left + 4*panel_w + 3*gap + 45, top + len(keys)*row_h + 150
    name = "MAE 개선율(%)" if metric == "skill_pct" else "R1 자체 MAE(µg/m³)"
    svg = SVG(width, height, f"로컬 R1 · 64곳 × {'두 계절' if scheme == 'two' else '사계절'} × 지평 · {name}")
    svg.label(32,38, f"로컬 R1 · 64곳 × {'두 계절' if scheme == 'two' else '사계절'} × 지평", size=23, weight="bold")
    svg.label(32,67,"2024년 · LightGBM Wind-K64 · seed 11 · 정답 시각(KST) 기준 계절",size=13)
    svg.label(32,91,"주 기준선: Local-Full(50km) 일반 IDW(h=0) / 현재 IDW를 유지하는 공간 지속(h=3·6·12)",size=13)
    description = "양수: R1 개선 / 음수: R1 악화. 색 범위 ±30%, 숫자·툴팁은 실제 값." if metric == "skill_pct" else f"방법 자체 유효 사례의 MAE. 네 지평·두/사계절 공통 색 범위 0–{mae_maximum:.0f}."
    svg.label(32,115,description,size=12)
    svg.label(32,138,"×: 공통 사례 200개 미만 또는 가용률 80% 미만 또는 날짜 30일 미만. —: 유효 관측·예측 없음.",size=12,fill="#536273")
    for i,h in enumerate(HORIZONS):
        x0 = left+i*(panel_w+gap)
        svg.label(x0+panel_w/2,162,f"h={h}" + (" · 같은 시각" if h == 0 else "시간 후"),size=14,anchor="middle",weight="bold")
        for j,season in enumerate(seasons):
            svg.label(x0+(j+.5)*cell_w,180,SEASON_KO[season],size=11,anchor="middle")
    for i,key in enumerate(keys):
        y = top+i*row_h
        meta = site_meta[key]
        svg.label(left-12,y+16,f"{meta['region_ko']} · {meta['station_name']}",size=12,anchor="end")
        if i and meta["region_ko"] != site_meta[keys[i-1]]["region_ko"]:
            svg.line(24,y-1,width-30,y-1,stroke="#788a9d",width=1.5)
        for hi,h in enumerate(HORIZONS):
            for sj,season in enumerate(seasons):
                pair = lookup.get((key,season,h),{})
                origin = own_lookup.get((key,season,h),{})
                value = number(pair.get(metric)) if metric == "skill_pct" else number(origin.get("B_mae"))
                x = left+hi*(panel_w+gap)+sj*cell_w
                color = cell_color(value,metric,mae_maximum)
                tooltip = f"{meta['station_name']} ({key}) | {SEASON_KO[season]} | h={h}\n{name}: {fmt(value,4,metric=='skill_pct')}\n공통 수: {pair.get('n_common','없음')} / 기대: {pair.get('n_expected','없음')}\n가용률: {fmt(100*number(pair.get('common_rate')),2)}%, 날짜: {pair.get('n_dates','없음')}\n개선율 95% 구간: [{fmt(pair.get('skill_lo'),3)}, {fmt(pair.get('skill_hi'),3)}]\n구간 상태: {pair.get('ci_status','없음')}"
                svg.rect(x,y,cell_w,row_h,color,tooltip)
                font_color = "#fff" if (math.isfinite(value) and (abs(value)>20 if metric=="skill_pct" else value>.6*mae_maximum)) else "#172c41"
                svg.label(x+cell_w/2,y+16,fmt(value,1 if metric=="skill_pct" else 2,signed=metric=="skill_pct"),size=10,fill=font_color,anchor="middle")
                if pair and low_quality(pair) and finite(value):
                    svg.label(x+cell_w-7,y+9,"×",size=9,fill=font_color,anchor="middle",weight="bold")
    y = top+len(keys)*row_h+35
    svg.label(32,y,"표본을 줄여 좋은 결과만 표시하지 않았습니다. 64곳 전체를 공개하며 저가용·결측 셀도 남깁니다.",size=12)
    svg.label(32,y+24,"색이 같은 셀도 수치는 다를 수 있습니다. 셀 위에 마우스를 놓으면 실제 점수·표본·구간 상태를 볼 수 있습니다.",size=12,fill="#536273")
    # Small shared scale legend, with exact endpoint labels.
    start, end = (-30.,30.) if metric=="skill_pct" else (0.,mae_maximum)
    lx,ly,lw = 300,y+47,420
    for i in range(120):
        value = start+(end-start)*i/119
        svg.rect(lx+i*lw/120,ly,lw/120+1,13,cell_color(value,metric,mae_maximum),stroke="none")
    svg.label(lx-10,ly+11,fmt(start,0),size=11,anchor="end")
    svg.label(lx+lw+10,ly+11,fmt(end,0),size=11)
    svg.save(destination)


def marker(svg,x,y,season,color,hollow=False,title=""):
    fill = "white" if hollow else color
    svg.parts.append(f'<g><title>{text(title)}</title>')
    if season=="spring":
        svg.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
    elif season=="summer":
        svg.parts.append(f'<rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
    else:
        points = [(x,y-5),(x-4.5,y+3.5),(x+4.5,y+3.5)] if season=="autumn" else [(x,y-5),(x-4.5,y),(x,y+5),(x+4.5,y)]
        svg.parts.append(f'<polygon points="{" ".join(f"{a:.2f},{b:.2f}" for a,b in points)}" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
    svg.parts.append('</g>')


def draw_regions(rows,destination):
    data = [r for r in rows if r["season_scheme"]=="four" and r["group_type"] in ("region","all64")]
    groups = list(REGIONS)+["all64"]
    lookup = {(r["group"],r["season_label"],int(r["h"])):r for r in data}
    extents = [number(r.get(k)) for r in data for k in ("skill_pct","skill_lo","skill_hi") if finite(r.get(k))]
    low = min(-5., math.floor(min(extents)/5)*5)
    high = max(5., math.ceil(max(extents)/5)*5)
    step = 5 if high-low<=50 else 10 if high-low<=100 else 20
    low,high = math.floor(low/step)*step,math.ceil(high/step)*step
    width,height,left,right,top,panel_h,gap = 1240,1330,84,45,185,214,65
    plot_w=width-left-right
    svg = SVG(width,height,"로컬 R1 · 권역 × 사계절 × 지평 MAE 개선율과 신뢰구간")
    svg.label(32,38,"로컬 R1 · 권역 × 사계절 × 지평",size=23,weight="bold")
    svg.label(32,67,"2024년 · LightGBM Wind-K64 · seed 11 · 주 기준선 대비 MAE 개선율(%)",size=14)
    svg.label(32,91,"Local-Full(50km) IDW(h=0) / 공간 지속(h=3·6·12). 권역은 그 권역의 평가 지점 평균입니다.",size=13)
    svg.label(32,115,"양수: R1 개선. 선: 점별 95% 날짜 블록 구간. 빈 표식: 구간 미제공(유효 지점/표본 부족 등).",size=12)
    for i,s in enumerate(SEASONS["four"]):
        x=45+i*130; marker(svg,x,147,s,COLORS[s]); svg.label(x+13,151,SEASON_KO[s],size=13)
    for hi,h in enumerate(HORIZONS):
        panel_top=top+hi*(panel_h+gap)
        ymap=lambda value: panel_top+panel_h-(value-low)/(high-low)*panel_h
        svg.label(15,panel_top+18,f"h={h}",size=15,weight="bold")
        for tick in range(int(low),int(high)+1,step):
            y=ymap(tick)
            svg.line(left,y,width-right,y,stroke="#8c9baa" if tick==0 else "#e4e9ee",width=1.5 if tick==0 else 1)
            svg.label(left-10,y+4,str(tick),size=11,anchor="end",fill="#526578")
        for gi,group in enumerate(groups):
            x=left+(gi+.5)*plot_w/len(groups)
            n_expected=None
            for si,season in enumerate(SEASONS["four"]):
                row=lookup.get((group,season,h))
                if not row:continue
                n_expected=row.get("n_sites_expected")
                value=number(row.get("skill_pct"))
                if not math.isfinite(value):continue
                offset=(-24,-8,8,24)[si]
                xx=x+offset
                lo,upper=number(row.get("skill_lo")),number(row.get("skill_hi"))
                has_ci=math.isfinite(lo) and math.isfinite(upper) and row.get("ci_status","").startswith("ok")
                if has_ci:
                    svg.line(xx,ymap(lo),xx,ymap(upper),COLORS[season],1.7)
                    svg.line(xx-3,ymap(lo),xx+3,ymap(lo),COLORS[season],1.7)
                    svg.line(xx-3,ymap(upper),xx+3,ymap(upper),COLORS[season],1.7)
                tooltip=f"{'전체 64곳' if group=='all64' else group} · {SEASON_KO[season]} · h={h}\nMAE 개선율: {fmt(value,4,True)}%\n95% 구간: [{fmt(lo,4)}, {fmt(upper,4)}]\n유효 지점: {row.get('n_sites_with_common')} / {row.get('n_sites_expected')}\n공통 수: {row.get('n_common')}\n상태: {row.get('ci_status')}"
                marker(svg,xx,ymap(value),season,COLORS[season],not has_ci,tooltip)
            label="전체 64" if group=="all64" else group
            svg.label(x,panel_top+panel_h+21,label,size=12,anchor="middle")
            if n_expected:svg.label(x,panel_top+panel_h+39,f"({int(float(n_expected))}곳)",size=11,fill="#536273",anchor="middle")
    svg.label(32,1300,"정답 날짜의 7일 블록 1,000회, 고정 평가 지점·모델. 학습 불확실성·다중비교 보정은 포함하지 않습니다.",size=12,fill="#536273")
    svg.save(destination)


def make_html(destination,rows,figures):
    records=[]
    for r in rows:
        record={k:r.get(k,"") for k in ("station_name","station_key","region_ko","season_scheme","season_label","h","mae_B_paired","mae_ref_paired","skill_pct","skill_lo","skill_hi","n_common","common_rate","ci_status")}
        record["low_quality"]=low_quality(r)
        records.append(record)
    data=json.dumps(records,ensure_ascii=False).replace("</","<\\/")
    gallery="".join(f'<article><h2>{text(title)}</h2><a href="{name}">원본 SVG 열기·저장</a><img src="{name}" loading="lazy" alt="{text(title)}"/></article>' for name,title in figures)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>로컬 R1 지역·계절·지평 분석 그림</title>
<style>body{font:15px "Malgun Gothic",sans-serif;color:#213346;max-width:1500px;margin:35px auto;padding:0 22px}p{line-height:1.8}h1{font-size:26px}h2{font-size:19px}article{margin:40px 0;border-top:1px solid #d7e1eb;padding-top:20px}img{max-width:100%;display:block;margin:15px 0}select,input{padding:7px;margin:5px;border:1px solid #b7c6d7;border-radius:5px}table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid #dce4ec;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}thead{background:#eef3f8;position:sticky;top:0}.bad{background:#fff3df}.missing{color:#738399}.table-wrap{max-height:700px;overflow:auto}a{color:#1a6094}</style>
<h1>로컬 R1 · 64곳의 지역·계절·지평 성능</h1><p>2024년 · LightGBM Wind-K64 · seed 11.<br>주 기준선: <b>Local-Full(50km) 일반 IDW(h=0), 현재 IDW를 유지하는 공간 지속(h=3·6·12)</b>.<br>MAE 개선율 = 100 × (1 − R1 MAE / 기준선 MAE), 두 방법의 같은 유효 사례에서 지점별 계산 후 동일 가중합니다. 양수는 개선입니다.<br>계절은 정답 시각의 KST 월입니다. 사후 대표 사례만으로 전체 결과를 대신하지 않도록 64곳 전체를 보여드립니다.</p>
<h2>개별 지점·계절·지평 표</h2><div><select id="region"><option value="">모든 권역</option></select><select id="scheme"><option value="four">사계절</option><option value="two">두 계절</option></select><select id="h"><option value="">모든 지평</option><option>0</option><option>3</option><option>6</option><option>12</option></select><input id="query" placeholder="관측소명·코드 검색"><span id="count"></span></div>
<p>표의 R1·기준선 MAE는 대응 표본 점수입니다. 황색 행은 사전에 정한 표본·가용률 기준 미달입니다. 결측값은 0으로 채우지 않습니다.</p>
<div class="table-wrap"><table><thead><tr><th>지점</th><th>권역</th><th>계절</th><th>h</th><th>R1 MAE</th><th>기준선 MAE</th><th>개선율(%)</th><th>95% 구간</th><th>공통 수</th><th>가용률(%)</th><th>구간 상태</th></tr></thead><tbody id="tbody"></tbody></table></div>
'''+gallery+'''<p>각 SVG의 셀·표식에 마우스를 놓으면 실제 수치와 표본 정보를 확인할 수 있습니다. 신뢰구간은 고정한 평가 지점·모델의 실제 날짜 변동에 대한 점별 구간이며 다중비교 보정이 없습니다.</p>
<script>const rows=__DATA__;const ko={cold:'추운',warm:'따뜻한',spring:'봄',summer:'여름',autumn:'가을',winter:'겨울'};
const fmt=(v,p=2)=>Number.isFinite(parseFloat(v))?parseFloat(v).toFixed(p):'—';const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
[...new Set(rows.map(r=>r.region_ko))].sort().forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;document.getElementById('region').append(o)});
function render(){const region=document.getElementById('region').value,scheme=document.getElementById('scheme').value,h=document.getElementById('h').value,q=document.getElementById('query').value.toLowerCase();const selected=rows.filter(r=>(!region||r.region_ko===region)&&r.season_scheme===scheme&&(!h||r.h===h)&&(!q||(r.station_name+r.station_key).toLowerCase().includes(q)));
document.getElementById('count').textContent=selected.length+'개 셀';document.getElementById('tbody').innerHTML=selected.map(r=>`<tr class="${r.low_quality?'bad':''}"><td>${esc(r.station_name)}<br><small>${esc(r.station_key)}</small></td><td>${esc(r.region_ko)}</td><td>${ko[r.season_label]||esc(r.season_label)}</td><td>${r.h}</td><td>${fmt(r.mae_B_paired,3)}</td><td>${fmt(r.mae_ref_paired,3)}</td><td>${fmt(r.skill_pct,2)}</td><td>[${fmt(r.skill_lo)}, ${fmt(r.skill_hi)}]</td><td>${esc(r.n_common)}</td><td>${fmt(100*parseFloat(r.common_rate),1)}</td><td>${esc(r.ci_status)}</td></tr>`).join('')}
['region','scheme','h','query'].forEach(id=>document.getElementById(id).addEventListener('input',render));render();</script></html>'''
    Path(destination).write_text(page.replace("__DATA__",data),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True,help="Completed R1 analysis output directory")
    parser.add_argument("--out",type=Path,help="New figure directory; defaults to <results>/figures_r1")
    args=parser.parse_args()
    results=args.results.resolve()
    manifest_path=results/"analysis_manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("model_source") != "local_R1":
        raise ValueError("Refusing to label historical/non-R1 analysis as local R1")
    files={name:results/name for name in ("paired_station_season_h.csv","station_season_h_scores.csv","group_season_h_scores_all.csv")}
    paired,own,groups=(read_csv(files[name]) for name in files)
    targets={r["station_key"] for r in paired}
    if len(targets)!=64 or any(r.get("year")!="2024" or r.get("seed")!="11" for r in paired):
        raise ValueError("Expected approved 64-site, 2024, seed11 R1 results")
    combinations={(r["station_key"],r["season_scheme"],r["season_label"],int(r["h"])) for r in paired}
    if len(combinations)!=len(paired) or len(paired)!=64*6*4:
        raise ValueError("Incomplete or duplicated two/four-season horizon cells")
    out=(args.out or results/"figures_r1").resolve()
    if out==results or out in [p.parent.resolve() for p in files.values()]:
        raise ValueError("Figures must have their own output directory")
    out.mkdir(parents=True,exist_ok=True)
    maximum=max(number(r["B_mae"]) for r in own if finite(r.get("B_mae")))
    maximum=max(1.,math.ceil(maximum))
    figures=[]
    for scheme in ("four","two"):
        for metric in ("skill_pct","B_mae"):
            label="MAE 개선율" if metric=="skill_pct" else "R1 자체 MAE"
            name=f"heatmap_{'skill' if metric=='skill_pct' else 'mae_R1'}_{scheme}.svg"
            draw_heatmap(paired,own,metric,scheme,out/name,maximum)
            figures.append((name,f"{'사계절' if scheme=='four' else '두 계절'} · {label}"))
    draw_regions(groups,out/"region_season4_skill_ci.svg")
    figures.append(("region_season4_skill_ci.svg","권역·사계절별 개선율과 점별 신뢰구간"))
    make_html(out/"index.html",paired,figures)
    audit={"status":"complete","model_source":"local_R1","year":2024,"seed":11,
           "targets":64,"paired_cells":len(paired),"seasons":["two","four"],"horizons":list(HORIZONS),
           "analysis_manifest_sha256":sha(manifest_path),"source_csv_sha256":{name:sha(p) for name,p in files.items()},
           "mae_color_max":maximum,"skill_color_limits_pct":[-30,30],
           "training_performed":False,"historical_results_modified":False,
           "files":[{"path":p.name,"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file() and p.name!="figures_manifest.json"]}
    (out/"figures_manifest.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"complete","figures":len(figures),"paired_cells":len(paired),"output":str(out)},ensure_ascii=False))


if __name__=="__main__":
    main()
