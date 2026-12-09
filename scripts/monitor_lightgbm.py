"""Read-only local monitor. Does not import or change the experiment code.
Run: python3 monitor_lightgbm.py --repo /path/to/repository --port 8765
"""
import argparse
from datetime import datetime
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--port', type=int, default=8765)
parser.add_argument('--work', type=Path)
parser.add_argument('--results', type=Path)
args = parser.parse_args()
REPO = args.repo.resolve()
RESULTS = args.results.resolve() if args.results else REPO / 'results/asos_lightgbm_handoff_20261210'
WORK = args.work.resolve() if args.work else REPO / 'work/asos_lightgbm_handoff_20261210'
SETTINGS = ['full'] + [f'{p}_k{k}' for k in (64, 32, 16) for p in ('nearest', 'wind', 'optimized')]

def tail(path, maximum=14000):
    try:
        with path.open('rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - maximum))
            return f.read().decode('utf-8', errors='replace')
    except OSError:
        return ''

def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def snapshot():
    now = time.time()
    process_error = None
    processes = []
    try:
        raw = subprocess.run(['ps', '-axo', 'pid=,etime=,time=,pcpu=,rss=,command='],
                             capture_output=True, text=True, timeout=4, check=True).stdout
        for line in raw.splitlines():
            fields = line.strip().split(None, 5)
            if len(fields) != 6:
                continue
            pid, elapsed, cpu_time, cpu, rss, command = fields
            if not ('scripts/run_s08_seed11.py' in command or ' -m final.' in command):
                continue
            # Exclude the monitor itself and shell wrappers.
            if ' -c ' in command or ('Python' not in command and '/python' not in command):
                continue
            if str(REPO) not in command:
                try:
                    cwd = subprocess.run(['/usr/sbin/lsof','-a','-p',pid,'-d','cwd','-Fn'],
                                         capture_output=True,text=True,timeout=2,check=True).stdout
                    if 'n'+str(REPO) not in cwd.splitlines():
                        continue
                except (OSError, subprocess.SubprocessError):
                    continue
            processes.append(dict(pid=int(pid), elapsed=elapsed, cpu_time=cpu_time,
                                  cpu=float(cpu), memory_gib=int(rss)/1024**2, command=command))
    except (OSError, subprocess.SubprocessError) as error:
        process_error = str(error)
    logs = list((RESULTS/'logs').glob('lightgbm_*.log'))
    log = max(logs, key=lambda p:p.stat().st_mtime) if logs else None
    text = tail(log) if log else ''
    s08_units = set()
    units = {phase: {setting:set() for setting in SETTINGS} for phase in ('val','final')}
    baseline = {'val':set(), 'final':set()}
    roots = list((RESULTS/'checkpoints').glob('*/manifest.json'))
    for manifest_path in roots:
        context = read_json(manifest_path)
        if context.get('quick'):
            continue
        relevant = context.get('task') == 's08' or context.get('model') in ('A','B')
        if not relevant:
            continue
        for path in manifest_path.parent.glob('*.json'):
            if path.name == 'manifest.json' or path.name.startswith('validation_'):
                continue
            info = read_json(path)
            if info.get('signature') != manifest_path.parent.name and not str(info.get('signature','')).startswith(manifest_path.parent.name):
                continue
            if not path.with_suffix('.parquet').is_file():
                continue
            unit = info.get('unit', {})
            if context.get('task') == 's08':
                if unit.get('h') in (0,3,6,12):
                    s08_units.add(unit['h'])
                continue
            phase = unit.get('phase')
            key = json.dumps(unit, sort_keys=True)
            if context.get('model') == 'B' and phase in units and context.get('setting') in units[phase]:
                units[phase][context['setting']].add(key)
            if context.get('model') == 'A' and context.get('setting') == 'full' and phase in baseline:
                baseline[phase].add(key)
    caches = []
    for directory in (WORK/'features').glob('full_k*_hshared_*'):
        caches.extend(directory.glob('*.parquet'))
    newest_cache = max((p.stat().st_mtime for p in caches), default=None)
    s08_active = any('scripts/run_s08_seed11.py' in p['command'] for p in processes)
    s08_manifest = any(read_json(p).get('task') == 's08' for p in roots)
    if s08_active:
        stage = 's08 · 관측소별 입력표 준비' if not s08_manifest else 's08 · 학습 / SHAP / 선택 규칙 계산'
    elif processes:
        p = processes[-1]
        command = p['command']
        setting = re.search(r'--setting\s+(\S+)', command)
        phase = re.search(r'--phase\s+(\S+)', command)
        if setting:
            stage = f"{'소규모 확인 · ' if '--quick' in command else ''}{setting[1]} · {phase[1] if phase else ''}"
        elif 'final.checks' in command:
            stage = '입력·누수 검사'
        elif 'final.evaluate' in command:
            stage = '최종 성능 집계'
        else:
            stage = '입력 확인'
    elif 'Validation complete.' in text:
        stage = '검증 학습 완료 · 설정 확인 후 final 실행'
    elif 'Traceback (most recent call last)' in text or 'STOPPED:' in text:
        stage = '오류 또는 보호 조건으로 중단 · 아래 로그 확인'
    else:
        stage = '실행 중인 학습 프로세스가 없습니다'
    return dict(now=datetime.now().astimezone().isoformat(timespec='seconds'),
                running=bool(processes), process_error=process_error, stage=stage,
                processes=processes, cpu=sum(p['cpu'] for p in processes),
                memory_gib=sum(p['memory_gib'] for p in processes),
                log=str(log) if log else None, log_text=text,
                log_age_seconds=now-log.stat().st_mtime if log else None,
                full_cache_files=len(caches), newest_cache_age_seconds=now-newest_cache if newest_cache else None,
                s08_completed_horizons=sorted(s08_units),
                baseline={p:len(v) for p,v in baseline.items()},
                units={p:{s:len(v) for s,v in d.items()} for p,d in units.items()},
                disk_free_gib=shutil.disk_usage(REPO).free/1024**3)

def render(s):
    esc=lambda x:html.escape(str(x))
    active='실행 중' if s['running'] else '학습 프로세스 없음'
    cpu=f"{s['cpu']:.1f}%" if not s['process_error'] else '조회 불가'
    memory=f"{s['memory_gib']:.2f} GiB" if s['running'] else '—'
    age=lambda x: '—' if x is None else (f'{int(x)}초 전' if x<60 else f'{x/60:.1f}분 전')
    bars=[]
    for setting in SETTINGS:
        label='Local-Full (50km)' if setting=='full' else setting.replace('nearest','Nearest').replace('wind','Wind').replace('optimized','Optimized').replace('_k',' · K')
        cells=''.join(f'<td><progress max="480" value="{min(s["units"][phase][setting],480)}"></progress><span>{s["units"][phase][setting]} / 480</span></td>' for phase in ('val','final'))
        bars.append(f'<tr><th>{esc(label)}</th>{cells}</tr>')
    procs=''.join(f'<tr><td>{p["pid"]}</td><td>{esc(p["elapsed"])}</td><td>{esc(p["cpu_time"])}</td><td>{p["cpu"]:.1f}%</td><td>{p["memory_gib"]:.2f} GiB</td></tr>' for p in s['processes'])
    horizons=''.join(f'<span class="chip {"done" if h in s["s08_completed_horizons"] else ""}">h={h} · {"완료 기록" if h in s["s08_completed_horizons"] else "대기 / 진행"}</span>' for h in (0,3,6,12))
    return f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="5"><title>LightGBM 진행 상태</title>
<style>
:root{{color-scheme:light dark;--bg:Canvas;--fg:CanvasText;--panel:color-mix(in srgb,CanvasText 4%,Canvas);--line:color-mix(in srgb,CanvasText 15%,Canvas);--muted:color-mix(in srgb,CanvasText 70%,Canvas);--accent:light-dark(#2367b1,#85baff);--good:light-dark(#117241,#72d6a2)}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,-apple-system,sans-serif}}main{{max-width:1150px;margin:32px auto;padding:0 24px}}h1{{font-size:27px;margin:0}}h2{{font-size:19px;margin-top:26px}}small,.muted{{color:var(--muted)}}header{{display:flex;justify-content:space-between;gap:20px;align-items:center}}.status{{color:var(--good);font-weight:700}}.stage{{background:var(--panel);padding:20px;border-radius:12px;margin:22px 0}}.stage strong{{font-size:22px;display:block}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.card{{background:var(--panel);padding:16px;border-radius:10px}}.value{{display:block;font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}}.chip{{display:inline-block;padding:6px 12px;background:var(--panel);border-radius:8px;margin:0 8px 8px 0}}.done{{color:var(--good);font-weight:700}}table{{width:100%;border-collapse:collapse;text-align:left}}td,th{{padding:10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}}progress{{appearance:auto;accent-color:var(--accent);width:60%;height:9px;margin-right:10px}}pre{{padding:18px;background:var(--panel);border-radius:10px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto;font-size:12px}}details summary{{font-weight:600}}@media(max-width:720px){{.cards{{grid-template-columns:repeat(2,1fr)}}main{{padding:0 14px}}header{{display:block}}td span{{display:block}}progress{{width:90%}}}}
</style></head><body><main>
<header><div><h1>LightGBM 실험 진행 상태</h1><div class="muted">5초마다 자동 갱신 · 읽기 전용</div></div><div><div class="status">{active}</div><small>{esc(s['now'])}</small></div></header>
<section class="stage"><small>현재 확인되는 단계</small><strong>{esc(s['stage'])}</strong><span class="muted">세부 트리 횟수와 선별 반복은 원본 로그에 없어 표시하지 않습니다.</span></section>
<section class="cards"><div class="card">CPU 합계<span class="value">{cpu}</span><small>100% = CPU 1코어 사용</small></div><div class="card">프로세스 메모리<span class="value">{memory}</span><small>학습 프로세스 RSS 합계</small></div><div class="card">남은 디스크<span class="value">{s['disk_free_gib']:.1f} GiB</span><small>원본 디스크 보호 조건 유지</small></div><div class="card">Full 특징 캐시<span class="value">{s['full_cache_files']}개</span><small>최근 파일: {age(s['newest_cache_age_seconds'])}</small></div></section>
<h2>s08 · 공통 선택 규칙</h2><div>{horizons}</div><small>완료된 지평 기록 기준입니다. 캐시 개수는 전체 학습 완료율이 아닙니다.</small>
<h2>LightGBM · 저장된 완료 단위</h2><small>설정별 120곳 × 4지평 = 480단위 · seed 11 · 소규모 확인은 제외</small>
<table><thead><tr><th>설정</th><th>val · 검증</th><th>final · 최종 평가</th></tr></thead><tbody>{''.join(bars)}</tbody></table>
<p class="muted">A 기준선 완료 기록: val {s['baseline']['val']} / 120곳 · final {s['baseline']['final']} / 120곳</p>
<h2>실행 프로세스</h2><table><thead><tr><th>PID</th><th>실행 시간</th><th>누적 CPU 시간</th><th>CPU</th><th>메모리</th></tr></thead><tbody>{procs or '<tr><td colspan="5">실행 중인 학습 프로세스가 없습니다.</td></tr>'}</tbody></table>
<p class="muted">로그 마지막 기록: {age(s['log_age_seconds'])}. 로그가 그대로여도 CPU 시간이나 캐시가 증가하면 작업이 진행되고 있습니다.</p>
<details open><summary>최근 로그</summary><pre>{esc(s['log_text'][-6500:])}</pre></details>
<small>완료 수는 저장된 메타데이터와 출력 파일의 존재로 집계합니다. 원본의 서명·내용 검증을 대신하지 않습니다. 정확한 남은 시간은 추정하지 않습니다.</small>
</main></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/','/status.json'):
            self.send_error(404);return
        s=snapshot()
        payload=(json.dumps(s,ensure_ascii=False) if self.path=='/status.json' else render(s)).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json; charset=utf-8' if self.path=='/status.json' else 'text/html; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(payload)
    def log_message(self,*unused):pass

if __name__=='__main__':
    print(f'LightGBM monitor: http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
