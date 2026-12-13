# Map demo on this PC with a public Cloudflare quick tunnel (*.trycloudflare.com, no account).
#
#   $env:AIRKOREA_KEY = "..."; $env:KMA_AUTH_KEY = "..."     # set in this PowerShell window only; never in a file
#   powershell -ExecutionPolicy Bypass -File service\start_demo.ps1        # add -NoLive to skip the hourly updater
#
# Starts: the API/page on 127.0.0.1:8000, the hourly live updater (if keys are set), and the tunnel.
# Prints the public address. Ctrl+C, then close the window, stops everything. Keep the PC awake while it runs.
param([switch]$NoLive, [int]$Port = 8000)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$cf = Get-ChildItem "C:\Program Files*\cloudflared\cloudflared.exe" | Select-Object -First 1 -ExpandProperty FullName
if (-not $cf) { throw "cloudflared not installed: winget install --id Cloudflare.cloudflared" }
$logs = Join-Path $repo "service\store\demo_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONPATH = $repo
$data = Join-Path $repo "work\asos_final_v3"                   # 2024 panel + audited ASOS used by the store and what-if
if (Test-Path $data) { $env:TSA_WORK = $data; $env:TSA_LIVE_SRC = $data }

$procs = @()
$procs += Start-Process python -ArgumentList "-m uvicorn service.app:app --host 127.0.0.1 --port $Port --app-dir `"$repo`"" `
    -WorkingDirectory $repo -RedirectStandardError "$logs\api.log" -WindowStyle Hidden -PassThru
if (-not $NoLive) {
    if (-not $env:AIRKOREA_KEY -or -not $env:KMA_AUTH_KEY) { Write-Warning "AIRKOREA_KEY / KMA_AUTH_KEY not set: live updates off" }
    else {
        $procs += Start-Process python -ArgumentList "-X utf8 -m service.live loop" -WorkingDirectory $repo `
            -RedirectStandardOutput "$logs\live.log" -RedirectStandardError "$logs\live.err" -WindowStyle Hidden -PassThru
    }
}
try {
    $url = $null
    for ($try = 1; $try -le 5 -and -not $url; $try++) {         # quick tunnels sometimes answer 429: wait and retry
        $t = Start-Process $cf -ArgumentList "tunnel --no-autoupdate --url http://127.0.0.1:$Port" `
            -RedirectStandardError "$logs\tunnel.log" -WindowStyle Hidden -PassThru
        for ($i = 0; $i -lt 45 -and -not $url -and -not $t.HasExited; $i++) {
            Start-Sleep 1
            $m = Select-String -Path "$logs\tunnel.log" -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($m) { $url = $m.Matches[0].Value }
        }
        if ($url) { $procs += $t } else { if (-not $t.HasExited) { Stop-Process -Id $t.Id -Force }; Start-Sleep (30 * $try) }
    }
    if ($url) { Write-Host "`n공개 주소: $url`n(이 창을 닫으면 모두 멈춥니다)" -ForegroundColor Green }
    else { Write-Warning "tunnel address not found yet; see $logs\tunnel.log" }
    while ($true) { Start-Sleep 5; if ($procs | Where-Object HasExited) { Write-Warning "a process exited; see $logs"; break } }
}
finally { $procs | Where-Object { -not $_.HasExited } | ForEach-Object { Stop-Process -Id $_.Id -Force } }
