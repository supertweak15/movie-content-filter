<#
.SYNOPSIS
    SafeVision 2.0 Live Production Dashboard (PowerShell 7).
    Reads actual checkpoints and telemetry from dashboard-telemetry.json,
    plus real-time CPU, RAM, RTX 5070 GPU/VRAM/NVDEC/NVENC, and D:/E: free space.
#>
[CmdletBinding()]
param(
    [string]$TelemetryPath = 'E:\movie-content-filter\reports\v2-full-library\dashboard-telemetry.json',
    [string]$QueueDbPath = 'E:\movie-content-filter\cache\v2-metadata\safevision-v2-full-library-queue.sqlite',
    [string]$PythonExe = 'E:\movie-content-filter\.venv\Scripts\python.exe',
    [int]$RefreshSeconds = 5
)

$Host.UI.RawUI.WindowTitle = 'SafeVision 2.0 — Live Full Library Dashboard'

function Format-Dur([double]$sec) {
    if ($sec -lt 0 -or [double]::IsNaN($sec)) { return '--:--:--' }
    $ts = [TimeSpan]::FromSeconds([math]::Floor($sec))
    return ('{0:00}:{1:00}:{2:00}' -f [int]$ts.TotalHours, $ts.Minutes, $ts.Seconds)
}

function Format-Bar([double]$pct, [int]$width = 36) {
    $clamped = [math]::Max(0.0, [math]::Min(100.0, $pct))
    $filled = [int][math]::Round($width * $clamped / 100.0)
    $empty = $width - $filled
    return ('[' + ('#' * $filled) + ('-' * $empty) + ('] {0,5:N1}%' -f $clamped))
}

$bootTime = Get-Date
$lastHistoryFetch = [DateTime]::MinValue
$completedLines = @()
$avgMinText = ''
$totalsText = ''
$cntBlurredItems = 0
$cntMutedOnlyItems = 0
$cntCleanItems = 0
$paused = $false
$lastRender = [DateTime]::MinValue
$needsRedraw = $true

while ($true) {
    # Non-blocking keyboard handling: P pause/resume (for free mouse scrolling), R refresh now, Q quit
    while ([Console]::KeyAvailable) {
        $k = [Console]::ReadKey($true)
        switch ($k.Key) {
            'P' { $paused = -not $paused; $needsRedraw = $true }
            'R' { $lastHistoryFetch = [DateTime]::MinValue; $needsRedraw = $true }
            'Q' { return }
        }
    }

    $now = Get-Date
    if (-not $needsRedraw -and ($paused -or ($now - $lastRender).TotalSeconds -lt $RefreshSeconds)) {
        Start-Sleep -Milliseconds 150
        continue
    }
    $needsRedraw = $false
    $lastRender = $now

    if (((Get-Date) - $lastHistoryFetch).TotalSeconds -ge 10 -and (Test-Path -LiteralPath $QueueDbPath) -and (Test-Path -LiteralPath $PythonExe)) {
        try {
            $pyCode = @'
import json, pathlib, re, sqlite3, sys

db_path = sys.argv[1]
cache_file = pathlib.Path(r'E:\movie-content-filter\reports\v2-full-library\dashboard-counts-cache.json')
counts_cache = {}
if cache_file.is_file():
    try:
        counts_cache = json.loads(cache_file.read_text(encoding='utf-8'))
    except Exception:
        counts_cache = {}

uri = 'file:///' + db_path.replace('\\', '/') + '?mode=ro'
c = sqlite3.connect(uri, uri=True, timeout=5)
rows = c.execute(
    "SELECT job_id, title, year, processing_mode, elapsed_seconds, updated_utc, cache_db_path, deployed_path, media_type, series_title, season_number, episode_number "
    "FROM full_library_jobs WHERE status='COMPLETE' ORDER BY updated_utc ASC"
).fetchall()
c.close()

dirty = False
out_rows = []
tot_blurs = 0
tot_mutes = 0
n_blurred = 0
n_muted_only = 0
n_clean = 0

def _resolve_counts(cdb_str, dep_str):
    blurs, mutes = None, None
    # 1. Ground truth for blur scenes: count numbered lines in *Blur Timestamps*.txt next to deployed file
    # (always matches final post-VLM-prune scenes even on older movies whose report.json predated Phase-2 sync!)
    if dep_str:
        dep_p = pathlib.Path(dep_str)
        if dep_p.parent.is_dir():
            for txt in dep_p.parent.glob('*Blur Timestamps*.txt'):
                try:
                    lines = txt.read_text(encoding='utf-8', errors='ignore').splitlines()
                    blurs = sum(1 for ln in lines if re.match(r'^\s*\d+\.\s+\d{2}:\d{2}:\d{2}', ln))
                    break
                except Exception:
                    pass
    # 2. Fast path for profanity mutes (and fallback for blurs if no Blur Timestamps.txt)
    if cdb_str:
        rep = pathlib.Path(cdb_str).parent / 'full-movie-qualification-report.json'
        if rep.is_file():
            try:
                rj = json.loads(rep.read_text(encoding='utf-8'))
                if blurs is None and 'total_blur_events' in rj:
                    blurs = int(rj['total_blur_events'] or 0)
                if 'total_profanity_events' in rj:
                    mutes = int(rj['total_profanity_events'] or 0)
            except Exception:
                pass
    # 3. Fallback: read directly from per-movie SQLite cache if present
    if (blurs is None or mutes is None) and cdb_str and pathlib.Path(cdb_str).is_file():
        try:
            u2 = 'file:///' + cdb_str.replace('\\', '/') + '?mode=ro'
            cc = sqlite3.connect(u2, uri=True, timeout=2)
            if mutes is None:
                mutes = int(cc.execute("SELECT COUNT(*) FROM profanity_events").fetchone()[0])
            if blurs is None:
                ts_vals = [float(x[0]) for x in cc.execute("SELECT timestamp_sec FROM frame_masks ORDER BY timestamp_sec ASC").fetchall()]
                ev_c = 0
                last_t = None
                for tv in ts_vals:
                    if last_t is None or (tv - last_t) > 2.0:
                        ev_c += 1
                    last_t = tv
                blurs = ev_c
            cc.close()
        except Exception:
            pass
    return blurs, mutes

for jid, title, year, mode, el_sec, upd, cdb, dep, mtype, series, snum, enum in rows:
    ck = f"{jid}:{upd}"
    entry = counts_cache.get(ck)
    if entry is None:
        b_cnt, m_cnt = _resolve_counts(cdb, dep)
        entry = [b_cnt, m_cnt]
        counts_cache[ck] = entry
        dirty = True
    b_cnt, m_cnt = entry[0], entry[1]
    if b_cnt is not None:
        tot_blurs += b_cnt
    if m_cnt is not None:
        tot_mutes += m_cnt
    if (b_cnt or 0) > 0:
        n_blurred += 1
    elif (m_cnt or 0) > 0:
        n_muted_only += 1
    elif b_cnt == 0 and m_cnt == 0:
        n_clean += 1
    if mtype == 'tv' and series and snum is not None and enum is not None:
        disp = f"{series} S{int(snum):02d}E{int(enum):02d}"
    else:
        disp = f"{title} ({year})" if year else f"{title}"
    out_rows.append([disp, mode or '', float(el_sec or 0.0), b_cnt, m_cnt])

if dirty:
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(counts_cache), encoding='utf-8')
    except Exception:
        pass

print(json.dumps({
    "rows": out_rows,
    "tot_blurs": tot_blurs,
    "tot_mutes": tot_mutes,
    "n_blurred": n_blurred,
    "n_muted_only": n_muted_only,
    "n_clean": n_clean,
}))
'@
            $histJson = & $PythonExe -c $pyCode $QueueDbPath 2>$null
            if ($histJson) {
                $histObj = $histJson | ConvertFrom-Json
                $histRows = @($histObj.rows)
                $cntBlurredItems = [int]$histObj.n_blurred
                $cntMutedOnlyItems = [int]$histObj.n_muted_only
                $cntCleanItems = [int]$histObj.n_clean
                $completedLines = @()
                $sumSec = 0.0
                $idx = 0
                foreach ($hr in $histRows) {
                    $idx++
                    $ttl = "$($hr[0])"
                    if ($ttl.Length -gt 38) { $ttl = $ttl.Substring(0, 35) + '...' }
                    $mode = switch ("$($hr[1])") {
                        'BOTH'           { 'B&M' }
                        'BLUR_ONLY'      { 'B' }
                        'PROFANITY_ONLY' { 'M' }
                        default          { '-' }
                    }
                    $sec = [double]($hr[2])
                    $sumSec += $sec
                    $bStr = if ($null -eq $hr[3]) { '   -' } elseif ([int]$hr[3] -eq 0) { '   -' } else { ('{0,4}' -f [int]$hr[3]) }
                    $mStr = if ($null -eq $hr[4]) { '    -' } elseif ([int]$hr[4] -eq 0) { '    -' } else { ('{0,5}' -f [int]$hr[4]) }
                    $minStr = ('{0,5:N1} min' -f ($sec / 60.0))
                    $completedLines += (' {0,4}. {1,-38} | {2,-3} | {3} | {4} | {5}' -f $idx, $ttl, $mode, $bStr, $mStr, $minStr)
                }
                if ($idx -gt 0) {
                    $avgMinText = ('Avg: {0:N1} min' -f (($sumSec / $idx) / 60.0))
                    $totalsText = ('Totals: {0:N0} blur scenes · {1:N0} mutes' -f [int]$histObj.tot_blurs, [int]$histObj.tot_mutes)
                }
            }
            $lastHistoryFetch = Get-Date
        } catch { }
    }
    $t = $null
    if (Test-Path -LiteralPath $TelemetryPath) {
        try {
            $fs = [System.IO.File]::Open(
                $TelemetryPath,
                [System.IO.FileMode]::Open,
                [System.IO.FileAccess]::Read,
                [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
            )
            try {
                $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8)
                $raw = $sr.ReadToEnd()
                $sr.Close()
            } finally {
                $fs.Close()
            }
            if ($raw.Trim()) { $t = $raw | ConvertFrom-Json -ErrorAction Stop }
        } catch { }
    }

    # Live Hardware Metrics
    $cpuPct = try {
        [math]::Round((Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average, 1)
    } catch { 0.0 }
    $os = try { Get-CimInstance Win32_OperatingSystem } catch { $null }
    $ramTotalGb = if ($os) { [math]::Round($os.TotalVisibleMemorySize / 1MB, 1) } else { 0.0 }
    $ramFreeGb = if ($os) { [math]::Round($os.FreePhysicalMemory / 1MB, 1) } else { 0.0 }
    $ramUsedGb = [math]::Round($ramTotalGb - $ramFreeGb, 1)

    $gpuName = 'RTX 5070'; $gpuUtil = '0%'; $decUtil = '0%'; $encUtil = '0%'; $vramUsed = '0 MiB'; $vramTot = '12227 MiB'; $gpuTemp = '--C'
    try {
        $nv = (& nvidia-smi --query-gpu=name,utilization.gpu,utilization.decoder,utilization.encoder,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>$null)
        if ($nv) {
            $p = $nv.Split(',') | ForEach-Object { $_.Trim() }
            if ($p.Count -ge 7) {
                $gpuName = $p[0]; $gpuUtil = $p[1]; $decUtil = $p[2]; $encUtil = $p[3]
                $vramUsed = $p[4]; $vramTot = $p[5]; $gpuTemp = "$($p[6])C"
            }
        }
    } catch { }

    $dFree = try { [math]::Round((Get-PSDrive D).Free / 1GB, 1) } catch { 0.0 }
    $eFree = try { [math]::Round((Get-PSDrive E).Free / 1GB, 1) } catch { 0.0 }

    $state = if ($t -and $t.state) { $t.state } else { 'INITIALIZING' }
    $stage = if ($t -and $t.stage) { $t.stage } else { 'Waiting for pipeline telemetry...' }
    $curItem = if ($t -and $t.current_item) { $t.current_item } else { '(none)' }
    $curPct = if ($t -and $null -ne $t.current_item_percent) { [double]$t.current_item_percent } else { 0.0 }
    $ovrPct = if ($t -and $null -ne $t.overall_percent) { [double]$t.overall_percent } else { 0.0 }
    $compCnt = if ($t -and $null -ne $t.completed_items) { [int]$t.completed_items } else { 0 }
    $remCnt = if ($t -and $null -ne $t.remaining_items) { [int]$t.remaining_items } else { 0 }
    $failCnt = if ($t -and $null -ne $t.failed_items) { [int]$t.failed_items } else { 0 }
    $skipCnt = if ($t -and $null -ne $t.skipped_items) { [int]$t.skipped_items } else { 0 }
    $blkCnt = if ($t -and $null -ne $t.blocked_items) { [int]$t.blocked_items } else { 0 }
    $elapsed = if ($t -and $null -ne $t.elapsed_seconds) { [double]$t.elapsed_seconds } else { ((Get-Date) - $bootTime).TotalSeconds }
    $etaSec = if ($t -and $null -ne $t.eta_seconds) { [double]$t.eta_seconds } else { -1.0 }
    $etaConf = if ($t -and $t.eta_confidence) { $t.eta_confidence } else { 'LOW' }
    $latest = if ($t -and $t.latest_action) { $t.latest_action } else { 'Starting...' }
    $warnCnt = if ($t -and $null -ne $t.warnings_count) { [int]$t.warnings_count } else { 0 }
    $errCnt = if ($t -and $null -ne $t.errors_count) { [int]$t.errors_count } else { 0 }
    $plexAct = if ($t -and $null -ne $t.plex_active_sessions) { [int]$t.plex_active_sessions } else { 0 }

    Clear-Host
    Write-Host '==========================================================================' -ForegroundColor Cyan
    Write-Host '   SAFEVISION 2.0 — FULL LIBRARY PROCESSING & DEPLOYMENT DASHBOARD        ' -ForegroundColor Cyan
    Write-Host '==========================================================================' -ForegroundColor Cyan
    $stateColor = switch ($state) {
        'RUNNING' { 'Green' }
        'PAUSED_FOR_PLEX_PLAYBACK' { 'Yellow' }
        'COMPLETE' { 'Cyan' }
        'FAILED' { 'Red' }
        default { 'White' }
    }
    $pauseTag = if ($paused) { ' [PAUSED — press P to resume]' } else { '' }
    Write-Host (" State        : {0,-26}  Plex Active Streams : {1}{2}" -f $state, $plexAct, $pauseTag) -ForegroundColor $stateColor
    Write-Host (" Current Item : {0}" -f $curItem) -ForegroundColor White
    Write-Host (" Stage        : {0}" -f $stage) -ForegroundColor Yellow
    Write-Host (" Item Progress: {0}" -f (Format-Bar $curPct)) -ForegroundColor Green
    Write-Host (" Overall      : {0}" -f (Format-Bar $ovrPct)) -ForegroundColor Cyan
    Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
    Write-Host (" Completed: {0,-5} (Blurred: {1} | Muted-Only: {2} | Clean: {3}) | Remaining: {4,-4} | Skipped: {5,-4} | Failed: {6}" -f $compCnt, $cntBlurredItems, $cntMutedOnlyItems, $cntCleanItems, $remCnt, $skipCnt, $failCnt) -ForegroundColor White
    Write-Host (" Elapsed  : {0,-10} | ETA: {1,-10} (Confidence: {2})" -f (Format-Dur $elapsed), (Format-Dur $etaSec), $etaConf) -ForegroundColor White
    Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
    Write-Host (" CPU / RAM    : CPU {0,5:N1}% | RAM {1:N1} / {2:N1} GB ({3:N1} GB free)" -f $cpuPct, $ramUsedGb, $ramTotalGb, $ramFreeGb) -ForegroundColor Gray
    Write-Host (" GPU / VRAM   : {0} | GPU {1} | VRAM {2} / {3} | Temp {4}" -f $gpuName, $gpuUtil, $vramUsed, $vramTot, $gpuTemp) -ForegroundColor Gray
    Write-Host (" NVDEC / NVENC: Decoder {0,-6} | Encoder {1,-6}" -f $decUtil, $encUtil) -ForegroundColor Gray
    Write-Host (" Disk Free    : D:\Movies {0:N1} GB free | E:\TV & Backups {1:N1} GB free" -f $dFree, $eFree) -ForegroundColor Gray
    Write-Host '--------------------------------------------------------------------------' -ForegroundColor DarkGray
    Write-Host (" Latest Action: {0}" -f $latest) -ForegroundColor White
    $warnColor = if ($errCnt -gt 0) { 'Red' } elseif ($warnCnt -gt 0) { 'Yellow' } else { 'DarkGray' }
    Write-Host (" Warnings: {0,-4} | Errors: {1,-4} | Updated: {2} | [P] Pause to Scroll | [R] Refresh | [Q] Quit" -f $warnCnt, $errCnt, (Get-Date -Format 'HH:mm:ss')) -ForegroundColor $warnColor
    Write-Host '==========================================================================' -ForegroundColor Cyan
    if ($completedLines.Count -gt 0) {
        Write-Host (" Processed Items (1 to {0}) — {1} | {2}" -f $completedLines.Count, $avgMinText, $totalsText) -ForegroundColor Cyan
        Write-Host '------------------------------------------------------------------------------' -ForegroundColor DarkGray
        Write-Host '    #  Title                                  | Typ | Blur | Mutes |     Time' -ForegroundColor Gray
        Write-Host '------------------------------------------------------------------------------' -ForegroundColor DarkGray
        foreach ($cl in $completedLines) {
            Write-Host $cl -ForegroundColor White
        }
        Write-Host '==============================================================================' -ForegroundColor Cyan
    }
}
