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
    [int]$RefreshSeconds = 2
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
$scrollOffset = 0
$autoFollowTail = $true
$paused = $false
$lastRender = [DateTime]::MinValue
$needsRedraw = $true

Clear-Host

while ($true) {
    # Non-blocking keyboard handling: Up/Down/PgUp/PgDn/Home/End scroll, P pause, Q quit
    while ([Console]::KeyAvailable) {
        $k = [Console]::ReadKey($true)
        switch ($k.Key) {
            'UpArrow'   { $autoFollowTail = $false; $scrollOffset = [math]::Max(0, $scrollOffset - 1); $needsRedraw = $true }
            'DownArrow' { $scrollOffset++; $needsRedraw = $true }
            'PageUp'    { $autoFollowTail = $false; $scrollOffset = [math]::Max(0, $scrollOffset - 10); $needsRedraw = $true }
            'PageDown'  { $scrollOffset += 10; $needsRedraw = $true }
            'Home'      { $autoFollowTail = $false; $scrollOffset = 0; $needsRedraw = $true }
            'End'       { $autoFollowTail = $true; $needsRedraw = $true }
            'P'         { $paused = -not $paused; $needsRedraw = $true }
            'Q'         { return }
        }
    }

    $now = Get-Date
    if (-not $needsRedraw -and ($paused -or ($now - $lastRender).TotalSeconds -lt $RefreshSeconds)) {
        Start-Sleep -Milliseconds 100
        continue
    }
    $needsRedraw = $false
    $lastRender = $now

    if (((Get-Date) - $lastHistoryFetch).TotalSeconds -ge 10 -and (Test-Path -LiteralPath $QueueDbPath) -and (Test-Path -LiteralPath $PythonExe)) {
        try {
            $pyCode = @'
import json, sqlite3, sys
uri = 'file:///' + sys.argv[1].replace('\\', '/') + '?mode=ro'
c = sqlite3.connect(uri, uri=True)
rows = c.execute("SELECT title, year, processing_mode, elapsed_seconds FROM full_library_jobs WHERE status='COMPLETE' ORDER BY updated_utc ASC").fetchall()
c.close()
print(json.dumps({"rows": rows}))
'@
            $histJson = & $PythonExe -c $pyCode $QueueDbPath 2>$null
            if ($histJson) {
                $histObj = $histJson | ConvertFrom-Json
                $histRows = @($histObj.rows)
                $completedLines = @()
                $sumSec = 0.0
                $idx = 0
                foreach ($hr in $histRows) {
                    $idx++
                    $ttl = if ($hr[1]) { "$($hr[0]) ($($hr[1]))" } else { "$($hr[0])" }
                    if ($ttl.Length -gt 40) { $ttl = $ttl.Substring(0, 37) + '...' }
                    $mode = "$($hr[2])"
                    $sec = [double]($hr[3])
                    $sumSec += $sec
                    $minStr = ('{0,5:N1} min' -f ($sec / 60.0))
                    $completedLines += (' {0,3}. {1,-40} | {2,-14} | {3}' -f $idx, $ttl, $mode, $minStr)
                }
                if ($idx -gt 0) {
                    $avgMinText = ('Avg: {0:N1} min' -f (($sumSec / $idx) / 60.0))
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

    # Compute visible window for completed movies list based on current console height
    # Keep total rendered rows strictly <= winHeight - 1 so nothing ever scrolls into scrollback!
    $winHeight = try { [Console]::WindowHeight } catch { 35 }
    $winWidth = try { [math]::Max(74, [Console]::WindowWidth - 1) } catch { 100 }
    $headerRows = 24
    $listPageSize = [math]::Max(3, $winHeight - $headerRows)
    $maxScroll = [math]::Max(0, $completedLines.Count - $listPageSize)
    if ($autoFollowTail) {
        $scrollOffset = $maxScroll
    } else {
        $scrollOffset = [math]::Max(0, [math]::Min($maxScroll, $scrollOffset))
        if ($scrollOffset -eq $maxScroll) { $autoFollowTail = $true }
    }

    function Write-Line([string]$Text, [string]$Color = 'White', [switch]$NoNewline) {
        $padded = if ($Text.Length -ge $winWidth) { $Text.Substring(0, $winWidth) } else { $Text.PadRight($winWidth) }
        if ($NoNewline) {
            Write-Host $padded -ForegroundColor $Color -NoNewline
        } else {
            Write-Host $padded -ForegroundColor $Color
        }
    }

    Write-Host "`e[H" -NoNewline
    Write-Line '==========================================================================' 'Cyan'
    Write-Line '   SAFEVISION 2.0 — FULL LIBRARY PROCESSING & DEPLOYMENT DASHBOARD        ' 'Cyan'
    Write-Line '==========================================================================' 'Cyan'
    $stateColor = switch ($state) {
        'RUNNING' { 'Green' }
        'PAUSED_FOR_PLEX_PLAYBACK' { 'Yellow' }
        'COMPLETE' { 'Cyan' }
        'FAILED' { 'Red' }
        default { 'White' }
    }
    $pauseTag = if ($paused) { ' [VIEW PAUSED]' } else { '' }
    Write-Line (" State        : {0,-26}  Plex Active Streams : {1}{2}" -f $state, $plexAct, $pauseTag) $stateColor
    Write-Line (" Current Item : {0}" -f $curItem) 'White'
    Write-Line (" Stage        : {0}" -f $stage) 'Yellow'
    Write-Line (" Item Progress: {0}" -f (Format-Bar $curPct)) 'Green'
    Write-Line (" Overall      : {0}" -f (Format-Bar $ovrPct)) 'Cyan'
    Write-Line '--------------------------------------------------------------------------' 'DarkGray'
    Write-Line (" Completed: {0,-5} | Remaining: {1,-5} | Skipped: {2,-5} | Failed: {3,-4} | Blocked: {4}" -f $compCnt, $remCnt, $skipCnt, $failCnt, $blkCnt) 'White'
    Write-Line (" Elapsed  : {0,-10} | ETA: {1,-10} (Confidence: {2})" -f (Format-Dur $elapsed), (Format-Dur $etaSec), $etaConf) 'White'
    Write-Line '--------------------------------------------------------------------------' 'DarkGray'
    Write-Line (" CPU / RAM    : CPU {0,5:N1}% | RAM {1:N1} / {2:N1} GB ({3:N1} GB free)" -f $cpuPct, $ramUsedGb, $ramTotalGb, $ramFreeGb) 'Gray'
    Write-Line (" GPU / VRAM   : {0} | GPU {1} | VRAM {2} / {3} | Temp {4}" -f $gpuName, $gpuUtil, $vramUsed, $vramTot, $gpuTemp) 'Gray'
    Write-Line (" NVDEC / NVENC: Decoder {0,-6} | Encoder {1,-6}" -f $decUtil, $encUtil) 'Gray'
    Write-Line (" Disk Free    : D:\Movies {0:N1} GB free | E:\TV & Backups {1:N1} GB free" -f $dFree, $eFree) 'Gray'
    Write-Line '--------------------------------------------------------------------------' 'DarkGray'
    Write-Line (" Latest Action: {0}" -f $latest) 'White'
    $warnColor = if ($errCnt -gt 0) { 'Red' } elseif ($warnCnt -gt 0) { 'Yellow' } else { 'DarkGray' }
    Write-Line (" Warnings: {0,-4} | Errors: {1,-4} | Updated: {2}" -f $warnCnt, $errCnt, (Get-Date -Format 'HH:mm:ss')) $warnColor
    Write-Line '==========================================================================' 'Cyan'
    if ($completedLines.Count -gt 0) {
        $startNum = $scrollOffset + 1
        $endNum = [math]::Min($completedLines.Count, $scrollOffset + $listPageSize)
        Write-Line (" Processed Movies ({0}-{1} of {2}) — {3} | [Up/Down/PgUp/PgDn/Home/End] Scroll | [P] Pause | [Q] Quit" -f $startNum, $endNum, $completedLines.Count, $avgMinText) 'Cyan'
        Write-Line '--------------------------------------------------------------------------' 'DarkGray'
        for ($i = $scrollOffset; $i -lt $endNum; $i++) {
            Write-Line $completedLines[$i] 'White'
        }
        for ($pad = ($endNum - $scrollOffset); $pad -lt $listPageSize; $pad++) {
            Write-Line '' 'White'
        }
        Write-Line '==========================================================================' 'Cyan' -NoNewline
    } else {
        Write-Line ' [Up/Down/PgUp/PgDn] Scroll | [P] Pause Refresh | [Q] Quit' 'DarkGray' -NoNewline
    }
}
