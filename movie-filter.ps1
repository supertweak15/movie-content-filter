param(
    [switch]$Status,
    [switch]$LibraryStatus,
    [switch]$SuspiciousFiles,
    [switch]$QueueStatus,
    [switch]$MediaAudit
)

$ErrorActionPreference = "Stop"

$ProjectRoot = "E:\movie-content-filter"
$MovieRoot = "D:\Movies"
$QuarantineRoot = "D:\_DuplicateSourceQuarantine"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$extensions = ".mkv",".mp4",".avi",".mov",".m4v",".webm"

function Get-MovieFiles {
    @(
        Get-ChildItem $MovieRoot -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension.ToLowerInvariant() -in $extensions }
    )
}

if ($MediaAudit) {
    Write-Host ""
    Write-Host "Queued Media Integrity Audit" -ForegroundColor Cyan
    Write-Host "============================" -ForegroundColor Cyan

    $auditPath = Join-Path $ProjectRoot "reports\collection-processor-queue-audit.csv"

    if (-not (Test-Path -LiteralPath $auditPath)) {
        Write-Host ""
        Write-Host "Queue audit not found:" -ForegroundColor Yellow
        Write-Host "  $auditPath"
        exit 1
    }

    $queue = @(Import-Csv -LiteralPath $auditPath)
    $results = @()

    foreach ($item in $queue) {
        $exists = Test-Path -LiteralPath $item.Path -PathType Leaf

        if (-not $exists) {
            $results += [PSCustomObject]@{
                Title  = $item.Title
                Year   = $item.Year
                Result = "MISSING"
                Path   = $item.Path
            }
            continue
        }

        & ffprobe -v error `
            -select_streams v:0 `
            -show_entries "format=duration:stream=codec_name,width,height" `
            -of "default=noprint_wrappers=1" `
            $item.Path *> $null

        $probeCode = $LASTEXITCODE

        $results += [PSCustomObject]@{
            Title  = $item.Title
            Year   = $item.Year
            Result = if ($probeCode -eq 0) { "OK" } else { "PROBE_FAILED" }
            Path   = $item.Path
        }
    }

    $ok = @($results | Where-Object Result -eq "OK")
    $failed = @($results | Where-Object Result -eq "PROBE_FAILED")
    $missing = @($results | Where-Object Result -eq "MISSING")

    $totalGB = ($queue | Measure-Object -Property SizeGB -Sum).Sum

    Write-Host ""
    Write-Host "Queue"
    Write-Host "  Entries:          $($queue.Count)"
    Write-Host "  Files present:    $($queue.Count - $missing.Count)"
    Write-Host "  Files missing:    $($missing.Count)"
    Write-Host "  ffprobe OK:       $($ok.Count)"
    Write-Host "  ffprobe failed:   $($failed.Count)"
    Write-Host "  Source GB:        $([math]::Round([double]$totalGB,2))"

    $problems = @($results | Where-Object Result -ne "OK")

    if ($problems.Count -gt 0) {
        Write-Host ""
        Write-Host "Problems" -ForegroundColor Yellow

        $problems |
            Select-Object Title,Year,Result,Path |
            Format-Table -Wrap
    }

    Write-Host ""

    if ($problems.Count -eq 0) {
        Write-Host "Media audit passed." -ForegroundColor Green
    } else {
        Write-Host "Media audit completed with warnings." -ForegroundColor Yellow
    }

    Write-Host "Read-only audit. No files were modified."
    exit 0
}
if ($QueueStatus) {
    Write-Host ""
    Write-Host "Collection Queue Status" -ForegroundColor Cyan
    Write-Host "=======================" -ForegroundColor Cyan

    $auditPath = Join-Path $ProjectRoot "reports\collection-processor-queue-audit.csv"

    if (-not (Test-Path -LiteralPath $auditPath)) {
        Write-Host ""
        Write-Host "Queue audit not found:" -ForegroundColor Yellow
        Write-Host "  $auditPath"
        exit 1
    }

    $queue = @(Import-Csv -LiteralPath $auditPath)

    $existing = @(
        $queue | Where-Object { $_.Exists -eq "True" }
    )

    $missing = @(
        $queue | Where-Object { $_.Exists -ne "True" }
    )

    $totalGB = (
        $queue |
        Measure-Object -Property SizeGB -Sum
    ).Sum

    Write-Host ""
    Write-Host "Queue"
    Write-Host "  Entries:          $($queue.Count)"
    Write-Host "  Sources present:  $($existing.Count)"
    Write-Host "  Sources missing:  $($missing.Count)"
    Write-Host "  Source GB:        $([math]::Round([double]$totalGB,2))"

    if ($missing.Count -gt 0) {
        Write-Host ""
        Write-Host "Missing Sources" -ForegroundColor Yellow

        $missing |
            Select-Object Title,Year,Path |
            Format-Table -Wrap
    }

    Write-Host ""
    Write-Host "Read-only queue status complete." -ForegroundColor Green
    exit 0
}
if ($SuspiciousFiles) {
    Write-Host ""
    Write-Host "Suspicious Movie Files" -ForegroundColor Cyan
    Write-Host "======================" -ForegroundColor Cyan

    $movies = Get-MovieFiles

    $patterns = @(
        "prob4",
        "temp",
        "preview",
        "sample",
        "test"
    )

    # Match processing markers as distinct filename tokens rather than
    # substrings inside legitimate titles such as Tempest or Greatest.
    $patternRegex = '(?i)(?:^|[._ ()-])(prob4|temp|preview|sample|test)(?:$|[._ ()-])'

    $suspicious = @(
        $movies | Where-Object {
            $_.Name -match $patternRegex
        }
    )

    $suspiciousBytes = ($suspicious | Measure-Object Length -Sum).Sum

    Write-Host ""
    Write-Host "Summary"
    Write-Host "  Files:       $($suspicious.Count)"
    Write-Host "  Size GB:     $([math]::Round($suspiciousBytes / 1GB,2))"
    Write-Host "  Patterns:    $($patterns -join ', ')"

    if ($suspicious.Count -gt 0) {
        Write-Host ""
        Write-Host "Files"

        $suspicious |
            Sort-Object Length -Descending |
            Select-Object `
                @{N="SizeGB";E={[math]::Round($_.Length / 1GB,2)}},
                Name,
                FullName |
            Format-Table -Wrap
    }
    else {
        Write-Host ""
        Write-Host "No suspicious filenames found." -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "Read-only scan complete. No files were modified." -ForegroundColor Green
    exit 0
}
if ($LibraryStatus) {
    Write-Host ""
    Write-Host "Movie Library Status" -ForegroundColor Cyan
    Write-Host "====================" -ForegroundColor Cyan

    $movies = Get-MovieFiles
    $bytes = ($movies | Measure-Object Length -Sum).Sum
    $censored = @($movies | Where-Object { $_.Name -match '(?i)censored' })
    $drive = Get-PSDrive D

    Write-Host "`nLibrary"
    Write-Host "  Root:              $MovieRoot"
    Write-Host "  Video files:       $($movies.Count)"
    Write-Host "  Library size GB:   $([math]::Round($bytes / 1GB,2))"
    Write-Host "  Censored filenames:$($censored.Count)"
    Write-Host "  D: free GB:        $([math]::Round($drive.Free / 1GB,2))"

    Write-Host "`n10 Largest Video Files"

    $movies |
        Sort-Object Length -Descending |
        Select-Object -First 10 `
            @{N="SizeGB";E={[math]::Round($_.Length / 1GB,2)}},
            Name,
            DirectoryName |
        Format-Table -Wrap

    Write-Host "`nQuarantine"

    if (Test-Path $QuarantineRoot) {
        $q = @(Get-ChildItem $QuarantineRoot -File -ErrorAction SilentlyContinue)
        $qBytes = ($q | Measure-Object Length -Sum).Sum

        Write-Host "  Files:             $($q.Count)"
        Write-Host "  Size GB:           $([math]::Round($qBytes / 1GB,2))"
    }
    else {
        Write-Host "  Not present"
    }

    Write-Host ""
    Write-Host "Library status complete." -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "Movie Content Filter - System Status" -ForegroundColor Cyan
Write-Host "====================================" -ForegroundColor Cyan

Write-Host "`nProject"
Write-Host "  Root:        $ProjectRoot"
Write-Host "  Exists:      $(Test-Path $ProjectRoot)"

Write-Host "`nMovie Library"
Write-Host "  Root:        $MovieRoot"
Write-Host "  Exists:      $(Test-Path $MovieRoot)"

$movies = Get-MovieFiles

Write-Host "  Video files: $($movies.Count)"

Write-Host "`nPython"
Write-Host "  Executable:  $Python"
Write-Host "  Exists:      $(Test-Path $Python)"

if (Test-Path $Python) {
    & $Python --version
}

Write-Host "`nFFmpeg"
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
$ffprobe = Get-Command ffprobe -ErrorAction SilentlyContinue

Write-Host "  ffmpeg:      $([bool]$ffmpeg)"
Write-Host "  ffprobe:     $([bool]$ffprobe)"

Write-Host "`nNVIDIA"
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue

if ($nvidia) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
}
else {
    Write-Host "  nvidia-smi not found" -ForegroundColor Yellow
}

Write-Host "`nGit"
Set-Location $ProjectRoot
git status -sb

Write-Host "`nQuarantine"

if (Test-Path $QuarantineRoot) {
    $q = @(Get-ChildItem $QuarantineRoot -File -ErrorAction SilentlyContinue)
    $qBytes = ($q | Measure-Object Length -Sum).Sum

    Write-Host "  Files:       $($q.Count)"
    Write-Host "  Size GB:     $([math]::Round($qBytes / 1GB,2))"
}
else {
    Write-Host "  Not present"
}

Write-Host ""
Write-Host "Status check complete." -ForegroundColor Green




