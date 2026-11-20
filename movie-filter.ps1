param(
    [switch]$Status
)

$ErrorActionPreference = "Stop"

$ProjectRoot = "E:\movie-content-filter"
$MovieRoot = "D:\Movies"
$QuarantineRoot = "D:\_DuplicateSourceQuarantine"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host ""
Write-Host "Movie Content Filter - System Status" -ForegroundColor Cyan
Write-Host "====================================" -ForegroundColor Cyan

Write-Host "`nProject"
Write-Host "  Root:        $ProjectRoot"
Write-Host "  Exists:      $(Test-Path $ProjectRoot)"

Write-Host "`nMovie Library"
Write-Host "  Root:        $MovieRoot"
Write-Host "  Exists:      $(Test-Path $MovieRoot)"

$extensions = ".mkv",".mp4",".avi",".mov",".m4v",".webm"

$movies = @(
    Get-ChildItem $MovieRoot -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension.ToLowerInvariant() -in $extensions }
)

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
} else {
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
} else {
    Write-Host "  Not present"
}

Write-Host ""
Write-Host "Status check complete." -ForegroundColor Green
