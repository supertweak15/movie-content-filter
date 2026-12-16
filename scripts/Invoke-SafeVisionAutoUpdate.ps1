<#
.SYNOPSIS
    SafeVision Automated Safe Updater with Snapshot, GPU Smoke Test, and Automatic Rollback.
.DESCRIPTION
    Designed for unattended Windows Task Scheduler runs. Never mutates an active production
    full_library_runner job. Workflow:
      1. Checks if full_library_runner is active (defers cleanly or waits up to -WaitForIdleMinutes).
      2. Snapshots git HEAD, pip freeze, config/fp_filter_tuned.json, models/, and models/trt/.
      3. Pulls upstream git updates (fast-forward only, clean working tree required),
         optionally updates Python deps, checks/downloads newer model weights via model_updater.py,
         and automatically rebuilds any invalidated TensorRT 11.5 FP16 engines.
      4. Runs pytest tests/v2 + scripts/smoke_test_gpu_pipeline.py (CUDA/TRT inference + NVENC render
         + 100% TP recall check against tp-fp-baseline.json).
      5. Automatically rolls back to the snapshot on ANY failure and writes a structured log to
         reports/auto-update/update-<timestamp>.json.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$PythonExe = '',
    [string]$ModelsRoot = '',
    [string]$BaselinePath = '',
    [int]$WaitForIdleMinutes = 0,
    [switch]$UpdatePythonDeps,
    [switch]$SkipGitPull,
    [switch]$SkipModelUpdate,
    [switch]$SkipSmokeTest,
    [switch]$DryRun,
    [switch]$ForceRollbackTest
)

$ErrorActionPreference = 'Stop'

if (-not $PythonExe) { $PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe' }
if (-not $ModelsRoot) { $ModelsRoot = Join-Path $RepoRoot 'models' }
if (-not $BaselinePath) { $BaselinePath = Join-Path $RepoRoot 'reports\v2-full-library\tp-fp-baseline.json' }

$ts = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmssZ')
$logDir = Join-Path $RepoRoot 'reports\auto-update'
$snapDir = Join-Path $RepoRoot "cache\update-snapshots\snapshot-$ts"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logJson = Join-Path $logDir "update-$ts.json"

$report = [ordered]@{
    timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
    repo_root     = $RepoRoot
    dry_run       = [bool]$DryRun
    status        = 'RUNNING'
    steps         = [System.Collections.ArrayList]::new()
    rolled_back   = $false
    error         = ''
}

function Add-StepLog {
    param([string]$Name, [string]$Status, [string]$Detail = '')
    $entry = [ordered]@{
        step   = $Name
        status = $Status
        detail = $Detail
        utc    = (Get-Date).ToUniversalTime().ToString('o')
    }
    [void]$report.steps.Add($entry)
    Write-Host "[AutoUpdate][$Name] $Status $(if ($Detail) { "- $Detail" })"
}

function Save-Report {
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $logJson -Encoding utf8
}

function Test-ActiveFullLibraryRunner {
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and $_.CommandLine -like '*movie_content_filter.v2.full_library_runner*'
    }
    return ($null -ne $procs -and @($procs).Count -gt 0)
}

# 1. Production Safety Guard: never mutate while full_library_runner is active
$deadline = (Get-Date).AddMinutes([Math]::Max(0, $WaitForIdleMinutes))
while (Test-ActiveFullLibraryRunner) {
    if ((Get-Date) -ge $deadline) {
        Add-StepLog -Name 'daemon_guard' -Status 'DEFERRED' -Detail 'full_library_runner is actively running; deferring update safely.'
        $report.status = 'DEFERRED_ACTIVE_RUN'
        Save-Report
        exit 0
    }
    Start-Sleep -Seconds 15
}
Add-StepLog -Name 'daemon_guard' -Status 'OK' -Detail 'No active full_library_runner detected.'

# Validate environment
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
$srcRoot = Join-Path $RepoRoot 'src'
$env:PYTHONPATH = $srcRoot
$env:YOLO_CONFIG_DIR = Join-Path $RepoRoot 'cache\ultralytics-cfg'

# 2. Capture pre-update snapshot
$origHead = (& git -C $RepoRoot rev-parse HEAD).Trim()
$origBranch = (& git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
$gitDirty = (& git -C $RepoRoot status --porcelain --untracked-files=no)
$pipChanged = $false
$gitChanged = $false

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $snapDir, (Join-Path $snapDir 'models'), (Join-Path $snapDir 'trt'), (Join-Path $snapDir 'config') | Out-Null
    $origHead | Set-Content -LiteralPath (Join-Path $snapDir 'git-head.txt') -Encoding utf8
    & $PythonExe -m pip freeze | Set-Content -LiteralPath (Join-Path $snapDir 'requirements-snapshot.txt') -Encoding utf8

    $cfgFile = Join-Path $RepoRoot 'config\fp_filter_tuned.json'
    if (Test-Path -LiteralPath $cfgFile) {
        Copy-Item -LiteralPath $cfgFile -Destination (Join-Path $snapDir 'config\fp_filter_tuned.json') -Force
    }
    $verFile = Join-Path $ModelsRoot 'model_versions.json'
    if (Test-Path -LiteralPath $verFile) {
        Copy-Item -LiteralPath $verFile -Destination (Join-Path $snapDir 'models\model_versions.json') -Force
    }
    foreach ($rel in @('640m.onnx', 'erax_nsfw_yolo11m.pt', 'v2\yolo26s-nsfw_v2.pt')) {
        $srcM = Join-Path $ModelsRoot $rel
        if (Test-Path -LiteralPath $srcM) {
            $dstM = Join-Path $snapDir ("models\" + ($rel -replace '\\', '__'))
            Copy-Item -LiteralPath $srcM -Destination $dstM -Force
        }
    }
    $trtDir = Join-Path $ModelsRoot 'trt'
    if (Test-Path -LiteralPath $trtDir) {
        Get-ChildItem -LiteralPath $trtDir -Filter '*.engine' -File | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $snapDir ("trt\" + $_.Name)) -Force
        }
    }
    Add-StepLog -Name 'snapshot' -Status 'OK' -Detail "Created rollback snapshot at $snapDir (HEAD=$origHead, branch=$origBranch)"
} else {
    Add-StepLog -Name 'snapshot' -Status 'DRY_RUN' -Detail "Would snapshot HEAD=$origHead ($origBranch)"
}

function Invoke-Rollback {
    param([string]$Reason)
    Write-Warning "[AutoUpdate] Rolling back due to: $Reason"
    if ($DryRun) { return }
    try {
        if ($gitChanged) {
            & git -C $RepoRoot reset --hard $origHead | Out-Null
        }
        $cfgBak = Join-Path $snapDir 'config\fp_filter_tuned.json'
        if (Test-Path -LiteralPath $cfgBak) {
            Copy-Item -LiteralPath $cfgBak -Destination (Join-Path $RepoRoot 'config\fp_filter_tuned.json') -Force
        }
        $verBak = Join-Path $snapDir 'models\model_versions.json'
        if (Test-Path -LiteralPath $verBak) {
            Copy-Item -LiteralPath $verBak -Destination (Join-Path $ModelsRoot 'model_versions.json') -Force
        }
        foreach ($rel in @('640m.onnx', 'erax_nsfw_yolo11m.pt', 'v2\yolo26s-nsfw_v2.pt')) {
            $bakM = Join-Path $snapDir ("models\" + ($rel -replace '\\', '__'))
            if (Test-Path -LiteralPath $bakM) {
                Copy-Item -LiteralPath $bakM -Destination (Join-Path $ModelsRoot $rel) -Force
            }
        }
        $trtBakDir = Join-Path $snapDir 'trt'
        if (Test-Path -LiteralPath $trtBakDir) {
            Get-ChildItem -LiteralPath $trtBakDir -Filter '*.engine' -File | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $ModelsRoot ("trt\" + $_.Name)) -Force
            }
        }
        if ($pipChanged) {
            $reqBak = Join-Path $snapDir 'requirements-snapshot.txt'
            if (Test-Path -LiteralPath $reqBak) {
                & $PythonExe -m pip install --quiet -r $reqBak
            }
        }
        $report.rolled_back = $true
        Add-StepLog -Name 'rollback' -Status 'OK' -Detail "Restored HEAD=$origHead, config, models, and TRT engines."
    } catch {
        Add-StepLog -Name 'rollback' -Status 'FAILED' -Detail $_.Exception.Message
    }
}

try {
    # 3a. Upstream git pull (fast-forward only)
    if (-not $SkipGitPull) {
        if ($gitDirty) {
            Add-StepLog -Name 'git_pull' -Status 'SKIPPED_DIRTY' -Detail 'Tracked files have uncommitted changes; skipping git pull.'
        } else {
            & git -C $RepoRoot fetch --quiet
            $upstream = (& git -C $RepoRoot rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>$null)
            if ($LASTEXITCODE -eq 0 -and $upstream) {
                $behind = [int](& git -C $RepoRoot rev-list --count "HEAD..$($upstream.Trim())")
                if ($behind -gt 0) {
                    if ($DryRun) {
                        Add-StepLog -Name 'git_pull' -Status 'DRY_RUN' -Detail "$behind commit(s) available from $($upstream.Trim())"
                    } else {
                        & git -C $RepoRoot pull --ff-only
                        if ($LASTEXITCODE -ne 0) { throw 'git pull --ff-only failed' }
                        $newHead = (& git -C $RepoRoot rev-parse HEAD).Trim()
                        $gitChanged = ($newHead -ne $origHead)
                        Add-StepLog -Name 'git_pull' -Status 'UPDATED' -Detail "$origHead -> $newHead ($behind commits)"
                    }
                } else {
                    Add-StepLog -Name 'git_pull' -Status 'UP_TO_DATE' -Detail "HEAD matches $($upstream.Trim())"
                }
            } else {
                Add-StepLog -Name 'git_pull' -Status 'SKIPPED_NO_UPSTREAM' -Detail "Branch $origBranch has no tracking upstream."
            }
        }
    }

    # 3b. Python dependency update (only if requested or pyproject.toml changed)
    if ($UpdatePythonDeps) {
        if ($DryRun) {
            Add-StepLog -Name 'pip_deps' -Status 'DRY_RUN' -Detail 'Would run pip install --upgrade -e .'
        } else {
            & $PythonExe -m pip install --quiet --upgrade -e $RepoRoot
            if ($LASTEXITCODE -ne 0) { throw "pip install failed with exit code $LASTEXITCODE" }
            $pipChanged = $true
            Add-StepLog -Name 'pip_deps' -Status 'UPDATED' -Detail 'Updated package dependencies.'
        }
    }

    # 3c. Model weight check/update + TRT rebuild if invalidated
    if (-not $SkipModelUpdate) {
        $dlFlag = if ($DryRun) { 'False' } else { 'True' }
        $pyCmd = "import json, pathlib; from movie_content_filter.v2.model_updater import check_and_update_models, default_model_specs; " +
                 "r = check_and_update_models(specs=default_model_specs(pathlib.Path(r'$ModelsRoot')), " +
                 "baseline_path=pathlib.Path(r'$BaselinePath'), " +
                 "tuned_config_path=pathlib.Path(r'$(Join-Path $RepoRoot 'config\fp_filter_tuned.json')'), " +
                 "force=True, download=$dlFlag, auto_adapt=True); print(json.dumps(r.to_dict()))"
        $updJson = & $PythonExe -c $pyCmd
        if ($LASTEXITCODE -ne 0) { throw "model_updater failed with exit code $LASTEXITCODE" }
        $updObj = $updJson | ConvertFrom-Json
        if ($updObj.rolled_back) {
            throw 'model_updater rolled back weights because 100% TP recall could not be preserved.'
        }
        $anyUpdated = [bool]$updObj.any_updated
        Add-StepLog -Name 'model_update' -Status $(if ($anyUpdated) { 'UPDATED' } else { 'UP_TO_DATE' }) -Detail ($updObj.models | ForEach-Object { "$($_.name)=$($_.status)" } | Out-String).Trim()

        # Rebuild any invalidated TRT engines so inference never silently degrades to ONNX/PyTorch
        $staleEngines = @(Get-ChildItem -LiteralPath (Join-Path $ModelsRoot 'trt') -Filter '*.engine.stale' -File -ErrorAction SilentlyContinue)
        if ($staleEngines.Count -gt 0 -and -not $DryRun) {
            Add-StepLog -Name 'trt_rebuild' -Status 'RUNNING' -Detail "Rebuilding $($staleEngines.Count) invalidated TRT engine(s)..."
            & $PythonExe -c "from movie_content_filter.v2.setup_wizard import run_setup_wizard; raise SystemExit(run_setup_wizard(build_trt=True, force_rebuild_trt=False))"
            if ($LASTEXITCODE -ne 0) { throw "TRT engine rebuild failed with exit code $LASTEXITCODE" }
            $staleEngines | Remove-Item -Force -ErrorAction SilentlyContinue
            Add-StepLog -Name 'trt_rebuild' -Status 'OK' -Detail 'TensorRT engines rebuilt.'
        }
    }

    # 4. Unit tests + Automated GPU Smoke Test
    $pytestExe = Join-Path (Split-Path -Parent $PythonExe) 'pytest.exe'
    $testsDir = Join-Path $RepoRoot 'tests\v2'
    if (Test-Path -LiteralPath $pytestExe) {
        & $pytestExe $testsDir -q
        if ($LASTEXITCODE -ne 0) { throw "pytest tests/v2 failed with exit code $LASTEXITCODE" }
        Add-StepLog -Name 'unit_tests' -Status 'OK' -Detail 'pytest tests/v2 passed.'
    }

    if (-not $SkipSmokeTest) {
        $smokeScript = Join-Path $RepoRoot 'scripts\smoke_test_gpu_pipeline.py'
        $smokeOut = Join-Path $logDir "smoke-$ts.json"
        & $PythonExe $smokeScript --models-root $ModelsRoot --config (Join-Path $RepoRoot 'config\fp_filter_tuned.json') --baseline $BaselinePath --json-out $smokeOut
        if ($LASTEXITCODE -ne 0) { throw "GPU smoke test failed (see $smokeOut)" }
        Add-StepLog -Name 'gpu_smoke_test' -Status 'OK' -Detail "Passed CUDA/TRT/NVENC + 100% TP recall check ($smokeOut)"
    }

    if ($ForceRollbackTest) {
        throw 'Simulated failure (-ForceRollbackTest) to verify automatic rollback.'
    }

    $report.status = if ($DryRun) { 'DRY_RUN_OK' } else { 'SUCCESS' }
    Save-Report
    Write-Host "[AutoUpdate] Completed successfully ($($report.status)). Log: $logJson"
    exit 0
} catch {
    $msg = $_.Exception.Message
    $report.status = 'FAILED_ROLLED_BACK'
    $report.error = $msg
    Add-StepLog -Name 'error' -Status 'FAILED' -Detail $msg
    Invoke-Rollback -Reason $msg
    Save-Report
    Write-Error "[AutoUpdate] Failed and rolled back: $msg (Log: $logJson)"
    exit 1
}
