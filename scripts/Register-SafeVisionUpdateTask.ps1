<#
.SYNOPSIS
    Registers or unregisters the Windows Task Scheduler job for SafeVision's Safe Auto-Updater.
.EXAMPLE
    pwsh -File scripts\Register-SafeVisionUpdateTask.ps1 -DayOfWeek Sunday -At '03:30'
    pwsh -File scripts\Register-SafeVisionUpdateTask.ps1 -Unregister
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$TaskName = 'SafeVision-AutoUpdate',
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [ValidateSet('Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday')]
    [string]$DayOfWeek = 'Sunday',
    [string]$At = '03:30',
    [int]$WaitForIdleMinutes = 30,
    [switch]$UpdatePythonDeps,
    [switch]$Unregister
)

$ErrorActionPreference = 'Stop'

if ($Unregister) {
    if ($PSCmdlet.ShouldProcess($TaskName, 'Unregister Scheduled Task')) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
        Write-Host "[TaskScheduler] Unregistered task '$TaskName'."
    }
    exit 0
}

$updaterScript = Join-Path $RepoRoot 'scripts\Invoke-SafeVisionAutoUpdate.ps1'
if (-not (Test-Path -LiteralPath $updaterScript)) {
    throw "Updater script not found: $updaterScript"
}

$pwshExe = (Get-Command pwsh -ErrorAction SilentlyContinue).Source
if (-not $pwshExe) { $pwshExe = 'powershell.exe' }

$argList = @(
    '-NoProfile',
    '-ExecutionPolicy', 'Bypass',
    '-File', "`"$updaterScript`"",
    '-RepoRoot', "`"$RepoRoot`"",
    '-WaitForIdleMinutes', $WaitForIdleMinutes
)
if ($UpdatePythonDeps) { $argList += '-UpdatePythonDeps' }

$action = New-ScheduledTaskAction -Execute $pwshExe -Argument ($argList -join ' ') -WorkingDirectory $RepoRoot
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $DayOfWeek -At $At
$settings = New-ScheduledTaskSettingsSet `
    -RunOnlyIfNetworkAvailable `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1)

if ($PSCmdlet.ShouldProcess($TaskName, "Register weekly SafeVision auto-update ($DayOfWeek at $At)")) {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Host "[TaskScheduler] Registered '$TaskName' ($DayOfWeek at $At) -> $updaterScript"
}
