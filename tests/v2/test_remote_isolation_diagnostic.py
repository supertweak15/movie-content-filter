from __future__ import annotations

import re
from pathlib import Path

from scripts.safevision_remote_isolation import (
    PRODUCTION_CONFIG_PATH,
    PROTECTED_PATHS,
    REPOSITORY_PATH,
    RUNS_PATH,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTIC_PATH = REPOSITORY_ROOT / "scripts" / "Invoke-RemoteSafeVisionIsolationDiagnostic.ps1"


def _read_diagnostic() -> str:
    return DIAGNOSTIC_PATH.read_text(encoding="utf-8-sig")


def _remote_script_block(source: str) -> str:
    match = re.search(
        r"\$RemoteDiagnosticSource\s*=\s*@'\r?\n(.*?)\r?\n'@",
        source,
        flags=re.DOTALL,
    )
    assert match is not None, "The read-only remote script block must remain isolated in its here-string."
    return match.group(1)


def test_diagnostic_covers_every_remote_preflight_path() -> None:
    source = _read_diagnostic()
    expected = {*PROTECTED_PATHS, REPOSITORY_PATH, PRODUCTION_CONFIG_PATH, RUNS_PATH}

    for path in expected:
        assert path in source


def test_diagnostic_uses_saved_credentials_and_https_without_running_tests() -> None:
    source = _read_diagnostic()

    assert "SafeVisionCredentialStore.ps1" in source
    assert "Get-SafeVisionRemoteCredential" in source
    assert "New-PSSession -ComputerName $RemoteComputer -UseSSL -Credential $Credential" in source
    assert "Invoke-RemoteSafeVisionTests.ps1" not in source
    assert "pytest" not in source.lower()
    assert "Register-ScheduledTask" not in source
    assert "Start-ScheduledTask" not in source


def test_remote_inventory_is_read_only_and_does_not_follow_reparse_directories() -> None:
    remote_source = _remote_script_block(_read_diagnostic())

    forbidden_commands = re.compile(
        r"(?im)^\s*(?:New-Item|Set-Acl|Remove-Item|Move-Item|Copy-Item|Rename-Item|"
        r"Add-Content|Set-Content|Out-File|Register-ScheduledTask|Start-ScheduledTask)\b"
    )
    assert forbidden_commands.search(remote_source) is None
    assert "[System.IO.Directory]::EnumerateFileSystemEntries" in remote_source
    assert "FileAttributes]::ReparsePoint" in remote_source
    assert "reparsepoint query" in remote_source
    assert "$reparseQueryExitCode -ne 0" in remote_source
    assert "Phase 'reparsepoint-query'" in remote_source
    assert "$current.Recursive -and $item.PSIsContainer -and -not $isReparsePoint" in remote_source
    assert "Get-Acl -LiteralPath $current.Path" in remote_source


def test_remote_argument_payload_preserves_each_scan_target() -> None:
    source = _read_diagnostic()
    remote_source = _remote_script_block(source)

    assert "ConvertFrom-Json -InputObject $DiagnosticPayload" in remote_source
    assert "$ProtectedPaths = @(" in remote_source
    assert "$ScanTargets = @(" in remote_source
    assert "Path = [string]$target.Path" in remote_source
    assert "scan_targets = @(" in source
    assert "foreach ($target in $ScanTargets)" in source
    assert "-ArgumentList $diagnosticPayload" in source
    assert "$invokeArguments" not in source


def test_scan_uses_literal_paths_including_paths_with_spaces() -> None:
    source = _read_diagnostic()
    remote_source = _remote_script_block(source)

    assert "'E:\\TV SHOWS'" in source
    assert "'E:\\Unedited TV Shows backups'" in source
    assert "'E:\\Original unblurred movies'" in source
    assert "Get-Item -LiteralPath $current.Path -Force -ErrorAction Stop" in remote_source
    assert "Get-Acl -LiteralPath $current.Path -ErrorAction Stop" in remote_source


def test_missing_paths_are_recorded_individually_and_fail_closed() -> None:
    remote_source = _remote_script_block(_read_diagnostic())

    assert "$scanErrorCount++\n        New-ScanError -Path $current.Path -Role $current.Role -Phase 'Get-Item'" in remote_source
    assert "continue\n    }\n\n    $isReparsePoint" in remote_source
    assert "$scanErrorCount -eq 0" in remote_source
    assert "isolation_verified = $false" in remote_source


def test_diagnostic_results_are_local_and_isolation_never_reports_verified() -> None:
    source = _read_diagnostic()
    remote_source = _remote_script_block(source)

    assert "$env:LOCALAPPDATA" in source
    assert "diagnostic.jsonl" in source
    assert "summary.json" in source
    assert "isolation_verified = $false" in remote_source
    assert "effective_access_check_performed = $false" in remote_source
    assert "The authenticated remote token is not the SafeVisionTest token." in remote_source
