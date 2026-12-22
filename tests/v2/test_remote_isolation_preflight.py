from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from scripts.safevision_remote_isolation import (
    PRODUCTION_CONFIG_PATH,
    PROTECTED_PATHS,
    REPOSITORY_PATH,
    RUNS_PATH,
    evaluate_report,
)


ALL_PROTECTED = (*PROTECTED_PATHS, REPOSITORY_PATH, PRODUCTION_CONFIG_PATH)


def _path_report(path: str, *, writable: bool = False, output: bool = False) -> dict:
    allow_rules = (
        [{"sid": "S-1-1-0", "type": "Allow", "rights": 2032127, "inherited": True}]
        if writable
        else []
    )
    return {
        "path": path,
        "exists": True,
        "reparse_point": False,
        "acl_readable": True,
        "acl_scan_complete": True,
        "effective_write_access": writable if output else False,
        "rules": allow_rules,
    }


def _safe_report() -> dict:
    return {
        "computer": "DESKTOP-UR4PL2S",
        "identity": "DESKTOP-UR4PL2S\\SafeVisionTest",
        "is_administrator": False,
        "token_sids": ["S-1-5-21-1-2-3-1001", "S-1-1-0", "S-1-5-11"],
        "paths": [
            *[_path_report(path) for path in ALL_PROTECTED],
            _path_report(RUNS_PATH, writable=True, output=True),
        ],
    }


def test_isolation_preflight_accepts_only_complete_safe_evidence() -> None:
    result = evaluate_report(_safe_report())

    assert result["passed"] is True
    assert result["blockers"] == []


def test_isolation_preflight_blocks_wrong_host_identity_and_admin() -> None:
    report = _safe_report()
    report["computer"] = "OTHER-HOST"
    report["identity"] = "DESKTOP-UR4PL2S\\plexserver"
    report["is_administrator"] = True

    result = evaluate_report(report)

    assert result["passed"] is False
    assert any("remote host" in blocker for blocker in result["blockers"])
    assert any("effective identity" in blocker for blocker in result["blockers"])
    assert any("non-administrator" in blocker for blocker in result["blockers"])


def test_isolation_preflight_blocks_inherited_everyone_write_grant() -> None:
    report = _safe_report()
    report["paths"][0]["rules"] = [
        {"sid": "S-1-1-0", "type": "Allow", "rights": 2032127, "inherited": True}
    ]

    result = evaluate_report(report)

    assert result["passed"] is False
    assert any("S-1-1-0" in blocker for blocker in result["blockers"])


def test_isolation_preflight_blocks_inherited_authenticated_users_write_grant() -> None:
    report = _safe_report()
    report["paths"][0]["rules"] = [
        {"sid": "S-1-5-11", "type": "Allow", "rights": 2032127, "inherited": True}
    ]

    result = evaluate_report(report)

    assert result["passed"] is False
    assert any("S-1-5-11" in blocker for blocker in result["blockers"])


def test_isolation_preflight_blocks_missing_acl_and_reparse_evidence() -> None:
    report = _safe_report()
    report["paths"][0]["acl_scan_complete"] = False
    report["paths"][1]["reparse_point"] = True
    report["paths"][2]["exists"] = False

    result = evaluate_report(report)

    assert result["passed"] is False
    assert any("complete tree is unverified" in blocker for blocker in result["blockers"])
    assert any("reparse point" in blocker for blocker in result["blockers"])
    assert any("path is missing" in blocker for blocker in result["blockers"])


def test_isolation_preflight_blocks_unverified_effective_access_and_output() -> None:
    report = deepcopy(_safe_report())
    report["paths"][0]["effective_write_access"] = None
    report["paths"][-1]["effective_write_access"] = False

    result = evaluate_report(report)

    assert result["passed"] is False
    assert any("effective write/delete access was not proven absent" in blocker for blocker in result["blockers"])
    assert any("write access for the test token was not proven" in blocker for blocker in result["blockers"])


def test_remote_task_generates_new_run_ids_and_resumes_only_explicitly() -> None:
    task_path = Path(__file__).resolve().parents[2] / ".vscode" / "tasks.json"
    tasks = json.loads(task_path.read_text(encoding="utf-8-sig"))
    remote_run = next(
        task for task in tasks["tasks"] if task["label"] == "SafeVision: Remote pytest on RTX 5070"
    )
    resume = next(
        task for task in tasks["tasks"] if task["label"] == "SafeVision: Resume remote pytest run"
    )
    input_ids = {item["id"] for item in tasks["inputs"]}
    runner = (task_path.parents[1] / "scripts" / "Invoke-RemoteSafeVisionTests.ps1").read_text(
        encoding="utf-8-sig"
    )
    assert "-RunId" not in remote_run["command"]
    assert "safevisionRunId" not in input_ids
    assert "-RunId" in resume["command"]
    assert "safevisionResumeRunId" in input_ids
    assert "-Resume" in resume["command"]
    assert "[switch]$Resume" in runner
    assert "[guid]::NewGuid().ToString('D')" in runner


def test_credential_setup_and_level2_authorization_are_separate() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    task_config = json.loads(
        (repo_root / ".vscode" / "tasks.json").read_text(encoding="utf-8-sig")
    )
    remote = (repo_root / "scripts" / "Invoke-RemoteSafeVisionTests.ps1").read_text(
        encoding="utf-8-sig"
    )
    store = (repo_root / "scripts" / "SafeVisionCredentialStore.ps1").read_text(
        encoding="utf-8-sig"
    )

    assert any(task["label"] == "SafeVision: Save remote credential securely" for task in task_config["tasks"])
    assert "CredReadW" in store
    assert "CredWriteW" in store
    assert remote.index("$Authorization -cne $RequiredAuthorization") < remote.index("Get-SafeVisionRemoteCredential")
    assert "ConvertFrom-SecureString" not in store
    assert "ConvertTo-SecureString" not in store
    assert "New-PSSession -ComputerName $RemoteComputer -UseSSL -Credential $credential" in remote
    assert remote.index("$env:CUDA_CACHE_PATH") < remote.index("$gpuProbe =")


def test_credential_store_zeroes_and_frees_read_buffer_on_failure() -> None:
    store = (
        Path(__file__).resolve().parents[2] / "scripts" / "SafeVisionCredentialStore.ps1"
    ).read_text(encoding="utf-8-sig")

    assert 'EntryPoint = "RtlSecureZeroMemory"' not in store
    assert "private static void ZeroCredentialBlob(IntPtr buffer, int length)" in store
    assert "Marshal.WriteByte(buffer, index, 0);" in store
    assert "finally\n                {\n                    CredFree(buffer);" in store
    assert "password.Dispose();" in store
