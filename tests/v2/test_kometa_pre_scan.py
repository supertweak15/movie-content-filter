"""Unit tests for Kometa pre-scan startup hook in full_library_runner."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from movie_content_filter.v2 import full_library_runner as flr


def test_run_kometa_pre_scan_missing_install_is_graceful_noop(tmp_path: Path) -> None:
    res = flr.run_kometa_pre_scan(kometa_dir=tmp_path / "does-not-exist")
    assert res["status"] == "NOT_INSTALLED"


def test_run_kometa_pre_scan_success_writes_log(tmp_path: Path, monkeypatch) -> None:
    kdir = tmp_path / "Kometa"
    (kdir / "config").mkdir(parents=True)
    (kdir / "kometa.py").write_text("# dummy", encoding="utf-8")
    (kdir / "config" / "config.yml").write_text("libraries: {}\n", encoding="utf-8")
    log_path = tmp_path / "logs" / "kometa-last-run.log"

    calls: list[dict] = []

    def fake_run(cmd, cwd=None, stdout=None, stderr=None, timeout=None, check=False, **kwargs):
        calls.append({"cmd": cmd, "cwd": cwd, "timeout": timeout})
        if stdout is not None and hasattr(stdout, "write"):
            stdout.write("Kometa completed cleanly\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(flr, "_find_kometa_python", lambda _d: "C:\\Python311\\python.exe")
    monkeypatch.setattr(flr.subprocess, "run", fake_run)

    res = flr.run_kometa_pre_scan(kometa_dir=kdir, log_path=log_path, timeout_sec=120)
    assert res["status"] == "OK"
    assert res["returncode"] == 0
    assert len(calls) == 1
    assert calls[0]["cmd"][-3:] == ["--run", "--config", "config/config.yml"]
    assert calls[0]["cwd"] == str(kdir)
    assert "Kometa completed cleanly" in log_path.read_text(encoding="utf-8")


def test_run_kometa_pre_scan_nonzero_returns_failed(tmp_path: Path, monkeypatch) -> None:
    kdir = tmp_path / "Kometa"
    (kdir / "config").mkdir(parents=True)
    (kdir / "kometa.py").write_text("# dummy", encoding="utf-8")
    (kdir / "config" / "config.yml").write_text("libraries: {}\n", encoding="utf-8")

    monkeypatch.setattr(flr, "_find_kometa_python", lambda _d: "C:\\Python311\\python.exe")
    monkeypatch.setattr(
        flr.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=2),
    )

    res = flr.run_kometa_pre_scan(kometa_dir=kdir)
    assert res["status"] == "FAILED"
    assert res["returncode"] == 2
