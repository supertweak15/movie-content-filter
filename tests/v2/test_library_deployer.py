"""Unit tests for SafeVision 2.0 14-step atomic deployment, backup conflict protection, and Plex title formatting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from movie_content_filter.v2.cache import compute_fast_file_fingerprint
from movie_content_filter.v2.library_deployer import (
    BackupConflictError,
    compute_sha256_file,
    deploy_edited_item,
    format_plex_edited_title,
    resolve_backup_destination,
    resolve_movie_output_destination,
)
from movie_content_filter.v2.migrate_edited_movies import migrate_processed_movies


def test_format_plex_edited_title_movies_and_tv() -> None:
    assert format_plex_edited_title(media_type="movie", title="Mulholland Drive", year="2001") == "Mulholland Drive [censored]"
    assert format_plex_edited_title(media_type="movie", title="American Pie 2", year="2001", has_profanity_muting=True, has_nudity_blur=False) == "American Pie 2 [muted]"
    assert format_plex_edited_title(media_type="movie", title="American Pie 2 [muted]", year="2001", has_profanity_muting=True, has_nudity_blur=False) == "American Pie 2 [muted]"
    assert format_plex_edited_title(media_type="movie", title="American Pie 2 [SafeVision Edited]", year="2001", has_profanity_muting=True, has_nudity_blur=True) == "American Pie 2 [censored]"
    assert format_plex_edited_title(media_type="movie", title="American Pie 2 [Censored and Blurred] [censored]", year="2001", has_profanity_muting=True, has_nudity_blur=True) == "American Pie 2 [censored]"
    assert format_plex_edited_title(media_type="movie", title="Silent Film", year="1920", has_profanity_muting=False, has_nudity_blur=True) == "Silent Film [censored]"
    assert format_plex_edited_title(media_type="tv", title="Pilot", year="2008") == "Pilot [censored]"
    assert format_plex_edited_title(media_type="tv", title="Pilot [SafeVision Edited]", year="2008", has_profanity_muting=True, has_nudity_blur=False) == "Pilot [muted]"


def test_deploy_preserves_original_backup_never_overwrites_and_replaces_atomically(tmp_path: Path) -> None:
    movie_root = tmp_path / "Movies"
    movie_output_root = tmp_path / "Edited Movies"
    backup_root = tmp_path / "Original unblurred movies"
    tv_root = tmp_path / "TV SHOWS"
    tv_backup = tmp_path / "Unedited TV Shows"

    m_dir = movie_root / "Test Movie (2020)"
    m_dir.mkdir(parents=True)
    orig = m_dir / "Test.Movie.2020.mp4"
    orig_bytes = b"ORIGINAL_MOVIE_BYTES_" * 6000
    orig.write_bytes(orig_bytes)
    (m_dir / "Test.Movie.2020.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf-8")
    (m_dir / "movie.nfo").write_text("<movie><title>Test Movie</title></movie>", encoding="utf-8")

    rendered = tmp_path / "render_tmp" / "Test.Movie.2020.mp4"
    rendered.parent.mkdir(parents=True)
    edited_bytes = b"EDITED_SAFEVISION_BYTES_" * 6000
    rendered.write_bytes(edited_bytes)

    fp, sz = compute_fast_file_fingerprint(orig)
    orig_sha = compute_sha256_file(orig)
    edited_sha = compute_sha256_file(rendered)
    journal = tmp_path / "deploy.jsonl"

    fake_val = {
        "valid": True,
        "original_duration": 6000.0,
        "edited_duration": 6000.1,
        "duration_diff_sec": 0.1,
        "width": 1920,
        "height": 1080,
        "audio_streams": 1,
        "subtitle_streams": 0,
        "edited_size_bytes": len(edited_bytes),
        "spot_checks_passed": [0.0],
    }

    with patch("movie_content_filter.v2.library_deployer.validate_edited_media", return_value=fake_val), patch(
        "movie_content_filter.v2.library_deployer.ffprobe_media", return_value={"video": {"width": 1920, "height": 1080}}
    ), patch("movie_content_filter.v2.library_deployer.MIN_FREE_DISK_BYTES", 1024):
        rec = deploy_edited_item(
            original_path=orig,
            rendered_edited_path=rendered,
            expected_source_fingerprint=fp,
            expected_source_size=sz,
            media_type="movie",
            plex_base_url="",
            plex_token="",
            plex_rating_key=None,
            title="Test Movie",
            year="2020",
            movie_root=movie_root,
            movie_output_root=movie_output_root,
            tv_root=tv_root,
            movie_backup_root=backup_root,
            tv_backup_root=tv_backup,
            deployment_journal_path=journal,
            update_plex=False,
        )

    expected_backup = resolve_backup_destination(
        orig, media_type="movie", movie_root=movie_root, movie_backup_root=backup_root
    )
    expected_censored = resolve_movie_output_destination(
        orig, movie_root=movie_root, movie_output_root=movie_output_root
    )
    expected_out_dir = movie_output_root / "Test Movie (2020)"
    assert expected_backup == (backup_root / "Test Movie (2020)" / "Test.Movie.2020.mp4").resolve()
    assert expected_backup.is_file()
    assert compute_sha256_file(expected_backup) == orig_sha
    assert not orig.exists()
    assert not m_dir.exists()  # emptied source movie folder cleaned up after sidecars moved
    assert expected_censored == (expected_out_dir / "Test.Movie.2020_censored.mp4").resolve()
    assert expected_censored.is_file()
    assert compute_sha256_file(expected_censored) == edited_sha
    assert not rendered.exists()
    assert sorted(p.name for p in expected_out_dir.iterdir()) == [
        "Test.Movie.2020.srt",
        "Test.Movie.2020_censored.mp4",
        "movie.nfo",
    ]
    assert rec["sidecars_moved"] == 2
    assert rec["backup_status"] == "CREATED_AND_VERIFIED"
    assert rec["deployed_library_path"] == str(expected_censored.resolve())
    assert journal.is_file()

    # Now verify BackupConflictError prevents EVER overwriting a conflicting backup!
    # Re-create a different file at orig path to simulate a backup conflict
    m_dir.mkdir(parents=True, exist_ok=True)
    orig.write_bytes(b"DIFFERENT_ORIGINAL_BYTES_" * 6000)
    rendered2 = tmp_path / "render_tmp" / "Test.Movie.2020_v2.mp4"
    rendered2.write_bytes(b"ANOTHER_EDIT_" * 6000)
    fp2, sz2 = compute_fast_file_fingerprint(orig)
    with patch("movie_content_filter.v2.library_deployer.validate_edited_media", return_value=fake_val), patch(
        "movie_content_filter.v2.library_deployer.MIN_FREE_DISK_BYTES", 1024
    ):
        with pytest.raises(BackupConflictError):
            deploy_edited_item(
                original_path=orig,
                rendered_edited_path=rendered2,
                expected_source_fingerprint=fp2,
                expected_source_size=sz2,
                media_type="movie",
                plex_base_url="",
                plex_token="",
                plex_rating_key=None,
                title="Test Movie",
                year="2020",
                movie_root=movie_root,
                movie_output_root=movie_output_root,
                tv_root=tv_root,
                movie_backup_root=backup_root,
                tv_backup_root=tv_backup,
                update_plex=False,
            )
    # Original backup MUST remain completely untouched!
    assert compute_sha256_file(expected_backup) == orig_sha


def test_migrate_processed_movies_dry_run_and_apply(tmp_path: Path) -> None:
    import json
    import sqlite3

    movie_root = tmp_path / "Movies"
    output_root = tmp_path / "Edited Movies"
    reports_dir = tmp_path / "reports"
    qdb = tmp_path / "queue.sqlite"

    # 1. COMPLETE movie already ending in _censored + sidecars
    m1 = movie_root / "Movie A (2020)" / "Movie.A.2020_censored.mkv"
    m1.parent.mkdir(parents=True)
    m1.write_bytes(b"movie-a")
    (m1.parent / "Movie.A.2020.srt").write_text("sub-a", encoding="utf-8")

    # 2. ALREADY_DEPLOYED movie missing _censored suffix + nfo/art sidecars
    m2 = movie_root / "Movie B (2021)" / "Movie.B.2021.CLEAN.mkv"
    m2.parent.mkdir(parents=True)
    m2.write_bytes(b"movie-b")
    (m2.parent / "poster.jpg").write_bytes(b"jpg-b")

    # 3. ALREADY_DEPLOYED movie missing on disk (skip if missing)
    m3 = movie_root / "Movie C (2022)" / "Movie.C.2022_censored.mp4"

    # 4. QUEUED .CLEAN movie awaiting BLUR_ONLY (must NOT be moved!)
    m4 = movie_root / "Movie D (2023)" / "Movie.D.2023.CLEAN.mkv"
    m4.parent.mkdir(parents=True)
    m4.write_bytes(b"movie-d-queued")

    # 5. Pre-existing target in output_root/<Folder> (never overwrite!)
    m5 = movie_root / "Movie E (2024)" / "Movie.E.2024_censored.mp4"
    m5.parent.mkdir(parents=True)
    m5.write_bytes(b"movie-e-src")
    existing_e = output_root / "Movie E (2024)" / "Movie.E.2024_censored.mp4"
    existing_e.parent.mkdir(parents=True)
    existing_e.write_bytes(b"movie-e-existing")

    # 6. Previously flat-moved file in output_root with sidecar folder still in movie_root
    m6_orig_dir = movie_root / "Movie F (2025)"
    m6_orig_dir.mkdir(parents=True)
    (m6_orig_dir / "Movie.F.2025.nfo").write_text("<movie/>", encoding="utf-8")
    m6_flat = output_root / "Movie.F.2025_censored.mkv"
    m6_flat.write_bytes(b"movie-f-flat")

    con = sqlite3.connect(str(qdb))
    con.execute(
        """
        CREATE TABLE full_library_jobs (
            job_id INTEGER PRIMARY KEY,
            media_type TEXT,
            title TEXT,
            status TEXT,
            file_path TEXT,
            deployed_path TEXT,
            updated_utc TEXT
        )
        """
    )
    con.executemany(
        "INSERT INTO full_library_jobs VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "movie", "Movie A", "COMPLETE", str(movie_root / "Movie A (2020)" / "Movie.A.2020.mkv"), str(m1), ""),
            (2, "movie", "Movie B", "ALREADY_DEPLOYED", str(m2), None, ""),
            (3, "movie", "Movie C", "ALREADY_DEPLOYED", str(m3), None, ""),
            (4, "movie", "Movie D", "QUEUED", str(m4), None, ""),
            (5, "movie", "Movie E", "ALREADY_DEPLOYED", str(m5), None, ""),
            (6, "tv", "Show Ep 1", "ALREADY_DEPLOYED", str(tmp_path / "TV" / "ep1_censored.mkv"), None, ""),
            (7, "movie", "Movie F", "ALREADY_DEPLOYED", str(m6_orig_dir / "Movie.F.2025.mkv"), str(m6_flat), ""),
        ],
    )
    con.commit()
    con.close()

    dry_manifest = reports_dir / "dry.json"
    dry = migrate_processed_movies(
        movie_root=movie_root,
        output_root=output_root,
        queue_db_path=qdb,
        manifest_path=dry_manifest,
        reports_dir=reports_dir,
        dry_run=True,
    )
    assert dry_manifest.is_file()
    assert dry["counts"]["planned_move"] == 3
    assert dry["counts"]["sidecars_planned"] == 3
    assert dry["counts"]["renamed_to_censored"] == 1
    assert dry["counts"]["skipped_missing"] == 1
    assert dry["counts"]["skipped_exists"] == 1
    assert dry["db_stats"]["db_already_deployed_total"] == 5
    assert m1.is_file() and m2.is_file() and m4.is_file() and m6_flat.is_file()

    apply_manifest = reports_dir / "apply.json"
    res = migrate_processed_movies(
        movie_root=movie_root,
        output_root=output_root,
        queue_db_path=qdb,
        manifest_path=apply_manifest,
        reports_dir=reports_dir,
        dry_run=False,
    )
    assert res["counts"]["moved"] == 3
    assert res["counts"]["folders_moved"] == 3
    assert res["counts"]["sidecars_moved"] == 3
    assert res["counts"]["skipped_missing"] == 1
    assert res["counts"]["skipped_exists"] == 1
    assert res["counts"]["errors"] == 0
    assert (output_root / "Movie A (2020)" / "Movie.A.2020_censored.mkv").read_bytes() == b"movie-a"
    assert (output_root / "Movie A (2020)" / "Movie.A.2020.srt").read_text(encoding="utf-8") == "sub-a"
    assert (output_root / "Movie B (2021)" / "Movie.B.2021.CLEAN_censored.mkv").read_bytes() == b"movie-b"
    assert (output_root / "Movie B (2021)" / "poster.jpg").read_bytes() == b"jpg-b"
    assert (output_root / "Movie F (2025)" / "Movie.F.2025_censored.mkv").read_bytes() == b"movie-f-flat"
    assert (output_root / "Movie F (2025)" / "Movie.F.2025.nfo").read_text(encoding="utf-8") == "<movie/>"
    assert not m1.parent.exists() and not m2.parent.exists() and not m6_orig_dir.exists() and not m6_flat.exists()
    assert m4.is_file()  # QUEUED .CLEAN left untouched
    assert existing_e.read_bytes() == b"movie-e-existing"  # never overwritten

    # Verify DB deployed_path updated for moved jobs
    con = sqlite3.connect(str(qdb))
    dep_rows = dict(con.execute("SELECT job_id, deployed_path FROM full_library_jobs WHERE job_id IN (1, 2, 7)").fetchall())
    con.close()
    assert dep_rows[1] == str((output_root / "Movie A (2020)" / "Movie.A.2020_censored.mkv").resolve())
    assert dep_rows[2] == str((output_root / "Movie B (2021)" / "Movie.B.2021.CLEAN_censored.mkv").resolve())
    assert dep_rows[7] == str((output_root / "Movie F (2025)" / "Movie.F.2025_censored.mkv").resolve())
    assert json.loads(apply_manifest.read_text(encoding="utf-8"))["counts"]["moved"] == 3


def test_migrate_processed_movies_plex_tagging_pass(tmp_path: Path) -> None:
    import sqlite3

    movie_root = tmp_path / "Movies"
    output_root = tmp_path / "Edited Movies"
    reports_dir = tmp_path / "reports"
    qdb = tmp_path / "queue.sqlite"

    f_muted = output_root / "Muted Movie (2020)" / "Muted.Movie.2020_censored.mkv"
    f_muted.parent.mkdir(parents=True)
    f_muted.write_bytes(b"muted")

    f_censored = output_root / "Censored Movie (2021)" / "Censored.Movie.2021_censored.mkv"
    f_censored.parent.mkdir(parents=True)
    f_censored.write_bytes(b"censored")

    con = sqlite3.connect(str(qdb))
    con.execute(
        """
        CREATE TABLE full_library_jobs (
            job_id INTEGER PRIMARY KEY,
            media_type TEXT,
            title TEXT,
            year TEXT,
            status TEXT,
            file_path TEXT,
            deployed_path TEXT,
            plex_rating_key TEXT,
            processing_mode TEXT,
            run_profanity INTEGER,
            run_nudity_blur INTEGER,
            reason TEXT,
            plex_new_title TEXT,
            updated_utc TEXT
        )
        """
    )
    con.executemany(
        "INSERT INTO full_library_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "movie", "Muted Movie", "2020", "COMPLETE", str(movie_root / "Muted Movie (2020)" / "Muted.Movie.2020.mkv"), str(f_muted), "101", "PROFANITY_ONLY", 1, 0, "", None, ""),
            (2, "movie", "Censored Movie", "2021", "COMPLETE", str(movie_root / "Censored Movie (2021)" / "Censored.Movie.2021.mkv"), str(f_censored), "102", "BOTH", 1, 1, "", None, ""),
        ],
    )
    con.commit()
    con.close()

    dry = migrate_processed_movies(
        movie_root=movie_root,
        output_root=output_root,
        queue_db_path=qdb,
        manifest_path=reports_dir / "plex-dry.json",
        reports_dir=reports_dir,
        dry_run=True,
        update_plex=True,
    )
    assert dry["counts"]["plex_planned"] == 2
    planned_titles = {it["job_id"]: it["plex_planned_title"] for it in dry["items"]}
    assert planned_titles == {1: "Muted Movie [muted]", 2: "Censored Movie [censored]"}

    calls: list[tuple[str, bool, bool]] = []

    def _fake_plex(**kwargs):
        calls.append((kwargs["fallback_title"], kwargs["has_profanity_muting"], kwargs["has_nudity_blur"]))
        t = format_plex_edited_title(
            media_type="movie",
            title=kwargs["fallback_title"],
            year=kwargs["fallback_year"],
            has_profanity_muting=kwargs["has_profanity_muting"],
            has_nudity_blur=kwargs["has_nudity_blur"],
        )
        return {"plex_verified": True, "new_title": t}

    with patch("movie_content_filter.v2.migrate_edited_movies.update_and_verify_plex_edited_metadata", side_effect=_fake_plex):
        res = migrate_processed_movies(
            movie_root=movie_root,
            output_root=output_root,
            queue_db_path=qdb,
            manifest_path=reports_dir / "plex-apply.json",
            reports_dir=reports_dir,
            dry_run=False,
            update_plex=True,
            plex_base_url="http://127.0.0.1:32400",
            plex_token="tok",
        )
    assert res["counts"]["plex_updated"] == 2
    assert res["counts"]["plex_errors"] == 0
    assert calls == [("Muted Movie", True, False), ("Censored Movie", True, True)]

    con = sqlite3.connect(str(qdb))
    t_rows = dict(con.execute("SELECT job_id, plex_new_title FROM full_library_jobs").fetchall())
    con.close()
    assert t_rows == {1: "Muted Movie [muted]", 2: "Censored Movie [censored]"}


def test_loose_movie_always_gets_parent_folder(tmp_path: Path) -> None:
    movie_root = tmp_path / "Movies"
    output_root = tmp_path / "Edited Movies"
    reports_dir = tmp_path / "reports"
    movie_root.mkdir()
    output_root.mkdir()

    # 1. resolve_movie_output_destination for a loose movie in D:\Movies\
    loose_src = movie_root / "Loose.Movie.2022.mkv"
    loose_src.write_bytes(b"src")
    dest = resolve_movie_output_destination(loose_src, movie_root=movie_root, movie_output_root=output_root)
    assert dest == (output_root / "Loose.Movie.2022" / "Loose.Movie.2022_censored.mkv").resolve()

    # 2. migrate_processed_movies wraps loose movies already in D:\Edited Movies\ into parent folders
    loose_out = output_root / "Already.Loose.2021_censored.mkv"
    loose_out.write_bytes(b"out")
    res = migrate_processed_movies(
        movie_root=movie_root,
        output_root=output_root,
        queue_db_path=None,
        manifest_path=reports_dir / "loose-mig.json",
        reports_dir=reports_dir,
        dry_run=False,
    )
    assert res["counts"]["moved"] == 1
    assert not loose_out.exists()
    assert (output_root / "Already.Loose.2021" / "Already.Loose.2021_censored.mkv").read_bytes() == b"out"


def test_deploy_edited_item_preserves_backup_when_reprocessing_from_backup(tmp_path: Path, monkeypatch) -> None:
    import movie_content_filter.v2.library_deployer as ld

    movie_root = tmp_path / "Movies"
    output_root = tmp_path / "Edited Movies"
    backup_root = tmp_path / "Original unblurred movies"
    for d in (movie_root, output_root, backup_root):
        d.mkdir()

    backup_movie = backup_root / "Troy (2004)" / "Troy.2004.mp4"
    backup_movie.parent.mkdir(parents=True)
    backup_movie.write_bytes(b"ORIGINAL_UNBLURRED_BYTES_1234567890")
    (backup_movie.parent / "Troy.2004.srt").write_text("sub", encoding="utf-8")

    rendered = tmp_path / "rendered_troy.mp4"
    rendered.write_bytes(b"EDITED_BLURRED_BYTES_9876543210")

    monkeypatch.setattr(ld, "validate_edited_media", lambda *a, **kw: {"valid": True, "edited_size_bytes": rendered.stat().st_size})
    monkeypatch.setattr(ld, "ffprobe_media", lambda *a, **kw: {"duration": 100.0})

    fp, sz = ld.compute_fast_file_fingerprint(backup_movie)
    res = ld.deploy_edited_item(
        original_path=backup_movie,
        rendered_edited_path=rendered,
        expected_source_fingerprint=fp,
        expected_source_size=sz,
        media_type="movie",
        plex_base_url="",
        plex_token="",
        plex_rating_key=None,
        title="Troy",
        year="2004",
        movie_root=movie_root,
        movie_output_root=output_root,
        movie_backup_root=backup_root,
        deployment_journal_path=tmp_path / "journal.jsonl",
        update_plex=False,
    )
    # CRITICAL: original backup file & sidecars MUST remain completely untouched!
    assert backup_movie.is_file()
    assert backup_movie.read_bytes() == b"ORIGINAL_UNBLURRED_BYTES_1234567890"
    assert (backup_movie.parent / "Troy.2004.srt").is_file()
    deployed = Path(res["deployed_library_path"])
    assert deployed.is_file()
    assert deployed.read_bytes() == b"EDITED_BLURRED_BYTES_9876543210"

