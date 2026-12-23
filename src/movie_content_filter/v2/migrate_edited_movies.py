"""Backfill/migration tool to move already-processed movie folders from D:\\Movies to D:\\Edited Movies.

Moves full movie folders (primary video + all sidecars/subtitles/nfo/art) from
``D:\\Movies\\<Folder>`` into ``D:\\Edited Movies\\<Folder>`` (preserving relative layout;
loose files directly under ``D:\\Movies\\`` move to ``D:\\Edited Movies\\<stem>_censored<ext>``):
- Renames the primary movie file inside to ``<stem>_censored<ext>`` if the suffix is missing.
- Also rehydrates any previously flat-moved files in ``D:\\Edited Movies\\<stem>_censored<ext>``
  into ``D:\\Edited Movies\\<Folder>\\`` along with remaining sidecars from ``D:\\Movies\\<Folder>``.
- Skips missing source files cleanly (``SKIPPED_MISSING``).
- Never overwrites an existing destination file (``SKIPPED_EXISTS`` / ``SKIPPED_TARGET_COLLISION``).
- Supports ``--dry-run`` and always writes a JSON manifest under
  ``E:\\movie-content-filter\\reports\\v2-full-library\\`` (or ``--manifest``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cache import utc_now_iso
from .config import load_dotenv_into_environ
from .full_library_runner import (
    DEFAULT_QUEUE_DB,
    DEFAULT_REPORTS_DIR,
    _is_already_censored_filename,
    _is_clean_only_filename,
)
from .library_deployer import (
    DEFAULT_MOVIE_OUTPUT_ROOT,
    DEFAULT_MOVIE_ROOT,
    format_plex_edited_title,
    move_folder_sidecars,
    update_and_verify_plex_edited_metadata,
)
from .media_library import VIDEO_EXTENSIONS

_ENDS_WITH_CENSORED_RE = re.compile(r"_censored$", re.IGNORECASE)


def _is_under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _move_path_safe(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(str(src), str(dest))
    except OSError:
        shutil.move(str(src), str(dest))


def _count_sidecars(folder: Path | None, exclude_file: Path) -> int:
    if folder is None or not folder.is_dir():
        return 0
    ex_norm = os.path.normcase(str(exclude_file.resolve()))
    cnt = 0
    for child in folder.rglob("*"):
        if child.is_file() and os.path.normcase(str(child.resolve())) != ex_norm:
            cnt += 1
    return cnt


def _infer_edit_flags(cand: dict[str, Any]) -> tuple[bool, bool]:
    """Return ``(has_profanity_muting, has_nudity_blur)`` for a processed movie candidate."""
    mode = str(cand.get("processing_mode") or "").upper()
    run_prof = cand.get("run_profanity")
    run_blur = cand.get("run_nudity_blur")
    if mode == "PROFANITY_ONLY" or (run_prof == 1 and run_blur == 0):
        return True, False
    if mode in ("BOTH", "BLUR_ONLY") or run_blur == 1:
        return True, True
    reason = str(cand.get("reason") or "").lower()
    orig_fp = cand.get("orig_file_path") or cand.get("source_path")
    if "profanity-cleaned (.clean)" in reason or (orig_fp is not None and _is_clean_only_filename(str(orig_fp))):
        return True, False
    return True, True


def migrate_processed_movies(
    *,
    movie_root: Path = DEFAULT_MOVIE_ROOT,
    output_root: Path = DEFAULT_MOVIE_OUTPUT_ROOT,
    queue_db_path: Path | None = DEFAULT_QUEUE_DB,
    manifest_path: Path | None = None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    dry_run: bool = False,
    scan_filesystem: bool = True,
    update_db: bool = True,
    update_plex: bool = False,
    plex_base_url: str = "",
    plex_token: str = "",
) -> dict[str, Any]:
    """Move already-processed movie folders from ``movie_root`` to ``output_root`` and write manifest."""
    m_root = Path(movie_root).resolve()
    o_root = Path(output_root).resolve()
    rep_dir = Path(reports_dir).resolve()
    if manifest_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        suffix = "dryrun" if dry_run else "applied"
        manifest_file = rep_dir / f"edited-movies-migration-manifest-{suffix}-{stamp}.json"
    else:
        manifest_file = Path(manifest_path).resolve()

    candidates: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    active_queued_paths: set[str] = set()
    db_stats = {
        "db_already_deployed_total": 0,
        "db_already_deployed_movies": 0,
        "db_already_deployed_tv": 0,
        "db_complete_movies": 0,
    }

    qdb = Path(queue_db_path).resolve() if queue_db_path is not None else None
    has_plex_title_col = False
    if qdb is not None and qdb.is_file():
        con = sqlite3.connect(f"file:///{qdb.as_posix().lstrip('/')}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            cols = {str(r[1]) for r in con.execute("PRAGMA table_info(full_library_jobs)").fetchall()}
            has_plex_title_col = "plex_new_title" in cols
            for r in con.execute(
                "SELECT media_type, status, COUNT(*) AS cnt FROM full_library_jobs GROUP BY media_type, status"
            ).fetchall():
                mtype = str(r["media_type"])
                st = str(r["status"])
                cnt = int(r["cnt"])
                if st == "ALREADY_DEPLOYED":
                    db_stats["db_already_deployed_total"] += cnt
                    if mtype == "movie":
                        db_stats["db_already_deployed_movies"] += cnt
                    elif mtype == "tv":
                        db_stats["db_already_deployed_tv"] += cnt
                elif st == "COMPLETE" and mtype == "movie":
                    db_stats["db_complete_movies"] += cnt

            for r in con.execute(
                "SELECT file_path FROM full_library_jobs WHERE media_type='movie' AND status IN ('QUEUED', 'RUNNING')"
            ).fetchall():
                if r["file_path"]:
                    active_queued_paths.add(os.path.normcase(str(Path(str(r["file_path"])).resolve())))

            opt_cols = [
                c
                for c in ("year", "plex_rating_key", "processing_mode", "run_profanity", "run_nudity_blur", "reason")
                if c in cols
            ]
            sel_cols = ", ".join(["job_id", "title", "status", "file_path", "deployed_path"] + opt_cols)
            rows = con.execute(
                f"""
                SELECT {sel_cols}
                FROM full_library_jobs
                WHERE media_type = 'movie' AND status IN ('COMPLETE', 'ALREADY_DEPLOYED')
                ORDER BY job_id ASC
                """
            ).fetchall()
            for r in rows:
                dep = str(r["deployed_path"] or "").strip()
                fp = str(r["file_path"] or "").strip()
                src_str = dep or fp
                if not src_str:
                    continue
                src_p = Path(src_str)
                orig_fp = Path(fp) if fp else None
                norm = os.path.normcase(str(src_p.resolve()))
                if norm in seen_sources:
                    continue
                seen_sources.add(norm)
                candidates.append(
                    {
                        "source": "queue_db",
                        "job_id": int(r["job_id"]),
                        "title": str(r["title"] or src_p.stem),
                        "year": str(r["year"] or "") if "year" in opt_cols else "",
                        "plex_rating_key": r["plex_rating_key"] if "plex_rating_key" in opt_cols else None,
                        "processing_mode": r["processing_mode"] if "processing_mode" in opt_cols else "",
                        "run_profanity": r["run_profanity"] if "run_profanity" in opt_cols else None,
                        "run_nudity_blur": r["run_nudity_blur"] if "run_nudity_blur" in opt_cols else None,
                        "reason": r["reason"] if "reason" in opt_cols else "",
                        "db_status": str(r["status"]),
                        "source_path": src_p,
                        "orig_file_path": orig_fp,
                    }
                )
        finally:
            con.close()

    if scan_filesystem and m_root.is_dir():
        for p in sorted(m_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            norm = os.path.normcase(str(p.resolve()))
            if norm in seen_sources or norm in active_queued_paths:
                continue
            if _is_already_censored_filename(str(p)) or _is_clean_only_filename(str(p)):
                seen_sources.add(norm)
                candidates.append(
                    {
                        "source": "filesystem_scan",
                        "job_id": None,
                        "title": p.stem,
                        "db_status": None,
                        "source_path": p,
                        "orig_file_path": p,
                    }
                )

    # Also catch any loose video files sitting directly in output_root without a parent folder
    if scan_filesystem and o_root.is_dir():
        for p in sorted(o_root.iterdir()):
            if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            norm = os.path.normcase(str(p.resolve()))
            if norm in seen_sources:
                continue
            seen_sources.add(norm)
            candidates.append(
                {
                    "source": "output_loose_scan",
                    "job_id": None,
                    "title": p.stem,
                    "db_status": None,
                    "source_path": p,
                    "orig_file_path": p,
                }
            )

    items: list[dict[str, Any]] = []
    counts = {
        "total_candidates": len(candidates),
        "moved": 0,
        "folders_moved": 0,
        "sidecars_moved": 0,
        "sidecars_planned": 0,
        "planned_move": 0,
        "already_in_output": 0,
        "skipped_missing": 0,
        "skipped_outside_movie_root": 0,
        "skipped_exists": 0,
        "skipped_target_collision": 0,
        "errors": 0,
        "renamed_to_censored": 0,
        "plex_updated": 0,
        "plex_planned": 0,
        "plex_errors": 0,
    }
    planned_targets: set[str] = set()
    db_updates: list[tuple[str, str, int]] = []
    plex_db_updates: list[tuple[str, str, int]] = []

    if update_plex:
        load_dotenv_into_environ()
        plex_base_url = plex_base_url or os.environ.get("SAFEVISION_PLEX_URL") or "http://127.0.0.1:32400"
        plex_token = plex_token or os.environ.get("SAFEVISION_PLEX_TOKEN") or ""

    def _apply_plex_tag(cand: dict[str, Any], rec: dict[str, Any], deployed_p: Path) -> None:
        if not update_plex:
            return
        has_prof, has_blur = _infer_edit_flags(cand)
        planned_title = format_plex_edited_title(
            media_type="movie",
            title=str(cand.get("title") or deployed_p.stem),
            year=str(cand.get("year") or ""),
            has_profanity_muting=has_prof,
            has_nudity_blur=has_blur,
        )
        rec["plex_planned_title"] = planned_title
        if dry_run:
            rec["plex_status"] = "PLANNED"
            counts["plex_planned"] += 1
            return
        if not plex_token:
            rec["plex_status"] = "SKIPPED_NO_TOKEN"
            return
        try:
            px = update_and_verify_plex_edited_metadata(
                plex_base_url=plex_base_url,
                plex_token=plex_token,
                media_type="movie",
                deployed_file_path=deployed_p,
                plex_rating_key=cand.get("plex_rating_key"),
                fallback_title=str(cand.get("title") or deployed_p.stem),
                fallback_year=str(cand.get("year") or ""),
                has_profanity_muting=has_prof,
                has_nudity_blur=has_blur,
            )
            new_t = str(px.get("new_title") or planned_title)
            rec["plex_status"] = "UPDATED"
            rec["plex_new_title"] = new_t
            counts["plex_updated"] += 1
            if update_db and has_plex_title_col and cand["job_id"] is not None:
                plex_db_updates.append((new_t, utc_now_iso(), int(cand["job_id"])))
        except Exception as px_exc:
            rec["plex_status"] = f"ERROR: {type(px_exc).__name__}: {px_exc}"
            counts["plex_errors"] += 1

    for cand in candidates:
        src: Path = cand["source_path"]
        orig_fp: Path | None = cand.get("orig_file_path")
        rec_base: dict[str, Any] = {
            "source": cand["source"],
            "job_id": cand["job_id"],
            "title": cand["title"],
            "db_status": cand["db_status"],
            "source_path": str(src),
            "source_folder": None,
            "target_folder": None,
            "target_path": None,
            "renamed_to_censored": False,
            "sidecars_count": 0,
            "action": "",
            "reason": "",
        }

        rel_parent: Path | None = None
        src_folder: Path | None = None

        base_stem = re.sub(r"_censored$", "", src.stem, flags=re.IGNORECASE)
        if _is_under_root(src, m_root):
            rel_parent = src.resolve().parent.relative_to(m_root)
            if rel_parent != Path("."):
                src_folder = src.resolve().parent
            else:
                # Loose movie directly in D:\Movies\ -> create dedicated parent folder in D:\Edited Movies\<base_stem>\
                rel_parent = Path(base_stem)
        elif _is_under_root(src, o_root):
            # Already in output_root: if sitting loose directly under output_root, place inside a dedicated folder!
            if src.resolve().parent == o_root:
                if orig_fp is not None and _is_under_root(orig_fp, m_root):
                    orig_rel = orig_fp.resolve().parent.relative_to(m_root)
                    if orig_rel != Path("."):
                        rel_parent = orig_rel
                        src_folder = orig_fp.resolve().parent
                if rel_parent is None:
                    rel_parent = Path(base_stem)
            if rel_parent is None:
                rec_base["target_path"] = str(src)
                rec_base["target_folder"] = str(src.resolve().parent)
                rec_base["action"] = "ALREADY_IN_OUTPUT"
                rec_base["reason"] = "Already located under output_root"
                counts["already_in_output"] += 1
                if src.is_file():
                    _apply_plex_tag(cand, rec_base, src.resolve())
                items.append(rec_base)
                continue
        else:
            rec_base["action"] = "SKIPPED_OUTSIDE_MOVIE_ROOT"
            rec_base["reason"] = f"Source is outside movie_root ({m_root})"
            counts["skipped_outside_movie_root"] += 1
            items.append(rec_base)
            continue

        if not src.is_file():
            rec_base["action"] = "SKIPPED_MISSING"
            rec_base["reason"] = "Source file does not exist on disk"
            counts["skipped_missing"] += 1
            items.append(rec_base)
            continue

        target_folder = (o_root / rel_parent).resolve()
        target = (target_folder / f"{base_stem}_censored{src.suffix}").resolve()
        renamed = not bool(_ENDS_WITH_CENSORED_RE.search(src.stem))
        rec_base["source_folder"] = str(src_folder) if src_folder is not None else None
        rec_base["target_folder"] = str(target_folder)
        rec_base["target_path"] = str(target)
        rec_base["renamed_to_censored"] = renamed

        norm_target = os.path.normcase(str(target))
        if target.exists():
            rec_base["action"] = "SKIPPED_EXISTS"
            rec_base["reason"] = "Target already exists in output_root (never overwrite)"
            counts["skipped_exists"] += 1
            items.append(rec_base)
            continue

        if norm_target in planned_targets:
            rec_base["action"] = "SKIPPED_TARGET_COLLISION"
            rec_base["reason"] = "Another candidate in this run maps to the same target path"
            counts["skipped_target_collision"] += 1
            items.append(rec_base)
            continue

        planned_targets.add(norm_target)
        if renamed:
            counts["renamed_to_censored"] += 1

        sidecar_cnt = _count_sidecars(src_folder, src)
        rec_base["sidecars_count"] = sidecar_cnt

        if dry_run:
            rec_base["action"] = "PLANNED_MOVE"
            rec_base["reason"] = (
                f"Dry-run: would move folder ({sidecar_cnt} sidecars) to {target_folder}"
                if src_folder is not None
                else f"Dry-run: would move loose file to {target}"
            ) + (" and append _censored" if renamed else "")
            counts["planned_move"] += 1
            counts["sidecars_planned"] += sidecar_cnt
            _apply_plex_tag(cand, rec_base, target)
            items.append(rec_base)
            continue

        try:
            moved_sidecars = 0
            moved_folder = False
            if src_folder is not None and src_folder != target_folder:
                if src_folder.is_dir() and not target_folder.exists():
                    # Atomic whole-folder move preserving all sidecars/subtitles/nfo/art
                    src_in_folder = _is_under_root(src, src_folder)
                    _move_path_safe(src_folder, target_folder)
                    moved_folder = True
                    moved_sidecars = sidecar_cnt
                    if src_in_folder:
                        moved_primary = target_folder / src.name
                        if moved_primary.resolve() != target:
                            _move_path_safe(moved_primary, target)
                    else:
                        # Flat file in o_root being placed into its newly moved folder
                        _move_path_safe(src, target)
                else:
                    # Target folder already exists (or source folder already gone): move primary + merge sidecars
                    target_folder.mkdir(parents=True, exist_ok=True)
                    _move_path_safe(src, target)
                    if src_folder.is_dir():
                        m_sc, _ = move_folder_sidecars(src_folder, target_folder, stop_cleanup_root=m_root)
                        moved_sidecars = m_sc
                        moved_folder = not src_folder.exists()
            else:
                _move_path_safe(src, target)

            rec_base["sidecars_count"] = moved_sidecars
            rec_base["action"] = "MOVED"
            rec_base["reason"] = (
                f"Moved to {target_folder} ({moved_sidecars} sidecars)"
                + (" and appended _censored" if renamed else "")
            )
            counts["moved"] += 1
            if moved_folder:
                counts["folders_moved"] += 1
            counts["sidecars_moved"] += moved_sidecars
            if update_db and cand["job_id"] is not None:
                db_updates.append((str(target), utc_now_iso(), int(cand["job_id"])))
            _apply_plex_tag(cand, rec_base, target)
        except Exception as exc:
            rec_base["action"] = "ERROR"
            rec_base["reason"] = f"{type(exc).__name__}: {exc}"
            counts["errors"] += 1
        items.append(rec_base)

    if not dry_run and update_db and (db_updates or plex_db_updates) and qdb is not None and qdb.is_file():
        con_w = sqlite3.connect(str(qdb), timeout=30.0)
        try:
            with con_w:
                if db_updates:
                    con_w.executemany(
                        "UPDATE full_library_jobs SET deployed_path = ?, updated_utc = ? WHERE job_id = ?",
                        db_updates,
                    )
                if plex_db_updates and has_plex_title_col:
                    con_w.executemany(
                        "UPDATE full_library_jobs SET plex_new_title = ?, updated_utc = ? WHERE job_id = ?",
                        plex_db_updates,
                    )
        finally:
            con_w.close()

    manifest = {
        "generated_utc": utc_now_iso(),
        "dry_run": bool(dry_run),
        "movie_root": str(m_root),
        "output_root": str(o_root),
        "queue_db_path": str(qdb) if qdb is not None else None,
        "manifest_path": str(manifest_file),
        "db_stats": db_stats,
        "counts": counts,
        "items": items,
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = manifest_file.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_file)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill/migrate already-processed movie folders from D:\\Movies to D:\\Edited Movies"
    )
    parser.add_argument("--movie-root", type=Path, default=DEFAULT_MOVIE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_MOVIE_OUTPUT_ROOT)
    parser.add_argument("--queue-db", type=Path, default=DEFAULT_QUEUE_DB)
    parser.add_argument("--manifest", type=Path, default=None, help="Output JSON manifest path")
    parser.add_argument("--dry-run", action="store_true", help="Plan migration and write manifest without moving files")
    parser.add_argument("--no-scan-fs", action="store_true", help="Only use queue DB (skip filesystem scan)")
    parser.add_argument("--no-update-db", action="store_true", help="Do not update deployed_path in queue DB")
    parser.add_argument("--update-plex", action="store_true", help="Tag already-processed movies in Plex ([muted] / [censored])")
    parser.add_argument("--plex-url", type=str, default="", help="Plex server base URL")
    parser.add_argument("--plex-token", type=str, default="", help="Plex X-Plex-Token")
    args = parser.parse_args(argv)

    result = migrate_processed_movies(
        movie_root=args.movie_root,
        output_root=args.output_root,
        queue_db_path=args.queue_db,
        manifest_path=args.manifest,
        dry_run=bool(args.dry_run),
        scan_filesystem=not args.no_scan_fs,
        update_db=not args.no_update_db,
        update_plex=bool(args.update_plex),
        plex_base_url=args.plex_url,
        plex_token=args.plex_token,
    )
    summary = {
        "dry_run": result["dry_run"],
        "manifest_path": result["manifest_path"],
        "db_stats": result["db_stats"],
        "counts": result["counts"],
    }
    print(json.dumps(summary, indent=2))
    return 1 if result["counts"]["errors"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
