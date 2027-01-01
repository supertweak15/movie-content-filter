"""Backfill SafeVision Top-Left poster badges (MUTED / BLURRED / BLURRED & MUTED)
for all movies in the Plex 'Edited Movies' library.

Safe & idempotent: saves a clean backup of every original poster to
E:\\movie-content-filter\\cache\\v2-metadata\\poster-backups\\<ratingKey>.jpg
before stamping so posters are never double-stamped and can always be restyled or restored.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import sqlite3
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from movie_content_filter.v2.poster_overlay import apply_plex_poster_overlay  # noqa: E402


def _resolve_plex_token() -> str:
    tok = os.environ.get("SAFEVISION_PLEX_TOKEN", "").strip()
    if tok:
        return tok
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip().startswith("SAFEVISION_PLEX_TOKEN="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return ""

QUEUE_DB = REPO_ROOT / "cache" / "v2-metadata" / "safevision-v2-full-library-queue.sqlite"


def _plex_xml(base: str, token: str, path: str) -> ET.Element:
    sep = "&" if "?" in path else "?"
    url = f"{base.rstrip('/')}{path}{sep}X-Plex-Token={urllib.parse.quote(token, safe='')}"
    with urllib.request.urlopen(url, timeout=20.0) as resp:
        return ET.fromstring(resp.read())


def _load_db_lookup() -> dict[str, tuple[bool, bool]]:
    """Map normalized deployed_path -> (has_prof, has_blur) from queue DB."""
    out: dict[str, tuple[bool, bool]] = {}
    if not QUEUE_DB.is_file():
        return out
    con = sqlite3.connect(str(QUEUE_DB), timeout=15)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT deployed_path, processing_mode, run_profanity, run_nudity_blur FROM full_library_jobs WHERE deployed_path IS NOT NULL"
    ).fetchall()
    con.close()
    for r in rows:
        dp = os.path.normcase(str(r["deployed_path"]))
        mode = str(r["processing_mode"] or "").upper()
        if mode == "BOTH":
            out[dp] = (True, True)
        elif mode == "BLUR_ONLY":
            out[dp] = (False, True)
        elif mode == "PROFANITY_ONLY":
            out[dp] = (True, False)
        else:
            out[dp] = (bool(r["run_profanity"]), bool(r["run_nudity_blur"]))
    return out


def _detect_flags_for_movie(
    *,
    title: str,
    part_paths: list[str],
    db_lookup: dict[str, tuple[bool, bool]],
) -> tuple[bool, bool]:
    # 1. Check Blur Timestamps txt in the deployed movie folder (exact ground truth of actual edits!)
    for pp in part_paths:
        p = Path(pp)
        if p.parent.is_dir():
            for txt in p.parent.glob("*Blur Timestamps*.txt"):
                try:
                    content = txt.read_text(encoding="utf-8", errors="ignore")
                    m = re.search(r"Profanity mutes:\s*(\d+)\s*\|\s*Blur events:\s*(\d+)", content)
                    if m:
                        mutes, blurs = int(m.group(1)), int(m.group(2))
                        if mutes > 0 or blurs > 0:
                            return (mutes > 0, blurs > 0)
                except OSError:
                    pass

    # 2. Check queue DB deployed_path
    for pp in part_paths:
        key = os.path.normcase(pp)
        if key in db_lookup:
            return db_lookup[key]

    # 3. Fallback to Plex title tag
    tl = title.lower()
    if "[censored and blurred]" in tl or "[blurred & muted]" in tl or "[censored]" in tl:
        # Check if filename has .CLEAN (pre-muted + blurred -> BOTH)
        return (True, True)
    if "[blurred]" in tl:
        return (False, True)
    if "[muted]" in tl:
        return (True, False)
    return (True, False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill Plex poster badges on Edited Movies")
    ap.add_argument("--section", default="Edited Movies", help="Plex library section title")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for testing (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent Plex upload workers")
    args = ap.parse_args()

    token = _resolve_plex_token()
    if not token:
        print("ERROR: Could not resolve SAFEVISION_PLEX_TOKEN from env or .env.", file=sys.stderr)
        return 1
    base = os.environ.get("SAFEVISION_PLEX_URL", "http://127.0.0.1:32400").strip()

    sections_xml = _plex_xml(base, token, "/library/sections")
    sec_key = None
    for d in sections_xml.findall(".//Directory"):
        if d.attrib.get("title", "").strip().lower() == args.section.strip().lower():
            sec_key = d.attrib.get("key")
            break
    if not sec_key:
        print(f"ERROR: Plex section '{args.section}' not found.", file=sys.stderr)
        return 1

    items_xml = _plex_xml(base, token, f"/library/sections/{sec_key}/all")
    videos = items_xml.findall(".//Video")
    if args.limit > 0:
        videos = videos[: args.limit]
    db_lookup = _load_db_lookup()

    print(f"Found {len(videos)} movies in Plex section '{args.section}' (key={sec_key}). Stamping badges...")

    counts = {"BLURRED & MUTED": 0, "BLURRED": 0, "MUTED": 0, "SKIPPED": 0, "ERROR": 0}

    def _work(v: ET.Element) -> tuple[str, str, str]:
        rkey = v.attrib.get("ratingKey", "")
        title = v.attrib.get("title", "")
        parts = [p.attrib.get("file", "") for p in v.findall(".//Part") if p.attrib.get("file")]
        has_prof, has_blur = _detect_flags_for_movie(title=title, part_paths=parts, db_lookup=db_lookup)
        try:
            res = apply_plex_poster_overlay(
                plex_base_url=base,
                plex_token=token,
                rating_key=rkey,
                has_profanity_muting=has_prof,
                has_nudity_blur=has_blur,
            )
            if res.get("applied"):
                return (str(res["badge"]), title, "")
            return ("SKIPPED", title, str(res.get("reason", "")))
        except Exception as exc:
            return ("ERROR", title, str(exc))

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_work, v) for v in videos]
        for fut in as_completed(futs):
            status, title, err = fut.result()
            counts[status] = counts.get(status, 0) + 1
            done += 1
            if status == "ERROR":
                print(f"  [ERROR] {title}: {err}")
            elif done % 50 == 0 or done == len(videos):
                print(f"  Progress: {done}/{len(videos)} | {counts}")

    print("DONE:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
