"""Plex poster badge overlay for SafeVision 2.0.

Renders a crisp, high-contrast Top-Left pill badge directly onto a movie's Plex poster
so users can tell at a glance whether a movie is:
  - ``BLURRED & MUTED`` (emerald green)
  - ``BLURRED`` (amber)
  - ``MUTED`` (blue)

Always backs up the clean original poster to disk before stamping so posters are never
double-stamped and can be cleanly restyled or restored at any time.
"""

from __future__ import annotations

import io
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_POSTER_BACKUP_DIR = Path(r"E:\movie-content-filter\cache\v2-metadata\poster-backups")

# (label, fill_rgba, border_rgba)
_BADGE_STYLES: dict[str, tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]] = {
    "BOTH": ("BLURRED & MUTED", (21, 128, 61, 235), (187, 247, 208, 220)),     # Emerald green
    "BLUR": ("BLURRED", (217, 119, 6, 235), (254, 243, 199, 220)),             # Amber
    "MUTE": ("MUTED", (29, 111, 226, 235), (191, 219, 254, 220)),              # Royal blue
}

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def badge_kind_for_flags(*, has_profanity_muting: bool, has_nudity_blur: bool) -> str | None:
    if has_profanity_muting and has_nudity_blur:
        return "BOTH"
    if has_nudity_blur:
        return "BLUR"
    if has_profanity_muting:
        return "MUTE"
    return None


def _load_bold_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size=size_px)
            except Exception:
                continue
    return ImageFont.load_default()


def stamp_poster_badge(
    poster_bytes: bytes,
    *,
    has_profanity_muting: bool,
    has_nudity_blur: bool,
) -> bytes:
    """Overlay a Top-Left pill badge onto ``poster_bytes`` and return high-quality JPEG bytes."""
    kind = badge_kind_for_flags(
        has_profanity_muting=has_profanity_muting,
        has_nudity_blur=has_nudity_blur,
    )
    if kind is None:
        return poster_bytes

    label, fill_rgba, border_rgba = _BADGE_STYLES[kind]

    with Image.open(io.BytesIO(poster_bytes)) as src_im:
        base = src_im.convert("RGBA")

    w, h = base.size
    # Proportional sizing so the badge looks identical on 400px thumbnails and 2000px UHD posters
    font_size = max(14, int(round(w * 0.056)))
    font = _load_bold_font(font_size)

    # Ensure even the longest label ("BLURRED & MUTED") stays cleanly inside <= 72% of poster width
    # so it never collides with Plex's Top-Right watched checkmark.
    probe_draw = ImageDraw.Draw(base)
    max_text_w = int(w * 0.64)
    while font_size > 12:
        bbox = probe_draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        if tw <= max_text_w:
            break
        font_size = max(12, int(font_size * 0.9))
        font = _load_bold_font(font_size)

    bbox = probe_draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    pad_x = max(10, int(round(font_size * 0.55)))
    pad_y = max(6, int(round(font_size * 0.34)))
    margin = max(10, int(round(w * 0.032)))
    pill_w = tw + 2 * pad_x
    pill_h = th + 2 * pad_y
    radius = max(8, int(round(pill_h * 0.32)))
    border_w = max(2, int(round(w * 0.004)))

    x0, y0 = margin, margin
    x1, y1 = x0 + pill_w, y0 + pill_h

    # Soft drop shadow layer for legibility on both bright and dark posters
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow)
    s_off = max(2, int(round(w * 0.006)))
    s_draw.rounded_rectangle(
        [x0 + s_off, y0 + s_off, x1 + s_off, y1 + s_off],
        radius=radius,
        fill=(0, 0, 0, 165),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(3, int(round(w * 0.010)))))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    o_draw = ImageDraw.Draw(overlay)
    o_draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=fill_rgba,
        outline=border_rgba,
        width=border_w,
    )

    tx = x0 + pad_x - bbox[0]
    ty = y0 + pad_y - bbox[1]
    # Crisp 1-2px text shadow for maximum readability
    t_off = max(1, int(round(font_size * 0.05)))
    o_draw.text((tx + t_off, ty + t_off), label, font=font, fill=(0, 0, 0, 160))
    o_draw.text((tx, ty), label, font=font, fill=(255, 255, 255, 255))

    combined = Image.alpha_composite(base, shadow)
    combined = Image.alpha_composite(combined, overlay).convert("RGB")

    out = io.BytesIO()
    combined.save(out, format="JPEG", quality=93, optimize=True)
    return out.getvalue()


def apply_plex_poster_overlay(
    *,
    plex_base_url: str,
    plex_token: str,
    rating_key: str,
    has_profanity_muting: bool,
    has_nudity_blur: bool,
    backup_dir: Path = DEFAULT_POSTER_BACKUP_DIR,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    """Download clean poster (or reuse cached clean backup), stamp badge, and upload to Plex."""
    kind = badge_kind_for_flags(
        has_profanity_muting=has_profanity_muting,
        has_nudity_blur=has_nudity_blur,
    )
    if kind is None:
        return {"applied": False, "reason": "no_edits"}

    base = plex_base_url.rstrip("/")
    tok_q = urllib.parse.quote(plex_token, safe="")
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"{rating_key}.jpg"

    if backup_path.is_file() and backup_path.stat().st_size > 1024:
        clean_bytes = backup_path.read_bytes()
        reused_backup = True
    else:
        thumb_url = f"{base}/library/metadata/{rating_key}/thumb?X-Plex-Token={tok_q}"
        req = urllib.request.Request(thumb_url, headers={"Accept": "image/jpeg,image/png,*/*"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            clean_bytes = resp.read()
        if len(clean_bytes) < 1024:
            raise RuntimeError(f"Plex returned empty/tiny poster ({len(clean_bytes)} bytes) for ratingKey={rating_key}")
        tmp_bk = backup_path.with_suffix(".jpg.tmp")
        tmp_bk.write_bytes(clean_bytes)
        os.replace(tmp_bk, backup_path)
        reused_backup = False

    stamped = stamp_poster_badge(
        clean_bytes,
        has_profanity_muting=has_profanity_muting,
        has_nudity_blur=has_nudity_blur,
    )

    upload_url = f"{base}/library/metadata/{rating_key}/posters?X-Plex-Token={tok_q}"
    up_req = urllib.request.Request(
        upload_url,
        data=stamped,
        method="POST",
        headers={"Content-Type": "image/jpeg"},
    )
    with urllib.request.urlopen(up_req, timeout=timeout_sec) as resp:
        status_code = getattr(resp, "status", 200)
        resp.read()

    return {
        "applied": True,
        "badge": _BADGE_STYLES[kind][0],
        "rating_key": str(rating_key),
        "reused_backup": reused_backup,
        "backup_path": str(backup_path),
        "http_status": int(status_code),
    }
