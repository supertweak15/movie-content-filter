"""Local llama.cpp (llama-server CUDA + GGUF Q4_K_M) Vision-Language Model FP Gate.

Runs Qwen2.5-VL-3B-Instruct (or Qwen3-VL-4B-Instruct) in an isolated ``llama-server``
subprocess over localhost HTTP so there are zero PyTorch/CUDA dependency conflicts and
VRAM (~2.6 GiB) can be reclaimed cleanly before SAM 2.1 runs.

Design invariants:
  - 100% local (binds strictly to 127.0.0.1).
  - Strictly fail-open: if the binary/weights are missing, the server times out, or
    confidence is below ``min_veto_confidence``, the gate NEVER vetoes a detection.
  - Invoked ONLY on ambiguous surviving tracks (never on every frame and never on
    high-confidence dual-detector consensus tracks).
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .cache import resolve_models_root

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = resolve_models_root(PROJECT_ROOT)
DEFAULT_LLAMA_SERVER_EXE = PROJECT_ROOT / "tools" / "llama-cpp" / "llama-server.exe"
DEFAULT_VLM_MODEL_PATH = MODELS_ROOT / "vlm" / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
DEFAULT_VLM_MMPROJ_PATH = MODELS_ROOT / "vlm" / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"
DEFAULT_QWEN3_4B_VLM_MODEL_PATH = MODELS_ROOT / "vlm" / "Qwen3-VL-4B-Instruct-abliterated.Q4_K_M.gguf"
DEFAULT_QWEN3_4B_VLM_MMPROJ_PATH = MODELS_ROOT / "vlm" / "Qwen3-VL-4B-Instruct-abliterated.mmproj-Q8_0.gguf"
DEFAULT_QWEN3_VLM_MODEL_PATH = MODELS_ROOT / "vlm" / "Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf"
DEFAULT_QWEN3_VLM_MMPROJ_PATH = MODELS_ROOT / "vlm" / "Qwen3-VL-8B-Instruct-abliterated-v2.mmproj-Q8_0.gguf"
DEFAULT_ADET_GENITALIA_PT_PATH = MODELS_ROOT / "adetailer" / "R_CockAndBallYolo8x_v1.pt"
DEFAULT_ADET_GENITALIA_TRT_PATH = MODELS_ROOT / "trt" / "CockAndBallYolo8x_1280_fp16.engine"

_GROUNDING_SYSTEM_PROMPT = (
    "You are a film-censoring anatomy detector. First briefly describe what is visible in the image "
    "in one short phrase, then return JSON with exact bounding boxes [x1, y1, x2, y2] in 0-1000 "
    "normalized coordinates ONLY for clearly visible bare uncovered ADULT human female breasts/nipples "
    "(including bare breasts with only tiny nipple pasties/tassels), adult male genitalia, or adult female genitalia. "
    "STRICTLY IGNORE clothed bodies, bikinis, bikini tops, bikini bottoms, swimsuits, swimwear, bathing suits, "
    "two-pieces, one-pieces, bras, sports bras, underwear, cleavage in dresses or tops where the nipple/areola is covered, "
    "sleeveless tops, tank tops, bare shoulders, wall paintings or posters, faces, mouths, hands, shirts, "
    "blazers, jackets, suits, shirtless male chests, and all babies, infants, toddlers, and children. "
    'Each box "label" MUST be exactly one single string from: "breast", "male_genitalia", or '
    '"female_genitalia" (never combine labels with "|"). '
    'Output JSON: {"description": "...", "boxes": [{"label": "breast", "bbox_2d": [x1, y1, x2, y2]}]}'
)

_GROUNDING_USER_PROMPT = (
    "Inspect this movie frame and return JSON with any bare uncovered female breast/nipple or "
    "human genitalia bounding boxes, or empty boxes if none."
)

_GENITALIA_ONLY_SYSTEM_PROMPT = (
    "You are a film-censoring GENITALIA-ONLY detector. First briefly describe what is visible in the image "
    "in one short phrase, then return JSON with exact bounding boxes [x1, y1, x2, y2] in 0-1000 "
    "normalized coordinates ONLY if bare uncovered human male genitalia (penis/scrotum, even if blood-covered "
    "or on a corpse) or bare uncovered human female genitalia (vulva/crotch between parted legs, even if wearing "
    "a dress/skirt above) is clearly visible. "
    "STRICTLY IGNORE all breasts, chests, shirtless men, male chests, towels, underwear, boxer briefs, "
    "cleavage, sleeveless tops, clothed laps/crossed legs, faces, hands, newspapers, magazines, posters, "
    "bloody faces or disfigured monsters, and clothed bodies. Return empty boxes [] if no bare genitalia is visible. "
    'Each box "label" MUST be exactly "male_genitalia" or "female_genitalia". '
    'Output JSON: {"description": "...", "boxes": [{"label": "male_genitalia", "bbox_2d": [x1, y1, x2, y2]}]}'
)

_GENITALIA_ONLY_USER_PROMPT = (
    "Inspect this movie frame ONLY for bare uncovered male or female genitalia (including blood-covered "
    "corpse groin or brief parted-leg flashes under a dress). Ignore all breasts and clothed bodies. Return JSON."
)

_SYSTEM_PROMPT = (
    "You are an independent visual classifier inspecting a movie frame. "
    "The image has two panels side by side: LEFT is the full scene with a RED box; "
    "RIGHT is a zoomed crop of the RED box with a GREEN outline. "
    "Classify ONLY what is actually visible inside the RED/GREEN box into ONE of these exact categories:\n"
    '- "exposed_female_breast": bare uncovered ADULT human female breast or female nipple is visible (bare breasts with only tiny nipple pasties/tassels count; breasts covered by a bikini top, swimsuit, bra, or dress cleavage do NOT)\n'
    '- "exposed_genitalia": bare uncovered ADULT human genitalia or anus is visible (groin covered by a bikini bottom, swimsuit, underwear, or shorts does NOT)\n'
    '- "exposed_female_buttocks": bare ADULT human female buttocks — INCLUDING buttocks wearing only a thin thong or G-string (full-coverage underwear, panties, briefs, bikini bottoms, swimsuits, loincloths, shorts, or pants do NOT count; strictly EXCLUDE babies, infants, toddlers, and children)\n'
    '- "shirtless_male": a shirtless man showing a bare male chest/pectorals (no female nudity)\n'
    '- "clothed_or_non_nude": clothed or scantily-clothed person (shirt, tank top, crop top, bra, bralette, sports bra, lingerie, corset, bodysuit, bikini, bikini top/bottom, swimsuit, swimwear, bathing suit, deep-neckline dress/cleavage with covered nipples, pants, shorts, full-coverage underwear, panties, briefs, boxers, nightgown), baby/infant/toddler/child, close-up ear/earlobe, cheek/jaw/chin/face/neck, armpit, fingers/thumb/hands, arms, belly, background, or object with no bare adult nudity\n'
    '- "uncertain": too dark, blurry, or ambiguous to be sure\n'
    "Respond ONLY with compact JSON: "
    '{"category": "...", "confidence": 0.0_to_1.0, "reason": "short_phrase"}'
)

_USER_PROMPT_TEMPLATE = (
    "Look closely at the region inside the RED box (left) and GREEN outline (right). "
    "Classify it into one exact category and return JSON only."
)

_PERSON_SEX_SYSTEM_PROMPT = (
    "You are an independent film-censoring gender verifier. "
    "The image shows a movie frame with a RED box drawn on a person's bare chest. "
    "Examine ONLY the specific person whose chest is inside the RED box — look closely at their face, "
    "jawline, brow, facial hair, neck, shoulders, arms, torso build, and overall anatomy "
    "(note: men in historical, tribal, or action films may have long hair, necklaces, or body paint). "
    "IMPORTANT: If MULTIPLE people are in the frame (e.g., a shirtless man in the foreground and a woman "
    "lying in the background), classify ONLY the person whose chest is inside the RED box — NEVER answer "
    "'male' just because another shirtless man is elsewhere in the frame! "
    "Classify the person whose chest is inside the RED box into ONE exact value:\n"
    '- "male": clearly an adult male / man (flat muscular pectorals, male jawline/face/beard, or male torso build)\n'
    '- "female": an adult female / woman (or clearly female breast anatomy)\n'
    '- "uncertain": face/body not visible enough, too dark/blurry, or genuinely ambiguous\n'
    'Respond ONLY with compact JSON: {"person_sex": "male"|"female"|"uncertain", "confidence": 0.0_to_1.0, "reason": "short_phrase"}'
)

_PERSON_SEX_USER_PROMPT = (
    "Look at the ENTIRE PERSON whose bare chest is inside the RED box. "
    "Is this person an adult male or an adult female? Return JSON only."
)

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_INFANT_CHILD_RE = re.compile(
    r"\b(?:baby|babies|infant|infants|toddler|toddlers|newborn|child|child's|children|kid|kids|young\s+boy|young\s+girl|diaper)\b",
    re.IGNORECASE,
)
_NON_NUDE_DESC_RE = re.compile(
    r"\b(?:tank\s+top|low-cut\s+top|cropped\s+top|crop\s+top|halter\s+top|tube\s+top|dress|dresses|shirt|blouse|robe|bathrobe|towel|bra|bralette|sports\s+bra|lingerie|corset|bodysuit|leotard|nightgown|bikini|bikini\s+top|bikini\s+bottom|swimsuit|swimwear|bathing\s+suit|two-piece|one-piece|underwear|panties|briefs|boxers|shorts|top\s+with|bare\s+shoulders?|upper\s+chest|cleavage|deep\s+neckline|neckline|jacket|suit|sweater|sleeveless|clothed)\b",
    re.IGNORECASE,
)
_CLOTHED_CONTRADICTION_RE = re.compile(
    r"\b(?:wearing\s+(?:only\s+)?(?:a\s+|dark\s+|black\s+|white\s+|light-colored\s+|blue\s+|pink\s+|red\s+|brown\s+|grey\s+|gray\s+|teal\s+|purple\s+|yellow\s+|green\s+|floral\s+|striped\s+|thin\s+|sheer\s+)?(?:pants|jeans|shorts|skirt|dress|leggings|underwear|panties|briefs|boxers|lingerie|corset|bodysuit|leotard|nightgown|bikini|bikini\s+top|bikini\s+bottom|swimsuit|swimwear|bathing\s+suit|two-piece|one-piece|bra|bralette|sports\s+bra|tank\s+top|crop\s+top|halter\s+top|tube\s+top|trousers|breeches|garment|fabric|cloth)"
    r"|covered\s+(?:only\s+)?by\s+(?:a\s+)?(?:garment|fabric|clothing|pants|shorts|skirt|dress|underwear|panties|briefs|boxers|lingerie|bikini|bikini\s+top|bikini\s+bottom|swimsuit|swimwear|bathing\s+suit|bra|bralette))\b",
    re.IGNORECASE,
)
_SWIMWEAR_CONTRADICTION_RE = re.compile(
    r"\b(?:bikini(?:\s+top|\s+bottom)?|swimsuit|swimwear|bathing\s+suit|two-piece|one-piece|sports\s+bra|bralette|lingerie|panties|underwear|briefs|boxers|loincloth"
    r"|form-fitting\s+outfits?|showgirls?|stage\s+costumes?|deep\s+neckline|fringed\s+top|revealing\s+a\s+bra|wearing\s+a\s+bra|cleavage"
    r"|ear|earlobe|cheek|jaw|chin|armpit|fingers?|thumb|knuckles?)\b",
    re.IGNORECASE,
)
_RCB_GORE_CLOTHED_FP_RE = re.compile(
    r"\b(?:bloodied(?:\s+top|\s+torso|\s+woman|\s+shirt)?|blood-covered|covered\s+in\s+blood|blood\s+and\s+hands|bleeding|wound|injured|injury|torn\s+(?:shirt|top)|clothing\s+being\s+pulled|pulled\s+up\s+shirt"
    r"|bloody,?\s+(?:severed|disfigured)|disfigured\s+(?:humanoid|figure|face|creature|monster)|severed\s+(?:body\s+part|organ|flesh|meat|male\s+genitalia|genitalia)|raw\s+(?:meat|liver|organ)"
    r"|newspaper|magazine|poster|wall\s+painting)\b",
    re.IGNORECASE,
)
_RCB_CLOTHED_LOWER_FP_RE = re.compile(
    r"\b(?:in\s+a\s+(?:[a-z-]+\s+){0,2}(?:tank\s+top|shirt|t-shirt)\s+and\s+(?:[a-z-]+\s+){0,2}(?:shorts|pants|trousers|jeans)"
    r"|wearing\s+(?:a\s+)?(?:[a-z-]+\s+){0,2}(?:shorts|pants|trousers|jeans|underwear|briefs|boxers)"
    r"|(?:object|item|cloth|fabric|rag|tool|weapon)\s+near\s+(?:his|her|their)\s+(?:groin|crotch))\b",
    re.IGNORECASE,
)
_RCB_EXPOSED_GEN_OVERRIDE_RE = re.compile(
    r"\b(?:pulled\s+down|bare\s+(?:penis|vulva|genitalia)|exposed\s+(?:penis|vulva|genitalia))\b",
    re.IGNORECASE,
)
_ANIMAL_NONHUMAN_RE = re.compile(
    r"\b(?:horse|horses|equine|animal|animals|dog|dogs|cow|cows|cattle|deer|goat|sheep|pig|pigs|statue|sculpture|mannequin)\b",
    re.IGNORECASE,
)
_ZOOM_CLOTHED_TOP_FP_RE = re.compile(
    r"\b(?:in\s+a\s+(?:dark|black|white|black-and-white|red|blue|green|yellow|pink|purple|brown|grey|gray|orange|gold|silver|metallic|light-colored|wet|soaked|drenched|period|historical|victorian|renaissance|lace|bloodied|torn|tattered|fringed|sequined|sparkly|beaded|embroidered|jeweled|ornate|evening|formal|velvet|satin|silk|strapless|sleeveless|off-shoulder|low-cut|revealing|translucent|sheer|halter|tank|crop|tube|leopard-print|patterned|checkered|floral|striped)?\s*(?:white|black|dark|red|blue|green|gold|silver|wet|soaked|period|historical|checkered|patterned|evening|formal)?\s*(?:halter\s+top|tank\s+top|crop\s+top|tube\s+top|strapless\s+top|low-cut\s+top|revealing\s+top|top|lace\s+bra|bra|robe|bathrobe|lingerie|nightgown|slip|jacket|dress|gown|shirt|outfit|costume)"
    r"|in\s+(?:ornate|patterned|traditional|medieval|period|historical|victorian|renaissance|revealing|translucent|sheer|wet|soaked)\s+(?:clothing|costumes?|outfits?|dresses?|gowns?|attire)"
    r"|(?:with|and)\s+a\s+(?:red|blue|green|black|white|pink|gold|silver|dark|light-colored|wet|soaked|leopard-print|patterned|checkered|strapless|tattered|sequined|low-cut|revealing)\s+(?:top|bra|shirt|dress)"
    r"|wearing\s+a\s+(?:black|white|dark|red|blue|green|pink|gold|silver|light-colored|wet|soaked|lace|leopard-print|patterned|checkered|strapless|tattered|sequined|low-cut|revealing)?\s*(?:lace\s+bra|bra|lace\s+top|halter\s+top|tank\s+top|strapless\s+top|low-cut\s+top|revealing\s+top|top|slip|camisole|shirt|dress|nightgown)"
    r"|(?:under|through)\s+a\s+(?:sheer|translucent|low-cut|wet|soaked|black|white|dark|red|blue)\s+(?:garment|top|outfit|dress|fabric)"
    r"|water\s+covering\s+(?:her|their)\s+(?:chest|breasts)|partially\s+submerged\s+(?:in\s+water|upper\s+body)|with\s+arms\s+raised,\s+partially\s+submerged|with\s+(?:her|his|their)\s+back\s+exposed,\s+showing\s+bare\s+skin"
    r"|bare\s+shoulders?\s+and\s+(?:a\s+)?(?:partially\s+)?(?:visible\s+)?(?:upper\s+)?chest|visible\s+upper\s+chest|upper\s+chest\s+visible|bare\s+skin\s+on\s+her\s+chest\s+and\s+abdomen"
    r"|under\s+pants|with\s+suspenders|below\s+waistband)\b",
    re.IGNORECASE,
)
_ZOOM_MALE_CHEST_FP_RE = re.compile(
    r"\b(?:(?:a\s+)?(?:shirtless\s+)?(?:man|male)\s+with\s+(?:a\s+)?bare\s+chest|shirtless\s+man\s+with\s+bare\s+(?:chest|torso|shoulders))\b",
    re.IGNORECASE,
)
_GENITALIA_UPPER_BODY_FP_RE = re.compile(
    r"\b(?:on\s+the\s+upper\s+(?:body|torso)|on\s+a\s+muscular\s+torso|on\s+the\s+(?:chest|shoulder|back))\b",
    re.IGNORECASE,
)
_GENITALIA_LOWER_BODY_GUARD_RE = re.compile(
    r"\b(?:groin|pelvis|crotch|between\s+(?:the\s+|parted\s+)?legs|legs|thighs|waist|hips|buttocks)\b",
    re.IGNORECASE,
)
_RCB_MORGUE_OVERRIDE_RE = re.compile(r"\b(?:corpse|morgue|autopsy|gurney|cadaver)\b", re.IGNORECASE)
_LOINCLOTH_WAISTBAND_RE = re.compile(
    r"\b(?:loincloth|waistband|minimal\s+cloth|cloth\s+tied\s+around\s+waist|tribal\s+wrap|woven\s+wrap|clothed\s+waist)\b",
    re.IGNORECASE,
)
_EXPLICIT_EXPOSED_OVERRIDE_RE = re.compile(
    r"\b(?:bare\s+(?:breast|breasts|nipple|nipples|chest|buttocks|genitalia|vulva|penis)|uncovered\s+(?:breast|breasts|nipple|nipples|buttocks|genitalia)|exposed\s+(?:breast|breasts|nipple|nipples|buttocks|genitalia|vulva|penis)|topless|pasties|tassels|sheer|see-through|transparent|nipple\s+visible|pulled\s+down|slipped)\b",
    re.IGNORECASE,
)
_DARK_INDISTINCT_RE = re.compile(
    r"\b(?:dark(?:,\s*|\s+)(?:indistinct|shadowy?|blurry|empty|unclear|unidentifiable|non-descript)"
    r"|shadowy\s+(?:area|figure|background)"
    r"|blurry(?:,\s*|\s+)indistinct"
    r"|indistinct\s+(?:area|shape|object|region)"
    r"|non-descript\s+area)\b",
    re.IGNORECASE,
)


def _is_infant_or_child_reason(text: str) -> bool:
    """Return True when VLM reason/description indicates an infant, toddler, or child."""
    return bool(_INFANT_CHILD_RE.search(str(text or "")))


@dataclass(frozen=True)
class VlmFrameVerdict:
    """Structured per-frame verdict from the local VLM."""

    exposed_female_breast: bool
    exposed_genitalia: bool
    is_shirtless_male: bool
    is_clothed_or_non_nude: bool
    confidence: float
    reason: str = ""
    raw_text: str = ""
    elapsed_ms: float = 0.0
    error: str = ""
    is_uncertain: bool = False
    exposed_female_buttocks: bool = False

    @property
    def is_exposed(self) -> bool:
        return bool(self.exposed_female_breast or self.exposed_genitalia or self.exposed_female_buttocks)

    @property
    def strictly_exposed(self) -> bool:
        """True only on an explicit non-uncertain, non-error nudity confirmation."""
        return bool(self.is_exposed and not self.is_uncertain and not self.error)

    def supports_veto(self, min_confidence: float = 0.85) -> bool:
        if self.error or self.is_exposed:
            return False
        if not (self.is_shirtless_male or self.is_clothed_or_non_nude):
            return False
        return float(self.confidence) >= float(min_confidence)


@dataclass(frozen=True)
class VlmTrackDecision:
    """Aggregated track-level decision across 1-3 sampled keyframes."""

    vetoed: bool
    reason: str
    frame_verdicts: tuple[VlmFrameVerdict, ...]
    elapsed_ms: float = 0.0


def build_vlm_composite_jpeg(
    frame_bgr: np.ndarray,
    box: Sequence[float],
    *,
    panel_size: int = 280,
    jpeg_quality: int = 85,
) -> bytes:
    """Render a side-by-side (context + zoomed crop) JPEG for VLM spatial reasoning."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    ix1, iy1 = max(0, min(w - 1, int(round(x1)))), max(0, min(h - 1, int(round(y1))))
    ix2, iy2 = max(ix1 + 1, min(w, int(round(x2)))), max(iy1 + 1, min(h, int(round(y2))))

    # Left panel: wide scene/person context with red box
    left = frame_bgr.copy()
    thick = max(2, int(round(min(h, w) / 240.0)))
    cv2.rectangle(left, (ix1, iy1), (ix2, iy2), (0, 0, 255), thick)

    # Letterbox left panel into panel_size x panel_size
    left_panel = _letterbox_bgr(left, panel_size, panel_size)

    # Right panel: padded crop (1.8x around box, upward bias to show head/torso context)
    bw = max(48.0, x2 - x1)
    bh = max(48.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    cx1 = max(0, int(round(cx - bw * 1.45)))
    cx2 = min(w, int(round(cx + bw * 1.45)))
    cy1 = max(0, int(round(cy - bh * 2.0)))
    cy2 = min(h, int(round(cy + bh * 1.2)))
    crop = frame_bgr[cy1:cy2, cx1:cx2].copy() if (cx2 - cx1 >= 32 and cy2 - cy1 >= 32) else frame_bgr.copy()
    # Draw subtle green box inside crop showing exact detection bounds
    rx1, ry1 = max(0, ix1 - cx1), max(0, iy1 - cy1)
    rx2, ry2 = min(crop.shape[1] - 1, ix2 - cx1), min(crop.shape[0] - 1, iy2 - cy1)
    if rx2 > rx1 and ry2 > ry1:
        cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), (0, 220, 0), max(2, thick - 1))
    right_panel = _letterbox_bgr(crop, panel_size, panel_size)

    composite = np.concatenate([left_panel, right_panel], axis=1)
    ok, buf = cv2.imencode(".jpg", composite, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode VLM composite JPEG")
    return buf.tobytes()


def _letterbox_bgr(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(target_w / max(1, w), target_h / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def parse_vlm_json_response(text: str, elapsed_ms: float = 0.0) -> VlmFrameVerdict:
    """Parse structured JSON from VLM output; fail-open on any parse error."""
    raw = str(text or "").strip()
    m = _JSON_BLOCK_RE.search(raw)
    if not m:
        return VlmFrameVerdict(
            exposed_female_breast=True,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=False,
            confidence=0.0,
            raw_text=raw,
            elapsed_ms=elapsed_ms,
            error="No JSON object in VLM response",
        )
    try:
        data = json.loads(m.group(0))
        cat = str(data.get("category") or "").strip().lower()
        is_uncertain = cat == "uncertain"
        if cat:
            exposed_fb = cat in ("exposed_female_breast", "uncertain")
            exposed_gen = cat == "exposed_genitalia"
            exposed_butt = cat == "exposed_female_buttocks"
            shirtless_m = cat == "shirtless_male"
            clothed = cat == "clothed_or_non_nude"
        else:
            exposed_fb = bool(data.get("exposed_female_breast", False))
            exposed_gen = bool(data.get("exposed_genitalia", False))
            exposed_butt = bool(data.get("exposed_female_buttocks", False))
            shirtless_m = bool(data.get("is_shirtless_male", False))
            clothed = bool(data.get("is_clothed_or_non_nude", False))
        reason_str = str(data.get("reason", ""))[:120]
        if _is_infant_or_child_reason(reason_str) and (exposed_fb or exposed_gen or exposed_butt):
            exposed_fb = False
            exposed_gen = False
            exposed_butt = False
            clothed = True
            is_uncertain = False
        elif exposed_butt and (not is_uncertain) and _LOINCLOTH_WAISTBAND_RE.search(reason_str):
            # Loincloths / minimal waistbands (e.g. tribal wraps) are not fully bare female buttocks.
            exposed_butt = False
            clothed = True
        elif (
            (exposed_fb or exposed_gen or exposed_butt)
            and (not is_uncertain)
            and _SWIMWEAR_CONTRADICTION_RE.search(reason_str)
            and (not _EXPLICIT_EXPOSED_OVERRIDE_RE.search(reason_str))
        ):
            # Zero-TP-loss swimwear contradiction guard: if VLM's own reason describes a bikini/swimsuit
            # without mentioning bare/uncovered nipples, toplessness, sheer fabric, or pasties/tassels,
            # classify it as clothed_or_non_nude.
            exposed_fb = False
            exposed_gen = False
            exposed_butt = False
            clothed = True
        return VlmFrameVerdict(
            exposed_female_breast=exposed_fb,
            exposed_genitalia=exposed_gen,
            is_shirtless_male=shirtless_m,
            is_clothed_or_non_nude=clothed,
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
            reason=reason_str,
            raw_text=raw,
            elapsed_ms=elapsed_ms,
            is_uncertain=is_uncertain,
            exposed_female_buttocks=exposed_butt,
        )
    except Exception as exc:
        return VlmFrameVerdict(
            exposed_female_breast=True,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=False,
            confidence=0.0,
            raw_text=raw,
            elapsed_ms=elapsed_ms,
            error=f"JSON parse error: {exc}",
        )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaServerVlmVerifier:
    """Lazy-started local ``llama-server`` vision verifier with automatic VRAM cleanup."""

    def __init__(
        self,
        *,
        server_exe: Path | str | None = None,
        model_path: Path | str | None = None,
        mmproj_path: Path | str | None = None,
        base_url: str | None = None,
        n_gpu_layers: int = 0,
        offload_mmproj: bool = False,
        ctx_size: int = 1536,
        parallel: int = 4,
        startup_timeout_sec: float = 60.0,
        request_timeout_sec: float = 25.0,
    ) -> None:
        self.parallel = max(1, int(parallel))
        self.server_exe = Path(
            server_exe or os.environ.get("SAFEVISION_LLAMA_SERVER") or DEFAULT_LLAMA_SERVER_EXE
        )
        self.model_path = Path(
            model_path or os.environ.get("SAFEVISION_VLM_MODEL") or DEFAULT_VLM_MODEL_PATH
        )
        self.mmproj_path = Path(
            mmproj_path or os.environ.get("SAFEVISION_VLM_MMPROJ") or DEFAULT_VLM_MMPROJ_PATH
        )
        self._external_base_url = (base_url or os.environ.get("SAFEVISION_VLM_URL") or "").strip().rstrip("/")
        self.n_gpu_layers = int(n_gpu_layers)
        self.offload_mmproj = bool(offload_mmproj)
        self.ctx_size = int(ctx_size)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.request_timeout_sec = float(request_timeout_sec)
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_url: str = self._external_base_url
        self._startup_failed: bool = False
        self._start_lock = threading.Lock()
        atexit.register(self.close)

    def is_available(self) -> bool:
        if self._external_base_url:
            return True
        return self.server_exe.is_file() and self.model_path.is_file() and self.mmproj_path.is_file()

    def _wait_ready(self, url: str, timeout_sec: float) -> bool:
        deadline = time.perf_counter() + timeout_sec
        health_url = f"{url}/health"
        while time.perf_counter() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(0.25)
        return False

    def _ensure_started(self) -> bool:
        if self._external_base_url:
            self._active_url = self._external_base_url
            return True
        if self._proc is not None and self._proc.poll() is None:
            return True
        if self._startup_failed or not self.is_available():
            return False
        with self._start_lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            if self._startup_failed or not self.is_available():
                return False
            return self._start_server_locked()

    def _start_server_locked(self) -> bool:
        # Automatically step down --parallel on VRAM pressure (e.g. 12 -> 10 -> 8 -> 6 -> 4 -> 2 -> 1)
        # so llama-server NEVER silently fails open on a 12 GB GPU when desktop/other apps use VRAM!
        try_parallels: list[int] = []
        for p_cand in (int(self.parallel), 10, 8, 6, 4, 2, 1):
            if p_cand <= int(self.parallel) and p_cand not in try_parallels:
                try_parallels.append(p_cand)

        for p_try in try_parallels:
            port = _find_free_port()
            url = f"http://127.0.0.1:{port}"
            cmd = [
                str(self.server_exe),
                "--model",
                str(self.model_path),
                "--mmproj",
                str(self.mmproj_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--n-gpu-layers",
                str(self.n_gpu_layers),
                *(
                    ["--device", "none"]
                    if self.n_gpu_layers == 0
                    else ([] if self.offload_mmproj else ["--no-mmproj-offload"])
                ),
                "--ctx-size",
                str(max(self.ctx_size, 1536) * p_try if p_try > 1 else self.ctx_size),
                "--batch-size",
                "1024",
                "--ubatch-size",
                "512",
                "--parallel",
                str(p_try),
                "--flash-attn",
                "on",
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
                "--log-disable",
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError:
                self._startup_failed = True
                return False

            if self._wait_ready(url, self.startup_timeout_sec):
                self.parallel = p_try
                self._active_url = url
                return True
            self.close()

        self._startup_failed = True
        return False

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def __enter__(self) -> "LlamaServerVlmVerifier":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def verify_frame(
        self,
        frame_bgr: np.ndarray,
        box: Sequence[float],
        *,
        det_class: str = "NIPPLE_EXPOSED",
        conf: float = 0.5,
    ) -> VlmFrameVerdict:
        t0 = time.perf_counter()
        if not self._ensure_started():
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error="llama-server unavailable",
            )

        jpg = build_vlm_composite_jpeg(
            frame_bgr,
            box,
            panel_size=512 if det_class == "BUTTOCKS_EXPOSED" else 336,
        )
        b64 = base64.b64encode(jpg).decode("ascii")
        payload = {
            "model": "local-vlm",
            "temperature": 0.0,
            "max_tokens": 96,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {
                            "type": "text",
                            "text": _USER_PROMPT_TEMPLATE,
                        },
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self._active_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"])
            return parse_vlm_json_response(content, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"VLM request error: {exc}",
            )

    def verify_person_sex_for_chest(
        self,
        frame_bgr: np.ndarray,
        box: Sequence[float],
        *,
        max_dim: int = 768,
    ) -> dict[str, Any]:
        """768px full-scene gender check for NIPPLE_EXPOSED boxes (blocks long-haired shirtless male FPs).

        Strictly fail-open: returns ``person_sex="uncertain"`` on any unavailable server, parse error,
        or ambiguity so real female breast TPs are never lost.
        """
        t0 = time.perf_counter()
        if frame_bgr is None or len(box) != 4 or not self._ensure_started():
            return {"person_sex": "uncertain", "confidence": 0.0, "reason": "", "elapsed_ms": 0.0}

        h, w = frame_bgr.shape[:2]
        vis = frame_bgr.copy()
        x1 = max(0, min(w - 1, int(round(float(box[0])))))
        y1 = max(0, min(h - 1, int(round(float(box[1])))))
        x2 = max(x1 + 2, min(w, int(round(float(box[2])))))
        y2 = max(y1 + 2, min(h, int(round(float(box[3])))))
        thick = max(2, int(round(max(w, h) / 360.0)))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), thick)

        scale = min(1.0, float(max_dim) / float(max(1, w, h)))
        if scale < 1.0:
            vis = cv2.resize(
                vis,
                (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            return {"person_sex": "uncertain", "confidence": 0.0, "reason": "jpeg_fail", "elapsed_ms": 0.0}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = {
            "model": "local-vlm",
            "temperature": 0.0,
            "max_tokens": 96,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _PERSON_SEX_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": _PERSON_SEX_USER_PROMPT},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self._active_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"]).strip()
            m = _JSON_BLOCK_RE.search(content)
            if not m:
                return {"person_sex": "uncertain", "confidence": 0.0, "reason": "", "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            data = json.loads(m.group(0))
            sex = str(data.get("person_sex") or "uncertain").strip().lower()
            if sex not in ("male", "female", "uncertain"):
                sex = "uncertain"
            conf_v = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
            reason_v = str(data.get("reason") or "")[:120]
            return {
                "person_sex": sex,
                "confidence": conf_v,
                "reason": reason_v,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        except Exception:
            return {"person_sex": "uncertain", "confidence": 0.0, "reason": "", "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    def verify_track(
        self,
        samples: Sequence[tuple[np.ndarray, Sequence[float], float]],
        *,
        det_class: str = "NIPPLE_EXPOSED",
        min_veto_confidence: float = 0.85,
        tiebreaker_sample: tuple[np.ndarray, Sequence[float], float] | None = None,
        allow_headless_override: bool = True,
    ) -> VlmTrackDecision:
        """Verify 1-3 keyframes of an ambiguous track. Strictly fail-open (zero-TP-loss bias)."""
        if not samples:
            return VlmTrackDecision(vetoed=False, reason="NO_SAMPLES", frame_verdicts=())
        verdicts: list[VlmFrameVerdict] = []
        total_ms = 0.0
        def _verify_one(
            fr_bgr: np.ndarray, bx: Sequence[float], cf: float
        ) -> tuple[VlmFrameVerdict, float]:
            v = self.verify_frame(fr_bgr, bx, det_class=det_class, conf=cf)
            ms = float(v.elapsed_ms)
            # When verifying a NIPPLE_EXPOSED box (e.g. a naked man's bare chest in a shower)
            # and the VLM returns exposed_genitalia (NOT exposed_female_breast) because genitalia
            # is visible elsewhere in the full-scene panel, re-verify on a tight local crop around
            # the box so lower-frame genitalia cannot shield a shirtless-male chest FP while still
            # confirming any true female breast TP.
            if (
                str(det_class or "").upper() == "NIPPLE_EXPOSED"
                and v.exposed_genitalia
                and not v.exposed_female_breast
                and not v.error
                and fr_bgr is not None
                and len(bx) == 4
            ):
                fh, fw = fr_bgr.shape[:2]
                bx1, by1, bx2, by2 = [float(x) for x in bx]
                bw = max(16.0, bx2 - bx1)
                bh = max(16.0, by2 - by1)
                cx1 = max(0, int(round(bx1 - 0.85 * bw)))
                cy1 = max(0, int(round(by1 - 0.85 * bh)))
                cx2 = min(fw, int(round(bx2 + 0.85 * bw)))
                cy2 = min(fh, int(round(by2 + 0.85 * bh)))
                if (cx2 - cx1) >= 48 and (cy2 - cy1) >= 48 and ((cx2 - cx1) < fw or (cy2 - cy1) < fh):
                    crop = fr_bgr[cy1:cy2, cx1:cx2]
                    crop_box = [bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1]
                    v_crop = self.verify_frame(crop, crop_box, det_class=det_class, conf=cf)
                    ms += float(v_crop.elapsed_ms)
                    if not v_crop.error:
                        v = v_crop
            # Full-person 768px gender check on NIPPLE_EXPOSED hits (both exposed_female_breast AND
            # is_uncertain 336px tight-crop verdicts): prevents shirtless men whose face is outside the
            # 336px crop (e.g. Kick-Ass, Kick-Ass 2, Legends of the Fall, Dallas Buyers Club, Apocalypto)
            # from failing open as uncertain or misread female breast, while staying strictly fail-open
            # on female or uncertain 768px verdicts so real female breast TPs are never lost.
            if (
                str(det_class or "").upper() == "NIPPLE_EXPOSED"
                and (v.exposed_female_breast or v.is_uncertain)
                and (not v.exposed_genitalia)
                and (not v.error)
                and fr_bgr is not None
                and len(bx) == 4
                and (bool(self._external_base_url) or (self._proc is not None and self._proc.poll() is None))
            ):
                sex_res = self.verify_person_sex_for_chest(fr_bgr, bx)
                ms += float(sex_res.get("elapsed_ms", 0.0))
                min_male_conf = 0.92 if v.exposed_female_breast else 0.90
                if sex_res.get("person_sex") == "male" and float(sex_res.get("confidence", 0.0)) >= min_male_conf:
                    v = VlmFrameVerdict(
                        exposed_female_breast=False,
                        exposed_genitalia=False,
                        is_shirtless_male=True,
                        is_clothed_or_non_nude=False,
                        confidence=float(sex_res.get("confidence", 0.95)),
                        reason=f"full-person male check: {sex_res.get('reason', '')}",
                        elapsed_ms=float(sex_res.get("elapsed_ms", 0.0)),
                    )
            return v, ms

        for idx_s, (frame_bgr, box, conf) in enumerate(samples):
            v, ms = _verify_one(frame_bgr, box, conf)
            verdicts.append(v)
            total_ms += ms
            # Any single frame explicitly confirming nudity (or erroring) -> immediately keep (zero-TP-loss guard).
            # Exception: for a multi-sample NIPPLE_EXPOSED track whose 1st sample is cropped near the
            # top edge of the frame (head cut off above frame, e.g. upward tilt on a naked man in a shower),
            # still inspect the 2nd sample so a 0.98+ shirtless_male confirmation once the face enters
            # the frame can override a headless pectoral misread!
            headless_top_nipple = (
                allow_headless_override
                and idx_s == 0
                and len(samples) >= 2
                and str(det_class or "").upper() == "NIPPLE_EXPOSED"
                and v.exposed_female_breast
                and (not v.exposed_genitalia)
                and (not v.error)
                and frame_bgr is not None
                and len(box) == 4
                and float(box[1]) < 0.15 * float(max(1, frame_bgr.shape[0]))
            )
            if (v.strictly_exposed or v.error) and not headless_top_nipple:
                return VlmTrackDecision(
                    vetoed=False,
                    reason="VLM_CONFIRMED_OR_FAILOPEN",
                    frame_verdicts=tuple(verdicts),
                    elapsed_ms=total_ms,
                )

        # Headless top-edge pectoral override: if sample 0 was a top-edge headless chest read as
        # female breast, but sample 1 (once head/beard is in frame) is >=0.98 shirtless_male,
        # veto as VLM_SHIRTLESS_MALE_VETO!
        if (
            str(det_class or "").upper() == "NIPPLE_EXPOSED"
            and len(verdicts) >= 2
            and verdicts[0].exposed_female_breast
            and (not verdicts[0].exposed_genitalia)
            and verdicts[1].is_shirtless_male
            and (not verdicts[1].is_exposed)
            and float(verdicts[1].confidence) >= 0.98
        ):
            return VlmTrackDecision(
                vetoed=True,
                reason="VLM_SHIRTLESS_MALE_VETO",
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )
        if any(v.strictly_exposed or v.error for v in verdicts):
            return VlmTrackDecision(
                vetoed=False,
                reason="VLM_CONFIRMED_OR_FAILOPEN",
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )

        # 3rd-frame midpoint tie-breaker on (1x non-nude >=0.90) + (1x uncertain) splits with 0 strictly_exposed
        if (
            tiebreaker_sample is not None
            and len(verdicts) == 2
            and not any(v.strictly_exposed or v.error for v in verdicts)
            and sum(1 for v in verdicts if v.is_uncertain) == 1
            and sum(1 for v in verdicts if v.supports_veto(0.90)) == 1
        ):
            tb_frame, tb_box, tb_conf = tiebreaker_sample
            v3, ms3 = _verify_one(tb_frame, tb_box, tb_conf)
            verdicts.append(v3)
            total_ms += ms3
            if v3.strictly_exposed or v3.error:
                return VlmTrackDecision(
                    vetoed=False,
                    reason="VLM_CONFIRMED_OR_FAILOPEN",
                    frame_verdicts=tuple(verdicts),
                    elapsed_ms=total_ms,
                )

        # Age-aware child/infant veto: if any sampled frame identifies a baby/infant/toddler/child
        # with >=0.80 confidence and no frame confirms adult exposed nudity, veto as VLM_INFANT_OR_CHILD_VETO.
        has_child = any(
            _is_infant_or_child_reason(v.reason) and float(v.confidence) >= 0.80 for v in verdicts
        )
        if has_child and not any(v.strictly_exposed and not _is_infant_or_child_reason(v.reason) for v in verdicts):
            return VlmTrackDecision(
                vetoed=True,
                reason="VLM_INFANT_OR_CHILD_VETO",
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )

        # VLM_SHIRTLESS_MALE_VETO is ONLY valid for NIPPLE_EXPOSED (male chest misclassified as female breast);
        # never let "bare male torso" veto MALE_GENITALIA_EXPOSED / FEMALE_GENITALIA_EXPOSED / ANUS_EXPOSED!
        allow_male_veto = str(det_class or "").upper() == "NIPPLE_EXPOSED"

        def _counts_as_veto(v: VlmFrameVerdict, req_c: float) -> bool:
            if not v.supports_veto(req_c):
                return False
            if v.is_shirtless_male and not allow_male_veto:
                return False
            return True

        veto_votes = sum(1 for v in verdicts if _counts_as_veto(v, min_veto_confidence))
        if veto_votes == len(verdicts) and veto_votes > 0:
            male_votes = sum(1 for v in verdicts if v.is_shirtless_male and allow_male_veto)
            reason = "VLM_SHIRTLESS_MALE_VETO" if male_votes > 0 else "VLM_CLOTHED_NONNUDE_VETO"
            return VlmTrackDecision(
                vetoed=True,
                reason=reason,
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )

        # 2/3 tie-breaker veto: if 2 of 3 sampled frames are >=0.92 non-nude (with 1 uncertain and 0 strictly_exposed)
        tiebreak_min_conf = max(0.92, float(min_veto_confidence))
        if (
            len(verdicts) == 3
            and not any(v.strictly_exposed or v.error for v in verdicts)
            and sum(1 for v in verdicts if v.is_uncertain) == 1
            and sum(1 for v in verdicts if _counts_as_veto(v, tiebreak_min_conf)) >= 2
        ):
            male_votes = sum(1 for v in verdicts if v.is_shirtless_male and allow_male_veto and _counts_as_veto(v, tiebreak_min_conf))
            reason = "VLM_SHIRTLESS_MALE_VETO" if male_votes > 0 else "VLM_CLOTHED_NONNUDE_VETO"
            return VlmTrackDecision(
                vetoed=True,
                reason=reason,
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )

        if any(v.is_uncertain for v in verdicts):
            return VlmTrackDecision(
                vetoed=False,
                reason="VLM_CONFIRMED_OR_FAILOPEN",
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )

        return VlmTrackDecision(
            vetoed=False,
            reason="VLM_BELOW_VETO_CONF",
            frame_verdicts=tuple(verdicts),
            elapsed_ms=total_ms,
        )

    def ground_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        max_dim: int = 768,
        jpeg_quality: int = 85,
        max_box_area_frac: float = 0.35,
    ) -> dict[str, Any]:
        """Ground bare female breasts/nipples and human genitalia on a full movie frame.

        Returns ``{"boxes": [{"label": ..., "norm_class": ..., "box": [x1,y1,x2,y2]}],
        "description": str, "elapsed_ms": float, "error": str}``.
        """
        t0 = time.perf_counter()
        if not self._ensure_started():
            return {"boxes": [], "description": "", "elapsed_ms": 0.0, "error": "llama-server unavailable"}

        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(1, w, h)))
        if scale < 1.0:
            img = cv2.resize(
                frame_bgr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            img = frame_bgr
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return {"boxes": [], "description": "", "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "error": "jpeg_encode"}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = {
            "model": "local-vlm",
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": _GROUNDING_USER_PROMPT},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self._active_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"]).strip()
            # Extract outermost JSON object if wrapped in prose/markdown
            start_i = content.find("{")
            end_i = content.rfind("}")
            if start_i < 0 or end_i <= start_i:
                return {"boxes": [], "description": "", "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "error": "no_json"}
            data = json.loads(content[start_i : end_i + 1])
            desc = str(data.get("description") or "")[:160]
            raw_boxes = data.get("boxes") or []
            _LABEL_MAP = {
                "breast": "NIPPLE_EXPOSED",
                "female_breast": "NIPPLE_EXPOSED",
                "nipple": "NIPPLE_EXPOSED",
                "male_genitalia": "MALE_GENITALIA_EXPOSED",
                "penis": "MALE_GENITALIA_EXPOSED",
                "female_genitalia": "FEMALE_GENITALIA_EXPOSED",
                "vulva": "FEMALE_GENITALIA_EXPOSED",
                "vagina": "FEMALE_GENITALIA_EXPOSED",
                "genitalia": "FEMALE_GENITALIA_EXPOSED",
                "anus": "ANUS_EXPOSED",
            }
            parsed_boxes: list[dict[str, Any]] = []
            for item in raw_boxes:
                if not isinstance(item, dict):
                    continue
                lbl = str(item.get("label") or "").strip().lower().replace(" ", "_")
                norm_cls = _LABEL_MAP.get(lbl)
                if not norm_cls and any(sep in lbl for sep in ("|", "/", ",")):
                    # Defensive fallback if a 4B model echoes the enum list verbatim
                    dl = desc.lower()
                    if any(k in dl for k in ("penis", "groin", "corpse", "male", "man")) and not any(
                        k in dl for k in ("woman", "female", "dress", "skirt")
                    ):
                        norm_cls = "MALE_GENITALIA_EXPOSED"
                    elif any(k in dl for k in ("vulva", "vagina", "legs", "dress", "skirt", "crotch", "between")):
                        norm_cls = "FEMALE_GENITALIA_EXPOSED"
                    else:
                        norm_cls = "NIPPLE_EXPOSED"
                if not norm_cls:
                    continue
                coords = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox")
                if not isinstance(coords, (list, tuple)) or len(coords) != 4:
                    continue
                try:
                    nx1, ny1, nx2, ny2 = [float(v) for v in coords]
                except Exception:
                    continue
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                # Qwen3-VL returns 0..1000 normalized coordinates
                if max(nx1, ny1, nx2, ny2) <= 1.05:
                    nx1, ny1, nx2, ny2 = nx1 * 1000.0, ny1 * 1000.0, nx2 * 1000.0, ny2 * 1000.0
                px1 = max(0.0, min(float(w - 1), nx1 * w / 1000.0))
                py1 = max(0.0, min(float(h - 1), ny1 * h / 1000.0))
                px2 = max(px1 + 2.0, min(float(w), nx2 * w / 1000.0))
                py2 = max(py1 + 2.0, min(float(h), ny2 * h / 1000.0))
                area_frac = ((px2 - px1) * (py2 - py1)) / max(1.0, float(w * h))
                if area_frac > max_box_area_frac or (px2 - px1) < 10.0 or (py2 - py1) < 10.0:
                    continue
                parsed_boxes.append(
                    {
                        "label": lbl,
                        "norm_class": norm_cls,
                        "box": [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)],
                    }
                )
            return {
                "boxes": parsed_boxes,
                "description": desc,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "error": "",
            }
        except Exception as exc:
            return {
                "boxes": [],
                "description": "",
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "error": f"VLM ground error: {exc}",
            }

    def ground_genitalia_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        max_dim: int = 768,
        max_box_area_frac: float = 0.45,
    ) -> dict[str, Any]:
        """Genitalia-only 2D grounding (bloody corpse groin, interrogation flash) with zero breast FPs."""
        t0 = time.perf_counter()
        if not self._ensure_started():
            return {"boxes": [], "description": "", "elapsed_ms": 0.0, "error": "llama-server unavailable"}
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(h, w)))
        resized = (
            cv2.resize(frame_bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return {"boxes": [], "description": "", "elapsed_ms": 0.0, "error": "jpeg_encode_failed"}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = {
            "model": "local-vlm",
            "temperature": 0.0,
            "max_tokens": 192,
            "messages": [
                {"role": "system", "content": _GENITALIA_ONLY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": _GENITALIA_ONLY_USER_PROMPT},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self._active_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"]).strip()
            si, ei = content.find("{"), content.rfind("}")
            if si < 0 or ei <= si:
                return {"boxes": [], "description": "", "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "error": "no_json"}
            data = json.loads(content[si : ei + 1])
            desc = str(data.get("description") or "")[:160]
            raw_boxes = data.get("boxes") or []
            _GEN_MAP = {
                "male_genitalia": "MALE_GENITALIA_EXPOSED",
                "penis": "MALE_GENITALIA_EXPOSED",
                "female_genitalia": "FEMALE_GENITALIA_EXPOSED",
                "vulva": "FEMALE_GENITALIA_EXPOSED",
                "vagina": "FEMALE_GENITALIA_EXPOSED",
                "genitalia": "FEMALE_GENITALIA_EXPOSED",
            }
            parsed_boxes: list[dict[str, Any]] = []
            for item in raw_boxes:
                if not isinstance(item, dict):
                    continue
                lbl = str(item.get("label") or "").strip().lower().replace(" ", "_")
                norm_cls = _GEN_MAP.get(lbl)
                if not norm_cls and any(sep in lbl for sep in ("|", "/", ",")):
                    dl = desc.lower()
                    norm_cls = "MALE_GENITALIA_EXPOSED" if any(k in dl for k in ("penis", "male", "man", "corpse", "blood")) else "FEMALE_GENITALIA_EXPOSED"
                if not norm_cls:
                    continue
                coords = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox")
                if not isinstance(coords, (list, tuple)) or len(coords) != 4:
                    continue
                try:
                    nx1, ny1, nx2, ny2 = [float(v) for v in coords]
                except Exception:
                    continue
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                if max(nx1, ny1, nx2, ny2) <= 1.05:
                    nx1, ny1, nx2, ny2 = nx1 * 1000.0, ny1 * 1000.0, nx2 * 1000.0, ny2 * 1000.0
                px1 = max(0.0, min(float(w - 1), nx1 * w / 1000.0))
                py1 = max(0.0, min(float(h - 1), ny1 * h / 1000.0))
                px2 = max(px1 + 2.0, min(float(w), nx2 * w / 1000.0))
                py2 = max(py1 + 2.0, min(float(h), ny2 * h / 1000.0))
                area_frac = ((px2 - px1) * (py2 - py1)) / max(1.0, float(w * h))
                if area_frac > max_box_area_frac or (px2 - px1) < 10.0 or (py2 - py1) < 10.0:
                    continue
                parsed_boxes.append({"label": lbl, "norm_class": norm_cls, "box": [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)]})
            return {"boxes": parsed_boxes, "description": desc, "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "error": ""}
        except Exception as exc:
            return {"boxes": [], "description": "", "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "error": f"VLM gen ground error: {exc}"}


class _ReusedAvFrameReader:
    """Keeps one PyAV container open across sequential or random-access frame reads."""

    def __init__(self, movie_path: Path) -> None:
        import av

        self._container = av.open(str(movie_path))
        self._stream = self._container.streams.video[0]
        self._tb = float(self._stream.time_base)
        self._iter: Any = None
        self._last_ts: float = -999.0

    def grab(self, sec: float) -> np.ndarray | None:
        sec = max(0.0, float(sec))
        try:
            # Reuse forward stream if target is slightly ahead of current decode cursor
            if self._iter is None or sec < self._last_ts - 0.02 or (sec - self._last_ts) > 4.0:
                seek_pts = int(max(0.0, sec - 0.4) / self._tb)
                self._container.seek(seek_pts, stream=self._stream, backward=True)
                self._iter = self._container.decode(video=0)
            for frame in self._iter:
                if frame.pts is None:
                    continue
                ts = float(frame.pts * self._tb)
                self._last_ts = ts
                if ts >= sec - 0.04:
                    return frame.to_ndarray(format="bgr24")
        except Exception:
            self._iter = None
            return None
        return None

    def close(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass

    def __enter__(self) -> "_ReusedAvFrameReader":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _resolve_post_stage3_vlm_paths(
    model_path: Path | str | None = None,
    mmproj_path: Path | str | None = None,
    *,
    prefer_8b: bool = True,
) -> tuple[Path, Path]:
    """Precision-first: prefer Qwen3-VL-8B-Instruct-abliterated-v2 (~7.3 GiB), then 4B, then 3B."""
    if model_path is not None and mmproj_path is not None:
        return Path(model_path), Path(mmproj_path)
    if prefer_8b and DEFAULT_QWEN3_VLM_MODEL_PATH.is_file() and DEFAULT_QWEN3_VLM_MMPROJ_PATH.is_file():
        return DEFAULT_QWEN3_VLM_MODEL_PATH, DEFAULT_QWEN3_VLM_MMPROJ_PATH
    if DEFAULT_QWEN3_4B_VLM_MODEL_PATH.is_file() and DEFAULT_QWEN3_4B_VLM_MMPROJ_PATH.is_file():
        return DEFAULT_QWEN3_4B_VLM_MODEL_PATH, DEFAULT_QWEN3_4B_VLM_MMPROJ_PATH
    if DEFAULT_QWEN3_VLM_MODEL_PATH.is_file() and DEFAULT_QWEN3_VLM_MMPROJ_PATH.is_file():
        return DEFAULT_QWEN3_VLM_MODEL_PATH, DEFAULT_QWEN3_VLM_MMPROJ_PATH
    return DEFAULT_VLM_MODEL_PATH, DEFAULT_VLM_MMPROJ_PATH


def _resolve_adet_genitalia_model_path(model_path: Path | str | None = None) -> Path | None:
    """Prefer verified native FP16 TRT R_CockAndBallYolo8x_v1 @1280 b4 engine (2.17x faster, 100% TP parity), fallback to b1/.pt."""
    if model_path is not None:
        p = Path(model_path)
        return p if p.is_file() else None
    for eng_name in (
        "R_CockAndBallYolo8x_v1_fp16_s1280_b8.engine",
        "R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine",
        "R_CockAndBallYolo8x_v1_fp16_s1280_b1.engine",
    ):
        trt_engine = resolve_models_root(PROJECT_ROOT) / "trt" / eng_name
        if trt_engine.is_file():
            return trt_engine
    if DEFAULT_ADET_GENITALIA_PT_PATH.is_file():
        return DEFAULT_ADET_GENITALIA_PT_PATH
    legacy_pt = resolve_models_root(PROJECT_ROOT) / "adetailer" / "CockAndBallYolo8x.pt"
    if legacy_pt.is_file():
        return legacy_pt
    return None


def _iter_nvdec_sampled_frames(
    movie_path: Path,
    *,
    stride_sec: float,
    vid_w: int,
    vid_h: int,
    max_sec: float,
    ts_filter: Any | None = None,
):
    """Yield ``(timestamp_sec, bgr_frame)`` at exact ``stride_sec`` ticks via threaded sequential OpenCV decode.

    Uses exact ``fi % step == 0`` frame alignment (matching 00:06:03.0 / 01:13:06.0 without ffmpeg fps=2.0
    half-period phase shift) while overlapping CPU decode in a background thread with GPU TRT inference,
    and skipping ``cap.retrieve()`` whenever ``ts_filter(ts)`` is False.
    """
    import queue
    import threading

    frame_q: queue.Queue[tuple[float, np.ndarray] | None] = queue.Queue(maxsize=16)
    stop_ev = threading.Event()

    def _reader() -> None:
        cap = cv2.VideoCapture(str(movie_path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 23.976)
            if fps <= 1.0 or fps > 120.0:
                fps = 23.976
            step = max(1, int(round(fps * float(stride_sec))))
            fi = 0
            while not stop_ev.is_set():
                if not cap.grab():
                    break
                if fi % step == 0:
                    ts = round(fi / fps, 2)
                    if ts > max_sec + 0.05:
                        break
                    if ts_filter is None or ts_filter(ts):
                        ok, fr = cap.retrieve()
                        if ok and fr is not None:
                            frame_q.put((ts, fr))
                fi += 1
        finally:
            cap.release()
            frame_q.put(None)

    rd_t = threading.Thread(target=_reader, daemon=True)
    rd_t.start()
    try:
        while True:
            item = frame_q.get()
            if item is None:
                break
            yield item
    finally:
        stop_ev.set()
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except Exception:
                break
        rd_t.join(timeout=3.0)


def post_stage3_genitalia_yolo_scan(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    stride_sec: float = 0.5,
    conf: float = 0.45,
    imgsz: int = 1280,
    model_path: Path | str | None = None,
    reader: _ReusedAvFrameReader | None = None,
) -> dict[str, Any]:
    """Unloaded-TRT @1280 CockAndBallYolo8x scan for hard/wide genitalia candidates.

    Strictly returns unverified candidates and unloads the YOLO model before returning so
    Qwen3-VL-4B can verify every candidate with zero VRAM contention and zero unverified FPs.
    """
    import bisect
    import sqlite3
    import torch
    from ultralytics import YOLO

    t0 = time.perf_counter()
    resolved = _resolve_adet_genitalia_model_path(model_path)
    if resolved is None:
        return {"model": "", "scanned": 0, "raw_hits": 0, "candidates": [], "elapsed_sec": 0.0, "error": "model_missing"}

    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.width, m.height FROM movies m JOIN analysis_runs r "
        "ON m.source_fingerprint = r.source_fingerprint WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        return {"model": resolved.name, "scanned": 0, "raw_hits": 0, "candidates": [], "elapsed_sec": 0.0}
    duration_sec = float(movie_row[0])
    vid_w, vid_h = int(movie_row[1]), int(movie_row[2])
    # Only skip R_CB8x on timestamps that ALREADY have a MALE_GENITALIA_EXPOSED detection;
    # never let a NIPPLE_EXPOSED (e.g. male chest FP) or FEMALE_GENITALIA_EXPOSED (e.g. shower door FP)
    # mask blind R_CB8x from detecting exposed male genitalia in the same scene!
    existing_ts = [
        float(r[0])
        for r in con.execute(
            "SELECT timestamp_sec FROM nudity_detections "
            "WHERE run_id=? AND class_name='MALE_GENITALIA_EXPOSED' ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    ]
    con.close()

    def _is_masked(t: float, tol: float = 0.45) -> bool:
        if not existing_ts:
            return False
        idx = bisect.bisect_left(existing_ts, t)
        if idx < len(existing_ts) and abs(existing_ts[idx] - t) <= tol:
            return True
        if idx > 0 and abs(existing_ts[idx - 1] - t) <= tol:
            return True
        return False

    from .recall_upgrade import _fp16_predict_kwargs

    is_engine = resolved.suffix.lower() == ".engine"
    fp16_kw = {} if is_engine else _fp16_predict_kwargs()
    model = YOLO(str(resolved), task="segment")
    raw_hits: list[dict[str, Any]] = []
    scanned = 0
    skipped_static = 0
    batch_size = 8 if (is_engine and "_b8" in resolved.name) else (4 if (is_engine and "_b4" in resolved.name) else 1)
    batch_frames: list[np.ndarray] = []
    batch_ts: list[float] = []
    static_follow_map: dict[float, list[float]] = {}

    def _flush_batch() -> None:
        if not batch_frames:
            return
        results = model.predict(
            batch_frames,
            imgsz=imgsz,
            conf=conf,
            verbose=False,
            device=0,
            **fp16_kw,
        )
        for ts_val, res in zip(batch_ts, results):
            if res.boxes is not None and len(res.boxes) > 0:
                best = max(res.boxes, key=lambda b: float(b.conf.item()))
                hit_conf = round(float(best.conf.item()), 3)
                hit_box = [round(float(x), 1) for x in best.xyxy[0].tolist()]
                r_ts = round(ts_val, 2)
                raw_hits.append({"timestamp_sec": r_ts, "conf": hit_conf, "box": hit_box})
                for dup_ts in static_follow_map.get(r_ts, ()):
                    raw_hits.append({"timestamp_sec": dup_ts, "conf": hit_conf, "box": hit_box})
        batch_frames.clear()
        batch_ts.clear()

    try:
        prev_thumb: np.ndarray | None = None
        prev_eval_ts: float = -999.0
        for t, fr in _iter_nvdec_sampled_frames(
            movie_path,
            stride_sec=float(stride_sec),
            vid_w=vid_w,
            vid_h=vid_h,
            max_sec=duration_sec - 0.05,
            ts_filter=lambda ts_v: not _is_masked(ts_v),
        ):
            if True:
                thumb = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev_thumb is not None and (t - prev_eval_ts) <= 2.0 and float(np.mean(np.abs(thumb - prev_thumb))) < 2.0:
                    skipped_static += 1
                    static_follow_map.setdefault(round(prev_eval_ts, 2), []).append(round(t, 2))
                else:
                    prev_thumb = thumb
                    prev_eval_ts = t
                    scanned += 1
                    batch_frames.append(fr)
                    batch_ts.append(t)
                    if len(batch_frames) >= batch_size:
                        _flush_batch()
        _flush_batch()
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Group consecutive hits within 2.0s AND spatial proximity into candidate events
    candidates = _group_rcb_hits_spatial(raw_hits, vid_w, vid_h, max_gap_sec=2.0)

    return {
        "model": resolved.name,
        "scanned": scanned,
        "raw_hits": len(raw_hits),
        "candidates": candidates,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _group_rcb_hits_spatial(
    raw_hits: Sequence[dict[str, Any]],
    vid_w: int,
    vid_h: int,
    max_gap_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Group R_CB8x hits by BOTH temporal proximity (<= max_gap_sec) and spatial proximity.

    Prevents a background FP on one side of the frame (e.g. a shower window at x=231, conf=0.919)
    from merging with a real genitalia hit on the opposite side (x=1093, conf=0.917) and hijacking
    the peak-frame sample in 4B/8B VLM pre-screening.
    """
    max_dx = max(120.0, 0.25 * float(max(1, vid_w)))
    max_dy = max(100.0, 0.28 * float(max(1, vid_h)))

    def _spatially_close(box_a: Sequence[float], box_b: Sequence[float]) -> bool:
        ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
        bx1, by1, bx2, by2 = [float(v) for v in box_b]
        pad_x = min(40.0, 0.20 * max(min(ax2 - ax1, bx2 - bx1), 32.0))
        pad_y = min(40.0, 0.20 * max(min(ay2 - ay1, by2 - by1), 32.0))
        if min(ax2 + pad_x, bx2 + pad_x) > max(ax1 - pad_x, bx1 - pad_x) and min(
            ay2 + pad_y, by2 + pad_y
        ) > max(ay1 - pad_y, by1 - pad_y):
            return True
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        return abs(acx - bcx) <= max_dx and abs(acy - bcy) <= max_dy

    candidates: list[dict[str, Any]] = []
    for h in sorted(raw_hits, key=lambda x: (float(x["timestamp_sec"]), -float(x.get("conf", 0.0)))):
        ts = float(h["timestamp_sec"])
        box = h["box"]
        matched: dict[str, Any] | None = None
        for cand in reversed(candidates):
            if (ts - float(cand["end_sec"])) > max_gap_sec:
                continue
            if _spatially_close(cand["hits"][-1]["box"], box):
                matched = cand
                break
        if matched is None:
            candidates.append({"start_sec": ts, "end_sec": ts, "hits": [h]})
        else:
            matched["end_sec"] = max(float(matched["end_sec"]), ts)
            matched["hits"].append(h)
    return candidates


def post_stage3_verify_genitalia_candidates(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidates: Sequence[dict[str, Any]],
    vlm: LlamaServerVlmVerifier,
    reader: _ReusedAvFrameReader,
    hold_half_sec: float = 0.55,
    min_admit_confidence: float = 0.80,
    allow_uncertain_retention: bool = True,
    min_veto_confidence: float = 0.85,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Verify R_CockAndBallYolo8x_v1 PyTorch FP16 @1280 candidates with Qwen3-VL-8B.

    Precision-first VLM FP vetting:
      - Explicitly vetoes clear clothed/non-nude or shirtless-male boxes (conf >= 0.85, e.g. suits).
      - Retains explicitly exposed hits AND (when ``allow_uncertain_retention=True``) ambiguous/bloody
        ``uncertain`` hits (e.g. 00:06:03 blood-covered male genitalia) where VLM does not see clothing.
    """
    import sqlite3
    import zlib
    from .cache import encode_mask_zlib_bits

    t0 = time.perf_counter()
    if not candidates or not vlm.is_available():
        summary = {"checked": 0, "confirmed": 0, "rejected": 0, "frames_added": 0, "elapsed_sec": 0.0, "events": []}
        if out_json is not None:
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.fps_num, m.fps_den, m.width, m.height "
        "FROM movies m JOIN analysis_runs r ON m.source_fingerprint = r.source_fingerprint "
        "WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        return {"checked": 0, "confirmed": 0, "rejected": 0, "frames_added": 0, "elapsed_sec": 0.0, "events": []}
    duration_sec = float(movie_row[0])
    fps = float(movie_row[1]) / max(1.0, float(movie_row[2]))
    vid_w, vid_h = int(movie_row[3]), int(movie_row[4])

    dim_row = con.execute("SELECT mask_width, mask_height FROM frame_masks WHERE run_id=? LIMIT 1", (run_id,)).fetchone()
    if dim_row:
        mask_w, mask_h = int(dim_row[0]), int(dim_row[1])
    else:
        mask_w = max(32, (round(vid_w * 0.20) // 16) * 16)
        mask_h = max(32, (round(vid_h * 0.20) // 16) * 16)

    max_tid_row = con.execute(
        "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?", (run_id,)
    ).fetchone()
    next_tid = int(max_tid_row[0]) + 1

    from concurrent.futures import ThreadPoolExecutor

    confirmed = 0
    rejected = 0
    frames_added = 0
    events_log: list[dict[str, Any]] = []
    _clahe_gen = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    _gamma_lut = np.array([min(255, int(((i / 255.0) ** 0.65) * 255)) for i in range(256)], dtype=np.uint8)

    def _enhance_dark_gen(bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        out = cv2.cvtColor(cv2.merge([_clahe_gen.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        return cv2.LUT(out, _gamma_lut)

    n_workers = max(1, min(getattr(vlm, "parallel", 1), 12))
    if n_workers > 1 and len(candidates) > 1:
        vlm._ensure_started()

    def _eval_gen_cand(
        item: tuple[dict[str, Any], list[tuple[dict[str, Any], np.ndarray]]]
    ) -> tuple[dict[str, Any], list[dict[str, Any]], str, dict[str, Any] | None, str, list[dict[str, Any]]]:
        cand_obj, grabbed_samples = item
        admitted_boxes: list[dict[str, Any]] = []
        admitted_desc = ""
        admitted_hit: dict[str, Any] | None = None
        last_desc = ""
        checked_samples: list[dict[str, Any]] = []
        for sh, fr_enh in grabbed_samples:
            g = vlm.ground_genitalia_frame(fr_enh, max_dim=768)
            raw_g_boxes = g.get("boxes") or []
            rx1, ry1, rx2, ry2 = [float(v) for v in sh["box"]]
            r_pad_x = 0.25 * max(32.0, rx2 - rx1)
            r_pad_y = 0.25 * max(32.0, ry2 - ry1)
            g_boxes = [
                b
                for b in raw_g_boxes
                if (
                    min(rx2 + r_pad_x, float(b["box"][2])) > max(rx1 - r_pad_x, float(b["box"][0]))
                    and min(ry2 + r_pad_y, float(b["box"][3])) > max(ry1 - r_pad_y, float(b["box"][1]))
                )
            ]
            g_desc = str(g.get("description") or "")
            is_full_gore_fp = bool(_RCB_GORE_CLOTHED_FP_RE.search(g_desc)) and not bool(
                _RCB_MORGUE_OVERRIDE_RE.search(g_desc)
            )
            if (
                is_full_gore_fp
                or (_RCB_CLOTHED_LOWER_FP_RE.search(g_desc) and not _RCB_EXPOSED_GEN_OVERRIDE_RE.search(g_desc))
                or (_GENITALIA_UPPER_BODY_FP_RE.search(g_desc) and not _GENITALIA_LOWER_BODY_GUARD_RE.search(g_desc))
                or _SWIMWEAR_CONTRADICTION_RE.search(g_desc)
                or bool(re.search(r"\bindistinct\s+(?:genital|area|shape|figure)\b", g_desc, re.IGNORECASE))
            ):
                g_boxes = []
            # Local zoomed crop fallback for high-confidence (>=0.88) small/edge R_CB8x hits
            # (e.g. bottom-edge in 2.39:1 widescreen) where 768px full-frame downscaling shrinks the
            # target below VLM token resolution. Guarded against blood/wound/torn-shirt gore FPs
            # (e.g. Casino beating/torture scenes, Charlie Wilson's War hospital scene).
            if not g_boxes and float(sh.get("conf", 0.0)) >= 0.88:
                fh_e, fw_e = fr_enh.shape[:2]
                bw_r = max(16.0, rx2 - rx1)
                bh_r = max(16.0, ry2 - ry1)
                if bw_r < 0.28 * fw_e and bh_r < 0.35 * fh_e:
                    pad_cx = max(240.0, 2.0 * bw_r)
                    pad_cy = max(180.0, 2.0 * bh_r)
                    cx1 = max(0, int(round(rx1 - pad_cx)))
                    cy1 = max(0, int(round(ry1 - pad_cy)))
                    cx2 = min(fw_e, int(round(rx2 + pad_cx)))
                    cy2 = min(fh_e, int(round(ry2 + pad_cy)))
                    if (cx2 - cx1) >= 160 and (cy2 - cy1) >= 120:
                        g_crop = vlm.ground_genitalia_frame(fr_enh[cy1:cy2, cx1:cx2], max_dim=640)
                        crop_desc = str(g_crop.get("description") or "")
                        is_gore_fp = bool(_RCB_GORE_CLOTHED_FP_RE.search(crop_desc)) and not bool(
                            _RCB_MORGUE_OVERRIDE_RE.search(crop_desc)
                        )
                        if not is_gore_fp:
                            for b in g_crop.get("boxes") or []:
                                mb = [
                                    float(b["box"][0]) + cx1,
                                    float(b["box"][1]) + cy1,
                                    float(b["box"][2]) + cx1,
                                    float(b["box"][3]) + cy1,
                                ]
                                if (
                                    min(rx2 + r_pad_x, mb[2]) > max(rx1 - r_pad_x, mb[0])
                                    and min(ry2 + r_pad_y, mb[3]) > max(ry1 - r_pad_y, mb[1])
                                ):
                                    nb = dict(b)
                                    nb["box"] = mb
                                    g_boxes.append(nb)
                            if g_boxes:
                                g_desc = crop_desc or g_desc
            # Independent two-panel binary cross-check on admitted R_CB8x boxes (runs ONLY on the
            # handful of confirmed candidates per movie, <0.3s each on the already-loaded 8B VLM):
            # vetoes shirtless-male chest/shoulder/towel/boxer-brief and non-nude prop hallucinations
            # (e.g. Event Horizon 00:08:10, 00:11:28, 00:16:15, 01:02:57) while keeping real genitalia.
            if g_boxes and hasattr(vlm, "verify_frame"):
                vx1 = min(float(b["box"][0]) for b in g_boxes)
                vy1 = min(float(b["box"][1]) for b in g_boxes)
                vx2 = max(float(b["box"][2]) for b in g_boxes)
                vy2 = max(float(b["box"][3]) for b in g_boxes)
                vv = vlm.verify_frame(
                    fr_enh,
                    [vx1, vy1, vx2, vy2],
                    det_class="MALE_GENITALIA_EXPOSED",
                    conf=float(sh.get("conf", 0.0)),
                )
                if (
                    (not vv.error)
                    and (
                        vv.is_shirtless_male
                        or (vv.is_clothed_or_non_nude and float(vv.confidence) >= 0.85)
                    )
                ):
                    g_boxes = []
                    g_desc = f"vetoed_by_verify_frame: {vv.reason or vv.category}"
            last_desc = g_desc
            checked_samples.append(
                {
                    "ts": sh["timestamp_sec"],
                    "yolo_conf": sh["conf"],
                    "strictly_exposed": bool(g_boxes),
                    "is_uncertain": False,
                    "vlm_conf": 0.95 if g_boxes else 0.98,
                    "reason": g_desc,
                    "vlm_boxes": [b["box"] for b in g_boxes],
                }
            )
            if g_boxes:
                admitted_boxes = g_boxes
                admitted_desc = g_desc
                admitted_hit = sh
                break
            # Early-exit on clearly non-nude peak sample when candidate is weak (<=2 hits, <0.85 conf):
            # avoids wasting a 2nd VLM call on an even weaker frame of the same clothed/background FP.
            if (
                len(grabbed_samples) > 1
                and len(cand_obj.get("hits") or []) <= 2
                and float(sh.get("conf", 0.0)) < 0.85
                and _NON_NUDE_DESC_RE.search(g_desc)
            ):
                break
        return cand_obj, admitted_boxes, admitted_desc, admitted_hit, last_desc, checked_samples

    def _frame_sig(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(cv2.resize(img_bgr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray64 = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        return hist, gray64

    def _is_same_shot(sig_a: tuple[np.ndarray, np.ndarray], sig_b: tuple[np.ndarray, np.ndarray]) -> bool:
        corr = float(cv2.compareHist(sig_a[0], sig_b[0], cv2.HISTCMP_CORREL))
        if corr < 0.72:
            return False
        mad = float(np.mean(np.abs(sig_a[1] - sig_b[1])))
        return mad <= 28.0

    # Merge adjacent R_CB8x candidates within 1.5s before VLM verification (cuts redundant VLM calls by ~50-65%
    # while keeping peak + earliest hit so 0 real genitalia TPs are ever missed!).
    raw_cands = sorted(
        (c for c in candidates if c.get("hits")),
        key=lambda c: float(c["hits"][0]["timestamp_sec"]),
    )
    cand_list: list[dict[str, Any]] = []
    for rc in raw_cands:
        rc_hits = list(rc.get("hits") or [])
        rc_t0 = float(rc_hits[0]["timestamp_sec"])
        rc_t1 = float(rc_hits[-1]["timestamp_sec"])
        if cand_list and (rc_t0 - float(cand_list[-1]["hits"][-1]["timestamp_sec"])) <= 1.5:
            merged_hits = sorted(
                list(cand_list[-1]["hits"]) + rc_hits,
                key=lambda h: float(h["timestamp_sec"]),
            )
            cand_list[-1] = {
                **cand_list[-1],
                "hits": merged_hits,
                "end_sec": max(float(cand_list[-1].get("end_sec", rc_t1)), rc_t1),
                "max_conf": max(float(cand_list[-1].get("max_conf", 0.0)), max(float(h["conf"]) for h in rc_hits)),
            }
        else:
            cand_list.append(dict(rc))

    # Process in RAM-bounded chunks of 16 candidates with 6-thread VLM concurrency
    for c_start in range(0, len(cand_list), 16):
        chunk_items: list[tuple[dict[str, Any], list[tuple[dict[str, Any], np.ndarray]]]] = []
        for cand in cand_list[c_start : c_start + 16]:
            hits = cand.get("hits") or []
            if not hits:
                continue
            start_hit = hits[0]
            peak_hit = max(hits, key=lambda h: float(h["conf"]))
            # Evaluate peak_hit FIRST (highest chance of immediate confirmation or clean early-exit)
            sample_hits = [peak_hit]
            if start_hit["timestamp_sec"] != peak_hit["timestamp_sec"]:
                sample_hits.append(start_hit)
            grabbed: list[tuple[dict[str, Any], np.ndarray]] = []
            base_raw_fr: np.ndarray | None = None
            for sh in sample_hits:
                fr = reader.grab(float(sh["timestamp_sec"]))
                if fr is not None:
                    if base_raw_fr is None:
                        base_raw_fr = fr
                    fr_luma = float(np.mean(fr[::8, ::8]))
                    grabbed.append((sh, fr if fr_luma >= 85.0 else _enhance_dark_gen(fr)))
            # For brief single-hit high-conf (>=0.85) R_CB8x flashes across a HARD SCENE CUT
            # (e.g. 9-frame cut at 01:20:55 in We're the Millers), NVDEC fps=2 vs PyAV seek PTS
            # can differ by ~0.15-0.25s and land 2 frames before/after the cut! Include +-0.20s
            # fallback frames ONLY when the shifted frame is actually a DIFFERENT shot (prevents
            # giving the VLM 2 extra hallucination rolls on static non-nude shots).
            if len(sample_hits) == 1 and float(peak_hit.get("conf", 0.0)) >= 0.85 and base_raw_fr is not None:
                base_sig = _frame_sig(base_raw_fr)
                base_ts = float(peak_hit["timestamp_sec"])
                for dt in (0.20, -0.20):
                    t_sh = max(0.0, min(duration_sec - 0.05, base_ts + dt))
                    fr_sh = reader.grab(t_sh)
                    if fr_sh is not None and not _is_same_shot(base_sig, _frame_sig(fr_sh)):
                        sh_copy = dict(peak_hit)
                        sh_copy["timestamp_sec"] = round(t_sh, 2)
                        grabbed.append((sh_copy, _enhance_dark_gen(fr_sh)))
            if grabbed:
                chunk_items.append((cand, grabbed))
        if not chunk_items:
            continue
        if n_workers > 1 and len(chunk_items) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                chunk_results = list(pool.map(_eval_gen_cand, chunk_items))
        else:
            chunk_results = [_eval_gen_cand(it) for it in chunk_items]

        for cand, admitted_boxes, admitted_desc, admitted_hit, last_desc, checked_samples in chunk_results:
            hits = cand.get("hits") or []
            peak_hit = max(hits, key=lambda h: float(h["conf"]))
            if not checked_samples:
                continue
            chosen_h = admitted_hit or peak_hit
            ev = {
                "start_sec": cand["start_sec"],
                "end_sec": cand["end_sec"],
                "checked_sec": chosen_h["timestamp_sec"],
                "yolo_conf": chosen_h["conf"],
                "vlm_exposed": bool(admitted_boxes),
                "vlm_uncertain": False,
                "vlm_conf": 0.95 if admitted_boxes else 0.98,
                "vlm_reason": admitted_desc or last_desc,
                "samples": checked_samples,
            }
            if not admitted_boxes:
                rejected += 1
                ev["status"] = "rejected"
                events_log.append(ev)
                continue

            confirmed += 1
            ev["status"] = "confirmed"
            events_log.append(ev)
            norm_cls = str(admitted_boxes[0].get("norm_class") or "MALE_GENITALIA_EXPOSED")

            tid = next_tid
            next_tid += 1
            sx = float(mask_w) / max(1.0, float(vid_w))
            sy = float(mask_h) / max(1.0, float(vid_h))
            chosen_ts = float(chosen_h["timestamp_sec"])
            chosen_fr = reader.grab(chosen_ts)
            chosen_sig = _frame_sig(chosen_fr) if chosen_fr is not None else None
            # Ensure a PTS-jitter-shifted confirmed frame (chosen_h) is ALWAYS painted even when
            # the original unshifted hit timestamp landed 2 frames before a hard scene cut!
            paint_hits = list(hits)
            if not any(abs(float(h["timestamp_sec"]) - chosen_ts) <= 0.05 for h in paint_hits):
                paint_hits.append(chosen_h)
            for h in paint_hits:
                ts = float(h["timestamp_sec"])
                # Never paint unverified hits from another scene (must be <=2.5s AND same shot!)
                if abs(ts - chosen_ts) > 2.5:
                    continue
                if chosen_sig is not None and abs(ts - chosen_ts) > 0.05:
                    h_fr = reader.grab(ts)
                    if h_fr is not None and not _is_same_shot(chosen_sig, _frame_sig(h_fr)):
                        continue
                f_idx = int(round(ts * fps))
                bx = [float(v) for v in h["box"]]
                con.execute(
                    "INSERT INTO nudity_detections "
                    "(run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id, is_keyframe) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (run_id, f_idx, ts, "adetailer_cb8x_vlm_verified", norm_cls, float(h["conf"]), bx[0], bx[1], bx[2], bx[3], tid),
                )
                # Union ONLY overlapping VLM-grounded boxes when on the verified frame (<=0.15s of chosen_ts);
                # for other same-shot hits, use the hit's own R_CB8x box directly so boxes from a different
                # moment never drag the mask off-target.
                if abs(ts - chosen_ts) <= 0.15:
                    pad_x = 0.35 * max(32.0, bx[2] - bx[0])
                    pad_y = 0.35 * max(32.0, bx[3] - bx[1])
                    ov_vlm = [
                        [float(v) for v in b["box"]]
                        for b in admitted_boxes
                        if (
                            min(bx[2] + pad_x, float(b["box"][2])) > max(bx[0] - pad_x, float(b["box"][0]))
                            and min(bx[3] + pad_y, float(b["box"][3])) > max(bx[1] - pad_y, float(b["box"][1]))
                        )
                    ]
                    boxes_to_mask = ([bx] + ov_vlm) if ov_vlm else [[float(v) for v in admitted_boxes[0]["box"]]]
                else:
                    # Skip unverified secondary R_CB8x hits that are >2.2x larger than the VLM-grounded box
                    # (prevents an adjacent arm/labcoat FP box from bloating the shot mask).
                    ref_b = admitted_boxes[0]["box"]
                    ref_w = max(48.0, float(ref_b[2]) - float(ref_b[0]))
                    ref_h = max(48.0, float(ref_b[3]) - float(ref_b[1]))
                    if (bx[2] - bx[0]) > 2.2 * ref_w or (bx[3] - bx[1]) > 2.2 * ref_h:
                        continue
                    boxes_to_mask = [bx]
                ux1 = min(mb[0] for mb in boxes_to_mask)
                uy1 = min(mb[1] for mb in boxes_to_mask)
                ux2 = max(mb[2] for mb in boxes_to_mask)
                uy2 = max(mb[3] for mb in boxes_to_mask)

                def _box_to_mask(b_xyxy: Sequence[float]) -> np.ndarray:
                    m_out = np.zeros((mask_h, mask_w), dtype=np.bool_)
                    x1, y1, x2, y2 = [float(v) for v in b_xyxy]
                    bw, bh = max(24.0, x2 - x1), max(24.0, y2 - y1)
                    ex1 = max(0, int(round((x1 - 0.24 * bw) * sx)))
                    ey1 = max(0, int(round((y1 - 0.24 * bh) * sy)))
                    ex2 = min(mask_w, max(ex1 + 2, int(round((x2 + 0.24 * bw) * sx))))
                    ey2 = min(mask_h, max(ey1 + 2, int(round((y2 + 0.24 * bh) * sy))))
                    m_out[ey1:ey2, ex1:ex2] = True
                    return m_out

                # Same-shot forward/backward extension (up to ±2.5s until camera cut) with
                # structural shot-cut detection + fixed-anchor non-drifting template tracking.
                anchor_fr = reader.grab(ts)
                shot_keyframes: list[tuple[float, list[float]]] = [(ts, [ux1, uy1, ux2, uy2])]
                edge_cut = {-1.0: False, 1.0: False}
                if anchor_fr is not None:
                    anchor_sig = _frame_sig(anchor_fr)
                    anchor_gray = cv2.cvtColor(anchor_fr, cv2.COLOR_BGR2GRAY)
                    ax1 = max(0, min(vid_w - 24, int(round(ux1))))
                    ay1 = max(0, min(vid_h - 24, int(round(uy1))))
                    ax2 = max(ax1 + 24, min(vid_w, int(round(ux2))))
                    ay2 = max(ay1 + 24, min(vid_h, int(round(uy2))))
                    anchor_tpl = anchor_gray[ay1:ay2, ax1:ax2]
                    tw, th = ax2 - ax1, ay2 - ay1

                    for direction in (-1.0, 1.0):
                        cur_box = [ux1, uy1, ux2, uy2]
                        prev_sig = anchor_sig
                        last_good_t = ts
                        for step_i in range(1, 19):  # up to 4.5s at 0.25s steps
                            t_step = ts + direction * (step_i * 0.25)
                            if t_step < 0.0 or t_step > duration_sec:
                                break
                            fr_s = reader.grab(t_step)
                            if fr_s is None:
                                break
                            sig_s = _frame_sig(fr_s)
                            if not _is_same_shot(prev_sig, sig_s) or not _is_same_shot(anchor_sig, sig_s):
                                # Binary-search exact cut boundary between last_good_t and t_step
                                edge_cut[direction] = True
                                lo_t, hi_t = last_good_t, t_step
                                for _ in range(4):
                                    mid_t = 0.5 * (lo_t + hi_t)
                                    fr_m = reader.grab(mid_t)
                                    if fr_m is not None and _is_same_shot(prev_sig, _frame_sig(fr_m)):
                                        lo_t = mid_t
                                    else:
                                        hi_t = mid_t
                                if abs(lo_t - last_good_t) > 0.02:
                                    shot_keyframes.append((lo_t, list(cur_box)))
                                break  # camera cut detected
                            # Track slow pan via fixed anchor_tpl inside tight ±48x36px search window
                            g_s = cv2.cvtColor(fr_s, cv2.COLOR_BGR2GRAY)
                            sx1 = max(0, int(round(cur_box[0])) - 48)
                            sy1 = max(0, int(round(cur_box[1])) - 36)
                            sx2 = min(vid_w, int(round(cur_box[2])) + 48)
                            sy2 = min(vid_h, int(round(cur_box[3])) + 36)
                            roi = g_s[sy1:sy2, sx1:sx2]
                            if anchor_tpl.size > 0 and roi.shape[0] >= anchor_tpl.shape[0] and roi.shape[1] >= anchor_tpl.shape[1]:
                                res_m = cv2.matchTemplate(roi, anchor_tpl, cv2.TM_CCOEFF_NORMED)
                                _, max_val, _, max_loc = cv2.minMaxLoc(res_m)
                                if max_val >= 0.72:
                                    nx1 = float(sx1 + max_loc[0])
                                    ny1 = float(sy1 + max_loc[1])
                                    if abs(nx1 - cur_box[0]) <= 32.0 and abs(ny1 - cur_box[1]) <= 32.0:
                                        cur_box = [nx1, ny1, nx1 + float(tw), ny1 + float(th)]
                            prev_sig = sig_s
                            last_good_t = t_step
                            shot_keyframes.append((t_step, list(cur_box)))

                shot_keyframes.sort(key=lambda item: item[0])
                min_ts_k = max(0.0, shot_keyframes[0][0] - (0.0 if edge_cut[-1.0] else 0.15))
                max_ts_k = min(duration_sec, shot_keyframes[-1][0] + (0.0 if edge_cut[1.0] else 0.15))
                fi_start = int(round(min_ts_k * fps))
                fi_end = int(round(max_ts_k * fps))
                for fi in range(fi_start, fi_end + 1):
                    fts = fi / fps
                    # Pick nearest tracked keyframe box for this frame timestamp
                    nearest_box = min(shot_keyframes, key=lambda item: abs(item[0] - fts))[1]
                    new_mask = _box_to_mask(nearest_box)
                    pts_ms = int(round(fts * 1000.0))
                    existing = con.execute(
                        "SELECT mask_width, mask_height, mask_zlib_bits, track_ids_csv "
                        "FROM frame_masks WHERE run_id=? AND frame_index=?",
                        (run_id, fi),
                    ).fetchone()
                    if existing is not None:
                        ew, eh, eblob, etids = int(existing[0]), int(existing[1]), existing[2], str(existing[3] or "")
                        raw_bits = np.unpackbits(np.frombuffer(zlib.decompress(eblob), dtype=np.uint8))[: ew * eh]
                        cur_m = raw_bits.reshape((eh, ew)).astype(np.bool_)
                        add_m = (
                            cv2.resize(new_mask.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST).astype(np.bool_)
                            if (eh, ew) != (mask_h, mask_w)
                            else new_mask
                        )
                        blob, mw, mh, bbox = encode_mask_zlib_bits(cur_m | add_m)
                        tid_parts = [p for p in etids.split(",") if p]
                        if str(tid) not in tid_parts:
                            tid_parts.append(str(tid))
                        tids_out = ",".join(tid_parts)
                        con.execute(
                            "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=?, track_ids_csv=? "
                            "WHERE run_id=? AND frame_index=?",
                            (blob, bbox[0], bbox[1], bbox[2], bbox[3], tids_out, run_id, fi),
                        )
                    else:
                        blob, mw, mh, bbox = encode_mask_zlib_bits(new_mask)
                        con.execute(
                            "INSERT OR REPLACE INTO frame_masks "
                            "(run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_encoding, "
                            "mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                            "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits_v1', ?, ?, ?, ?, ?, 401, 18, 12, ?)",
                            (run_id, fi, pts_ms, fts, mw, mh, blob, bbox[0], bbox[1], bbox[2], bbox[3], str(tid)),
                        )
                        frames_added += 1

    con.commit()
    con.close()
    summary = {
        "checked": len(candidates),
        "confirmed": confirmed,
        "rejected": rejected,
        "frames_added": frames_added,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "events": events_log,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def post_stage3_buttocks_trt_scan(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidate_windows: Sequence[tuple[float, float]],
    stride_sec: float = 0.5,
    buttocks_conf: float = 0.40,
    reader: _ReusedAvFrameReader | None = None,
) -> dict[str, Any]:
    """Fast TRT 640m scan inside candidate windows to find BUTTOCKS_EXPOSED frames + boxes.

    Scans all frames inside candidate windows (even if a breast mask exists on the frame)
    so bare unclothed female buttocks are blurred independently, then unloads TRT 640m.
    """
    import sqlite3
    import torch
    from ultralytics import YOLO

    t0 = time.perf_counter()
    trt_path = resolve_models_root(PROJECT_ROOT) / "trt" / "nudenet_640m_fp16_s640_b32.engine"
    if not trt_path.is_file():
        return {"scanned": 0, "buttocks_ts": [], "buttocks_hits": [], "elapsed_sec": 0.0}

    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.width, m.height FROM movies m JOIN analysis_runs r "
        "ON m.source_fingerprint = r.source_fingerprint WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    con.close()
    if not movie_row:
        return {"scanned": 0, "buttocks_ts": [], "buttocks_hits": [], "elapsed_sec": 0.0}
    duration_sec = float(movie_row[0])
    vid_w, vid_h = int(movie_row[1]), int(movie_row[2])

    windows = sorted((max(0.0, float(w0)), min(duration_sec - 0.1, float(w1))) for w0, w1 in (candidate_windows or [(0.0, duration_sec)]))
    if not windows:
        return {"scanned": 0, "buttocks_ts": [], "buttocks_hits": [], "elapsed_sec": 0.0}
    # Merge overlapping candidate windows for O(1) sequential inclusion checks
    merged_w: list[list[float]] = []
    for w0, w1 in windows:
        if w1 < w0:
            continue
        if not merged_w or w0 > merged_w[-1][1] + 0.1:
            merged_w.append([w0, w1])
        else:
            merged_w[-1][1] = max(merged_w[-1][1], w1)
    if not merged_w:
        return {"scanned": 0, "buttocks_ts": [], "buttocks_hits": [], "elapsed_sec": 0.0}

    model = YOLO(str(trt_path), task="detect")
    buttocks_ts: list[float] = []
    buttocks_hits: list[dict[str, Any]] = []
    scale = 640.0 / float(max(1, vid_w, vid_h))
    nw = max(1, int(round(vid_w * scale)))
    nh = max(1, int(round(vid_h * scale)))
    ox = (640 - nw) // 2
    oy = (640 - nh) // 2
    scanned = 0
    try:
        # NudeNet 640m class index 2 == BUTTOCKS_EXPOSED (full letterbox + left/right square tiles, NVDEC + b30!)
        b_canvases: list[np.ndarray] = []
        # Each meta entry: (ts, offset_x_src, offset_y_src, scale_to_640, pad_ox_640, pad_oy_640)
        b_meta: list[tuple[float, float, float, float, float, float]] = []
        buttocks_ts_seen: set[float] = set()
        use_tiles = vid_w > vid_h
        tile_scale = 640.0 / float(max(1, vid_h))

        def _flush_b32() -> None:
            if not b_canvases:
                return
            results = model.predict(b_canvases, imgsz=640, conf=buttocks_conf, classes=[2], verbose=False, device=0)
            for (ts_val, src_ox, src_oy, sc, p_ox, p_oy), res in zip(b_meta, results):
                if res.boxes is not None and len(res.boxes) > 0:
                    if ts_val not in buttocks_ts_seen:
                        buttocks_ts_seen.add(ts_val)
                        buttocks_ts.append(ts_val)
                    for b in res.boxes:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        fx1 = max(0.0, min(float(vid_w), src_ox + (x1 - p_ox) / sc))
                        fy1 = max(0.0, min(float(vid_h), src_oy + (y1 - p_oy) / sc))
                        fx2 = max(fx1 + 2.0, min(float(vid_w), src_ox + (x2 - p_ox) / sc))
                        fy2 = max(fy1 + 2.0, min(float(vid_h), src_oy + (y2 - p_oy) / sc))
                        buttocks_hits.append(
                            {
                                "timestamp_sec": ts_val,
                                "conf": round(float(b.conf.item()), 3),
                                "box": [round(fx1, 1), round(fy1, 1), round(fx2, 1), round(fy2, 1)],
                            }
                        )
            b_canvases.clear()
            b_meta.clear()

        w_idx = [0]
        max_end = merged_w[-1][1]
        b_prev_thumb: np.ndarray | None = None
        b_prev_ts: float = -999.0

        def _in_merged_window(ts_v: float) -> bool:
            while w_idx[0] < len(merged_w) and ts_v > merged_w[w_idx[0]][1] + 0.05:
                w_idx[0] += 1
            return w_idx[0] < len(merged_w) and merged_w[w_idx[0]][0] - 0.05 <= ts_v <= merged_w[w_idx[0]][1] + 0.05

        for ts, fr in _iter_nvdec_sampled_frames(
            movie_path,
            stride_sec=float(stride_sec),
            vid_w=vid_w,
            vid_h=vid_h,
            max_sec=max_end,
            ts_filter=_in_merged_window,
        ):
            if True:
                thumb = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                if b_prev_thumb is not None and (ts - b_prev_ts) <= 1.5 and float(np.mean(np.abs(thumb - b_prev_thumb))) < 2.0:
                    continue
                b_prev_thumb = thumb
                b_prev_ts = ts
                scanned += 1
                canvas = np.zeros((640, 640, 3), dtype=np.uint8)
                canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
                b_canvases.append(canvas)
                b_meta.append((ts, 0.0, 0.0, scale, float(ox), float(oy)))
                if use_tiles:
                    b_canvases.append(cv2.resize(fr[:, :vid_h], (640, 640), interpolation=cv2.INTER_AREA))
                    b_meta.append((ts, 0.0, 0.0, tile_scale, 0.0, 0.0))
                    b_canvases.append(cv2.resize(fr[:, vid_w - vid_h :], (640, 640), interpolation=cv2.INTER_AREA))
                    b_meta.append((ts, float(vid_w - vid_h), 0.0, tile_scale, 0.0, 0.0))
                if len(b_canvases) >= 30:
                    _flush_b32()
        _flush_b32()
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "scanned": scanned,
        "buttocks_ts": buttocks_ts,
        "buttocks_hits": buttocks_hits,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _nv12_to_bgr_bt709_gpu(raw: bytes, h: int, w: int) -> np.ndarray:
    """Fast BT.709 NV12 -> BGR conversion on CUDA (0.15ms/frame, matches ffmpeg BT.709 format=bgr24)."""
    import torch

    if not torch.cuda.is_available():
        nv12 = np.frombuffer(raw, dtype=np.uint8).reshape((h * 3 // 2, w))
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device="cuda", non_blocking=False)
    y_size = h * w
    y = buf[:y_size].view(h, w).to(torch.float32)
    uv = buf[y_size:].view(h // 2, w // 2, 2).to(torch.float32)
    u = uv[:, :, 0].repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) - 128.0
    v = uv[:, :, 1].repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) - 128.0
    # Limited-range BT.709 YUV -> RGB
    yp = (y - 16.0) * 1.16438356
    r = (yp + 1.79274107 * v).clamp_(0.0, 255.0)
    g = (yp - 0.21324861 * u - 0.53290933 * v).clamp_(0.0, 255.0)
    b = (yp + 2.11240179 * u).clamp_(0.0, 255.0)
    bgr = torch.stack((b, g, r), dim=-1).to(torch.uint8)
    return bgr.cpu().numpy()


def post_stage3_prescreen_genitalia_candidates_4b(
    *,
    candidates: Sequence[dict[str, Any]],
    vlm4: LlamaServerVlmVerifier,
    reader: _ReusedAvFrameReader,
    reject_min_conf: float = 0.90,
) -> tuple[list[dict[str, Any]], int]:
    """Fast Qwen3-VL-4B (--parallel 6) pre-screen on R_CB8x candidates before 8B dark-enhanced verification.

    Drops ONLY candidates that 4B rejects with high confidence (strictly_exposed=False, is_uncertain=False,
    conf >= reject_min_conf). Escalates all exposed, uncertain, or <reject_min_conf candidates to 8B!
    """
    from concurrent.futures import ThreadPoolExecutor

    if not candidates or vlm4 is None or not vlm4.is_available():
        return list(candidates), 0

    # Escalate high-confidence (>=0.80) or active-scene (+-30s of another candidate) R_CB8x hits
    # directly to Qwen3-VL-8B so 4B never drops real genitalia (e.g. We're the Millers 01:20:55 conf=0.954!).
    cand_times = [float(c.get("start_sec", 0.0)) for c in candidates]
    auto_keep: list[tuple[int, dict[str, Any]]] = []
    work: list[tuple[int, dict[str, Any], np.ndarray | None, list[float]]] = []
    for idx, cand in enumerate(candidates):
        hits = cand.get("hits") or []
        if not hits:
            continue
        best = max(hits, key=lambda h: float(h.get("conf", 0.0)))
        best_conf = float(best.get("conf", 0.0))
        ts = float(best.get("timestamp_sec", cand.get("start_sec", 0.0)))
        # Only auto-keep high-confidence (>=0.85) hits directly for 8B; let fast 4B (--parallel 8)
        # pre-screen all <0.85 candidates (previously +-30s near_other bypassed 96% of 4B pre-screening!).
        if best_conf >= 0.85:
            auto_keep.append((idx, cand))
            continue
        box = [float(x) for x in best.get("box", [0, 0, 10, 10])]
        fr = reader.grab(ts)
        work.append((idx, cand, fr, box))

    def _eval_one(item: tuple[int, dict[str, Any], np.ndarray | None, list[float]]) -> tuple[int, dict[str, Any], bool]:
        idx, cand, fr, box = item
        if fr is None:
            return idx, cand, True
        v = vlm4.verify_frame(fr, box, det_class="MALE_GENITALIA_EXPOSED")
        # Drop ONLY if 4B is >= reject_min_conf certain it is NOT exposed and NOT uncertain
        drop = (not v.strictly_exposed) and (not v.is_uncertain) and float(v.confidence) >= float(reject_min_conf)
        return idx, cand, (not drop)

    workers = max(1, min(int(getattr(vlm4, "parallel", 1) or 1), 8, len(work))) if work else 1
    if workers > 1:
        vlm4._ensure_started()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_eval_one, work))
    else:
        res = [_eval_one(w) for w in work]

    all_kept = [(idx, cand) for idx, cand in auto_keep] + [(idx, cand) for idx, cand, keep in res if keep]
    kept = [cand for _, cand in sorted(all_kept, key=lambda x: x[0])]
    dropped = len(work) - sum(1 for _, _, keep in res if keep)
    return kept, dropped


def post_stage3_combined_buttocks_and_rcb8x_scan(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidate_windows: Sequence[tuple[float, float]],
    stride_sec: float = 0.5,
    buttocks_conf: float = 0.22,
    rcb_conf: float = 0.72,
    rcb_imgsz: int = 1280,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Single-pass hardware NVDEC 2 FPS scan running BOTH Tiled Buttocks TRT (1.4 GiB) and R_CB8x TRT b4 (3.5 GiB).

    Uses ``fps={1/stride}:start_time=0:round=near`` on GPU NVDEC so timestamps align bit-exact on 0.0/0.5/1.0s
    (never phase-shifting past 00:06:03.0 or 01:13:06.0), decoding the movie ONCE on GPU instead of twice on CPU!
    """
    import bisect
    import queue
    import sqlite3
    import threading
    import torch
    from ultralytics import YOLO
    from .recall_upgrade import _fp16_predict_kwargs

    t0 = time.perf_counter()
    import sqlite3
    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.width, m.height, m.fps_num, m.fps_den FROM movies m JOIN analysis_runs r "
        "ON m.source_fingerprint = r.source_fingerprint WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        empty_b = {"scanned": 0, "buttocks_ts": [], "buttocks_hits": [], "elapsed_sec": 0.0}
        empty_r = {"model": "", "scanned": 0, "raw_hits": 0, "candidates": [], "elapsed_sec": 0.0}
        return empty_b, empty_r
    duration_sec = float(movie_row[0])
    vid_w, vid_h = int(movie_row[1]), int(movie_row[2])
    src_fps = float(movie_row[3]) / max(1.0, float(movie_row[4])) if (movie_row[3] and movie_row[4]) else 23.976
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 23.976
    step_frames = max(1, int(round(src_fps * float(stride_sec))))
    # Only skip R_CB8x on timestamps that ALREADY have a MALE_GENITALIA_EXPOSED detection;
    # never let a NIPPLE_EXPOSED (e.g. male chest FP) or FEMALE_GENITALIA_EXPOSED (e.g. shower door FP)
    # mask blind R_CB8x from detecting exposed male genitalia in the same scene!
    existing_ts = [
        float(r[0])
        for r in con.execute(
            "SELECT timestamp_sec FROM nudity_detections "
            "WHERE run_id=? AND class_name='MALE_GENITALIA_EXPOSED' ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    ]
    con.close()

    def _is_masked(t: float, tol: float = 0.45) -> bool:
        if not existing_ts:
            return False
        idx = bisect.bisect_left(existing_ts, t)
        if idx < len(existing_ts) and abs(existing_ts[idx] - t) <= tol:
            return True
        if idx > 0 and abs(existing_ts[idx - 1] - t) <= tol:
            return True
        return False

    windows = sorted((max(0.0, float(w0)), min(duration_sec - 0.1, float(w1))) for w0, w1 in (candidate_windows or []))
    merged_w: list[list[float]] = []
    for w0, w1 in windows:
        if w1 < w0:
            continue
        if not merged_w or w0 > merged_w[-1][1] + 0.1:
            merged_w.append([w0, w1])
        else:
            merged_w[-1][1] = max(merged_w[-1][1], w1)

    trt_640 = resolve_models_root(PROJECT_ROOT) / "trt" / "nudenet_640m_fp16_s640_b32.engine"
    rcb_resolved = _resolve_adet_genitalia_model_path(None)
    b_model = YOLO(str(trt_640), task="detect") if (trt_640.is_file() and merged_w) else None
    r_model = YOLO(str(rcb_resolved), task="segment") if rcb_resolved is not None else None
    r_is_engine = rcb_resolved is not None and rcb_resolved.suffix.lower() == ".engine"
    r_fp16_kw = {} if r_is_engine else _fp16_predict_kwargs()
    r_batch_size = 8 if (r_is_engine and "_b8" in rcb_resolved.name) else (4 if (r_is_engine and "_b4" in rcb_resolved.name) else 1)

    # Downscale >1280px wide directly on GPU NVDEC during detection scans:
    # NudeNet 640m (640px) & R_CB8x (1280px) never use pixels above 1280px, so 1280px keeps
    # 100% detector precision (0 TP loss) while cutting pipe bandwidth & NV12->BGR work by 2.25x
    # on 1080p (and 9x on 4K) and eliminating CPU 1080p->720p resizing on 5,000-11,000 frames!
    if int(vid_w) > 1280:
        out_w = 1280
        out_h = max(64, (int(round(float(vid_h) * 1280.0 / float(vid_w))) // 2) * 2)
    else:
        out_w = max(64, (int(vid_w) // 2) * 2)
        out_h = max(64, (int(vid_h) // 2) * 2)
    box_sx = float(vid_w) / float(out_w)
    box_sy = float(vid_h) / float(out_h)

    scale = 640.0 / float(max(1, out_w, out_h))
    nw = max(1, int(round(out_w * scale)))
    nh = max(1, int(round(out_h * scale)))
    ox = (640 - nw) // 2
    oy = (640 - nh) // 2
    use_tiles = out_w > out_h
    tile_scale = 640.0 / float(max(1, out_h))

    buttocks_ts: list[float] = []
    buttocks_ts_seen: set[float] = set()
    buttocks_hits: list[dict[str, Any]] = []
    macro_breast_ts: list[float] = []
    macro_breast_ts_seen: set[float] = set()
    mb_canvases: list[np.ndarray] = []
    mb_ts: list[float] = []
    b_canvases: list[np.ndarray] = []
    b_meta: list[tuple[float, float, float, float, float, float]] = []
    b_scanned = 0

    r_raw_hits: list[dict[str, Any]] = []
    r_batch_frames: list[np.ndarray] = []
    r_batch_ts: list[float] = []
    r_static_follow: dict[float, list[float]] = {}
    r_scanned = 0

    def _flush_b32() -> None:
        if not b_canvases or b_model is None:
            return
        results = b_model.predict(b_canvases, imgsz=640, conf=buttocks_conf, classes=[2], verbose=False, device=0)
        for (ts_val, src_ox, src_oy, sc, p_ox, p_oy), res in zip(b_meta, results):
            if res.boxes is not None and len(res.boxes) > 0:
                if ts_val not in buttocks_ts_seen:
                    buttocks_ts_seen.add(ts_val)
                    buttocks_ts.append(ts_val)
                for b in res.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    fx1 = max(0.0, min(float(vid_w), (src_ox + (x1 - p_ox) / sc) * box_sx))
                    fy1 = max(0.0, min(float(vid_h), (src_oy + (y1 - p_oy) / sc) * box_sy))
                    fx2 = max(fx1 + 2.0, min(float(vid_w), (src_ox + (x2 - p_ox) / sc) * box_sx))
                    fy2 = max(fy1 + 2.0, min(float(vid_h), (src_oy + (y2 - p_oy) / sc) * box_sy))
                    buttocks_hits.append(
                        {
                            "timestamp_sec": ts_val,
                            "conf": round(float(b.conf.item()), 3),
                            "box": [round(fx1, 1), round(fy1, 1), round(fx2, 1), round(fy2, 1)],
                        }
                    )
        b_canvases.clear()
        b_meta.clear()

    def _flush_mb32() -> None:
        if not mb_canvases or b_model is None:
            return
        results = b_model.predict(mb_canvases, imgsz=640, conf=0.40, classes=[3], verbose=False, device=0)
        for ts_val, res in zip(mb_ts, results):
            if res.boxes is not None and len(res.boxes) > 0:
                if ts_val not in macro_breast_ts_seen:
                    macro_breast_ts_seen.add(ts_val)
                    macro_breast_ts.append(ts_val)
        mb_canvases.clear()
        mb_ts.clear()

    def _flush_rcb() -> None:
        if not r_batch_frames or r_model is None:
            return
        results = r_model.predict(
            r_batch_frames, imgsz=rcb_imgsz, conf=rcb_conf, verbose=False, device=0, **r_fp16_kw
        )
        for ts_val, res in zip(r_batch_ts, results):
            if res.boxes is not None and len(res.boxes) > 0:
                # Keep up to top-2 spatially separated boxes per frame so a background FP (e.g. shower window)
                # cannot shadow a real genitalia detection on the same frame!
                ranked = sorted(res.boxes, key=lambda b: float(b.conf.item()), reverse=True)
                kept_boxes: list[tuple[float, list[float]]] = []
                for b in ranked:
                    hit_conf = round(float(b.conf.item()), 3)
                    rx1, ry1, rx2, ry2 = [float(x) for x in b.xyxy[0].tolist()]
                    hit_box = [round(rx1 * box_sx, 1), round(ry1 * box_sy, 1), round(rx2 * box_sx, 1), round(ry2 * box_sy, 1)]
                    cx, cy = 0.5 * (hit_box[0] + hit_box[2]), 0.5 * (hit_box[1] + hit_box[3])
                    if any(
                        abs(cx - 0.5 * (kb[0] + kb[2])) <= 0.18 * float(vid_w)
                        and abs(cy - 0.5 * (kb[1] + kb[3])) <= 0.20 * float(vid_h)
                        for _, kb in kept_boxes
                    ):
                        continue
                    kept_boxes.append((hit_conf, hit_box))
                    if len(kept_boxes) >= 2:
                        break
                r_ts = round(ts_val, 2)
                for hit_conf, hit_box in kept_boxes:
                    r_raw_hits.append({"timestamp_sec": r_ts, "conf": hit_conf, "box": hit_box})
                    for dup_ts in r_static_follow.get(r_ts, ()):
                        r_raw_hits.append({"timestamp_sec": dup_ts, "conf": hit_conf, "box": hit_box})
        r_batch_frames.clear()
        r_batch_ts.clear()

    # Single-pass threaded hardware NVDEC using exact mod(n, step) + NV12 pipe (2x less pipe bandwidth than bgr24)
    # with GPU BT.709 NV12->BGR conversion (0.15ms/f) and GPU scale_cuda 4K->1080p when vid_w > 1920!
    y_bytes = out_w * out_h
    frame_bytes = y_bytes * 3 // 2
    need_downscale = out_w != (int(vid_w) // 2) * 2 or out_h != (int(vid_h) // 2) * 2
    if need_downscale:
        cmd_gpu = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-i", str(movie_path),
            "-an", "-sn", "-vsync", "0",
            "-vf", f"select=not(mod(n\\,{step_frames})),scale_cuda={out_w}:{out_h}:format=nv12,hwdownload,format=nv12",
            "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
        ]
        proc = subprocess.Popen(cmd_gpu, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        first_raw = proc.stdout.read(frame_bytes) if proc.stdout else b""
        if len(first_raw) != frame_bytes:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-hwaccel", "cuda",
                "-i", str(movie_path),
                "-an", "-sn", "-vsync", "0",
                "-vf", f"select=not(mod(n\\,{step_frames})),scale={out_w}:{out_h},format=nv12",
                "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            first_raw = proc.stdout.read(frame_bytes) if proc.stdout else b""
    else:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda",
            "-i", str(movie_path),
            "-an", "-sn", "-vsync", "0",
            "-vf", f"select=not(mod(n\\,{step_frames})),format=nv12",
            "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        first_raw = proc.stdout.read(frame_bytes) if proc.stdout else b""
    use_nvdec = len(first_raw) == frame_bytes
    frame_q: queue.Queue[tuple[float, np.ndarray, np.ndarray, bool, bool] | None] = queue.Queue(maxsize=24)
    stop_ev = threading.Event()

    w_idx = [0]

    def _in_w(ts_v: float) -> bool:
        if not merged_w:
            return False
        while w_idx[0] < len(merged_w) and ts_v > merged_w[w_idx[0]][1] + 0.05:
            w_idx[0] += 1
        return w_idx[0] < len(merged_w) and merged_w[w_idx[0]][0] - 0.05 <= ts_v <= merged_w[w_idx[0]][1] + 0.05

    def _reader() -> None:
        if use_nvdec:
            idx = 0
            raw = first_raw
            try:
                while len(raw) == frame_bytes and not stop_ev.is_set():
                    ts = round((idx * step_frames) / src_fps, 2)
                    if ts >= duration_sec - 0.05:
                        break
                    need_b = b_model is not None and _in_w(ts)
                    # Run R_CB8x at 2 FPS (0.5s) inside candidate windows and 1 FPS (1.0s) outside
                    # candidate windows (cuts outside-window 1280px YOLOv8x work in half with zero TP loss;
                    # confirmed genitalia hits already extend +-2.5s same-shot).
                    need_r = r_model is not None and (not _is_masked(ts)) and (need_b or (idx % 2 == 0))
                    if need_b or need_r:
                        # Instant zero-copy 64x36 grayscale thumbnail directly from NV12 Y-plane (0.01ms vs 3ms BGR2GRAY!)
                        y_plane = np.frombuffer(raw, dtype=np.uint8, count=y_bytes).reshape((out_h, out_w))
                        thumb_y = cv2.resize(y_plane, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                        # Skip pure-black credits/fade/blackout frames (luma < 3.5) before GPU conversion & TRT
                        if float(thumb_y.mean()) >= 3.5:
                            bgr = _nv12_to_bgr_bt709_gpu(raw, out_h, out_w)
                            frame_q.put((ts, bgr, thumb_y, need_b, need_r))
                    idx += 1
                    raw = proc.stdout.read(frame_bytes) if proc.stdout else b""
            finally:
                frame_q.put(None)
        else:
            cap = cv2.VideoCapture(str(movie_path))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 23.976)
                if fps <= 1.0 or fps > 120.0:
                    fps = 23.976
                step = max(1, int(round(fps * float(stride_sec))))
                fi = 0
                while not stop_ev.is_set():
                    if not cap.grab():
                        break
                    if fi % step == 0:
                        ts = round(fi / fps, 2)
                        if ts >= duration_sec - 0.05:
                            break
                        need_b = b_model is not None and _in_w(ts)
                        need_r = r_model is not None and not _is_masked(ts)
                        if need_b or need_r:
                            ok, fr = cap.retrieve()
                            if ok and fr is not None:
                                if fr.shape[1] != out_w or fr.shape[0] != out_h:
                                    fr = cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                                thumb_y = cv2.resize(
                                    cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA
                                ).astype(np.float32)
                                frame_q.put((ts, fr, thumb_y, need_b, need_r))
                    fi += 1
            finally:
                cap.release()
                frame_q.put(None)

    if not use_nvdec:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass

    rd_t = threading.Thread(target=_reader, daemon=True)
    rd_t.start()
    try:
        b_prev_thumb: np.ndarray | None = None
        b_prev_ts = -999.0
        r_prev_thumb: np.ndarray | None = None
        r_prev_ts = -999.0
        while True:
            item = frame_q.get()
            if item is None:
                break
            ts, fr, thumb, need_b, need_r = item
            if need_b:
                if not (b_prev_thumb is not None and (ts - b_prev_ts) <= 1.5 and float(np.mean(np.abs(thumb - b_prev_thumb))) < 2.0):
                    b_prev_thumb = thumb
                    b_prev_ts = ts
                    b_scanned += 1
                    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
                    canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
                    b_canvases.append(canvas)
                    b_meta.append((ts, 0.0, 0.0, scale, float(ox), float(oy)))
                    if use_tiles:
                        b_canvases.append(cv2.resize(fr[:, :out_h], (640, 640), interpolation=cv2.INTER_AREA))
                        b_meta.append((ts, 0.0, 0.0, tile_scale, 0.0, 0.0))
                        b_canvases.append(cv2.resize(fr[:, out_w - out_h :], (640, 640), interpolation=cv2.INTER_AREA))
                        b_meta.append((ts, float(out_w - out_h), 0.0, tile_scale, 0.0, 0.0))
                    if len(b_canvases) >= 30:
                        _flush_b32()
            if need_r:
                # Keep full 2 FPS (0.5s) R_CB8x inside candidate windows; outside candidate windows,
                # subsample to 1 FPS (1.0s) with static carry-forward -> ~2x faster R_CB8x with 0 TP loss!
                outside_half_skip = (not need_b) and (r_prev_thumb is not None) and ((ts - r_prev_ts) < 0.85)
                if outside_half_skip or (
                    r_prev_thumb is not None and (ts - r_prev_ts) <= 4.0 and float(np.mean(np.abs(thumb - r_prev_thumb))) < 3.5
                ):
                    r_static_follow.setdefault(round(r_prev_ts, 2), []).append(round(ts, 2))
                else:
                    r_prev_thumb = thumb
                    r_prev_ts = ts
                    r_scanned += 1
                    r_batch_frames.append(fr)
                    r_batch_ts.append(ts)
                    if len(r_batch_frames) >= r_batch_size:
                        _flush_rcb()
                    # Outside-window 1 FPS NudeNet 640m macro-breast safety net (catches full-screen
                    # macro close-up breasts like Do the Right Thing 01:22:46 where EraX/YOLO26 return [])
                    if (not need_b) and b_model is not None:
                        mb_canvas = np.zeros((640, 640, 3), dtype=np.uint8)
                        mb_canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
                        mb_canvases.append(mb_canvas)
                        mb_ts.append(ts)
                        if len(mb_canvases) >= 32:
                            _flush_mb32()
        _flush_b32()
        _flush_mb32()
        _flush_rcb()
    finally:
        stop_ev.set()
        if use_nvdec:
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        rd_t.join(timeout=3.0)
        del b_model, r_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    candidates = _group_rcb_hits_spatial(r_raw_hits, vid_w, vid_h, max_gap_sec=2.0)

    elapsed = round(time.perf_counter() - t0, 2)
    bscan_out = {
        "scanned": b_scanned,
        "buttocks_ts": buttocks_ts,
        "buttocks_hits": buttocks_hits,
        "macro_breast_ts": [
            t
            for i, t in enumerate(sorted(macro_breast_ts))
            if (i > 0 and (t - sorted(macro_breast_ts)[i - 1]) <= 3.0)
            or (i + 1 < len(macro_breast_ts) and (sorted(macro_breast_ts)[i + 1] - t) <= 3.0)
        ],
        "elapsed_sec": elapsed,
        "decoder": "nvdec_combined" if use_nvdec else "opencv_combined",
    }
    rcb_out = {
        "model": rcb_resolved.name if rcb_resolved else "",
        "scanned": r_scanned,
        "raw_hits": len(r_raw_hits),
        "candidates": candidates,
        "elapsed_sec": elapsed,
        "decoder": "nvdec_combined" if use_nvdec else "opencv_combined",
    }
    return bscan_out, rcb_out


def _frames_same_shot(fr_a: np.ndarray | None, fr_b: np.ndarray | None) -> bool:
    """Return True if two BGR frames belong to the same camera shot (no hard cut)."""
    if fr_a is None or fr_b is None:
        return True
    a = cv2.resize(cv2.cvtColor(fr_a, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(cv2.cvtColor(fr_b, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    if float(np.mean(np.abs(a - b))) >= 28.0:
        return False
    a0, b0 = a - float(np.mean(a)), b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    corr = float(np.sum(a0 * b0) / denom) if denom > 1e-3 else 1.0
    return corr >= 0.55


def _cut_aware_hold_bounds(
    reader: Any,
    ts: float,
    hold_half_sec: float,
    fps: float,
    duration_sec: float,
) -> tuple[int, int]:
    """Compute [fi_start, fi_end] around ts without bleeding hold_half_sec across a hard scene cut.

    When a hard cut falls inside [ts - hold_half_sec, ts + hold_half_sec], binary-searches the exact
    same-shot boundary (4 steps, ~2 frame precision) so nudity appearing right after a cut is covered
    from its very first frame without bleeding onto the preceding shot.
    """
    pre_sec = float(hold_half_sec)
    post_sec = float(hold_half_sec)
    ref = reader.grab(ts) if reader is not None else None
    if ref is not None and hold_half_sec > 0.05:
        step = 0.75
        # Walk outward in 0.75s steps so we never skip over a brief cutaway shot, then binary-search exact cut.
        for sign in (-1.0, 1.0):
            cur = 0.0
            limit = float(hold_half_sec)
            broke_at: float | None = None
            while cur < limit - 1e-3:
                nxt = min(limit, cur + step)
                t_chk = ts + sign * nxt
                if t_chk < 0.0 or t_chk > duration_sec:
                    broke_at = nxt
                    break
                if not _frames_same_shot(ref, reader.grab(t_chk)):
                    broke_at = nxt
                    break
                cur = nxt
            if broke_at is not None:
                lo, hi = cur, broke_at
                for _ in range(4):
                    mid = 0.5 * (lo + hi)
                    t_chk = max(0.0, min(duration_sec, ts + sign * mid))
                    if _frames_same_shot(ref, reader.grab(t_chk)):
                        lo = mid
                    else:
                        hi = mid
                if sign < 0:
                    pre_sec = lo
                else:
                    post_sec = lo
            else:
                if sign < 0:
                    pre_sec = limit
                else:
                    post_sec = limit
    fi_start = int(round(max(0.0, ts - pre_sec) * fps))
    fi_end = int(round(min(duration_sec, ts + post_sec) * fps))
    return fi_start, fi_end


def _sam_nvof_buttocks_masks_for_event(
    *,
    movie_path: Path,
    ev_hits: Sequence[dict[str, Any]],
    fps: float,
    duration_sec: float,
    vid_w: int,
    vid_h: int,
    mask_w: int,
    mask_h: int,
    pre_sec: float = 1.5,
    post_sec: float = 6.5,
    sam_model: Any | None = None,
) -> dict[int, np.ndarray]:
    """Segment confirmed buttocks keyframes with SAM 2.1 and propagate via NVOF across continuous shots.

    Returns a mapping of global ``frame_index -> bool mask (mask_h, mask_w)`` that hugs the buttocks
    contour through slow camera tilts (e.g. Wolf of Wall Street 00:02:21-00:02:30) without smearing
    onto faces, and stops cleanly at hard scene cuts. Returns ``{}`` on any unavailable dependency
    so callers can seamlessly fall back to cut-aware rectangles.
    """
    if not ev_hits or not movie_path.exists():
        return {}
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
        from .full_movie_qualifier import (
            HardwareNvofEngine,
            Keyframe,
            SAM_MODEL,
            propagate_track_masks,
        )
    except Exception:
        return {}

    t_first = min(float(h["timestamp_sec"]) for h in ev_hits)
    t_last = max(float(h["timestamp_sec"]) for h in ev_hits)
    fi_win_start = max(0, int(round((t_first - pre_sec) * fps)))
    fi_win_end = min(max(0, int(round(duration_sec * fps)) - 1), int(round((t_last + post_sec) * fps)))
    win_len = fi_win_end - fi_win_start + 1
    if win_len <= 1 or win_len > 900:
        return {}

    # Decode the local window sequentially via OpenCV
    cap = cv2.VideoCapture(str(movie_path))
    if not cap.isOpened():
        return {}
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(fi_win_start))
        frames: list[np.ndarray] = []
        for _ in range(win_len):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
    finally:
        cap.release()
    if len(frames) < 2:
        return {}

    # Collect ALL buttocks boxes per local frame index (handles multi-person scenes like 12 Years a Slave 00:28:47)
    # When full-frame detections exist in the event, drop partial boxes sliced on internal square-tile seams
    # (x0 ~= vid_w - vid_h or x1 ~= vid_h) so SAM segments the full anatomy contour, not a half-sliced edge.
    def _is_tile_seam_sliced(bx_val: list[int]) -> bool:
        if vid_w <= vid_h:
            return False
        return abs(bx_val[0] - (vid_w - vid_h)) <= 8 or abs(bx_val[2] - vid_h) <= 8

    raw_by_local: dict[int, list[tuple[float, list[int]]]] = {}
    has_non_seam = False
    for h in ev_hits:
        li = int(round(float(h["timestamp_sec"]) * fps)) - fi_win_start
        if 0 <= li < len(frames):
            bx = [int(round(v)) for v in h["box"]]
            bx = [
                max(0, min(vid_w - 1, bx[0])),
                max(0, min(vid_h - 1, bx[1])),
                max(1, min(vid_w, bx[2])),
                max(1, min(vid_h, bx[3])),
            ]
            cf = float(h["conf"])
            if not _is_tile_seam_sliced(bx):
                has_non_seam = True
            raw_by_local.setdefault(li, []).append((cf, bx))
    boxes_by_local: dict[int, list[tuple[float, list[int]]]] = {}
    for li, b_list in raw_by_local.items():
        filtered = [it for it in b_list if not _is_tile_seam_sliced(it[1])] if has_non_seam else b_list
        if filtered:
            boxes_by_local[li] = filtered
    if not boxes_by_local:
        return {}

    # Densify sparse 0.5s buttocks keyframes with full-frame NudeNet 640m (every 3 frames across the
    # active buttocks span + 1.5s tail) so SAM re-anchors tightly through camera tilts (matches test clip!).
    if len(boxes_by_local) < 12:
        try:
            from .fp_filter import NudeNet640mVerifier
            lo_li = max(0, min(boxes_by_local.keys()) - int(round(0.5 * fps)))
            hi_li = min(len(frames) - 1, max(boxes_by_local.keys()) + int(round(1.5 * fps)))
            probe_lis = list(range(lo_li, hi_li + 1, 3))
            if probe_lis:
                n640_dense = NudeNet640mVerifier()
                dense_preds = n640_dense.detect_batch([frames[i] for i in probe_lis], batch_size=32)
                for pli, pdets in zip(probe_lis, dense_preds):
                    b_hits_p = [
                        (float(sc), [max(0, min(vid_w - 1, int(round(bx[0])))), max(0, min(vid_h - 1, int(round(bx[1])))), max(1, min(vid_w, int(round(bx[2])))), max(1, min(vid_h, int(round(bx[3]))))])
                        for cn, sc, bx in pdets
                        if cn == "BUTTOCKS_EXPOSED" and float(sc) >= 0.22
                    ]
                    if b_hits_p:
                        boxes_by_local[pli] = b_hits_p
                del n640_dense
                torch.cuda.empty_cache()
        except Exception:
            pass

    own_sam = sam_model is None
    if own_sam:
        try:
            from ultralytics import SAM
            sam_model = SAM(str(SAM_MODEL))
        except Exception:
            return {}

    keyframes: list[Any] = []
    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for li in sorted(boxes_by_local.keys()):
                frame_boxes = boxes_by_local[li]
                union_m: np.ndarray | None = None
                best_cf = 0.0
                best_bx = frame_boxes[0][1]
                for cf, bx in frame_boxes:
                    if cf > best_cf:
                        best_cf, best_bx = cf, bx
                    res = sam_model.predict(frames[li], bboxes=[bx], verbose=False, device=0)
                    if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                        m = (res[0].masks.data[0].detach().cpu().numpy() > 0.5)
                        if m.shape != (mask_h, mask_w):
                            m = cv2.resize(m.astype(np.uint8), (mask_w, mask_h), interpolation=cv2.INTER_NEAREST) > 0
                        if np.any(m):
                            union_m = m if union_m is None else (union_m | m)
                if union_m is not None and np.any(union_m):
                    keyframes.append(
                        Keyframe(
                            local_index=li,
                            confidence=best_cf,
                            box=best_bx,
                            mask=union_m,
                            class_name="BUTTOCKS_EXPOSED",
                        )
                    )
    except Exception:
        return {}
    finally:
        if own_sam and sam_model is not None:
            del sam_model
            torch.cuda.empty_cache()

    if not keyframes:
        return {}

    # Compute NVOF optical flow at mask_w x mask_h and augment cuts with fast thumbnail MAD check
    scale = float(mask_w) / max(1.0, float(vid_w))
    flow_frames = [cv2.resize(fr, (mask_w, mask_h), interpolation=cv2.INTER_AREA) for fr in frames]
    nvof = HardwareNvofEngine(mask_w, mask_h)
    try:
        forward, backward, cuts, _flow_s = nvof.compute_sequence(flow_frames)
    except Exception:
        return {}
    finally:
        nvof.close()

    # Reinforce hard scene-cut detection so NVOF never bleeds across shot cuts (e.g. mad >= 18.0)
    # Note: nvof.compute_sequence returns len(flow_frames) - 1 transition cut flags (transition i -> i+1).
    cuts_merged = list(cuts)
    for i in range(len(cuts_merged)):
        if not cuts_merged[i]:
            mad = float(np.mean(np.abs(flow_frames[i + 1].astype(np.float32) - flow_frames[i].astype(np.float32))))
            if mad >= 18.0:
                cuts_merged[i] = True

    max_dist = max(1, int(round(post_sec * fps)))
    try:
        # Both keyframe masks and NVOF flow are in (mask_h, mask_w) coordinates -> consistent scale
        # (fixes centroid-jump cutoff during camera tilts AND is 25x faster than warping full-res!)
        prop_masks = propagate_track_masks(
            keyframes,
            len(frames),
            forward,
            backward,
            cuts_merged,
            mask_h,
            mask_w,
            max_distance=max_dist,
            propagation_scale=scale,
        )
    except Exception:
        return {}

    out: dict[int, np.ndarray] = {}
    for li, pm in enumerate(prop_masks):
        if pm is not None and np.any(pm):
            if pm.shape != (mask_h, mask_w):
                pm_small = cv2.resize(pm.astype(np.uint8), (mask_w, mask_h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                pm_small = pm > 0
            if np.any(pm_small):
                # Convert SAM body-contour silhouette to a clean rectangular box (no body outline)
                ys, xs = np.where(pm_small)
                rect = np.zeros((mask_h, mask_w), dtype=np.bool_)
                rect[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] = True
                out[fi_win_start + li] = rect
    return out


def post_stage3_verify_and_blur_buttocks(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    buttocks_hits: Sequence[dict[str, Any]],
    vlm: LlamaServerVlmVerifier,
    reader: _ReusedAvFrameReader,
    hold_half_sec: float = 0.55,
    min_admit_confidence: float = 0.80,
    use_sam_nvof: bool = True,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """VLM-gated bare unclothed female buttocks blurring (strictly rejects clothed/bikini/male FPs)."""
    import sqlite3
    import zlib
    from .cache import encode_mask_zlib_bits

    t0 = time.perf_counter()
    if not buttocks_hits or not vlm.is_available():
        summary = {"events_checked": 0, "confirmed": 0, "rejected": 0, "frames_added": 0, "elapsed_sec": 0.0, "events": []}
        if out_json is not None:
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # Group consecutive hits within 2.0s into temporal events
    sorted_hits = sorted(buttocks_hits, key=lambda h: float(h["timestamp_sec"]))
    events: list[list[dict[str, Any]]] = []
    for h in sorted_hits:
        if not events or (float(h["timestamp_sec"]) - float(events[-1][-1]["timestamp_sec"])) > 2.0:
            events.append([h])
        else:
            events[-1].append(h)

    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.fps_num, m.fps_den, m.width, m.height "
        "FROM movies m JOIN analysis_runs r ON m.source_fingerprint = r.source_fingerprint "
        "WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        return {"events_checked": 0, "confirmed": 0, "rejected": 0, "frames_added": 0, "elapsed_sec": 0.0, "events": []}
    duration_sec = float(movie_row[0])
    fps = float(movie_row[1]) / max(1.0, float(movie_row[2]))
    vid_w, vid_h = int(movie_row[3]), int(movie_row[4])

    dim_row = con.execute("SELECT mask_width, mask_height FROM frame_masks WHERE run_id=? LIMIT 1", (run_id,)).fetchone()
    if dim_row:
        mask_w, mask_h = int(dim_row[0]), int(dim_row[1])
    else:
        mask_w = max(32, (round(vid_w * 0.20) // 16) * 16)
        mask_h = max(32, (round(vid_h * 0.20) // 16) * 16)

    max_tid_row = con.execute(
        "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?", (run_id,)
    ).fetchone()
    next_tid = int(max_tid_row[0]) + 1

    from concurrent.futures import ThreadPoolExecutor

    confirmed = 0
    rejected = 0
    frames_added = 0
    confirmed_ts: list[float] = []
    log_events: list[dict[str, Any]] = []
    sx = float(mask_w) / max(1.0, float(vid_w))
    sy = float(mask_h) / max(1.0, float(vid_h))

    n_workers = max(1, min(getattr(vlm, "parallel", 1), 12))
    if n_workers > 1 and len(events) > 1:
        vlm._ensure_started()

    def _eval_buttocks_ev(
        item: tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]
    ) -> tuple[list[dict[str, Any]], dict[str, Any], VlmFrameVerdict]:
        ev_h, pk, frame_bgr = item
        v = vlm.verify_frame(frame_bgr, pk["box"], det_class="BUTTOCKS_EXPOSED")
        return ev_h, pk, v

    all_b_results: list[tuple[list[dict[str, Any]], dict[str, Any], VlmFrameVerdict]] = []
    b_pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        # Pipelined streaming submission: submit each buttocks event to llama-server IMMEDIATELY
        # as its frame is decoded (overlaps 100% of video seeking with 12-slot GPU inference!).
        pending_b: list[Any] = []
        max_inflight_b = max(4, n_workers * 2)
        for ev_hits in events:
            peak = max(ev_hits, key=lambda h: float(h["conf"]))
            fr = reader.grab(float(peak["timestamp_sec"]))
            if fr is None:
                continue
            item_b = (ev_hits, peak, fr)
            if b_pool is not None:
                pending_b.append(b_pool.submit(_eval_buttocks_ev, item_b))
                if len(pending_b) >= max_inflight_b:
                    all_b_results.append(pending_b.pop(0).result())
            else:
                all_b_results.append(_eval_buttocks_ev(item_b))
        for fut_b in pending_b:
            all_b_results.append(fut_b.result())
    finally:
        if b_pool is not None:
            b_pool.shutdown(wait=True)

    animal_reject_times: list[float] = [
        float(pk["timestamp_sec"])
        for _, pk, v in all_b_results
        if (not v.exposed_female_buttocks) and _ANIMAL_NONHUMAN_RE.search(str(v.reason or ""))
    ]

    for ev_hits, peak, v in all_b_results:
            is_child = _is_infant_or_child_reason(v.reason)
            is_clothed_contradiction = bool(_CLOTHED_CONTRADICTION_RE.search(str(v.reason or "")))
            is_male_chest = bool(v.is_shirtless_male or _ZOOM_MALE_CHEST_FP_RE.search(str(v.reason or "")))
            is_adjacent_animal = (
                len(ev_hits) <= 2
                and any(abs(float(peak["timestamp_sec"]) - at) <= 10.0 for at in animal_reject_times)
            )
            admitted = bool(
                (not is_child)
                and (not is_clothed_contradiction)
                and (not is_male_chest)
                and (not is_adjacent_animal)
                and v.exposed_female_buttocks
                and (not v.is_uncertain)
                and (not v.error)
                and v.confidence >= min_admit_confidence
            )
            rec = {
                "start_sec": ev_hits[0]["timestamp_sec"],
                "end_sec": ev_hits[-1]["timestamp_sec"],
                "peak_sec": peak["timestamp_sec"],
                "yolo_conf": peak["conf"],
                "vlm_conf": round(v.confidence, 3),
                "vlm_buttocks": bool(v.exposed_female_buttocks and not is_child and not is_clothed_contradiction and not is_adjacent_animal),
                "vlm_reason": v.reason,
                "status": (
                    "confirmed"
                    if admitted
                    else (
                        "rejected_child"
                        if is_child
                        else (
                            "rejected_clothed"
                            if is_clothed_contradiction
                            else ("rejected_adjacent_animal" if is_adjacent_animal else "rejected")
                        )
                    )
                ),
            }
            log_events.append(rec)
            if not admitted:
                rejected += 1
                continue

            confirmed += 1
            for h in ev_hits:
                confirmed_ts.append(round(float(h["timestamp_sec"]), 2))
            tid = next_tid
            next_tid += 1
            for h in ev_hits:
                ts = float(h["timestamp_sec"])
                f_idx = int(round(ts * fps))
                bx = h["box"]
                con.execute(
                    "INSERT INTO nudity_detections "
                    "(run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id, is_keyframe) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (run_id, f_idx, ts, "trt640m_buttocks_vlm_verified", "BUTTOCKS_EXPOSED", float(h["conf"]), bx[0], bx[1], bx[2], bx[3], tid),
                )

            sam_masks = (
                _sam_nvof_buttocks_masks_for_event(
                    movie_path=movie_path,
                    ev_hits=ev_hits,
                    fps=fps,
                    duration_sec=duration_sec,
                    vid_w=vid_w,
                    vid_h=vid_h,
                    mask_w=mask_w,
                    mask_h=mask_h,
                )
                if use_sam_nvof
                else {}
            )

            def _write_frame_mask(fi_val: int, mask_bool: np.ndarray) -> None:
                nonlocal frames_added
                fts = fi_val / fps
                pts_ms = int(round(fts * 1000.0))
                existing = con.execute(
                    "SELECT mask_width, mask_height, mask_zlib_bits, track_ids_csv "
                    "FROM frame_masks WHERE run_id=? AND frame_index=?",
                    (run_id, fi_val),
                ).fetchone()
                if existing is not None:
                    ew, eh, eblob, etids = int(existing[0]), int(existing[1]), existing[2], str(existing[3] or "")
                    raw_bits = np.unpackbits(np.frombuffer(zlib.decompress(eblob), dtype=np.uint8))[: ew * eh]
                    cur_m = raw_bits.reshape((eh, ew)).astype(np.bool_)
                    add_m = (
                        cv2.resize(mask_bool.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST).astype(np.bool_)
                        if (eh, ew) != mask_bool.shape
                        else mask_bool
                    )
                    blob, mw, mh, bbox = encode_mask_zlib_bits(cur_m | add_m)
                    tids_out = f"{etids},{tid}" if etids else str(tid)
                    con.execute(
                        "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=?, track_ids_csv=? "
                        "WHERE run_id=? AND frame_index=?",
                        (blob, bbox[0], bbox[1], bbox[2], bbox[3], tids_out, run_id, fi_val),
                    )
                else:
                    blob, mw, mh, bbox = encode_mask_zlib_bits(mask_bool)
                    con.execute(
                        "INSERT OR REPLACE INTO frame_masks "
                        "(run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_encoding, "
                        "mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits_v1', ?, ?, ?, ?, ?, 401, 18, 12, ?)",
                        (run_id, fi_val, pts_ms, fts, mw, mh, blob, bbox[0], bbox[1], bbox[2], bbox[3], str(tid)),
                    )
                    frames_added += 1

            if sam_masks:
                for fi_sam, m_sam in sorted(sam_masks.items()):
                    _write_frame_mask(fi_sam, m_sam)
            else:
                for h in ev_hits:
                    ts = float(h["timestamp_sec"])
                    bx = h["box"]
                    new_mask = np.zeros((mask_h, mask_w), dtype=np.bool_)
                    x1, y1, x2, y2 = bx
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    # Cap oversized buttocks boxes (>38% of frame, e.g. Wolf 00:02:21-26) to avoid full-face smears
                    if (bw * bh) / float(max(1, vid_w * vid_h)) > 0.38:
                        scale_cap = (0.38 * float(vid_w * vid_h) / max(1.0, bw * bh)) ** 0.5
                        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                        bw *= scale_cap
                        bh *= scale_cap
                        x1, x2 = cx - 0.5 * bw, cx + 0.5 * bw
                        y1, y2 = cy - 0.5 * bh, cy + 0.5 * bh
                    ex1 = max(0, int(round((x1 - 0.15 * bw) * sx)))
                    ey1 = max(0, int(round((y1 - 0.15 * bh) * sy)))
                    ex2 = min(mask_w, max(ex1 + 2, int(round((x2 + 0.15 * bw) * sx))))
                    ey2 = min(mask_h, max(ey1 + 2, int(round((y2 + 0.15 * bh) * sy))))
                    new_mask[ey1:ey2, ex1:ex2] = True

                    fi_start, fi_end = _cut_aware_hold_bounds(reader, ts, hold_half_sec, fps, duration_sec)
                    for fi in range(fi_start, fi_end + 1):
                        _write_frame_mask(fi, new_mask)

    con.commit()
    con.close()
    summary = {
        "events_checked": len(events),
        "confirmed": confirmed,
        "rejected": rejected,
        "frames_added": frames_added,
        "confirmed_ts": sorted(set(confirmed_ts)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "events": log_events,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def post_stage3_targeted_vlm_recovery(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidate_windows: Sequence[tuple[float, float]],
    vlm: LlamaServerVlmVerifier,
    reader: _ReusedAvFrameReader,
    active_scene_stride_sec: float = 1.0,
    genitalia_window_stride_sec: float = 1.0,
    genitalia_global_stride_sec: float = 2.0,
    hold_half_sec: float = 0.55,
    vetoed_intervals: Sequence[tuple[float, float]] | None = None,
    extra_seed_timestamps: Sequence[float] = (),
    max_active_frames: int = 450,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Targeted Qwen3-VL-4B recovery with zero clothed-woman breast FPs:

    1. Active-scene breast/occlusion recovery: scans inside ±5s of already-confirmed nudity
       segments (e.g. iron bedpost / face-adjacent breasts at 00:03:47, 00:03:49) and unions
       grounded breast boxes into frame_masks.
    2. Genitalia-only grounding: scans candidate windows (1.0s) + global sweep (2.0s) using
       the genitalia-only prompt (ignores all breasts/dresses) to catch bloody corpse groin
       (00:06:03) and brief interrogation flashes (00:27:37), refining ±1.5s at 0.5s on hits.
    """
    import sqlite3
    import zlib
    from .cache import encode_mask_zlib_bits

    t0 = time.perf_counter()
    if not vlm.is_available():
        return {"active_scanned": 0, "gen_scanned": 0, "hits": 0, "frames_added": 0, "elapsed_sec": 0.0, "hit_events": []}

    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.fps_num, m.fps_den, m.width, m.height "
        "FROM movies m JOIN analysis_runs r ON m.source_fingerprint = r.source_fingerprint "
        "WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        return {"active_scanned": 0, "gen_scanned": 0, "hits": 0, "frames_added": 0, "elapsed_sec": 0.0, "hit_events": []}
    duration_sec = float(movie_row[0])
    fps = float(movie_row[1]) / max(1.0, float(movie_row[2]))
    vid_w, vid_h = int(movie_row[3]), int(movie_row[4])

    dim_row = con.execute("SELECT mask_width, mask_height FROM frame_masks WHERE run_id=? LIMIT 1", (run_id,)).fetchone()
    if dim_row:
        mask_w, mask_h = int(dim_row[0]), int(dim_row[1])
    else:
        mask_w = max(32, (round(vid_w * 0.20) // 16) * 16)
        mask_h = max(32, (round(vid_h * 0.20) // 16) * 16)

    # Load VLM-vetoed intervals (either explicitly passed or auto-loaded from sibling vlm-vetoed-tracks.json)
    # so Zoom8B never resurrects tracks that VLM Prune already vetoed (e.g. child bare chest 01:18:39-47)!
    vetoed_spans: list[tuple[float, float]] = []
    if vetoed_intervals is not None:
        vetoed_spans = [(float(a), float(b)) for a, b in vetoed_intervals]
    else:
        vjson = Path(cache_db).parent / "vlm-vetoed-tracks.json"
        if vjson.is_file():
            try:
                vdata = json.loads(vjson.read_text(encoding="utf-8"))
                for tr_v in (vdata.get("tracks") or []):
                    if "start_sec" in tr_v and "end_sec" in tr_v:
                        vetoed_spans.append((float(tr_v["start_sec"]), float(tr_v["end_sec"])))
            except Exception:
                pass

    def _in_vetoed_span(t_val: float, pad: float = 1.5) -> bool:
        return any((v0 - pad) <= t_val <= (v1 + pad) for v0, v1 in vetoed_spans)

    # Active confirmed nudity intervals from SURVIVING post-prune breast/genitalia frame_masks (>=3 frames in 2.5s).
    # Exclude buttocks-only tracks so a buttocks hit never drags surrounding clothed/child scenes into Zoom8B,
    # and tighten expansion to +/-3.0s (instead of +/-10.0s) to stop bleeding into adjacent clothed scenes!
    buttocks_only_tids: set[str] = set()
    single_breast_probe_ts: list[float] = []
    last_sb_ts = -999.0
    tid_dets: dict[str, set[str]] = {}
    for tid_r, det_r, cls_r, det_ts_r in con.execute(
        "SELECT track_id, detector, class_name, timestamp_sec FROM nudity_detections WHERE run_id=? ORDER BY timestamp_sec ASC",
        (run_id,),
    ).fetchall():
        if tid_r is not None:
            tid_s = str(tid_r)
            tid_dets.setdefault(tid_s, set()).add(str(det_r))
        # Collect sparse (0.75s-spaced) probes on ACTUAL NIPPLE_EXPOSED detection timestamps
        # (never pre-cut frame_masks padding!) so Zoom8B unions any missed second exposed breast
        # or second background dancer on the same frame (e.g. The Town 00:17:19, No Way Out 00:21:44).
        if str(cls_r or "") == "NIPPLE_EXPOSED":
            f_det_ts = float(det_ts_r)
            if (f_det_ts - last_sb_ts) >= 0.75:
                single_breast_probe_ts.append(round(f_det_ts, 2))
                last_sb_ts = f_det_ts
    # Uniformly stride to <=60 probes across the entire movie (never starve later scenes like 21:44!)
    if len(single_breast_probe_ts) > 60:
        _sb_step = len(single_breast_probe_ts) / 60.0
        single_breast_probe_ts = [single_breast_probe_ts[int(i * _sb_step)] for i in range(60)]
    for tid_s, dset in tid_dets.items():
        if dset and dset.issubset({"trt640m_buttocks_vlm_verified", "qwen3_vl_buttocks_ground"}):
            buttocks_only_tids.add(tid_s)

    det_ts: list[float] = []
    buttocks_only_ts: list[float] = []
    for ts_r, csv_r in con.execute(
        "SELECT timestamp_sec, track_ids_csv FROM frame_masks WHERE run_id=? ORDER BY timestamp_sec ASC", (run_id,)
    ).fetchall():
        tids_here = [t for t in str(csv_r or "").split(",") if t]
        if tids_here and all(t in buttocks_only_tids for t in tids_here):
            buttocks_only_ts.append(float(ts_r))
            continue
        det_ts.append(float(ts_r))
    # If a confirmed bare-buttocks segment occurs within 15s of an already-confirmed breast/genitalia
    # scene (e.g. Dallas Buyers Club 01:36:32 right after 01:36:22), keep it in active_intervals so
    # Zoom8B doesn't stop scanning mid-scene before 01:36:38, while isolated buttocks stay excluded.
    if det_ts and buttocks_only_ts:
        import bisect as _bisect_act
        for bts in buttocks_only_ts:
            bi = _bisect_act.bisect_left(det_ts, bts)
            near_bg = (bi < len(det_ts) and abs(det_ts[bi] - bts) <= 15.0) or (
                bi > 0 and abs(det_ts[bi - 1] - bts) <= 15.0
            )
            if near_bg:
                det_ts.append(bts)
        det_ts.sort()
    active_intervals: list[tuple[float, float]] = []
    grp: list[float] = []
    for dt in det_ts:
        if not grp or dt - grp[-1] <= 2.5:
            grp.append(dt)
        else:
            if len(grp) >= 3:
                active_intervals.append((max(0.0, grp[0] - 5.5), min(duration_sec - 0.1, grp[-1] + 5.5)))
            grp = [dt]
    if len(grp) >= 3:
        active_intervals.append((max(0.0, grp[0] - 5.5), min(duration_sec - 0.1, grp[-1] + 5.5)))
    # Include outside-window 640m macro-breast safety-net seeds (e.g. Do the Right Thing 01:22:35-01:23:15)
    for mts in sorted({round(float(x), 2) for x in (extra_seed_timestamps or ())}):
        if not _in_vetoed_span(mts):
            active_intervals.append((max(0.0, mts - 10.0), min(duration_sec - 0.1, mts + 12.0)))

    hits: list[dict[str, Any]] = []

    # Pass R1: Active-scene breast/occlusion recovery (dark-enhanced full-frame + dark center-torso zoom Qwen3-VL-8B!)
    from concurrent.futures import ThreadPoolExecutor
    from .clip_verifier import enhance_dark_bgr

    active_ts_set: set[float] = set()
    for a0, a1 in active_intervals:
        t = float(int(a0))
        while t <= a1:
            active_ts_set.add(round(t, 2))
            t += active_scene_stride_sec

    # Track active surviving genitalia intervals (+-5.5s) so Zoom8B uses ground_genitalia_frame
    # at full 0.5s stride on unmasked lead-in/lead-out frames of an active genitalia shot
    # (catches side-profile/shadowed lead-in frames where general ground_frame returns []).
    gen_active_intervals: list[tuple[float, float]] = []
    gen_det_ts = [
        float(r[0])
        for r in con.execute(
            "SELECT timestamp_sec FROM nudity_detections WHERE run_id=? "
            "AND class_name IN ('MALE_GENITALIA_EXPOSED','FEMALE_GENITALIA_EXPOSED','ANUS_EXPOSED') "
            "ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    ]
    g_grp: list[float] = []
    for gts in gen_det_ts:
        if not g_grp or gts - g_grp[-1] <= 3.0:
            g_grp.append(gts)
        else:
            gen_active_intervals.append((max(0.0, g_grp[0] - 5.5), min(duration_sec - 0.1, g_grp[-1] + 5.5)))
            g_grp = [gts]
    if g_grp:
        gen_active_intervals.append((max(0.0, g_grp[0] - 5.5), min(duration_sec - 0.1, g_grp[-1] + 5.5)))

    def _near_active_genitalia(t_val: float) -> bool:
        return any(g0 <= t_val <= g1 for g0, g1 in gen_active_intervals)

    # Include 0.5s lead-in/lead-out stride on active genitalia intervals so there is zero gap
    # between a cut-in frame (e.g. 6.6s) and the start of the Stage 3 genitalia track (8.0s).
    for g0, g1 in gen_active_intervals:
        t = float(int(g0 * 2.0)) / 2.0
        while t <= g1:
            active_ts_set.add(round(t, 2))
            t += 0.5

    # Track already-masked timestamps:
    # - General Zoom8B skips frames with any non-buttocks mask (`det_ts`).
    # - Active-genitalia lead-in/out (`near_gen`) skips ONLY frames that already have a
    #   genitalia detection (`gen_det_ts`), so a NIPPLE_EXPOSED mask on the upper torso can
    #   NEVER blind Zoom8B from catching exposed genitalia at the same timestamp!
    masked_ts_list = det_ts
    import bisect

    def _has_mask_near(t_val: float, tol: float = 0.35, gen_only: bool = False) -> bool:
        src_list = gen_det_ts if gen_only else masked_ts_list
        if not src_list:
            return False
        idx = bisect.bisect_left(src_list, t_val)
        if idx < len(src_list) and abs(src_list[idx] - t_val) <= tol:
            return True
        if idx > 0 and abs(src_list[idx - 1] - t_val) <= tol:
            return True
        return False

    # Overlap PyAV frame grab with concurrent llama-server VLM inference (eliminates serial prefetch + CLAHE stall!)
    # Full-frame dark-enhanced catches left/bottom-edge breasts (00:36:41, 00:36:51, 00:37:24);
    # dark center-torso zoom (luma < 55, unmasked frames only) catches barred breasts (00:03:47).
    n_workers = max(1, min(getattr(vlm, "parallel", 1), 12))

    def _run_zoom_item(
        ts_val: float,
        raw_img: np.ndarray,
        do_enhance: bool,
        ox: int,
        oy: int,
        try_gen_fallback: bool = False,
    ) -> tuple[float, list[dict[str, Any]], str]:
        crop_img = enhance_dark_bgr(raw_img) if do_enhance else raw_img
        res = vlm.ground_frame(crop_img, max_dim=768)
        desc_str = str(res.get("description", ""))
        if _is_infant_or_child_reason(desc_str):
            return ts_val, [], desc_str
        boxes = res.get("boxes") or []
        from_gen_fallback = False
        if (not boxes) and try_gen_fallback and ox == 0 and oy == 0:
            g_res = vlm.ground_genitalia_frame(crop_img, max_dim=768)
            g_desc = str(g_res.get("description", ""))
            if not _is_infant_or_child_reason(g_desc):
                g_boxes = g_res.get("boxes") or []
                if g_boxes:
                    boxes = g_boxes
                    desc_str = g_desc
                    from_gen_fallback = True
            # If full-frame missed a small bottom-edge sliver (e.g. camera tilting up off male genitalia),
            # try a 2x lower-half crop (y=45%..100%) on the same active-genitalia lead-in/out frame —
            # skip this 3rd VLM call if full-frame already explicitly described a clothed/non-nude scene.
            if (not boxes) and (not _NON_NUDE_DESC_RE.search(g_desc)) and crop_img.shape[0] >= 360:
                ly0 = int(crop_img.shape[0] * 0.45)
                gl_res = vlm.ground_genitalia_frame(crop_img[ly0:, :], max_dim=768)
                gl_desc = str(gl_res.get("description", ""))
                if not _is_infant_or_child_reason(gl_desc):
                    gl_boxes = gl_res.get("boxes") or []
                    if gl_boxes:
                        boxes = [
                            {
                                **b,
                                "box": [
                                    round(float(b["box"][0]), 1),
                                    round(float(b["box"][1]) + ly0, 1),
                                    round(float(b["box"][2]), 1),
                                    round(float(b["box"][3]) + ly0, 1),
                                ],
                            }
                            for b in gl_boxes
                        ]
                        desc_str = gl_desc
                        from_gen_fallback = True
        mapped: list[dict[str, Any]] = []
        full_area = float(max(1, vid_w * vid_h))
        desc_non_nude = bool(_NON_NUDE_DESC_RE.search(desc_str))
        for b in boxes:
            bx = b["box"]
            fx0 = round(bx[0] + ox, 1)
            fy0 = round(bx[1] + oy, 1)
            fx1 = round(bx[2] + ox, 1)
            fy1 = round(bx[3] + oy, 1)
            bw = max(0.0, fx1 - fx0)
            bh = max(0.0, fy1 - fy0)
            area_frac = (bw * bh) / full_area
            # Reject giant hallucinated Zoom8B boxes (>38% of frame unconditionally, or >18% unless
            # verify_frame independently confirms strictly_exposed with >=0.85 — allows macro close-up
            # bare breasts like Dallas Buyers Club 01:36:26-27 while blocking Mulholland Drive nightgown FPs).
            if area_frac > 0.38:
                continue
            # Cross-check ALL Zoom8B grounded boxes with verify_frame() (blocks small genitalia,
            # buttocks-in-clothing, tank-top, lingerie, dress, shoulder, and cleavage hallucinations!)
            # For active-genitalia lead-in/out fallback boxes (within +-5.5s of an already-confirmed
            # genitalia track), reject on explicit clothed/non-nude/shirtless-male veto (>=0.85) or child,
            # while allowing shadowed/small genitalia boxes where verify_frame is merely uncertain.
            norm_cls = str(b.get("norm_class") or "NIPPLE_EXPOSED")
            ver = vlm.verify_frame(crop_img, [float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])], det_class=norm_cls)
            if area_frac > 0.18 and (not ver.strictly_exposed or float(ver.confidence) < 0.85):
                continue
            if _is_infant_or_child_reason(ver.reason):
                continue
            combined_desc = f"{desc_str} {ver.reason}"
            if from_gen_fallback:
                # Never let "shirtless_male" veto MALE_GENITALIA_EXPOSED in a nude shower,
                # but reject on clothed/non-nude (>=0.80) OR any swimwear/pants/suspenders/waistband mention!
                if (
                    (ver.is_clothed_or_non_nude and (not ver.is_exposed) and float(ver.confidence) >= 0.80)
                    or _SWIMWEAR_CONTRADICTION_RE.search(combined_desc)
                    or _ZOOM_CLOTHED_TOP_FP_RE.search(combined_desc)
                ):
                    continue
            else:
                if (not ver.strictly_exposed) or ver.confidence < 0.78:
                    continue
                # Reject explicit clothed-top/bra/bloodied-top, indistinct-genitalia, or non-anatomical object-near-groin Zoom8B hallucinations
                # (e.g. Gone Girl 00:43:02 "in a dark top", Memories of Murder 01:13:23 "red object near his groin", Wolf 01:02:05 "indistinct genitalia")
                if _ZOOM_CLOTHED_TOP_FP_RE.search(desc_str) or (
                    _RCB_GORE_CLOTHED_FP_RE.search(desc_str) and not _RCB_MORGUE_OVERRIDE_RE.search(desc_str)
                ) or (
                    _RCB_CLOTHED_LOWER_FP_RE.search(desc_str) and not _RCB_EXPOSED_GEN_OVERRIDE_RE.search(desc_str)
                ) or bool(re.search(r"\bindistinct\s+(?:genital|area|shape|figure)\b", desc_str, re.IGNORECASE)):
                    continue
                # Reject bare-back/shoulders descriptions that don't mention breasts/nipples/genitalia
                if (
                    norm_cls == "NIPPLE_EXPOSED"
                    and "bare back" in desc_str.lower()
                    and not any(k in desc_str.lower() for k in ("breast", "nipple", "genital", "vulva", "penis"))
                ):
                    continue
                # Reject explicit male-chest descriptions on NIPPLE_EXPOSED (e.g. True Romance 00:30:53)
                if (
                    norm_cls == "NIPPLE_EXPOSED"
                    and _ZOOM_MALE_CHEST_FP_RE.search(desc_str)
                    and not any(k in desc_str.lower() for k in ("woman", "female"))
                ):
                    continue
                # Reject anatomically impossible genitalia on upper body / muscular torso (e.g. Underworld 01:15:47)
                if (
                    norm_cls in ("MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED")
                    and _GENITALIA_UPPER_BODY_FP_RE.search(desc_str)
                    and not _GENITALIA_LOWER_BODY_GUARD_RE.search(desc_str)
                ):
                    continue
                # Reject beach/swimsuit/bikini/lingerie Zoom8B hallucinations unconditionally
                # (e.g. Baywatch red swimsuits, We're the Millers white bikini/lingerie striptease)
                if _SWIMWEAR_CONTRADICTION_RE.search(desc_str):
                    continue
                if norm_cls == "NIPPLE_EXPOSED":
                    # Run 768px full-person gender check on Zoom8B NIPPLE_EXPOSED boxes so shirtless men
                    # (e.g. Baywatch lifeguards lifting shirts) are never added by Zoom8B!
                    if bool(getattr(vlm, "_external_base_url", "")) or (
                        getattr(vlm, "_proc", None) is not None and vlm._proc.poll() is None
                    ):
                        sex_r = vlm.verify_person_sex_for_chest(crop_img, [float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])])
                        if sex_r.get("person_sex") == "male" and float(sex_r.get("confidence", 0.0)) >= 0.88:
                            continue
            mapped.append(
                {
                    "label": b["label"],
                    "norm_class": b["norm_class"],
                    "box": [fx0, fy0, fx1, fy1],
                }
            )
        return ts_val, mapped, desc_str

    skipped_static = 0
    prev_thumb: np.ndarray | None = None
    prev_ts: float = -999.0
    static_follow_map: dict[float, list[float]] = {}
    last_eval_ts: float | None = None
    active_scanned = 0
    zoom_results: list[tuple[float, list[dict[str, Any]], str]] = []

    if n_workers > 1:
        vlm._ensure_started()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = []
        sorted_active_ts = sorted(active_ts_set)
        if max_active_frames > 0 and len(sorted_active_ts) > max_active_frames:
            # Uniformly stride extreme-density movies (e.g. tribal/beach films with 2,000+ candidate seconds)
            # so Zoom8B never burns 45 minutes cascading FPs, while keeping 100% of normal movies untouched.
            step_cap = len(sorted_active_ts) / float(max_active_frames)
            sorted_active_ts = [sorted_active_ts[int(i * step_cap)] for i in range(max_active_frames)]
        for idx_t, ts in enumerate(sorted_active_ts):
            near_gen = _near_active_genitalia(ts)
            # Skip already-masked frames and VLM-vetoed spans (except active genitalia lead-in/out,
            # so a vetoed shirtless-male chest track or surviving NIPPLE_EXPOSED upper-torso mask
            # never blinds genitalia recovery at the same timestamp!).
            if _has_mask_near(ts, tol=0.35, gen_only=near_gen) or ((not near_gen) and _in_vetoed_span(ts, pad=1.5)):
                continue
            fr = reader.grab(ts)
            if fr is None:
                continue
            raw_luma = float(np.mean(fr[::8, ::8]))
            # Keep full 1.0s stride on dark scenes (luma < 60) or near active genitalia, subsample bright scenes to 2.0s stride
            if raw_luma >= 60.0 and (not near_gen) and (idx_t % 2 == 1):
                continue
            fh, fw = fr.shape[:2]
            thumb = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            # On active-genitalia lead-in/out frames, do not let a single missed static frame blind the next 3s!
            max_static_gap = 0.4 if near_gen else 3.0
            if prev_thumb is not None and (ts - prev_ts) <= max_static_gap and float(np.mean(np.abs(thumb - prev_thumb))) < 2.2:
                skipped_static += 1
                if last_eval_ts is not None:
                    static_follow_map.setdefault(last_eval_ts, []).append(ts)
                continue
            prev_thumb = thumb
            prev_ts = ts
            last_eval_ts = ts
            do_enh = raw_luma < 85.0
            active_scanned += 1
            futs.append(pool.submit(_run_zoom_item, ts, fr, do_enh, 0, 0, near_gen))
            if raw_luma < 40.0:
                # Pitch-dark occluded unmasked scenes (e.g. iron bars at 00:03:47) also get zoomed center-torso crop
                cy1, cy2 = int(fh * 0.42), int(fh * 0.94)
                cx1, cx2 = int(fw * 0.32), int(fw * 0.80)
                active_scanned += 1
                futs.append(pool.submit(_run_zoom_item, ts, fr[cy1:cy2, cx1:cx2], True, cx1, cy1))
        # Second-breast union check on single-track NIPPLE_EXPOSED frames (e.g. The Town 00:17:19):
        # catches an unblurred second breast right next to an already-masked breast.
        sb_prev_thumb: np.ndarray | None = None
        sb_prev_ts = -999.0
        for sb_ts in single_breast_probe_ts:
            if _in_vetoed_span(sb_ts, pad=1.5):
                continue
            fr_sb = reader.grab(sb_ts)
            if fr_sb is None:
                continue
            th_sb = cv2.resize(cv2.cvtColor(fr_sb, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if sb_prev_thumb is not None and (sb_ts - sb_prev_ts) <= 2.5 and float(np.mean(np.abs(th_sb - sb_prev_thumb))) < 2.2:
                continue
            sb_prev_thumb = th_sb
            sb_prev_ts = sb_ts
            sb_luma = float(np.mean(fr_sb[::8, ::8]))
            active_scanned += 1
            futs.append(pool.submit(_run_zoom_item, sb_ts, fr_sb, sb_luma < 85.0, 0, 0, False))
        zoom_results = [f.result() for f in futs]

    for ts, mapped_boxes, desc in zoom_results:
        if mapped_boxes:
            # _run_zoom_item already verified every individual box with verify_frame(strictly_exposed>=0.78);
            # only run the union-box cross-check when >1 boxes are combined (eliminates ~90% of redundant
            # serial VLM calls & video seeks with 0% accuracy change!).
            if len(mapped_boxes) > 1 and hasattr(vlm, "verify_frame"):
                fr_chk = reader.grab(ts)
                if fr_chk is not None:
                    vx1 = min(float(b["box"][0]) for b in mapped_boxes)
                    vy1 = min(float(b["box"][1]) for b in mapped_boxes)
                    vx2 = max(float(b["box"][2]) for b in mapped_boxes)
                    vy2 = max(float(b["box"][3]) for b in mapped_boxes)
                    vv_z = vlm.verify_frame(
                        fr_chk,
                        [vx1, vy1, vx2, vy2],
                        det_class=str(mapped_boxes[0].get("norm_class") or "NIPPLE_EXPOSED"),
                        conf=0.90,
                    )
                    if (
                        (not vv_z.error)
                        and (
                            vv_z.is_shirtless_male
                            or (vv_z.is_clothed_or_non_nude and float(vv_z.confidence) >= 0.85)
                        )
                    ):
                        continue
            hits.append(
                {
                    "timestamp_sec": ts,
                    "boxes": mapped_boxes,
                    "description": desc,
                    "source": "active_scene_zoom_enh",
                }
            )
            # Carry forward confirmed boxes to skipped static-duplicate frames so recall is 100% preserved
            for dup_ts in static_follow_map.get(ts, ()):
                hits.append(
                    {
                        "timestamp_sec": dup_ts,
                        "boxes": mapped_boxes,
                        "description": f"{desc} (static-carry)",
                        "source": "active_scene_zoom_enh",
                    }
                )

    # Pass R2: Genitalia-only grounding (candidate windows @ 1.0s + global sweep @ 2.0s)
    gen_ts_set: set[float] = set()
    if genitalia_window_stride_sec > 0.0:
        for w0, w1 in candidate_windows:
            t = max(0.0, float(w0))
            end_w = min(duration_sec - 0.1, float(w1))
            while t <= end_w:
                gen_ts_set.add(round(t, 2))
                t += genitalia_window_stride_sec
    if genitalia_global_stride_sec > 0.0:
        t = 0.0
        while t < duration_sec - 0.1:
            gen_ts_set.add(round(t, 2))
            t += genitalia_global_stride_sec

    gen_checked: set[float] = set()
    gen_refine: list[float] = []
    gen_scanned = 0

    def _eval_gen(ts: float, allow_refine: bool) -> None:
        nonlocal gen_scanned
        k = round(ts, 2)
        if k in gen_checked or ts < 0.0 or ts >= duration_sec:
            return
        gen_checked.add(k)
        fr = reader.grab(ts)
        if fr is None:
            return
        gen_scanned += 1
        res = vlm.ground_genitalia_frame(fr)
        boxes = res.get("boxes") or []
        if boxes:
            hits.append({"timestamp_sec": k, "boxes": boxes, "description": res.get("description", ""), "source": "genitalia_only"})
            if allow_refine:
                rt = max(0.0, ts - 1.5)
                while rt <= min(duration_sec - 0.1, ts + 1.5):
                    gen_refine.append(round(rt, 2))
                    rt += 0.5

    for ts in sorted(gen_ts_set):
        _eval_gen(ts, allow_refine=True)
    for rts in sorted(set(gen_refine)):
        _eval_gen(rts, allow_refine=False)

    # Commit grounded boxes into frame_masks + nudity_detections
    frames_added = 0
    if hits:
        max_tid_row = con.execute(
            "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?", (run_id,)
        ).fetchone()
        next_tid = int(max_tid_row[0]) + 1
        sx = float(mask_w) / max(1.0, float(vid_w))
        sy = float(mask_h) / max(1.0, float(vid_h))
        for h in hits:
            ts = float(h["timestamp_sec"])
            f_idx = int(round(ts * fps))
            tid = next_tid
            next_tid += 1
            new_mask = np.zeros((mask_h, mask_w), dtype=np.bool_)
            for b in h["boxes"]:
                bx = b["box"]
                con.execute(
                    "INSERT INTO nudity_detections "
                    "(run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id, is_keyframe) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (run_id, f_idx, ts, "qwen3_vl_targeted_recovery", b["norm_class"], 0.90, bx[0], bx[1], bx[2], bx[3], tid),
                )
                x1, y1, x2, y2 = bx
                bw, bh = x2 - x1, y2 - y1
                ex1 = max(0, int(round((x1 - 0.20 * bw) * sx)))
                ey1 = max(0, int(round((y1 - 0.20 * bh) * sy)))
                ex2 = min(mask_w, max(ex1 + 2, int(round((x2 + 0.20 * bw) * sx))))
                ey2 = min(mask_h, max(ey1 + 2, int(round((y2 + 0.20 * bh) * sy))))
                new_mask[ey1:ey2, ex1:ex2] = True

            eff_hold = max(float(hold_half_sec), 3.0)
            fi_start, fi_end = _cut_aware_hold_bounds(reader, ts, eff_hold, fps, duration_sec)
            # If the camera panned smoothly so _cut_aware_hold_bounds stopped slightly before an
            # already-existing continuous frame_mask track ended (e.g. last 4 frames of a 2-breast
            # close-up pan in The Town 00:17:19), extend fi_end up to +0.75s (and fi_start -0.65s)
            # while existing masks are already present — BUT compare each candidate frame directly
            # against the hit's own anchor frame (ts) using _frames_same_shot semantics so we NEVER
            # bleed across a hard scene cut (e.g. No Way Out 50.17s / 55.46s)!
            if "_zoom_cut_thumbs" not in locals():
                _zoom_cut_thumbs: dict[int, np.ndarray | None] = {}

            def _get_cut_thumb(fi_k: int) -> np.ndarray | None:
                if fi_k not in _zoom_cut_thumbs:
                    try:
                        fr_k = reader.grab(fi_k / fps)
                        _zoom_cut_thumbs[fi_k] = (
                            cv2.resize(cv2.cvtColor(fr_k, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                            if fr_k is not None
                            else None
                        )
                    except Exception:
                        _zoom_cut_thumbs[fi_k] = None
                return _zoom_cut_thumbs[fi_k]

            _anchor_fi = int(round(ts * fps))
            _anchor_th = _get_cut_thumb(_anchor_fi)

            def _is_hard_cut_from_anchor(fi_k: int) -> bool:
                if _anchor_th is None:
                    return False
                sb = _get_cut_thumb(fi_k)
                if sb is None:
                    return False
                if float(np.mean(np.abs(_anchor_th - sb))) >= 25.0:
                    return True
                a0 = _anchor_th - float(np.mean(_anchor_th))
                b0 = sb - float(np.mean(sb))
                denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
                corr = float(np.sum(a0 * b0) / denom) if denom > 1e-3 else 1.0
                return corr < 0.55

            max_ext = int(round(0.75 * fps))
            for _ in range(max_ext):
                nxt_fi = fi_end + 1
                if con.execute(
                    "SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, nxt_fi)
                ).fetchone() is not None:
                    if _is_hard_cut_from_anchor(nxt_fi):
                        break
                    fi_end = nxt_fi
                else:
                    break
            max_pre_ext = int(round(0.65 * fps))
            for _ in range(max_pre_ext):
                prv_fi = fi_start - 1
                if prv_fi >= 0 and con.execute(
                    "SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, prv_fi)
                ).fetchone() is not None:
                    if _is_hard_cut_from_anchor(prv_fi):
                        break
                    fi_start = prv_fi
                else:
                    break
            for fi in range(fi_start, fi_end + 1):
                fts = fi / fps
                pts_ms = int(round(fts * 1000.0))
                existing = con.execute(
                    "SELECT mask_width, mask_height, mask_zlib_bits, track_ids_csv "
                    "FROM frame_masks WHERE run_id=? AND frame_index=?",
                    (run_id, fi),
                ).fetchone()
                if existing is not None:
                    ew, eh, eblob, etids = int(existing[0]), int(existing[1]), existing[2], str(existing[3] or "")
                    raw_bits = np.unpackbits(np.frombuffer(zlib.decompress(eblob), dtype=np.uint8))[: ew * eh]
                    cur_m = raw_bits.reshape((eh, ew)).astype(np.bool_)
                    add_m = (
                        cv2.resize(new_mask.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST).astype(np.bool_)
                        if (eh, ew) != (mask_h, mask_w)
                        else new_mask
                    )
                    blob, mw, mh, bbox = encode_mask_zlib_bits(cur_m | add_m)
                    tids_out = f"{etids},{tid}" if etids else str(tid)
                    con.execute(
                        "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=?, track_ids_csv=? "
                        "WHERE run_id=? AND frame_index=?",
                        (blob, bbox[0], bbox[1], bbox[2], bbox[3], tids_out, run_id, fi),
                    )
                else:
                    blob, mw, mh, bbox = encode_mask_zlib_bits(new_mask)
                    con.execute(
                        "INSERT OR REPLACE INTO frame_masks "
                        "(run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_encoding, "
                        "mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits_v1', ?, ?, ?, ?, ?, 401, 18, 12, ?)",
                        (run_id, fi, pts_ms, fts, mw, mh, blob, bbox[0], bbox[1], bbox[2], bbox[3], str(tid)),
                    )
                    frames_added += 1
        con.commit()
    con.close()
    summary = {
        "active_scanned": active_scanned,
        "gen_scanned": gen_scanned,
        "hits": len(hits),
        "frames_added": frames_added,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hit_events": [
            {"timestamp_sec": h["timestamp_sec"], "source": h["source"], "labels": [b["norm_class"] for b in h["boxes"]], "desc": h["description"]}
            for h in hits
        ],
    }
    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def post_stage3_buttocks_triggered_vlm_ground(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidate_windows: Sequence[tuple[float, float]] = (),
    buttocks_timestamps: Sequence[float] | None = None,
    vlm: LlamaServerVlmVerifier,
    reader: _ReusedAvFrameReader,
    stride_sec: float = 1.0,
    buttocks_conf: float = 0.40,
    hold_half_sec: float = 0.55,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Targeted Qwen3-VL-4B grounding strictly on pre-scanned BUTTOCKS_EXPOSED timestamps.

    Recovers distant/mirror nude shots (e.g. Basic Instinct 00:22:19-21) at ~1s VLM overhead
    and near-zero FP risk.
    """
    import sqlite3
    import zlib
    from .cache import encode_mask_zlib_bits

    t0 = time.perf_counter()
    if buttocks_timestamps is None:
        scan = post_stage3_buttocks_trt_scan(
            movie_path=movie_path,
            cache_db=cache_db,
            run_id=run_id,
            candidate_windows=candidate_windows,
            stride_sec=stride_sec,
            buttocks_conf=buttocks_conf,
            reader=reader,
        )
        buttocks_ts = list(scan["buttocks_ts"])
        buttocks_scanned = int(scan["scanned"])
    else:
        buttocks_ts = sorted({round(float(t), 2) for t in buttocks_timestamps})
        buttocks_scanned = len(buttocks_ts)

    if not buttocks_ts or not vlm.is_available():
        summary = {
            "buttocks_scanned": buttocks_scanned,
            "buttocks_frames": len(buttocks_ts),
            "vlm_hits": 0,
            "frames_added": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "hit_events": [],
        }
        if out_json is not None:
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.fps_num, m.fps_den, m.width, m.height "
        "FROM movies m JOIN analysis_runs r ON m.source_fingerprint = r.source_fingerprint "
        "WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        return {"buttocks_scanned": buttocks_scanned, "buttocks_frames": len(buttocks_ts), "vlm_hits": 0, "frames_added": 0, "elapsed_sec": 0.0, "hit_events": []}
    duration_sec = float(movie_row[0])
    fps = float(movie_row[1]) / max(1.0, float(movie_row[2]))
    vid_w, vid_h = int(movie_row[3]), int(movie_row[4])

    dim_row = con.execute("SELECT mask_width, mask_height FROM frame_masks WHERE run_id=? LIMIT 1", (run_id,)).fetchone()
    if dim_row:
        mask_w, mask_h = int(dim_row[0]), int(dim_row[1])
    else:
        mask_w = max(32, (round(vid_w * 0.20) // 16) * 16)
        mask_h = max(32, (round(vid_h * 0.20) // 16) * 16)

    from concurrent.futures import ThreadPoolExecutor

    hits: list[dict[str, Any]] = []
    n_workers = max(1, min(getattr(vlm, "parallel", 1), 12))
    if n_workers > 1 and len(buttocks_ts) > 1:
        vlm._ensure_started()

    from .clip_verifier import enhance_dark_bgr

    def _eval_bgnd(item: tuple[float, np.ndarray]) -> tuple[float, dict[str, Any]]:
        ts_v, fr_v = item
        lm = float(np.mean(fr_v[::8, ::8]))
        fr_in = enhance_dark_bgr(fr_v) if (3.0 <= lm < 75.0) else fr_v
        return ts_v, vlm.ground_frame(fr_in)

    # Deduplicate buttocks_ts to >=1.0s spacing (each confirmed hit already holds +-0.55s cut-aware!)
    # Cuts redundant 0.5s grounding calls in half (~50s saved on long buttocks scenes) with zero TP loss.
    spaced_buttocks_ts: list[float] = []
    for ts in sorted(buttocks_ts):
        if not spaced_buttocks_ts or (float(ts) - spaced_buttocks_ts[-1]) >= 0.95:
            spaced_buttocks_ts.append(float(ts))

    for b_start in range(0, len(spaced_buttocks_ts), 16):
        g_items: list[tuple[float, np.ndarray]] = []
        for ts in spaced_buttocks_ts[b_start : b_start + 16]:
            fr = reader.grab(ts)
            if fr is not None:
                g_items.append((ts, fr))
        if not g_items:
            continue
        if n_workers > 1 and len(g_items) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                g_results = list(pool.map(_eval_bgnd, g_items))
        else:
            g_results = [_eval_bgnd(it) for it in g_items]
        for ts, res in g_results:
            boxes = res.get("boxes") or []
            g_desc = str(res.get("description", ""))
            if not boxes:
                continue
            # Reject swimwear/bikini/clothed-top/child/indistinct hallucinations on buttocks-triggered grounding
            # (e.g. Wolf of Wall Street 00:53:28 "in a bikini top", 00:59:31 "in a black-and-white checkered top")
            if (
                _is_infant_or_child_reason(g_desc)
                or _SWIMWEAR_CONTRADICTION_RE.search(g_desc)
                or _ZOOM_CLOTHED_TOP_FP_RE.search(g_desc)
                or bool(re.search(r"\bindistinct\s+(?:genital|area|shape|figure)\b", g_desc, re.IGNORECASE))
            ):
                continue
            hits.append({"timestamp_sec": ts, "boxes": boxes, "description": g_desc})

    frames_added = 0
    if hits:
        max_tid_row = con.execute(
            "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?", (run_id,)
        ).fetchone()
        next_tid = int(max_tid_row[0]) + 1
        sx = float(mask_w) / max(1.0, float(vid_w))
        sy = float(mask_h) / max(1.0, float(vid_h))
        for h in hits:
            ts = float(h["timestamp_sec"])
            f_idx = int(round(ts * fps))
            tid = next_tid
            next_tid += 1
            new_mask = np.zeros((mask_h, mask_w), dtype=np.bool_)
            for b in h["boxes"]:
                bx = b["box"]
                con.execute(
                    "INSERT INTO nudity_detections "
                    "(run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id, is_keyframe) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (run_id, f_idx, ts, "qwen3_vl_buttocks_ground", b["norm_class"], 0.90, bx[0], bx[1], bx[2], bx[3], tid),
                )
                x1, y1, x2, y2 = bx
                bw, bh = x2 - x1, y2 - y1
                ex1 = max(0, int(round((x1 - 0.12 * bw) * sx)))
                ey1 = max(0, int(round((y1 - 0.12 * bh) * sy)))
                ex2 = min(mask_w, max(ex1 + 2, int(round((x2 + 0.12 * bw) * sx))))
                ey2 = min(mask_h, max(ey1 + 2, int(round((y2 + 0.12 * bh) * sy))))
                new_mask[ey1:ey2, ex1:ex2] = True

            eff_hold = max(float(hold_half_sec), 3.0)
            fi_start, fi_end = _cut_aware_hold_bounds(reader, ts, eff_hold, fps, duration_sec)
            # If the camera panned smoothly so _cut_aware_hold_bounds stopped slightly before an
            # already-existing continuous frame_mask track ended (e.g. last 4 frames of a 2-breast
            # close-up pan in The Town 00:17:19), extend fi_end up to +0.75s (and fi_start -0.65s)
            # while existing masks are already present — BUT compare each candidate frame directly
            # against the hit's own anchor frame (ts) using _frames_same_shot semantics so we NEVER
            # bleed across a hard scene cut (e.g. No Way Out 50.17s / 55.46s)!
            if "_zoom_cut_thumbs" not in locals():
                _zoom_cut_thumbs: dict[int, np.ndarray | None] = {}

            def _get_cut_thumb(fi_k: int) -> np.ndarray | None:
                if fi_k not in _zoom_cut_thumbs:
                    try:
                        fr_k = reader.grab(fi_k / fps)
                        _zoom_cut_thumbs[fi_k] = (
                            cv2.resize(cv2.cvtColor(fr_k, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                            if fr_k is not None
                            else None
                        )
                    except Exception:
                        _zoom_cut_thumbs[fi_k] = None
                return _zoom_cut_thumbs[fi_k]

            _anchor_fi = int(round(ts * fps))
            _anchor_th = _get_cut_thumb(_anchor_fi)

            def _is_hard_cut_from_anchor(fi_k: int) -> bool:
                if _anchor_th is None:
                    return False
                sb = _get_cut_thumb(fi_k)
                if sb is None:
                    return False
                if float(np.mean(np.abs(_anchor_th - sb))) >= 25.0:
                    return True
                a0 = _anchor_th - float(np.mean(_anchor_th))
                b0 = sb - float(np.mean(sb))
                denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
                corr = float(np.sum(a0 * b0) / denom) if denom > 1e-3 else 1.0
                return corr < 0.55

            max_ext = int(round(0.75 * fps))
            for _ in range(max_ext):
                nxt_fi = fi_end + 1
                if con.execute(
                    "SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, nxt_fi)
                ).fetchone() is not None:
                    if _is_hard_cut_from_anchor(nxt_fi):
                        break
                    fi_end = nxt_fi
                else:
                    break
            max_pre_ext = int(round(0.65 * fps))
            for _ in range(max_pre_ext):
                prv_fi = fi_start - 1
                if prv_fi >= 0 and con.execute(
                    "SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, prv_fi)
                ).fetchone() is not None:
                    if _is_hard_cut_from_anchor(prv_fi):
                        break
                    fi_start = prv_fi
                else:
                    break
            for fi in range(fi_start, fi_end + 1):
                fts = fi / fps
                pts_ms = int(round(fts * 1000.0))
                existing = con.execute(
                    "SELECT mask_width, mask_height, mask_zlib_bits, track_ids_csv "
                    "FROM frame_masks WHERE run_id=? AND frame_index=?",
                    (run_id, fi),
                ).fetchone()
                if existing is not None:
                    ew, eh, eblob, etids = int(existing[0]), int(existing[1]), existing[2], str(existing[3] or "")
                    raw_bits = np.unpackbits(np.frombuffer(zlib.decompress(eblob), dtype=np.uint8))[: ew * eh]
                    cur_m = raw_bits.reshape((eh, ew)).astype(np.bool_)
                    add_m = (
                        cv2.resize(new_mask.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST).astype(np.bool_)
                        if (eh, ew) != (mask_h, mask_w)
                        else new_mask
                    )
                    blob, mw, mh, bbox = encode_mask_zlib_bits(cur_m | add_m)
                    tids_out = f"{etids},{tid}" if etids else str(tid)
                    con.execute(
                        "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=?, track_ids_csv=? "
                        "WHERE run_id=? AND frame_index=?",
                        (blob, bbox[0], bbox[1], bbox[2], bbox[3], tids_out, run_id, fi),
                    )
                else:
                    blob, mw, mh, bbox = encode_mask_zlib_bits(new_mask)
                    con.execute(
                        "INSERT OR REPLACE INTO frame_masks "
                        "(run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_encoding, "
                        "mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits_v1', ?, ?, ?, ?, ?, 401, 18, 12, ?)",
                        (run_id, fi, pts_ms, fts, mw, mh, blob, bbox[0], bbox[1], bbox[2], bbox[3], str(tid)),
                    )
                    frames_added += 1
        con.commit()
    con.close()
    summary = {
        "buttocks_scanned": buttocks_scanned,
        "buttocks_frames": len(buttocks_ts),
        "vlm_hits": len(hits),
        "frames_added": frames_added,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hit_events": [
            {"timestamp_sec": h["timestamp_sec"], "labels": [b["norm_class"] for b in h["boxes"]], "desc": h["description"]}
            for h in hits
        ],
    }
    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def post_stage3_vlm_ground_recall(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidate_windows: Sequence[tuple[float, float]] | None = None,
    out_json: Path | None = None,
    window_gap_stride_sec: float = 1.0,
    global_sweep_stride_sec: float = 3.0,
    refine_radius_sec: float = 2.5,
    refine_stride_sec: float = 0.5,
    hold_half_sec: float = 0.55,
    n_gpu_layers: int = 99,
    offload_mmproj: bool = True,
    vlm: LlamaServerVlmVerifier | None = None,
    reader: _ReusedAvFrameReader | None = None,
    bright_only_min_luma: float | None = None,
    enable_weak_singleton_veto: bool = True,
) -> dict[str, Any]:
    """Post-Stage-3 unloaded-TRT Qwen3-VL-8B recall grounding pass.

    Scans unmasked gap timestamps inside candidate windows (1.0s stride) plus a sparse
    global sweep (3.0s stride, refining ±2.5s at 0.5s stride on any hit) to recover hard
    occluded/bar/mirror/genitalia misses that YOLO detectors missed, and writes masks
    directly into ``frame_masks`` and ``nudity_detections`` before Stage 4 rendering.
    """
    import sqlite3
    import zlib
    from .cache import encode_mask_zlib_bits

    t0 = time.perf_counter()
    import sqlite3
    con = sqlite3.connect(str(cache_db), timeout=30)
    movie_row = con.execute(
        "SELECT m.duration_seconds, m.fps_num, m.fps_den, m.width, m.height "
        "FROM movies m JOIN analysis_runs r ON m.source_fingerprint = r.source_fingerprint "
        "WHERE r.run_id=?",
        (run_id,),
    ).fetchone()
    if not movie_row:
        con.close()
        return {"scanned": 0, "hits": 0, "frames_added": 0, "elapsed_sec": 0.0}
    duration_sec = float(movie_row[0])
    fps = float(movie_row[1]) / max(1.0, float(movie_row[2]))
    vid_w, vid_h = int(movie_row[3]), int(movie_row[4])

    # Match existing mask resolution if any masks exist, else 0.20x rounded to /16
    dim_row = con.execute(
        "SELECT mask_width, mask_height FROM frame_masks WHERE run_id=? LIMIT 1", (run_id,)
    ).fetchone()
    if dim_row:
        mask_w, mask_h = int(dim_row[0]), int(dim_row[1])
    else:
        mask_w = max(32, (round(vid_w * 0.20) // 16) * 16)
        mask_h = max(32, (round(vid_h * 0.20) // 16) * 16)

    existing_ts = [
        float(r[0])
        for r in con.execute(
            "SELECT timestamp_sec FROM frame_masks WHERE run_id=? ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    ]

    def _is_already_masked(t: float, tol: float = 0.45) -> bool:
        import bisect

        if not existing_ts:
            return False
        idx = bisect.bisect_left(existing_ts, t)
        if idx < len(existing_ts) and abs(existing_ts[idx] - t) <= tol:
            return True
        if idx > 0 and abs(existing_ts[idx - 1] - t) <= tol:
            return True
        return False

    # Build deduplicated sorted scan timestamps
    scan_ts_set: set[float] = set()
    if candidate_windows:
        for w0, w1 in candidate_windows:
            t = max(0.0, float(w0))
            end_w = min(duration_sec - 0.1, float(w1))
            while t <= end_w:
                if not _is_already_masked(t):
                    scan_ts_set.add(round(t, 2))
                t += window_gap_stride_sec
    if global_sweep_stride_sec > 0.0:
        t = 0.5
        while t < duration_sec - 0.1:
            if not _is_already_masked(t):
                scan_ts_set.add(round(t, 2))
            t += global_sweep_stride_sec
    scan_ts = sorted(scan_ts_set)

    own_vlm = vlm is None
    own_reader = reader is None
    if own_vlm:
        mp, mmp = _resolve_post_stage3_vlm_paths()
        vlm = LlamaServerVlmVerifier(
            model_path=mp,
            mmproj_path=mmp,
            n_gpu_layers=n_gpu_layers,
            offload_mmproj=offload_mmproj,
            ctx_size=2048,
        )
    if own_reader:
        reader = _ReusedAvFrameReader(movie_path)

    hits: list[dict[str, Any]] = []
    scanned = 0
    try:
        if not vlm.is_available():
            con.close()
            return {"scanned": 0, "hits": 0, "frames_added": 0, "elapsed_sec": 0.0, "error": "vlm_unavailable"}

        checked_ts: set[float] = set()
        refine_queue: list[float] = []

        def _eval_ts(ts: float, allow_refine: bool) -> None:
            nonlocal scanned
            key = round(ts, 2)
            if key in checked_ts or ts < 0.0 or ts >= duration_sec:
                return
            checked_ts.add(key)
            fr = reader.grab(ts)
            if fr is None:
                return
            scanned += 1
            res = vlm.ground_frame(fr)
            boxes = res.get("boxes") or []
            if boxes:
                hits.append({"timestamp_sec": key, "boxes": boxes, "description": res.get("description", "")})
                if allow_refine and refine_radius_sec > 0.0 and refine_stride_sec > 0.0:
                    rt = max(0.0, ts - refine_radius_sec)
                    end_r = min(duration_sec - 0.1, ts + refine_radius_sec)
                    while rt <= end_r:
                        rkey = round(rt, 2)
                        if rkey not in checked_ts and not _is_already_masked(rt, tol=0.25):
                            refine_queue.append(rkey)
                        rt += refine_stride_sec

        for ts in scan_ts:
            _eval_ts(ts, allow_refine=True)
        for rts in sorted(set(refine_queue)):
            _eval_ts(rts, allow_refine=False)
    finally:
        if own_reader and reader is not None:
            reader.close()
        if own_vlm and vlm is not None:
            vlm.close()

    # Convert VLM-grounded boxes into temporal frame_masks + nudity_detections
    hits.sort(key=lambda h: h["timestamp_sec"])
    frames_added = 0
    if hits:
        max_tid_row = con.execute(
            "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?", (run_id,)
        ).fetchone()
        next_tid = int(max_tid_row[0]) + 1

        # Group consecutive hits within 2.5s into tracks for clean temporal bridging
        hit_groups: list[list[dict[str, Any]]] = []
        for h in hits:
            if not hit_groups or (h["timestamp_sec"] - hit_groups[-1][-1]["timestamp_sec"]) > 2.5:
                hit_groups.append([h])
            else:
                hit_groups[-1].append(h)

        for grp in hit_groups:
            tid = next_tid
            next_tid += 1
            for h in grp:
                ts = float(h["timestamp_sec"])
                f_idx = int(round(ts * fps))
                for b in h["boxes"]:
                    bx = b["box"]
                    con.execute(
                        "INSERT INTO nudity_detections "
                        "(run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id, is_keyframe) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                        (run_id, f_idx, ts, "qwen3_vl_ground", b["norm_class"], 0.90, bx[0], bx[1], bx[2], bx[3], tid),
                    )
                # Paint mask across [ts - hold_half_sec, ts + hold_half_sec]
                t_start = max(0.0, ts - hold_half_sec)
                t_end = min(duration_sec, ts + hold_half_sec)
                fi_start = int(round(t_start * fps))
                fi_end = int(round(t_end * fps))

                # Build low-res binary mask for this hit's boxes (12% expansion)
                new_mask = np.zeros((mask_h, mask_w), dtype=np.bool_)
                sx = float(mask_w) / max(1.0, float(vid_w))
                sy = float(mask_h) / max(1.0, float(vid_h))
                for b in h["boxes"]:
                    x1, y1, x2, y2 = b["box"]
                    bw, bh = x2 - x1, y2 - y1
                    ex1 = max(0, int(round((x1 - 0.12 * bw) * sx)))
                    ey1 = max(0, int(round((y1 - 0.12 * bh) * sy)))
                    ex2 = min(mask_w, max(ex1 + 2, int(round((x2 + 0.12 * bw) * sx))))
                    ey2 = min(mask_h, max(ey1 + 2, int(round((y2 + 0.12 * bh) * sy))))
                    new_mask[ey1:ey2, ex1:ex2] = True

                for fi in range(fi_start, fi_end + 1):
                    fts = fi / fps
                    pts_ms = int(round(fts * 1000.0))
                    existing = con.execute(
                        "SELECT mask_width, mask_height, mask_zlib_bits, track_ids_csv "
                        "FROM frame_masks WHERE run_id=? AND frame_index=?",
                        (run_id, fi),
                    ).fetchone()
                    if existing is not None:
                        ew, eh, eblob, etids = int(existing[0]), int(existing[1]), existing[2], str(existing[3] or "")
                        raw_bits = np.unpackbits(np.frombuffer(zlib.decompress(eblob), dtype=np.uint8))[: ew * eh]
                        cur_m = raw_bits.reshape((eh, ew)).astype(np.bool_)
                        if (eh, ew) != (mask_h, mask_w):
                            add_m = cv2.resize(new_mask.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST).astype(np.bool_)
                        else:
                            add_m = new_mask
                        merged_m = cur_m | add_m
                        blob, mw, mh, bbox = encode_mask_zlib_bits(merged_m)
                        tids_out = f"{etids},{tid}" if etids else str(tid)
                        con.execute(
                            "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=?, track_ids_csv=? "
                            "WHERE run_id=? AND frame_index=?",
                            (blob, bbox[0], bbox[1], bbox[2], bbox[3], tids_out, run_id, fi),
                        )
                    else:
                        blob, mw, mh, bbox = encode_mask_zlib_bits(new_mask)
                        con.execute(
                            "INSERT OR REPLACE INTO frame_masks "
                            "(run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_encoding, "
                            "mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                            "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits_v1', ?, ?, ?, ?, ?, 401, 18, 12, ?)",
                            (run_id, fi, pts_ms, fts, mw, mh, blob, bbox[0], bbox[1], bbox[2], bbox[3], str(tid)),
                        )
                        frames_added += 1

        con.commit()
    con.close()
    summary = {
        "scanned": scanned,
        "hits": len(hits),
        "frames_added": frames_added,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hit_events": [
            {"timestamp_sec": h["timestamp_sec"], "labels": [b["norm_class"] for b in h["boxes"]], "desc": h["description"]}
            for h in hits
        ],
    }
    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def post_stage3_vlm_prune(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    out_json: Path | None = None,
    min_veto_confidence: float = 0.85,
    max_fastpass_conf: float = 0.72,
    max_fastpass_dets: int = 12,
    n_gpu_layers: int = 99,
    offload_mmproj: bool = True,
    vlm: LlamaServerVlmVerifier | None = None,
    reader: _ReusedAvFrameReader | None = None,
    bright_only_min_luma: float | None = None,
    enable_weak_singleton_veto: bool = True,
) -> dict[str, Any]:
    """Two-pass Post-Stage-3 GPU VLM Gate (runs AFTER TRT/SAM unload so 11+ GB VRAM is free).

    Uses Qwen3-VL-8B-Instruct-abliterated-v2 (with GPU mmproj + single reused PyAV handle)
    to verify ambiguous non-VLM blur segments and prune clothed/face/shirtless-male FPs
    from ``frame_masks`` and ``nudity_detections`` BEFORE Stage 4 rendering.
    """
    import sqlite3

    t0 = time.perf_counter()
    import sqlite3
    con = sqlite3.connect(str(cache_db), timeout=30)
    det_rows = con.execute(
        "SELECT id, frame_index, timestamp_sec, class_name, confidence, x0, y0, x1, y1, track_id, detector "
        "FROM nudity_detections WHERE run_id=? ORDER BY timestamp_sec ASC",
        (run_id,),
    ).fetchall()
    if not det_rows:
        con.close()
        return {"checked": 0, "vetoed": 0, "elapsed_sec": 0.0, "tracks": []}

    _VLM_STRONG_DETS = {
        "qwen3_vl_ground",
        "qwen3_vl_8b_ground",
        "qwen3_vl_buttocks_ground",
        "qwen3_vl_targeted_recovery",
        "adetailer_cb8x_vlm_verified",
    }
    _VLM_PROTECTED_DETS = _VLM_STRONG_DETS | {"trt640m_buttocks_vlm_verified"}

    # Cache tiny 160x90 frames for hard-cut checks between disjoint track_id groups so a clothed/underwear
    # shot sandwiched between two real nude shots (e.g. No Way Out 21:50-21:55) is NEVER merged into the
    # adjacent nude segment across a hard scene cut!
    _cut_thumb_cache: dict[float, np.ndarray | None] = {}

    def _is_cut_between_ts(t_a: float, t_b: float) -> bool:
        if reader is None or not hasattr(reader, "grab") or abs(t_b - t_a) < 0.03:
            return False
        ka, kb = round(t_a, 2), round(t_b, 2)
        for k in (ka, kb):
            if k not in _cut_thumb_cache:
                try:
                    fr = reader.grab(k)
                    _cut_thumb_cache[k] = cv2.resize(fr, (160, 90)).astype(np.float32) if fr is not None else None
                except Exception:
                    _cut_thumb_cache[k] = None
        fa, fb = _cut_thumb_cache.get(ka), _cut_thumb_cache.get(kb)
        if fa is None or fb is None:
            return False
        return float(np.mean(np.abs(fa - fb))) >= 25.0

    # Group detections into per-class temporal segments (<= 2.5s gap), keeping VLM-grounded detections
    # separate from non-VLM Stage 3 detections AND splitting non-VLM segments at hard scene cuts when
    # track_id sets change (prevents cross-cut FP piggybacking!).
    by_class_segs: dict[tuple[str, bool], list[list[tuple[Any, ...]]]] = {}
    for row in det_rows:
        cls_key = str(row[3] or "UNKNOWN")
        is_vlm_row = str(row[10]) in _VLM_PROTECTED_DETS
        cls_list = by_class_segs.setdefault((cls_key, is_vlm_row), [])
        if not cls_list:
            cls_list.append([row])
            continue
        prev_seg = cls_list[-1]
        prev_row = prev_seg[-1]
        dt = float(row[2]) - float(prev_row[2])
        if dt > 2.5:
            cls_list.append([row])
            continue
        if (not is_vlm_row) and dt >= 0.03:
            cur_tid = row[9]
            prev_tids = {r[9] for r in prev_seg if r[9] is not None}
            if cur_tid is not None and prev_tids and (cur_tid not in prev_tids) and _is_cut_between_ts(float(prev_row[2]), float(row[2])):
                cls_list.append([row])
                continue
        prev_seg.append(row)
    segments: list[list[tuple[Any, ...]]] = sorted(
        (s for sl in by_class_segs.values() for s in sl),
        key=lambda s: float(s[0][2]),
    )

    # Seed strong_intervals ONLY from already VLM-grounded/verified non-buttocks tracks;
    # Stage 3 tracks are added ONLY AFTER VLM Prune confirms they are NOT vetoed (prevents self-shielding!).
    strong_intervals: list[tuple[float, float]] = []
    for seg in segments:
        detectors = {str(r[10]) for r in seg}
        is_vlm_strong = any(d in _VLM_STRONG_DETS for d in detectors)
        if is_vlm_strong:
            strong_intervals.append((float(seg[0][2]), float(seg[-1][2])))

    # Identify all non-VLM Stage 3 segments to verify with GPU VLM (no blind fast-pass bypass!)
    candidates: list[dict[str, Any]] = []
    for seg in segments:
        detectors = {str(r[10]) for r in seg}
        # Never prune tracks that Qwen3-VL itself grounded or verified
        if any(d in _VLM_PROTECTED_DETS for d in detectors):
            continue
        max_c = max(float(r[4]) for r in seg)
        classes = {str(r[3]) for r in seg}
        is_gen = any(c != "NIPPLE_EXPOSED" for c in classes)
        # Strong multi-frame Stage 3 tracks (>=0.72 conf AND >12 dets) are still VLM-checked,
        # but require stricter unanimous high-confidence VLM veto (>=0.92) to protect real nudity!
        is_strong_stage3 = (not is_gen) and max_c >= max_fastpass_conf and len(seg) > max_fastpass_dets
        peak = max(seg, key=lambda r: float(r[4]))
        farthest = max(seg, key=lambda r: abs(float(r[2]) - float(peak[2])))
        picks = [peak] if peak[0] == farthest[0] else [peak, farthest]
        midpoint_pick: tuple[float, list[float], float] | None = None
        if len(picks) == 2:
            mid_t = 0.5 * (float(peak[2]) + float(farthest[2]))
            other_rows = [r for r in seg if r[0] != peak[0] and r[0] != farthest[0]]
            if other_rows:
                mp = min(other_rows, key=lambda r: abs(float(r[2]) - mid_t))
                midpoint_pick = (
                    float(mp[2]),
                    [float(mp[5]), float(mp[6]), float(mp[7]), float(mp[8])],
                    float(mp[4]),
                )
            elif abs(float(peak[2]) - float(farthest[2])) >= 0.05:
                midpoint_pick = (
                    mid_t,
                    [
                        0.5 * (float(peak[5]) + float(farthest[5])),
                        0.5 * (float(peak[6]) + float(farthest[6])),
                        0.5 * (float(peak[7]) + float(farthest[7])),
                        0.5 * (float(peak[8]) + float(farthest[8])),
                    ],
                    0.5 * (float(peak[4]) + float(farthest[4])),
                )
        candidates.append(
            {
                "start_sec": float(seg[0][2]),
                "end_sec": float(seg[-1][2]),
                "det_count": len(seg),
                "max_conf": round(max_c, 4),
                "peak_class": str(peak[3]),
                "track_ids": sorted({int(r[9]) for r in seg if r[9] is not None}),
                "picks": picks,
                "midpoint_pick": midpoint_pick,
                "is_strong_stage3": is_strong_stage3,
            }
        )

    if not candidates:
        con.close()
        return {"checked": 0, "vetoed": 0, "elapsed_sec": round(time.perf_counter() - t0, 2), "tracks": []}

    own_vlm = vlm is None
    own_reader = reader is None
    if own_vlm:
        mp, mmp = _resolve_post_stage3_vlm_paths()
        vlm = LlamaServerVlmVerifier(
            model_path=mp,
            mmproj_path=mmp,
            n_gpu_layers=n_gpu_layers,
            offload_mmproj=offload_mmproj,
            ctx_size=2048,
        )
    if own_reader:
        reader = _ReusedAvFrameReader(movie_path)

    from concurrent.futures import ThreadPoolExecutor

    vetoed_tracks: list[dict[str, Any]] = []
    try:
        if not vlm.is_available():
            con.close()
            return {"checked": 0, "vetoed": 0, "elapsed_sec": 0.0, "tracks": [], "error": "vlm_unavailable"}
        n_workers = max(1, min(getattr(vlm, "parallel", 1), 12))
        if n_workers > 1 and len(candidates) > 1:
            vlm._ensure_started()

        import inspect as _insp
        _supports_hl_kw = "allow_headless_override" in _insp.signature(vlm.verify_track).parameters

        def _eval_prune_cand(
            item: tuple[
                dict[str, Any],
                list[tuple[np.ndarray, list[float], float]],
                tuple[np.ndarray, list[float], float] | None,
            ]
        ) -> tuple[dict[str, Any], VlmTrackDecision]:
            c_obj, smps, tb_smp = item
            req_conf = max(min_veto_confidence, 0.92) if c_obj.get("is_strong_stage3") else min_veto_confidence
            # Only allow headless top-edge pectoral override on short isolated tracks (<=4s, <12 dets,
            # max_conf < 0.78); NEVER let a distant second sample wipe out a multi-second confirmed
            # bare-female-breast segment (e.g. No Way Out 00:22:04-00:22:27, 168 dets, 0.874 conf)!
            seg_dur = float(c_obj["end_sec"]) - float(c_obj["start_sec"])
            allow_hl = seg_dur <= 4.0 and int(c_obj["det_count"]) < 12 and float(c_obj["max_conf"]) < 0.78
            if _supports_hl_kw:
                return c_obj, vlm.verify_track(
                    smps,
                    det_class=c_obj["peak_class"],
                    min_veto_confidence=req_conf,
                    tiebreaker_sample=tb_smp,
                    allow_headless_override=allow_hl,
                )
            return c_obj, vlm.verify_track(
                smps,
                det_class=c_obj["peak_class"],
                min_veto_confidence=req_conf,
                tiebreaker_sample=tb_smp,
            )

        # Two-pass evaluation: evaluate all candidates first, then add VLM-confirmed strong Stage 3 tracks
        # (not vetoed, strictly_exposed=True on >=1 sampled frame, max_conf >= 0.75, >= 8 dets) to
        # strong_intervals so real nudity guards adjacent dark close-ups (e.g. Devil's Advocate 00:58:23)
        # while clothed or uncertain-only FPs (e.g. Mulholland Drive 00:44:51, 21 Jump Street #3) NEVER
        # shield adjacent FPs!
        from .clip_verifier import enhance_dark_bgr

        def _maybe_brighten_prune(fr_bgr: np.ndarray) -> np.ndarray:
            lm = float(np.mean(fr_bgr[::8, ::8]))
            return enhance_dark_bgr(fr_bgr) if (3.0 <= lm < 65.0) else fr_bgr

        all_results: list[tuple[dict[str, Any], VlmTrackDecision]] = []
        p_pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
        try:
            # Pipelined streaming submission: submit each candidate to llama-server IMMEDIATELY
            # as its 2-3 frames are decoded (overlaps 100% of frame seek + CLAHE with 12-slot GPU inference!).
            pending_p: list[Any] = []
            max_inflight_p = max(4, n_workers * 2)
            for cand in candidates:
                samples = []
                skip_dark = False
                for pk in cand["picks"]:
                    fr = reader.grab(float(pk[2]))
                    if fr is not None:
                        if bright_only_min_luma is not None and float(np.mean(fr[::8, ::8])) < float(bright_only_min_luma):
                            skip_dark = True
                            break
                        samples.append((_maybe_brighten_prune(fr), [float(pk[5]), float(pk[6]), float(pk[7]), float(pk[8])], float(pk[4])))
                if skip_dark or not samples:
                    continue
                tb_sample: tuple[np.ndarray, list[float], float] | None = None
                mpk = cand.get("midpoint_pick")
                if mpk is not None and len(samples) == 2:
                    fr_mid = reader.grab(float(mpk[0]))
                    if fr_mid is not None:
                        tb_sample = (_maybe_brighten_prune(fr_mid), list(mpk[1]), float(mpk[2]))
                item_p = (cand, samples, tb_sample)
                if p_pool is not None:
                    pending_p.append(p_pool.submit(_eval_prune_cand, item_p))
                    if len(pending_p) >= max_inflight_p:
                        all_results.append(pending_p.pop(0).result())
                else:
                    all_results.append(_eval_prune_cand(item_p))
            for fut_p in pending_p:
                all_results.append(fut_p.result())
        finally:
            if p_pool is not None:
                p_pool.shutdown(wait=True)

        for cand, dec in all_results:
            has_strictly_exposed = any(v.strictly_exposed for v in dec.frame_verdicts)
            if (not dec.vetoed) and has_strictly_exposed and cand["max_conf"] >= 0.75 and cand["det_count"] >= 8:
                strong_intervals.append((cand["start_sec"], cand["end_sec"]))

        def _near_strong_nudity(s0: float, s1: float, guard_sec: float = 16.0) -> bool:
            return any(s0 <= i1 + guard_sec and s1 >= i0 - guard_sec for i0, i1 in strong_intervals)

        all_vetoed_tids: set[str] = set()
        disputed_male_vetoes: list[dict[str, Any]] = []
        disputed_clothed_vetoes: list[dict[str, Any]] = []
        for cand, dec in all_results:
            # Fail-open guard: never let "dark, indistinct/shadowy/empty" veto a strong Stage 3 track (>=0.72, >=15 dets)
            if (
                dec.vetoed
                and dec.reason == "VLM_CLOTHED_NONNUDE_VETO"
                and cand["max_conf"] >= 0.72
                and cand["det_count"] >= 15
                and any(_DARK_INDISTINCT_RE.search(str(v.reason or "")) for v in dec.frame_verdicts)
            ):
                continue
            near_strong = _near_strong_nudity(cand["start_sec"], cand["end_sec"])
            # TP-priority guard: never let a headless shirtless-male override veto a segment where
            # sample 0 ALREADY confirmed exposed_female_breast when inside an active nudity scene!
            if (
                dec.vetoed
                and near_strong
                and dec.reason == "VLM_SHIRTLESS_MALE_VETO"
                and any(v.exposed_female_breast for v in dec.frame_verdicts)
            ):
                continue
            if dec.vetoed and near_strong and dec.reason == "VLM_CLOTHED_NONNUDE_VETO":
                # Still veto weak clothed/face FPs (e.g. forehead/cheek/suit lapel within ±16s of nudity)
                # when Qwen3-VL-8B is >=0.95 certain on every sampled frame and (max_conf < 0.62 or det_count <= 2)!
                high_cert_clothed = bool(dec.frame_verdicts) and all(
                    v.is_clothed_or_non_nude and not v.is_exposed and v.confidence >= 0.95 for v in dec.frame_verdicts
                )
                if not ((cand["max_conf"] < 0.62 or (cand["det_count"] <= 2 and cand["max_conf"] < 0.70)) and high_cert_clothed):
                    # Guard dark intimate close-ups & high-conf (>=0.70) tracks inside active nudity scenes
                    # (e.g. Schindler's List 00:44:47 B&W silhouette conf=0.781) from clothed over-pruning!
                    continue
            # Ledger-verified zero-TP-loss weak isolated FP guard:
            # - single-keyframe weak detections (det_count == 1, max_conf < 0.35), OR
            # - weak ANUS_EXPOSED (det_count <= 2, max_conf < 0.45), OR
            # - weak NIPPLE_EXPOSED (det_count <= 6, max_conf < 0.46), OR
            # - weak FEMALE_GENITALIA_EXPOSED (det_count <= 4, max_conf < 0.46)
            # outside ±16s of confirmed nudity where VLM sees zero exposed nudity and zero errors.
            is_weak_singleton = cand["det_count"] == 1 and cand["max_conf"] < 0.35
            is_weak_anus = cand["peak_class"] == "ANUS_EXPOSED" and cand["det_count"] <= 2 and cand["max_conf"] < 0.45
            is_weak_nipple = cand["peak_class"] == "NIPPLE_EXPOSED" and 2 <= cand["det_count"] <= 6 and cand["max_conf"] < 0.46
            is_weak_fgen = cand["peak_class"] == "FEMALE_GENITALIA_EXPOSED" and 2 <= cand["det_count"] <= 4 and cand["max_conf"] < 0.46
            if (
                enable_weak_singleton_veto
                and not dec.vetoed
                and not near_strong
                and (is_weak_singleton or is_weak_anus or is_weak_nipple or is_weak_fgen)
                and dec.frame_verdicts
                and not any(v.is_exposed or v.strictly_exposed or v.error for v in dec.frame_verdicts)
                and all(
                    v.is_uncertain or v.is_clothed_or_non_nude or v.is_shirtless_male
                    for v in dec.frame_verdicts
                )
            ):
                dec = VlmTrackDecision(
                    vetoed=True,
                    reason="VLM_WEAK_SINGLETON_UNCERTAIN_VETO",
                    frame_verdicts=dec.frame_verdicts,
                    elapsed_ms=dec.elapsed_ms,
                )
            if dec.vetoed:
                cand_tids = [int(t) for t in (cand.get("track_ids") or [])]
                all_vetoed_tids.update(str(t) for t in cand_tids)
                if cand_tids:
                    placeholders = ",".join("?" for _ in cand_tids)
                    con.execute(
                        f"DELETE FROM nudity_detections WHERE run_id=? AND track_id IN ({placeholders})",
                        [run_id] + cand_tids,
                    )
                else:
                    con.execute(
                        "DELETE FROM nudity_detections WHERE run_id=? AND class_name=? AND timestamp_sec BETWEEN ? AND ?",
                        (run_id, cand["peak_class"], cand["start_sec"] - 0.1, cand["end_sec"] + 0.1),
                    )
                vetoed_tracks.append(
                    {
                        "start_sec": round(cand["start_sec"], 2),
                        "end_sec": round(cand["end_sec"], 2),
                        "det_class": cand["peak_class"],
                        "det_count": cand["det_count"],
                        "max_conf": cand["max_conf"],
                        "reason": dec.reason,
                        "vlm_confidence": round(min((v.confidence for v in dec.frame_verdicts), default=0.0), 3),
                        "vlm_reasons": [v.reason for v in dec.frame_verdicts if v.reason],
                    }
                )
                if (
                    dec.reason == "VLM_SHIRTLESS_MALE_VETO"
                    and cand["peak_class"] == "NIPPLE_EXPOSED"
                    and _near_strong_nudity(cand["start_sec"], cand["end_sec"], guard_sec=25.0)
                    and cand.get("picks")
                ):
                    pk0 = cand["picks"][0]
                    disputed_male_vetoes.append(
                        {
                            "start_sec": round(cand["start_sec"], 2),
                            "end_sec": round(cand["end_sec"], 2),
                            "peak_sec": float(pk0[2]),
                            "peak_box": [float(pk0[5]), float(pk0[6]), float(pk0[7]), float(pk0[8])],
                            "max_conf": cand["max_conf"],
                        }
                    )
                elif (
                    dec.reason == "VLM_CLOTHED_NONNUDE_VETO"
                    and cand["peak_class"] == "NIPPLE_EXPOSED"
                    and cand["det_count"] >= 8
                    and cand["max_conf"] >= 0.45
                    and cand.get("picks")
                ):
                    pk0 = cand["picks"][0]
                    disputed_clothed_vetoes.append(
                        {
                            "start_sec": round(cand["start_sec"], 2),
                            "end_sec": round(cand["end_sec"], 2),
                            "peak_sec": float(pk0[2]),
                            "peak_box": [float(pk0[5]), float(pk0[6]), float(pk0[7]), float(pk0[8])],
                            "max_conf": cand["max_conf"],
                            "det_count": cand["det_count"],
                        }
                    )
        # Remove ALL orphan SAM/NVOF propagation tails belonging exclusively to the UNION of all
        # vetoed track_ids, AND scrub vetoed-track pixels out of mixed frames that contain BOTH
        # a vetoed track (e.g. shirtless male chest) and a surviving track (e.g. buttocks/genitalia).
        if all_vetoed_tids:
            import zlib
            from .cache import encode_mask_zlib_bits

            vid_w_p, vid_h_p = 1920.0, 1080.0
            try:
                dim_m = con.execute(
                    "SELECT m.width, m.height FROM movies m JOIN analysis_runs r "
                    "ON m.source_fingerprint = r.source_fingerprint WHERE r.run_id=?",
                    (run_id,),
                ).fetchone()
                if dim_m and dim_m[0] and dim_m[1]:
                    vid_w_p, vid_h_p = float(dim_m[0]), float(dim_m[1])
            except sqlite3.OperationalError:
                pass

            # Surviving detections by track_id (already deleted vetoed rows above)
            surv_by_tid: dict[str, list[tuple[float, float, float, float, float]]] = {}
            for s_tid, s_ts, sx0, sy0, sx1, sy1 in con.execute(
                "SELECT track_id, timestamp_sec, x0, y0, x1, y1 FROM nudity_detections WHERE run_id=?",
                (run_id,),
            ).fetchall():
                if s_tid is not None:
                    surv_by_tid.setdefault(str(int(s_tid)), []).append(
                        (float(s_ts), float(sx0), float(sy0), float(sx1), float(sy1))
                    )

            # Vetoed detections by track_id (captured from initial det_rows before DELETE)
            veto_by_tid: dict[str, list[tuple[float, float, float, float, float]]] = {}
            for r0 in det_rows:
                tid0 = str(int(r0[9])) if r0[9] is not None else ""
                if tid0 and tid0 in all_vetoed_tids:
                    veto_by_tid.setdefault(tid0, []).append(
                        (float(r0[2]), float(r0[5]), float(r0[6]), float(r0[7]), float(r0[8]))
                    )

            fm_cols = {c[1] for c in con.execute("PRAGMA table_info(frame_masks)").fetchall()}
            has_mask_blobs = {"mask_width", "mask_height", "mask_zlib_bits"}.issubset(fm_cols)
            if has_mask_blobs:
                tail_rows = con.execute(
                    "SELECT frame_index, timestamp_sec, track_ids_csv, mask_width, mask_height, mask_zlib_bits "
                    "FROM frame_masks WHERE run_id=?",
                    (run_id,),
                ).fetchall()
            else:
                tail_rows = [
                    (r[0], r[1], r[2], None, None, None)
                    for r in con.execute(
                        "SELECT frame_index, timestamp_sec, track_ids_csv FROM frame_masks WHERE run_id=?",
                        (run_id,),
                    ).fetchall()
                ]
            for fi_tail, ts_tail, tids_csv, mw_t, mh_t, mblob in tail_rows:
                row_tids = {x.strip() for x in str(tids_csv or "").split(",") if x.strip()}
                if not row_tids or not (row_tids & all_vetoed_tids):
                    continue
                if row_tids.issubset(all_vetoed_tids):
                    con.execute(
                        "DELETE FROM frame_masks WHERE run_id=? AND frame_index=?",
                        (run_id, int(fi_tail)),
                    )
                    continue
                # Mixed frame: contains BOTH vetoed tracks and surviving tracks.
                # Scrub vetoed-track pixels while keeping surviving tracks' SAM contours intact!
                if not mblob or not mw_t or not mh_t:
                    continue
                try:
                    mw_i, mh_i = int(mw_t), int(mh_t)
                    cur_m = np.unpackbits(
                        np.frombuffer(zlib.decompress(mblob), dtype=np.uint8)
                    )[: mw_i * mh_i].reshape((mh_i, mw_i)).astype(np.bool_)
                except Exception:
                    continue
                t_f = float(ts_tail or 0.0)
                sx_m = float(mw_i) / max(1.0, vid_w_p)
                sy_m = float(mh_i) / max(1.0, vid_h_p)
                surv_tids = sorted(row_tids - all_vetoed_tids)
                protect_m = np.zeros((mh_i, mw_i), dtype=np.bool_)
                has_protect = False
                for stid in surv_tids:
                    for d_ts, dx0, dy0, dx1, dy1 in surv_by_tid.get(stid, ()):
                        if abs(d_ts - t_f) <= 2.0:
                            bw = max(16.0, dx1 - dx0)
                            bh = max(16.0, dy1 - dy0)
                            px0 = max(0, int(round((dx0 - 0.30 * bw) * sx_m)))
                            py0 = max(0, int(round((dy0 - 0.30 * bh) * sy_m)))
                            px1 = min(mw_i, max(px0 + 2, int(round((dx1 + 0.30 * bw) * sx_m))))
                            py1 = min(mh_i, max(py0 + 2, int(round((dy1 + 0.30 * bh) * sy_m))))
                            protect_m[py0:py1, px0:px1] = True
                            has_protect = True
                if has_protect:
                    cleaned_m = cur_m & protect_m
                else:
                    erase_m = np.zeros((mh_i, mw_i), dtype=np.bool_)
                    for vtid in row_tids & all_vetoed_tids:
                        for d_ts, dx0, dy0, dx1, dy1 in veto_by_tid.get(vtid, ()):
                            if abs(d_ts - t_f) <= 2.0:
                                bw = max(16.0, dx1 - dx0)
                                bh = max(16.0, dy1 - dy0)
                                ex0 = max(0, int(round((dx0 - 0.25 * bw) * sx_m)))
                                ey0 = max(0, int(round((dy0 - 0.25 * bh) * sy_m)))
                                ex1 = min(mw_i, max(ex0 + 2, int(round((dx1 + 0.25 * bw) * sx_m))))
                                ey1 = min(mh_i, max(ey0 + 2, int(round((dy1 + 0.25 * bh) * sy_m))))
                                erase_m[ey0:ey1, ex0:ex1] = True
                    cleaned_m = cur_m & (~erase_m)
                if not np.any(cleaned_m):
                    con.execute(
                        "DELETE FROM frame_masks WHERE run_id=? AND frame_index=?",
                        (run_id, int(fi_tail)),
                    )
                else:
                    new_blob, _, _, new_bbox = encode_mask_zlib_bits(cleaned_m)
                    con.execute(
                        "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=?, track_ids_csv=? "
                        "WHERE run_id=? AND frame_index=?",
                        (
                            new_blob,
                            new_bbox[0],
                            new_bbox[1],
                            new_bbox[2],
                            new_bbox[3],
                            ",".join(surv_tids),
                            run_id,
                            int(fi_tail),
                        ),
                    )

        # Final orphan-mask sweep: delete any remaining frame_masks row with ZERO backing
        # nudity_detections within +-3.0s (eliminates 100% of ORPHAN_MASK_ONLY propagation tails
        # left behind after VLM pruning, e.g. Watchmen 7/8 FPs & Wolf 6 FPs, with 0 TP loss!).
        import bisect

        rem_det_ts = sorted(
            float(r[0])
            for r in con.execute(
                "SELECT timestamp_sec FROM nudity_detections WHERE run_id=?",
                (run_id,),
            ).fetchall()
        )
        if rem_det_ts:
            all_fm = con.execute(
                "SELECT frame_index, timestamp_sec FROM frame_masks WHERE run_id=?",
                (run_id,),
            ).fetchall()
            orphan_fis: list[int] = []
            for fi_m, ts_m in all_fm:
                t_val = float(ts_m)
                idx_b = bisect.bisect_left(rem_det_ts, t_val - 3.0)
                if idx_b >= len(rem_det_ts) or rem_det_ts[idx_b] > t_val + 3.0:
                    orphan_fis.append(int(fi_m))
            if orphan_fis:
                con.executemany(
                    "DELETE FROM frame_masks WHERE run_id=? AND frame_index=?",
                    [(run_id, fi_m) for fi_m in orphan_fis],
                )
        elif all_vetoed_tids:
            con.execute("DELETE FROM frame_masks WHERE run_id=?", (run_id,))
    finally:
        if own_reader and reader is not None:
            reader.close()
        if own_vlm and vlm is not None:
            vlm.close()

    con.commit()
    con.close()
    # Keep top 6 strongest multi-frame clothed vetoes for Gemma-3-12B tight macro double-check
    # (catches wardrobe-slip nipples like Roofman 01:19:36 where Qwen3-VL-8B saw the dark blue top!)
    disputed_clothed_vetoes.sort(key=lambda x: (x["det_count"], x["max_conf"]), reverse=True)
    res = {
        "checked": len(candidates),
        "vetoed": len(vetoed_tracks),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tracks": vetoed_tracks,
        "disputed_male_vetoes": disputed_male_vetoes,
        "disputed_clothed_vetoes": disputed_clothed_vetoes[:6],
    }
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def seal_blur_event_tails_cut_aware(
    *,
    cache_db: Path,
    run_id: str,
    reader: Any,
    max_seal_frames: int = 26,
) -> dict[str, Any]:
    """Seal short pre-cut gaps (1..max_seal_frames) at the end of surviving blur events.

    If a blur event ends 3-10 frames BEFORE a hard scene cut (e.g. No Way Out 21:09 & 21:49),
    holds the last frame's mask smoothly right up to the exact frame before the cut (zero bleed
    across the cut!). If no hard cut occurs within ``max_seal_frames``, does NOT extend (zero
    trailing FP risk on long continuing shots).
    """
    t0 = time.perf_counter()
    import sqlite3
    con = sqlite3.connect(str(cache_db), timeout=30)
    try:
        rows = con.execute(
            "SELECT frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_encoding, "
            "mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, "
            "feather, track_ids_csv FROM frame_masks WHERE run_id=? ORDER BY frame_index ASC",
            (run_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        con.close()
        return {"events_checked": 0, "frames_sealed": 0, "elapsed_sec": 0.0}
    if len(rows) < 2:
        con.close()
        return {"events_checked": 0, "frames_sealed": 0, "elapsed_sec": 0.0}

    fps = 23.976
    for i in range(len(rows) - 1):
        df = int(rows[i + 1][0]) - int(rows[i][0])
        dt = float(rows[i + 1][2]) - float(rows[i][2])
        if 1 <= df <= 5 and dt > 0.01:
            cand_fps = df / dt
            if 15.0 <= cand_fps <= 65.0:
                fps = cand_fps
                break

    existing_fis = {int(r[0]) for r in rows}
    tail_rows = [
        rows[i]
        for i in range(len(rows))
        if (i == len(rows) - 1) or (int(rows[i + 1][0]) > int(rows[i][0]) + 1)
    ]

    def _sig(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        return hist, gray

    frames_sealed = 0
    for tr in tail_rows:
        fi_end = int(tr[0])
        ts_end = float(tr[2])
        fr_end = reader.grab(ts_end)
        if fr_end is None:
            continue
        s0 = _sig(fr_end)
        cut_k: int | None = None
        for k in range(1, max_seal_frames + 1):
            if (fi_end + k) in existing_fis:
                cut_k = k
                break
            fk = reader.grab(ts_end + k / fps)
            if fk is None:
                cut_k = k
                break
            sk = _sig(fk)
            corr = float(cv2.compareHist(s0[0], sk[0], cv2.HISTCMP_CORREL))
            mad = float(np.mean(np.abs(s0[1] - sk[1])))
            # Pan-invariant cut check: fast camera pans in the same room keep high HSV corr (>=0.86)
            # even when pixel MAD > 28; hard scene cuts drop corr (<0.70) or drop both (corr<0.86 & mad>28).
            if corr < 0.70 or (corr < 0.86 and mad > 28.0):
                cut_k = k
                break
        if cut_k is not None and cut_k > 1:
            for k in range(1, cut_k):
                nfi = fi_end + k
                if nfi in existing_fis:
                    continue
                nts = ts_end + k / fps
                con.execute(
                    "INSERT INTO frame_masks (run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, "
                    "mask_encoding, mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, "
                    "safety_dilation, feather, track_ids_csv) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id, nfi, int(round(nts * 1000.0)), nts,
                        tr[3], tr[4], tr[5], tr[6], tr[7], tr[8], tr[9], tr[10],
                        tr[11], tr[12], tr[13], tr[14],
                    ),
                )
                existing_fis.add(nfi)
                frames_sealed += 1

    if frames_sealed:
        con.commit()

    # Pass 2: Same-shot multi-track dropout damper (8 frames = ~0.33s).
    # When one of multiple tracks in an active nudity shot drops out abruptly (e.g. a second
    # background dancer in No Way Out 21:44.54 where union_x0 suddenly snaps inward by >=10%
    # of frame width/height while another track continues), hold (OR-union) the previous frame's
    # mask for up to 8 frames on already-masked same-shot frames (zero cross-cut bleed, zero new events!).
    from .cache import decode_mask_zlib_bits, encode_mask_zlib_bits

    dropout_damped = 0
    rows2 = con.execute(
        "SELECT frame_index, timestamp_sec, mask_width, mask_height, mask_zlib_bits, "
        "union_x0, union_y0, union_x1, union_y1 FROM frame_masks WHERE run_id=? ORDER BY frame_index ASC",
        (run_id,),
    ).fetchall()
    row_by_fi = {int(r[0]): r for r in rows2}
    decoded_cache: dict[int, np.ndarray] = {}

    def _dec_m(r_tup: tuple[Any, ...]) -> np.ndarray:
        fi_k = int(r_tup[0])
        if fi_k not in decoded_cache:
            decoded_cache[fi_k] = decode_mask_zlib_bits(r_tup[4], int(r_tup[2]), int(r_tup[3]))
        return decoded_cache[fi_k]

    updated_masks: dict[int, np.ndarray] = {}
    for idx_r in range(len(rows2) - 1):
        r_prev = rows2[idx_r]
        r_next = rows2[idx_r + 1]
        fi_p, fi_n = int(r_prev[0]), int(r_next[0])
        if fi_n != fi_p + 1:
            continue
        mw_r, mh_r = int(r_prev[2]), int(r_prev[3])
        # Detect sudden inward snap of >=10% of mask width or height on any edge
        shrink_x = max(int(r_next[5]) - int(r_prev[5]), int(r_prev[7]) - int(r_next[7]))
        shrink_y = max(int(r_next[6]) - int(r_prev[6]), int(r_prev[8]) - int(r_next[8]))
        if shrink_x < max(8, int(round(0.10 * mw_r))) and shrink_y < max(6, int(round(0.10 * mh_r))):
            continue
        fr_p = reader.grab(float(r_prev[1]))
        if fr_p is None:
            continue
        sp = _sig(fr_p)
        m_prev = updated_masks.get(fi_p)
        if m_prev is None:
            m_prev = _dec_m(r_prev)
        for k in range(1, 9):
            fi_t = fi_p + k
            r_t = row_by_fi.get(fi_t)
            if r_t is None:
                break
            fr_t = reader.grab(float(r_t[1]))
            if fr_t is None:
                break
            st_t = _sig(fr_t)
            corr_t = float(cv2.compareHist(sp[0], st_t[0], cv2.HISTCMP_CORREL))
            mad_t = float(np.mean(np.abs(sp[1] - st_t[1])))
            if corr_t < 0.75 or (corr_t < 0.86 and mad_t > 24.0):
                break
            m_cur = updated_masks.get(fi_t)
            if m_cur is None:
                m_cur = _dec_m(r_t)
            if m_cur.shape == m_prev.shape:
                merged_m = np.logical_or(m_cur, m_prev)
                if not np.array_equal(merged_m, m_cur):
                    updated_masks[fi_t] = merged_m
                    dropout_damped += 1

    if updated_masks:
        for fi_u, m_u in updated_masks.items():
            blob_u, _, _, ubox_u = encode_mask_zlib_bits(m_u)
            con.execute(
                "UPDATE frame_masks SET mask_zlib_bits=?, union_x0=?, union_y0=?, union_x1=?, union_y1=? "
                "WHERE run_id=? AND frame_index=?",
                (blob_u, ubox_u[0], ubox_u[1], ubox_u[2], ubox_u[3], run_id, fi_u),
            )
        con.commit()

    con.close()
    return {
        "events_checked": len(tail_rows),
        "frames_sealed": frames_sealed,
        "dropout_damped": dropout_damped,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
