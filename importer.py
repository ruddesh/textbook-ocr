"""
Vocab Importer — textbook photo → structured vocab JSON → _data.js

Two extraction modes:
  Mode A (fast)   — PaddleOCR extracts text, Qwen2.5 structures it into JSON
  Mode B (vision) — qwen2-vl reads the image directly and returns JSON

Auto mode tries A first; falls back to B if OCR yields too little Chinese text.

Run:
  python importer.py           # http://localhost:7777
  DATA_JS_PATH=../path/_data.js python importer.py
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"
STAGING_PATH = BASE_DIR / "staging.json"

# Path to _data.js — defaults to sibling of vocab-importer (../  _data.js)
DATA_JS_PATH = Path(os.environ.get("DATA_JS_PATH", str(BASE_DIR.parent / "_data.js")))

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_TEXT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b-instruct")
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")

# Minimum Chinese characters PaddleOCR must find for Mode A to be trusted.
# Real vocab pages typically have hundreds of CJK glyphs; if OCR found fewer
# than ~30 either it's not a vocab page or OCR mostly failed. 5 was way too
# lenient — it let stray page headers trigger "fast mode worked" on pages
# where the actual table wasn't read at all.
MIN_CHINESE_CHARS = 30

# PaddleOCR confidence floor. 0.5 was permissive enough to keep cropped /
# distorted glyphs that come back garbled. 0.7 drops obvious junk without
# losing real words.
OCR_CONF_MIN = 0.7

# Max concurrent extractions per /extract request. Vision mode in particular
# is heavy (~15-25s per image on Apple Silicon), so two or three in flight
# keeps the GPU saturated without thrashing.
EXTRACT_CONCURRENCY = int(os.environ.get("EXTRACT_CONCURRENCY", "3"))

# Resize photos before sending to the vision model. iPhone photos are
# ~4032x3024 — that's 12 megapixels of base64 going over the wire to Ollama
# for no good reason. 1600 px max keeps text crisp while ~6x'ing
# upload+inference speed.
VISION_MAX_DIM = int(os.environ.get("VISION_MAX_DIM", "1600"))

# Canonical POS taxonomy used by _data.js (audited from existing entries —
# real counts in parens). Importer must produce values from this set so new
# entries don't fragment the vocab.html filter buttons.
#   N (190), V (46), Vs (40), Phrase (32), Adv (30), M (15), V-sep (14),
#   Vst (11), Conj (10), Ptc (9), Vaux (9), Name (8), Vi (8), Prep (7),
#   Ph (7), Det (3), Vp (3), Num (2), N/V (2)
# Note: Ptc is the dominant convention (9 entries) vs Particle (1). Stick
# with Ptc and let the next dedupe / migration sweep clean the orphan.
POS_TAXONOMY = (
    "N", "V", "Vs", "Vst", "Vi", "Vp", "Vaux", "V-sep",
    "Adv", "Conj", "Prep", "Det", "Ptc", "M", "Phrase", "Name", "Num",
)

_paddle_ocr = None
_paddle_load_error: Optional[str] = None

# OpenCC converter for Simplified → Traditional, lazy-loaded.
_opencc_s2t = None
_opencc_load_error: Optional[str] = None

def _get_opencc():
    """Lazy-load OpenCC. We use s2t to detect + auto-convert any Simplified
    characters that slipped through the LLM prompt. CLAUDE.md is strict:
    no Simplified in content files unless explicitly asked."""
    global _opencc_s2t, _opencc_load_error
    if _opencc_s2t is not None or _opencc_load_error:
        return _opencc_s2t
    try:
        from opencc import OpenCC
        _opencc_s2t = OpenCC("s2t")
    except Exception as e:
        _opencc_load_error = str(e)
        print(f"[opencc] Failed to load: {e}")
    return _opencc_s2t


# Cached set of chars already present in _data.js. Used by /extract to mark
# duplicates so the user doesn't re-import words they already have.
_known_chars_cache: Optional[Set[str]] = None
_known_chars_mtime: float = 0.0

def _known_chars() -> Set[str]:
    """Return the set of vocab chars currently in _data.js.

    Cached, invalidated when the file's mtime changes — re-parses cheaply
    on edit. Empty set when the file is missing (no dedupe possible).
    """
    global _known_chars_cache, _known_chars_mtime
    if not DATA_JS_PATH.exists():
        return set()
    mtime = DATA_JS_PATH.stat().st_mtime
    if _known_chars_cache is not None and mtime == _known_chars_mtime:
        return _known_chars_cache
    text = DATA_JS_PATH.read_text(encoding="utf-8")
    # Match `char: "..."` at the start of vocab entries — the same pattern
    # `/append` writes. Strict-ish anchor (followed by `, py:`) so we don't
    # pick up `char:` keys in mnemonic objects.
    found = re.findall(r'char:\s*"([^"]+)"\s*,\s*py:\s*"', text)
    _known_chars_cache = set(found)
    _known_chars_mtime = mtime
    return _known_chars_cache


# Parser for the `lessonMeta` array. Surfaces it to the frontend so the user
# can see which lesson numbers already exist (and pre-fill label/title when
# editing an existing lesson). We parse with regex rather than a real JS
# parser because _data.js uses single-quoted unquoted-key syntax that JSON
# can't load.
_LESSON_META_RE = re.compile(
    r"\{\s*lessons\s*:\s*\[([^\]]*)\]\s*,"
    r"\s*label\s*:\s*'([^']*)'\s*,"
    r"\s*emoji\s*:\s*'([^']*)'\s*,"
    r"\s*title\s*:\s*'([^']*)'\s*,?\s*\}"
)

def _parse_lesson_meta(text: str) -> List[Dict]:
    """Return the existing lessonMeta entries as plain dicts. Best-effort —
    falls back to [] when _data.js has been edited in a way the regex can't
    match (e.g. somebody added a new field). Used for read-only UI hints."""
    out: List[Dict] = []
    for m in _LESSON_META_RE.finditer(text):
        lessons_raw, label, emoji, title = m.groups()
        nums = [int(s.strip()) for s in lessons_raw.split(",") if s.strip().isdigit()]
        out.append({"lessons": nums, "label": label, "emoji": emoji, "title": title})
    return out


def _known_lessons() -> List[Dict]:
    """All lessonMeta entries currently in _data.js (cached via mtime check
    inside _known_chars's caller; we just re-parse on each call since this
    is cheap and only used by GET /lesson-meta + /append)."""
    if not DATA_JS_PATH.exists():
        return []
    return _parse_lesson_meta(DATA_JS_PATH.read_text(encoding="utf-8"))


def _normalize_entry(entry: Dict) -> Dict:
    """Normalize a freshly-extracted vocab entry.

    Three correctness sweeps that the model can't be trusted to do itself:

      1. Trad-only: convert any Simplified chars via OpenCC, set
         `had_simplified` so the UI can flag it. Without this, mixing in
         Simplified silently corrupts _data.js and breaks the Traditional-
         characters rule from CLAUDE.md.

      2. POS normalization: snap to the canonical taxonomy. The LLM
         occasionally returns "Particle" instead of "Ptc", "Measure" for
         "M", etc. Anything unrecognized falls back to "Phrase" (the
         safest catch-all) and we mark `pos_was_unknown` so the user
         picks the right value in the review table.

      3. Pinyin auto-fix from characters: pypinyin is deterministic
         ground truth. Overwrite the LLM's pinyin when it differs from
         pypinyin's output (after light normalization) — flag the row
         so the user can double-check polyphones.
    """
    out = dict(entry)
    char = (out.get("char") or "").strip()
    out["char"] = char

    # --- Trad-only enforcement -----------------------------------------------
    cc = _get_opencc()
    if cc and char:
        converted = cc.convert(char)
        if converted != char:
            out["char"] = converted
            out["had_simplified"] = True

    # --- POS normalization ---------------------------------------------------
    pos = (out.get("pos") or "").strip()
    pos_aliases = {
        "Particle": "Ptc", "particle": "Ptc",
        "Measure": "M", "measure": "M", "MW": "M",
        "Verb": "V", "Noun": "N", "Adverb": "Adv",
        "Conjunction": "Conj", "Preposition": "Prep",
        "Number": "Num", "Numeral": "Num",
        "Place": "Phrase",  # locative phrases — closest existing bucket
    }
    if pos in pos_aliases:
        pos = pos_aliases[pos]
    if pos not in POS_TAXONOMY:
        out["pos_was_unknown"] = pos or "(empty)"
        pos = "Phrase"  # safest default — the reviewer will fix it
    out["pos"] = pos

    # --- Pinyin auto-fix -----------------------------------------------------
    if out["char"]:
        try:
            from pypinyin import pinyin, Style
            tone_pinyin = pinyin(
                out["char"], style=Style.TONE, heteronym=False,
            )
            authoritative = " ".join(seg[0] for seg in tone_pinyin if seg).strip()
        except Exception as e:
            authoritative = ""
            print(f"[pinyin] auto-fix failed on {out['char']!r}: {e}")

        given = (out.get("py") or "").strip()
        if authoritative:
            # Compare on a loose normalized form so cosmetic differences
            # (leading caps, missing inter-word spaces) don't trigger a flag.
            def _norm(s): return re.sub(r"\s+", "", s.lower())
            if _norm(authoritative) != _norm(given):
                out["py_was_changed"] = given
                out["py"] = authoritative
            elif not given:
                out["py"] = authoritative

    return out


# ---------------------------------------------------------------------------
# PaddleOCR (lazy load)
# ---------------------------------------------------------------------------

def get_paddle():
    global _paddle_ocr, _paddle_load_error
    if _paddle_ocr is not None:
        return _paddle_ocr
    if _paddle_load_error:
        return None
    try:
        from paddleocr import PaddleOCR
        # lang="ch" handles Traditional + Simplified Chinese + English.
        # use_textline_orientation replaces the deprecated use_angle_cls in v2.8+.
        try:
            _paddle_ocr = PaddleOCR(use_textline_orientation=True, lang="ch")
        except TypeError:
            # Older paddleocr API fallback
            _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="ch")
        print("[paddle] PaddleOCR loaded.")
    except Exception as e:
        _paddle_load_error = str(e)
        print(f"[paddle] Failed to load: {e}")
    return _paddle_ocr


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")

_EXTRACTION_PROMPT = """\
Look at this Chinese language textbook vocabulary section.
Extract every vocabulary entry and return ONLY a JSON array — no prose, no code fences, no explanation.

Each item must have exactly these fields:
  "char"    — Chinese characters (Traditional only, never Simplified)
  "py"      — pinyin with tone marks (e.g. nǐ hǎo, not ni3 hao3)
  "pos"     — part of speech: one of N (noun), V (verb), Vs (stative verb),
               Vst (transitive stative), Vi (intransitive), Vp (process),
               Vaux (auxiliary), V-sep (separable), Adv, Conj, Prep, Det,
               Ptc (particle, NOT "Particle"), M (measure word), Phrase,
               Name (proper name), Num (numeral)
  "meaning" — English definition (short, clear)
  "lesson"  — lesson number as an integer if visible on the page, otherwise null

If you are unsure about a field, make your best guess. Do not skip entries.
Return only the JSON array. Example:
[{"char":"你好","py":"nǐ hǎo","pos":"Phrase","meaning":"hello","lesson":1}]
"""


def _ocr_extract_text(image_path: str) -> str:
    """Run PaddleOCR on an image, return concatenated text lines.

    PaddleOCR changed its return shape between 2.7 and 2.8:

      Pre-2.8:  [[ [box, (text, conf)], ... ]]
                   list of pages; each page a list of [box, (text, conf)] pairs
      Post-2.8: [{"rec_texts": [...], "rec_scores": [...], ...}, ...]
                   list of dict / OCRResult objects with parallel arrays

    The previous parser only handled the old shape. On 2.8+ it crashed with
    "string index out of range" because iterating the new dict yields its
    string keys, and `line[1][1]` on a short key string raises immediately.
    This handles both shapes plus an unknown future shape (logged + skipped).
    """
    ocr = get_paddle()
    if ocr is None:
        return ""

    try:
        # 2.8+ dropped the `cls` kwarg; 2.7 still needs it. Probe and adapt.
        try:
            result = ocr.ocr(image_path)
        except TypeError:
            result = ocr.ocr(image_path, cls=True)
    except Exception as e:
        print(f"[paddle] OCR call failed: {type(e).__name__}: {e}")
        return ""

    if not result:
        return ""

    lines: List[str] = []

    def _add(text, conf) -> None:
        if not text:
            return
        try:
            c = float(conf) if conf is not None else 1.0
        except (TypeError, ValueError):
            c = 1.0
        if c > OCR_CONF_MIN:
            lines.append(str(text))

    for page in result:
        if page is None:
            continue

        # --- Shape A: PaddleOCR 2.8+ dict / OCRResult --------------------
        texts = getattr(page, "rec_texts", None)
        scores = getattr(page, "rec_scores", None)
        if texts is None and isinstance(page, dict):
            texts = page.get("rec_texts")
            scores = page.get("rec_scores")
        if texts is not None:
            scores = scores if scores is not None else [1.0] * len(texts)
            for t, s in zip(texts, scores):
                _add(t, s)
            continue

        # --- Shape B: PaddleOCR ≤ 2.7 list of [box, (text, conf)] --------
        if not isinstance(page, (list, tuple)):
            # Unknown shape — log it once so we can adapt, then move on.
            print(f"[paddle] unexpected page shape: {type(page).__name__}; "
                  f"sample={str(page)[:120]!r}")
            continue
        for line in page:
            if not isinstance(line, (list, tuple)) or len(line) < 2:
                continue
            pair = line[1]
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                _add(pair[0], pair[1])
            elif isinstance(pair, dict):
                _add(pair.get("text") or pair.get("transcription"),
                     pair.get("score") or pair.get("confidence"))

    return "\n".join(lines)


def _count_chinese(text: str) -> int:
    return len(_CHINESE_RE.findall(text))


def _parse_json_response(raw: str) -> List[Dict]:
    """Best-effort JSON array extraction from model output."""
    raw = raw.strip()
    # Strip code fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    # Find first [...] block
    start = raw.find("[")
    end = raw.rfind("]")
    if 0 <= start < end:
        try:
            data = json.loads(raw[start:end + 1])
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return []


async def _ollama_text(prompt: str) -> str:
    """Send a text-only prompt to Ollama (Qwen2.5)."""
    body = {
        "model": OLLAMA_TEXT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 2000},
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=body)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")


async def _ollama_vision(image_b64: str) -> str:
    """Send an image to Ollama qwen2-vl."""
    body = {
        "model": OLLAMA_VISION_MODEL,
        "messages": [{
            "role": "user",
            "content": _EXTRACTION_PROMPT,
            "images": [image_b64],
        }],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 2000},
    }
    async with httpx.AsyncClient(timeout=180.0) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=body)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")


def _preprocess_image_bytes(content: bytes) -> bytes:
    """Resize a raw image to VISION_MAX_DIM on its longest edge.

    Returns the original bytes unchanged if Pillow isn't available or the
    image is already small enough. iPhone photos are 12 MP — sending them
    raw to the vision model wastes upload time + base64 expansion.
    """
    try:
        from PIL import Image
    except ImportError:
        return content
    try:
        img = Image.open(io.BytesIO(content))
        w, h = img.size
        longest = max(w, h)
        if longest <= VISION_MAX_DIM:
            return content
        scale = VISION_MAX_DIM / longest
        new_size = (int(w * scale), int(h * scale))
        img = img.convert("RGB")  # JPEG-safe (PNG with alpha would otherwise fail)
        img = img.resize(new_size, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()
    except Exception as e:
        print(f"[preprocess] resize failed, sending original: {e}")
        return content


async def extract_vocab(
    image_path: str, image_b64: str, mode: str,
) -> tuple[List[Dict], str, Dict]:
    """
    Extract vocab entries from an image.
    Returns (entries, mode_used, diag) where:
      mode_used: "fast" or "vision" — which pipeline produced the entries.
      diag:      step-by-step counters + a `note` field surfaced in the
                 /extract response so silent failures (OCR found nothing,
                 model returned empty JSON, etc.) are visible to the user.

    Behaviour change in this version: Auto mode now falls back to Vision
    whenever Fast yields 0 entries, not just when OCR couldn't read enough
    Chinese. Previously a "fast (0)" silent dud would never trigger fallback.
    """
    diag: Dict = {"mode_requested": mode}

    # --- Vision-only path ----------------------------------------------------
    if mode == "vision":
        raw = await _ollama_vision(image_b64)
        diag["vision_reply_chars"] = len(raw or "")
        entries = _parse_json_response(raw)
        diag["vision_entries"] = len(entries)
        if not entries:
            diag["note"] = f"qwen2.5vl returned {len(raw or '')} chars of reply but 0 parsed entries"
        return entries, "vision", diag

    # --- Fast / Auto: OCR + Qwen ---------------------------------------------
    if mode in ("fast", "auto"):
        ocr_text = _ocr_extract_text(image_path)
        chinese_count = _count_chinese(ocr_text)
        diag["ocr_chars"] = chinese_count
        diag["ocr_preview"] = (ocr_text or "")[:80]
        print(f"[extract] OCR yielded {len(ocr_text)} chars total, "
              f"{chinese_count} Chinese · preview: {diag['ocr_preview']!r}")

        # If OCR caught enough Chinese, send it to Qwen.
        fast_entries: List[Dict] = []
        if chinese_count >= MIN_CHINESE_CHARS:
            prompt = (
                f"{_EXTRACTION_PROMPT}\n\n"
                f"Here is the OCR text extracted from the page:\n\n{ocr_text}"
            )
            try:
                raw = await _ollama_text(prompt)
                diag["ollama_reply_chars"] = len(raw or "")
                fast_entries = _parse_json_response(raw)
                diag["fast_entries"] = len(fast_entries)
                print(f"[extract] Qwen produced {len(raw or '')} chars → "
                      f"{len(fast_entries)} entries.")
            except Exception as e:
                diag["fast_error"] = f"{type(e).__name__}: {e}"
                print(f"[extract] Qwen call failed: {e}")
        else:
            diag["fast_skipped"] = (
                f"OCR only found {chinese_count} Chinese chars "
                f"(threshold {MIN_CHINESE_CHARS}); skipped Qwen"
            )
            print(f"[extract] {diag['fast_skipped']}")

        if fast_entries:
            return fast_entries, "fast", diag

        # Fast produced nothing. In Auto mode, fall back to Vision — this is
        # the fix for the "fast (0)" silent dud: any zero-entry Fast result
        # (low OCR yield OR empty Qwen reply OR Qwen error) now retries via
        # qwen2.5vl. In Fast mode (user explicitly chose OCR-only), don't
        # fall back; return [] + a helpful note instead.
        if mode == "auto":
            print("[extract] Fast yielded 0 entries — falling back to Vision.")
            try:
                raw = await _ollama_vision(image_b64)
                diag["vision_reply_chars"] = len(raw or "")
                entries = _parse_json_response(raw)
                diag["vision_entries"] = len(entries)
                if not entries:
                    diag["note"] = (
                        "Both Fast and Vision returned 0 entries. "
                        "Check that the photo is a vocabulary table (not "
                        "a prose page) and try cropping to the table only."
                    )
                return entries, "vision", diag
            except Exception as e:
                diag["vision_error"] = f"{type(e).__name__}: {e}"
                diag["note"] = f"Fast yielded 0 and Vision fallback failed: {e}"
                return [], "fast", diag

        # Pure Fast mode: explain why we returned empty.
        if "fast_skipped" in diag:
            diag["note"] = (
                f"{diag['fast_skipped']}. PaddleOCR couldn't read the page "
                "well — try the Vision or Auto mode instead."
            )
        elif diag.get("fast_entries") == 0:
            diag["note"] = (
                f"OCR found {chinese_count} Chinese chars but Qwen returned "
                "0 structured entries. Try Vision mode for a direct read."
            )
        else:
            diag["note"] = (
                "Fast mode produced 0 entries. Try Vision mode instead."
            )
        return [], "fast", diag

    return [], "fast", diag


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Vocab Importer")


# Pre-warm PaddleOCR on startup so the FIRST user request doesn't appear
# to hang for 30-90s while paddlepaddle downloads its model weights and
# loads them into memory. This runs in the background (asyncio task) so
# the server still binds quickly and `/health` becomes available immediately
# — clients see paddle_ok=false during the warm-up window and `true` once
# the load finishes. Cheap to skip if PADDLE_WARMUP=0 is set.
@app.on_event("startup")
async def _prewarm_paddle():
    if os.environ.get("PADDLE_WARMUP", "1") in ("0", "false", "no"):
        return
    import asyncio as _asyncio
    def _load():
        ok = get_paddle()
        if ok is not None:
            print("[startup] PaddleOCR pre-warmed and ready.")
        elif _paddle_load_error:
            print(f"[startup] PaddleOCR not loaded — Vision mode still works. ({_paddle_load_error})")
    _asyncio.get_event_loop().run_in_executor(None, _load)


@app.get("/")
def root():
    if INDEX_HTML.exists():
        return FileResponse(str(INDEX_HTML))
    return JSONResponse({"error": "index.html not found"}, status_code=404)


@app.get("/health")
async def health():
    paddle_ok = get_paddle() is not None
    vision_ok = False
    text_ok = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            if r.ok:
                models = [m["name"] for m in r.json().get("models", [])]
                # Match against the configured model names by their family
                # prefix — "qwen2.5:14b-instruct" matches if any model starts
                # with "qwen2.5", and the vision model matches by its own
                # family prefix (e.g. "qwen2.5vl"). The old hardcoded
                # "qwen2-vl" check missed qwen2.5vl entirely.
                text_family   = OLLAMA_TEXT_MODEL.split(":")[0]
                vision_family = OLLAMA_VISION_MODEL.split(":")[0]
                text_ok   = any(text_family   in m for m in models)
                vision_ok = any(vision_family in m for m in models)
    except Exception:
        pass

    return {
        "paddle_ocr": paddle_ok,
        "paddle_error": _paddle_load_error,
        "ollama_text": text_ok,
        "ollama_vision": vision_ok,
        "text_model": OLLAMA_TEXT_MODEL,
        "vision_model": OLLAMA_VISION_MODEL,
        "data_js": str(DATA_JS_PATH),
        "data_js_exists": DATA_JS_PATH.exists(),
        "known_chars": len(_known_chars()),
    }


@app.post("/extract")
async def extract_endpoint(
    images: List[UploadFile] = File(...),
    mode: str = Form(default="auto"),
):
    """
    Extract vocab from one or more images.

    mode: "auto" | "fast" | "vision"
    Returns: {"entries": [...], "mode_used": "...", "per_image": [...]}
    """
    if mode not in ("auto", "fast", "vision"):
        raise HTTPException(400, detail="mode must be auto, fast, or vision")

    if not images:
        raise HTTPException(400, detail="No images uploaded.")

    # Read all uploads up front (FastAPI's UploadFile.read is async).
    # We can't bound this with the semaphore because by the time we'd
    # enter the worker, the SpooledTemporaryFile may already be closed.
    raw_uploads: List[Tuple[str, bytes]] = []
    for upload in images:
        content = await upload.read()
        raw_uploads.append((upload.filename or "img.jpg", content))

    sem = asyncio.Semaphore(EXTRACT_CONCURRENCY)

    async def _process_one(filename: str, content: bytes) -> Dict:
        """Run extraction on a single image. Returns a per-image result dict
        including any error string so the UI can show partial successes."""
        suffix = Path(filename).suffix or ".jpg"
        # Resize for vision; PaddleOCR is fine with originals.
        vision_content = _preprocess_image_bytes(content)

        async with sem:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(content)  # OCR uses the full-res copy
                    tmp_path = tmp.name
                image_b64 = base64.b64encode(vision_content).decode("utf-8")
                entries, mode_used, diag = await extract_vocab(tmp_path, image_b64, mode)
                entries = [_normalize_entry(e) for e in entries if e.get("char")]
                return {
                    "filename": filename,
                    "mode_used": mode_used,
                    "entries": entries,
                    "count": len(entries),
                    "error": None,
                    "diag": diag,
                }
            except httpx.ConnectError as e:
                return {"filename": filename, "entries": [], "count": 0,
                        "error": f"Can't reach Ollama at {OLLAMA_URL} ({e})", "diag": {}}
            except Exception as e:
                return {"filename": filename, "entries": [], "count": 0,
                        "error": f"Extraction failed: {type(e).__name__}: {e}", "diag": {}}
            finally:
                if tmp_path:
                    try: os.unlink(tmp_path)
                    except OSError: pass

    results = await asyncio.gather(*[_process_one(fn, c) for fn, c in raw_uploads])

    all_entries: List[Dict] = []
    per_image = []
    for res in results:
        all_entries.extend(res.get("entries") or [])
        per_image.append({
            "filename": res["filename"],
            "mode_used": res.get("mode_used"),
            "count": res["count"],
            "error": res["error"],
            "diag": res.get("diag") or {},
        })

    # Mark duplicates against existing _data.js + dedupe within this batch
    # (same char shown on two pages of one upload). The UI hides duplicates
    # behind a toggle so the user can see they exist but doesn't re-import
    # by mistake.
    known = _known_chars()
    seen_in_batch: Set[str] = set()
    for e in all_entries:
        ch = e.get("char", "")
        if not ch:
            continue
        if ch in known:
            e["is_duplicate"] = True
            e["duplicate_reason"] = "already in _data.js"
        elif ch in seen_in_batch:
            e["is_duplicate"] = True
            e["duplicate_reason"] = "repeated in this batch"
        seen_in_batch.add(ch)

    return {
        "entries": all_entries,
        "total": len(all_entries),
        "duplicates": sum(1 for e in all_entries if e.get("is_duplicate")),
        "had_simplified": sum(1 for e in all_entries if e.get("had_simplified")),
        "pinyin_corrected": sum(1 for e in all_entries if e.get("py_was_changed")),
        "per_image": per_image,
    }


_ENRICH_PROMPT_TEMPLATE = """\
For the Traditional Chinese word "{char}" (pinyin: {py}, meaning: "{meaning}", POS: {pos}):

Return ONLY a JSON object with exactly these fields — no prose, no code fences:

  "mnemonic": array of 2-4 objects shaped {{"pos": <label>, "part": <component>, "tip": <memory hint>}}
  "example_zh": ONE short Traditional Chinese example sentence using the word (daily life, textbook-appropriate, ≤12 chars)
  "example_py": Hanyu Pinyin for the sentence with tone marks and proper word spacing (e.g. "Nǐ hǎo" not "ni3 hao3")
  "example_en": short, natural English translation

Mnemonic guidance:
- Decompose the character into radicals/components. For a multi-character word, use one entry per Chinese character.
- Position labels: "Left", "Right", "Top", "Bottom", "Center", "Inner", "Outer", "Whole", "Both", or the literal character for word-level entries.
- The "tip" should connect the component visually or semantically to the meaning — keep each tip under 14 words.

Traditional only. Never Simplified.

Schema example:
{{
  "mnemonic": [
    {{"pos": "Left", "part": "亻", "tip": "person radical"}},
    {{"pos": "Right", "part": "尔", "tip": "archaic form of 'you' — another person standing before you"}}
  ],
  "example_zh": "你是哪國人？",
  "example_py": "Nǐ shì nǎ guó rén?",
  "example_en": "Which country are you from?"
}}
"""


def _parse_enrich_json(raw: str) -> Optional[Dict]:
    """Same defensive JSON parsing as _parse_json_response, but for an object
    rather than an array. Returns None if we can't extract a usable dict."""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{"); end = raw.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(raw[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass
    return None


async def _enrich_entry(entry: Dict) -> Dict:
    """Add mnemonic[] + example_zh/py/en to a single entry via the local LLM.

    Mutates and returns `entry`. On any failure, leaves the entry alone
    and records `enrich_error` so the UI can surface what went wrong.
    """
    char = (entry.get("char") or "").strip()
    if not char:
        return entry
    prompt = _ENRICH_PROMPT_TEMPLATE.format(
        char=char,
        py=entry.get("py") or "",
        meaning=entry.get("meaning") or "",
        pos=entry.get("pos") or "Phrase",
    )
    try:
        raw = await _ollama_text(prompt)
    except Exception as e:
        entry["enrich_error"] = f"{type(e).__name__}: {e}"
        return entry

    obj = _parse_enrich_json(raw)
    if not obj:
        entry["enrich_error"] = "Could not parse JSON from model"
        return entry

    # Mnemonic: keep only items that have part + tip.
    mnemonic = obj.get("mnemonic") or []
    if isinstance(mnemonic, list):
        clean = []
        for m in mnemonic:
            if isinstance(m, dict) and m.get("part") and m.get("tip"):
                clean.append({
                    "pos": str(m.get("pos") or "Whole"),
                    "part": str(m["part"]),
                    "tip": str(m["tip"]),
                })
        entry["mnemonic"] = clean
    else:
        entry["mnemonic"] = []

    # Example: take all three fields if present; one missing = drop all.
    ex_zh = (obj.get("example_zh") or "").strip()
    ex_py = (obj.get("example_py") or "").strip()
    ex_en = (obj.get("example_en") or "").strip()
    if ex_zh and ex_en:
        # Trad-only enforcement on the example too.
        cc = _get_opencc()
        if cc:
            converted = cc.convert(ex_zh)
            if converted != ex_zh:
                ex_zh = converted
        # If pinyin is missing or looks ASCII (no tone marks), regenerate.
        try:
            from pypinyin import pinyin as _pinyin, Style
            if not ex_py or not re.search(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüńň]", ex_py):
                ex_py = " ".join(
                    seg[0] for seg in _pinyin(ex_zh, style=Style.TONE) if seg
                )
        except Exception:
            pass
        entry["example_zh"] = ex_zh
        entry["example_py"] = ex_py
        entry["example_en"] = ex_en

    entry.pop("enrich_error", None)
    return entry


@app.post("/enrich")
async def enrich_staging():
    """Run the local LLM over every staged entry to fill in mnemonic and
    example sentence fields. Sequential (Qwen is single-GPU on Mac so parallel
    calls just queue) — caller should expect ~3-5s per entry.

    Returns a summary the UI uses to decide whether the user wants to
    review again before appending.
    """
    if not STAGING_PATH.exists():
        raise HTTPException(400, detail="No staged entries. Stage first.")
    entries: List[Dict] = json.loads(STAGING_PATH.read_text(encoding="utf-8"))
    if not entries:
        raise HTTPException(400, detail="staging.json is empty.")

    enriched = 0
    failed = 0
    for i, e in enumerate(entries):
        # Skip entries that already have both fields — re-running /enrich
        # shouldn't burn LLM time on already-done work. Override by clearing
        # mnemonic in the UI first.
        if e.get("mnemonic") and e.get("example_zh"):
            continue
        try:
            entries[i] = await _enrich_entry(e)
            if entries[i].get("mnemonic") and entries[i].get("example_zh"):
                enriched += 1
            else:
                failed += 1
        except Exception as ex:
            entries[i]["enrich_error"] = str(ex)
            failed += 1

    STAGING_PATH.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return {
        "ok": True,
        "total": len(entries),
        "enriched": enriched,
        "failed": failed,
        "entries": entries,
    }


@app.post("/stage")
async def stage(payload: Dict):
    """Save reviewed vocab entries to staging.json.

    Default behaviour is to MERGE with any existing staged entries (deduped
    by char, new payload wins on conflict). Pass `replace: true` to clobber
    the existing staging instead — used by the UI's "clear staging" button.
    """
    entries = payload.get("entries", [])
    replace = bool(payload.get("replace"))
    if not isinstance(entries, list):
        raise HTTPException(400, detail="entries must be a list")

    if not replace and STAGING_PATH.exists():
        try:
            existing = json.loads(STAGING_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        if isinstance(existing, list):
            # Merge: existing entries first, payload overrides on char match.
            new_chars = {e.get("char") for e in entries if e.get("char")}
            kept = [e for e in existing if e.get("char") and e["char"] not in new_chars]
            entries = kept + entries

    STAGING_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "count": len(entries), "path": str(STAGING_PATH), "replaced": replace}


@app.get("/staging")
def get_staging():
    """Return current staging.json contents."""
    if not STAGING_PATH.exists():
        return {"entries": [], "count": 0}
    entries = json.loads(STAGING_PATH.read_text(encoding="utf-8"))
    return {"entries": entries, "count": len(entries)}


def _js_string(s: str) -> str:
    """Escape for a double-quoted JS string literal. Used for both the vocab
    and examples snippets. JSON.dumps would add outer quotes we'd strip
    back off, so we do it directly."""
    return (s.replace("\\", "\\\\")
             .replace('"', '\\"')
             .replace("\n", "\\n"))


def _format_vocab_line(e: Dict) -> str:
    """Render a single staging entry as the one-line vocab[] form used by
    _data.js. Kept identical to the hand-written entries so git diffs stay
    tight and the surrounding file style is preserved."""
    char = e.get("char", "")
    py = e.get("py", "")
    pos = e.get("pos", "")
    meaning = e.get("meaning", "")
    lesson = e.get("lesson")
    lesson_val = str(lesson) if lesson is not None else "null"
    mnemonic = e.get("mnemonic", [])
    mnemonic_json = json.dumps(mnemonic, ensure_ascii=False)
    return (f'  {{ char: "{_js_string(char)}", py: "{_js_string(py)}", '
            f'pos: "{pos}", meaning: "{_js_string(meaning)}", '
            f'lesson: {lesson_val}, mnemonic: {mnemonic_json} }},')


def _format_example_line(char: str, ex_zh: str, ex_py: str, ex_en: str) -> str:
    return (f'  "{_js_string(char)}": {{ zh: "{_js_string(ex_zh)}", '
            f'py: "{_js_string(ex_py)}", en: "{_js_string(ex_en)}" }},')


def _splice_into_block(source: str, opener_re: str, closer_token: str,
                       lesson_to_lines: Dict, marker_label: str = "Lesson") -> Tuple[str, int, int]:
    """Splice grouped lines into a `const X = [...]` or `const X = {...}` block,
    respecting existing `// ── Lesson N ──` markers.

    For each lesson number N in `lesson_to_lines`:
      - If a `// ── Lesson N ──` marker exists inside the block, insert that
        lesson's lines at the END of the corresponding block (just before
        the next marker, or before the block's closing token).
      - If no marker exists for N, append a new `// ── Lesson N ──` block
        right before the closing token.

    Returns (new_source, inserts_into_existing_blocks, blocks_created).
    """
    open_match = re.search(opener_re, source)
    if not open_match:
        return source, 0, 0
    open_end = open_match.end()
    close_pos = source.find(closer_token, open_end)
    if close_pos == -1:
        return source, 0, 0

    # Find all existing markers inside this block: list of (lesson_num, marker_start, content_start)
    # `content_start` = position right after the marker's newline.
    inside = source[open_end:close_pos]
    markers: List[Tuple[int, int, int]] = []
    for m in re.finditer(r"(?:^|\n)([ \t]*//\s*──\s*" + re.escape(marker_label) + r"\s+(\d+)[^\n]*\n)",
                         inside):
        lesson_num = int(m.group(2))
        marker_start = open_end + m.start(1)  # position relative to source
        content_start = open_end + m.end(1)
        markers.append((lesson_num, marker_start, content_start))
    markers.sort(key=lambda t: t[1])

    # Compute each existing marker's END boundary (= start of next marker, or close_pos).
    boundaries: Dict[int, int] = {}
    for i, (num, _, content_start) in enumerate(markers):
        next_marker_pos = markers[i + 1][1] if i + 1 < len(markers) else close_pos
        boundaries[num] = next_marker_pos

    # Build a list of edits to apply in reverse order (so offsets stay valid).
    edits: List[Tuple[int, str]] = []  # (insert_position, text_to_insert)
    inserts_existing = 0
    inserts_new = 0
    for lesson_num in sorted(lesson_to_lines.keys(), key=lambda x: (x is None, x or 0)):
        lines = lesson_to_lines[lesson_num]
        if not lines:
            continue
        body = "\n".join(lines)
        if lesson_num is not None and lesson_num in boundaries:
            # Splice at end of existing lesson block. Add a newline buffer so
            # the new lines visually attach to the rest of that lesson group.
            insert_pos = boundaries[lesson_num]
            edits.append((insert_pos, body + "\n"))
            inserts_existing += 1
        else:
            # No marker yet — create a fresh block right before the closer.
            # Format matches the existing in-file style: blank line above,
            # comment marker, body, then close.
            label = f"{marker_label} {lesson_num}" if lesson_num is not None else "Imported (no lesson)"
            block = f"\n  // ── {label} ──\n{body}\n"
            edits.append((close_pos, block))
            inserts_new += 1

    # Apply edits in REVERSE source order so earlier positions don't shift.
    edits.sort(key=lambda t: t[0], reverse=True)
    new_source = source
    for pos, text in edits:
        new_source = new_source[:pos] + text + new_source[pos:]

    return new_source, inserts_existing, inserts_new


def _splice_lesson_meta(source: str, lesson_meta: Dict) -> Tuple[str, bool]:
    """Insert a new lessonMeta row if the lesson number isn't already there.

    Returns (new_source, was_inserted). Idempotent — if the lesson is
    already present in any existing lessonMeta entry's `lessons` array,
    leaves the source unchanged.
    """
    nums = lesson_meta.get("lessons") or []
    label = lesson_meta.get("label") or ""
    emoji = lesson_meta.get("emoji") or ""
    title = lesson_meta.get("title") or ""
    if not nums or not title or not label:
        return source, False

    # Already there?
    existing = _parse_lesson_meta(source)
    existing_nums: Set[int] = set()
    for m in existing:
        for n in m.get("lessons", []):
            existing_nums.add(int(n))
    if all(int(n) in existing_nums for n in nums):
        return source, False

    open_match = re.search(r"const\s+lessonMeta\s*=\s*\[", source)
    if not open_match:
        return source, False
    close_pos = source.find("];", open_match.end())
    if close_pos == -1:
        return source, False

    nums_str = ", ".join(str(int(n)) for n in nums)
    new_row = (
        f"  {{ lessons: [{nums_str}], "
        f"label: '{label}', emoji: '{emoji}', title: '{title}' }},\n"
    )
    return source[:close_pos] + new_row + source[close_pos:], True


@app.post("/append")
async def append_to_data_js(payload: Optional[Dict] = None):
    """
    Append staged vocab entries to _data.js.

    Optional payload:
      {
        "lesson_meta": {
          "lessons": [13],
          "label":   "L13",
          "emoji":   "🚆",
          "title":   "Lesson 13 — Travel and Transportation"
        }
      }

    If lesson_meta is present and the lesson number isn't already in
    `lessonMeta`, a new row is inserted there too.

    Behaviour summary:
      - Entries are grouped by their `lesson` field.
      - For each lesson, if a `// ── Lesson N ──` marker exists inside the
        vocab[] (and vocabExamples{}) block, entries are spliced at the end
        of that block. Otherwise a fresh marker + block is created.
      - A `_data.js.bak` snapshot is written before any mutation.
      - When _data.js can't be found at DATA_JS_PATH, the response is a
        downloadable snippet you can paste in by hand.
    """
    if not STAGING_PATH.exists():
        raise HTTPException(400, detail="No staged entries. Run /stage first.")

    entries: List[Dict] = json.loads(STAGING_PATH.read_text(encoding="utf-8"))
    if not entries:
        raise HTTPException(400, detail="staging.json is empty.")

    lesson_meta = (payload or {}).get("lesson_meta") or {}

    # Group lines per lesson number for the lesson-aware splice. Entries
    # with no lesson go under None and end up in a single "(no lesson)" tail
    # block — surfaces them visibly rather than dumping into Lesson 1.
    vocab_by_lesson: Dict[Optional[int], List[str]] = {}
    examples_by_lesson: Dict[Optional[int], List[str]] = {}
    examples_count = 0

    for e in entries:
        lesson = e.get("lesson")
        try:
            lesson_key: Optional[int] = int(lesson) if lesson is not None else None
        except (TypeError, ValueError):
            lesson_key = None
        vocab_by_lesson.setdefault(lesson_key, []).append(_format_vocab_line(e))

        ex_zh = (e.get("example_zh") or "").strip()
        ex_py = (e.get("example_py") or "").strip()
        ex_en = (e.get("example_en") or "").strip()
        if ex_zh and ex_en:
            examples_by_lesson.setdefault(lesson_key, []).append(
                _format_example_line(e.get("char", ""), ex_zh, ex_py, ex_en)
            )
            examples_count += 1

    # If we have no _data.js to write into, return a snippet for hand-paste.
    if not DATA_JS_PATH.exists():
        download_lines: List[str] = []
        if lesson_meta.get("lessons"):
            nums = ", ".join(str(int(n)) for n in lesson_meta["lessons"])
            download_lines.append(
                "// ── lessonMeta row to add ──\n"
                f"  {{ lessons: [{nums}], label: '{lesson_meta.get('label','')}', "
                f"emoji: '{lesson_meta.get('emoji','')}', title: '{lesson_meta.get('title','')}' }},"
            )
        for lk, lines in sorted(vocab_by_lesson.items(), key=lambda t: (t[0] is None, t[0] or 0)):
            label = f"Lesson {lk}" if lk is not None else "(no lesson)"
            download_lines.append(f"\n// ── vocab — {label} ──\n" + "\n".join(lines))
        for lk, lines in sorted(examples_by_lesson.items(), key=lambda t: (t[0] is None, t[0] or 0)):
            label = f"Lesson {lk}" if lk is not None else "(no lesson)"
            download_lines.append(f"\n// ── vocabExamples — {label} ──\n" + "\n".join(lines))
        return Response(
            content="\n".join(download_lines),
            media_type="text/plain",
            headers={"Content-Disposition": "attachment; filename=vocab_entries.js"},
        )

    source = DATA_JS_PATH.read_text(encoding="utf-8")

    # Snapshot before any write — single-step undo for users without git.
    backup_path = DATA_JS_PATH.with_suffix(DATA_JS_PATH.suffix + ".bak")
    backup_path.write_text(source, encoding="utf-8")

    # 1. lessonMeta (if asked + missing)
    new_source, meta_inserted = _splice_lesson_meta(source, lesson_meta) if lesson_meta else (source, False)

    # 2. vocab[] — splice per-lesson
    new_source, vocab_existing, vocab_new = _splice_into_block(
        new_source, r"const\s+vocab\s*=\s*\[", "];", vocab_by_lesson,
    )

    # 3. vocabExamples{} — same lesson-aware splice
    examples_existing = examples_new = 0
    if examples_by_lesson:
        new_source, examples_existing, examples_new = _splice_into_block(
            new_source, r"const\s+vocabExamples\s*=\s*\{", "};", examples_by_lesson,
        )

    DATA_JS_PATH.write_text(new_source, encoding="utf-8")

    # Invalidate the known-chars cache so re-extracting after an append
    # immediately recognizes the just-added entries as duplicates.
    global _known_chars_cache, _known_chars_mtime
    _known_chars_cache = None
    _known_chars_mtime = 0.0

    # Clear staging after successful append
    STAGING_PATH.write_text("[]", encoding="utf-8")

    return {
        "ok": True,
        "appended": len(entries),
        "examples_appended": examples_count,
        "lesson_meta_inserted": meta_inserted,
        "vocab_blocks": {"existing": vocab_existing, "new": vocab_new},
        "examples_blocks": {"existing": examples_existing, "new": examples_new},
        "data_js": str(DATA_JS_PATH),
        "backup": str(backup_path),
    }


@app.get("/lesson-meta")
def get_lesson_meta():
    """Existing lessonMeta entries from _data.js, plus a derived list of
    individual lesson numbers + their titles. Used by the UI to pre-fill
    label/title fields when the user picks an existing lesson, and to
    warn when the chosen number collides with a different label."""
    meta = _known_lessons()
    by_num = {}
    for m in meta:
        for n in m.get("lessons", []):
            by_num[int(n)] = {
                "lessons": m["lessons"],
                "label": m["label"],
                "emoji": m["emoji"],
                "title": m["title"],
            }
    return {
        "entries": meta,
        "by_number": by_num,
        "data_js": str(DATA_JS_PATH),
        "data_js_exists": DATA_JS_PATH.exists(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("importer:app", host="0.0.0.0", port=7777, reload=False)
