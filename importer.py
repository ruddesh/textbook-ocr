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
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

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
# Used for /enrich (mnemonic + example generation) — strictly text in/out,
# so any chat-capable Ollama model works.
OLLAMA_TEXT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b-instruct")
# Used for /extract — vision-language model reads the photo directly.
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")

# Max concurrent extractions per /extract request. Vision is heavy
# (~8-15s per image on Apple Silicon), so two or three in flight keeps the
# GPU saturated without thrashing.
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
# Extraction prompt (used for both /extract and the LLM enrichment pass)
# ---------------------------------------------------------------------------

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
    """Send an image to qwen2.5vl and return the full reply (non-streaming).

    Kept for any caller that doesn't care about progress events. Streaming
    callers should use _ollama_vision_streaming instead.
    """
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


async def _ollama_vision_streaming(image_b64: str, on_chunk):
    """Send an image to qwen2.5vl with stream=true; call `on_chunk(text)`
    for every chunk Ollama emits. Returns the fully-assembled reply string.

    `on_chunk` is awaited so callers can push events out to clients without
    buffering. Errors propagate normally — caller should wrap.
    """
    body = {
        "model": OLLAMA_VISION_MODEL,
        "messages": [{
            "role": "user",
            "content": _EXTRACTION_PROMPT,
            "images": [image_b64],
        }],
        "stream": True,
        "options": {"temperature": 0.1, "num_predict": 2000},
    }
    parts: List[str] = []
    async with httpx.AsyncClient(timeout=180.0) as client:
        async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=body) as r:
            r.raise_for_status()
            # Ollama streams newline-delimited JSON objects, each shaped like:
            #   {"message": {"content": "..."}, "done": false}
            # — the final object carries "done": true with totals.
            async for line in r.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = (obj.get("message") or {}).get("content") or ""
                if text:
                    parts.append(text)
                    try:
                        await on_chunk(text)
                    except Exception:
                        # A failed status push must not kill the extraction.
                        pass
                if obj.get("done"):
                    break
    return "".join(parts)


# Register HEIC/HEIF opener with Pillow on import. iPhones default to
# HEIC and qwen2.5vl can't decode it — we need to re-encode to JPEG
# before sending. pillow-heif registers itself with PIL.Image so
# Image.open() handles .heic transparently after this single call.
_heif_registered = False
def _ensure_heif():
    global _heif_registered
    if _heif_registered:
        return
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        _heif_registered = True
    except ImportError:
        # pillow-heif is optional at runtime — HEIC uploads will fail with
        # a clean "Couldn't decode image" message from extract_endpoint.
        pass


def _preprocess_image_bytes(content: bytes) -> bytes:
    """Open an uploaded image and return JPEG bytes sized for the vision model.

    Three things happen here:
      1. HEIC → JPEG. iPhone photos are HEIC by default and qwen2.5vl
         can't decode that format directly. pillow-heif registers a
         Pillow plugin so PIL.Image.open() handles it transparently.
      2. Resize to VISION_MAX_DIM on the longest edge. iPhone photos
         are 12 MP — sending them raw wastes upload time and vision tokens.
      3. Always re-encode to JPEG (quality 88). Even if the source is
         already small JPEG, we standardize the output. PNG-with-alpha
         and HEIC both need conversion; JPEG-passthrough is fine since
         the size win is marginal.
    """
    _ensure_heif()
    try:
        from PIL import Image
    except ImportError:
        # No Pillow at all — pass bytes through and hope the model can read them.
        return content
    try:
        img = Image.open(io.BytesIO(content))
        # Force load now so EXIF orientation is applied before we resize.
        img.load()
        # Apple photos carry EXIF orientation — auto-rotate or the vision
        # model sees the image sideways.
        try:
            from PIL import ImageOps
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > VISION_MAX_DIM:
            scale = VISION_MAX_DIM / longest
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()
    except Exception as e:
        # Re-raise — the caller wraps this in a clean per-image error.
        # Returning original bytes would land an undecodable HEIC at the
        # vision model and the user wouldn't see what went wrong.
        raise RuntimeError(f"image preprocessing failed: {e}") from e


async def extract_vocab(
    image_b64: str,
) -> tuple[List[Dict], str, Dict]:
    """
    Extract vocab entries from an image using the local vision-language model.

    Returns (entries, mode_used, diag). `mode_used` is always "vision" now —
    kept in the tuple for API stability with callers that already unpack
    three values. `diag` carries reply-length + entries-found counters and
    a human-readable `note` when extraction silently produced zero rows.

    The OCR pipeline (PaddleOCR + Qwen text) was removed: on Apple Silicon
    it was slower than the vision model AND less robust on angled / messy
    photos. qwen2.5vl handles both cases.
    """
    diag: Dict = {}
    raw = await _ollama_vision(image_b64)
    diag["vision_reply_chars"] = len(raw or "")
    entries = _parse_json_response(raw)
    diag["vision_entries"] = len(entries)
    print(f"[extract] qwen2.5vl produced {len(raw or '')} chars → {len(entries)} entries.")
    if not entries:
        diag["note"] = (
            f"qwen2.5vl returned {len(raw or '')} chars of reply but 0 "
            "parsed entries. Check that the photo is a vocabulary table "
            "(not a prose page) and try cropping to the table only."
        )
    return entries, "vision", diag


async def extract_vocab_streaming(image_b64: str, on_progress):
    """Streaming variant of extract_vocab.

    `on_progress` is an async callback invoked with `(stage, info_dict)`:
      stage="vision_chunk", info={"chars": <running total>}  — for each
            chunk received from qwen2.5vl
      stage="parsing"     , info={}
      stage="normalizing" , info={}

    Returns the same `(entries, "vision", diag)` tuple as `extract_vocab`.
    Callers that don't want progress should use `extract_vocab` instead.
    """
    diag: Dict = {}
    chars_so_far = [0]  # box so the closure can mutate

    async def _chunk_cb(text):
        chars_so_far[0] += len(text)
        await on_progress("vision_chunk", {"chars": chars_so_far[0]})

    raw = await _ollama_vision_streaming(image_b64, _chunk_cb)
    await on_progress("parsing", {})
    diag["vision_reply_chars"] = len(raw or "")
    entries = _parse_json_response(raw)
    diag["vision_entries"] = len(entries)
    print(f"[extract] qwen2.5vl produced {len(raw or '')} chars → {len(entries)} entries.")
    if not entries:
        diag["note"] = (
            f"qwen2.5vl returned {len(raw or '')} chars of reply but 0 "
            "parsed entries. Check that the photo is a vocabulary table "
            "(not a prose page) and try cropping to the table only."
        )
    return entries, "vision", diag


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Vocab Importer")


@app.get("/")
def root():
    if INDEX_HTML.exists():
        return FileResponse(str(INDEX_HTML))
    return JSONResponse({"error": "index.html not found"}, status_code=404)


@app.get("/health")
async def health():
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
        "ollama_text": text_ok,
        "ollama_vision": vision_ok,
        "text_model": OLLAMA_TEXT_MODEL,
        "vision_model": OLLAMA_VISION_MODEL,
        "data_js": str(DATA_JS_PATH),
        "data_js_exists": DATA_JS_PATH.exists(),
        "known_chars": len(_known_chars()),
    }


def _sse(event_obj: Dict) -> bytes:
    """Format a JSON object as one Server-Sent Event frame.

    SSE spec: each event is `data: <line>\\n\\n`. We emit JSON in the data
    field so the frontend just parses each frame as a single object.
    """
    return f"data: {json.dumps(event_obj, ensure_ascii=False)}\n\n".encode("utf-8")


@app.post("/extract")
async def extract_endpoint(
    images: List[UploadFile] = File(...),
):
    """
    Extract vocab from images via qwen2.5vl. Returns Server-Sent Events
    streaming progress so the UI can show what's happening per-photo
    instead of staring at a generic spinner.

    Event types (`type` field on every frame):
      batch_started   {total}
      image_started   {filename, index, total}
      image_progress  {filename, index, stage, chars?}  — stage is
                      "preprocessing" | "vision_chunk" | "parsing" | "normalizing"
      image_done      {filename, index, count, error, diag}
      complete        {entries, total, duplicates, had_simplified,
                       pinyin_corrected, per_image}
      error           {message}   — fatal-only; per-image errors ride on
                                     image_done with error != null
    """
    if not images:
        raise HTTPException(400, detail="No images uploaded.")

    # Read all uploads up front (UploadFile is async + tied to the request).
    raw_uploads: List[Tuple[str, bytes]] = []
    for upload in images:
        content = await upload.read()
        raw_uploads.append((upload.filename or "img.jpg", content))

    sem = asyncio.Semaphore(EXTRACT_CONCURRENCY)
    events: asyncio.Queue = asyncio.Queue()

    async def _emit(event: Dict):
        await events.put(event)

    async def _process_one(filename: str, index: int) -> Dict:
        """Run extraction on a single image, pushing progress events to the
        queue as we go. Returns the per-image result dict."""
        content = raw_uploads[index][1]
        await _emit({"type": "image_started",
                     "filename": filename, "index": index, "total": len(raw_uploads)})

        # Preprocessing happens outside the semaphore — it's CPU work
        # (HEIC decode + resize) and we want to overlap it with anything
        # the GPU is doing for other images.
        await _emit({"type": "image_progress", "filename": filename, "index": index,
                     "stage": "preprocessing"})
        try:
            vision_content = _preprocess_image_bytes(content)
        except Exception as e:
            res = {"filename": filename, "entries": [], "count": 0,
                   "error": f"Couldn't decode image: {type(e).__name__}: {e}",
                   "diag": {}}
            await _emit({"type": "image_done", **{k: v for k, v in res.items() if k != "entries"},
                         "index": index})
            return res

        async with sem:
            try:
                image_b64 = base64.b64encode(vision_content).decode("utf-8")

                async def _on_progress(stage: str, info: Dict):
                    await _emit({"type": "image_progress", "filename": filename,
                                 "index": index, "stage": stage, **info})

                entries, mode_used, diag = await extract_vocab_streaming(
                    image_b64, _on_progress,
                )
                await _emit({"type": "image_progress", "filename": filename,
                             "index": index, "stage": "normalizing"})
                entries = [_normalize_entry(e) for e in entries if e.get("char")]
                res = {
                    "filename": filename, "mode_used": mode_used,
                    "entries": entries, "count": len(entries),
                    "error": None, "diag": diag,
                }
            except httpx.ConnectError as e:
                res = {"filename": filename, "entries": [], "count": 0,
                       "error": f"Can't reach Ollama at {OLLAMA_URL} ({e})", "diag": {}}
            except Exception as e:
                res = {"filename": filename, "entries": [], "count": 0,
                       "error": f"Extraction failed: {type(e).__name__}: {e}", "diag": {}}

        # image_done carries everything except the raw entries (those go
        # in the final `complete` event so the UI can render the table once).
        done_evt = {"type": "image_done", "index": index, "filename": filename,
                    "count": res["count"], "error": res["error"],
                    "diag": res.get("diag") or {}}
        if res.get("mode_used"):
            done_evt["mode_used"] = res["mode_used"]
        await _emit(done_evt)
        return res

    async def event_stream():
        # Kick off the batch.
        yield _sse({"type": "batch_started", "total": len(raw_uploads)})

        # Launch tasks; drain the event queue alongside them. Using
        # asyncio.create_task lets us emit progress events the instant they
        # land in the queue, even while other images are still working.
        tasks = [
            asyncio.create_task(_process_one(fn, i))
            for i, (fn, _) in enumerate(raw_uploads)
        ]
        gather_task = asyncio.gather(*tasks, return_exceptions=True)

        # Drain pattern: keep pulling from the queue until all tasks are
        # done AND the queue is empty. A short timeout lets us check the
        # done state without blocking forever on an empty queue.
        while not gather_task.done() or not events.empty():
            try:
                evt = await asyncio.wait_for(events.get(), timeout=0.25)
                yield _sse(evt)
            except asyncio.TimeoutError:
                # Heartbeat keeps proxies / browsers from killing the stream.
                yield b": keepalive\n\n"

        results = await gather_task

        all_entries: List[Dict] = []
        per_image: List[Dict] = []
        for res in results:
            if isinstance(res, Exception):
                per_image.append({"filename": "?", "count": 0,
                                  "error": f"task crashed: {res}", "diag": {}})
                continue
            all_entries.extend(res.get("entries") or [])
            per_image.append({
                "filename": res["filename"],
                "mode_used": res.get("mode_used"),
                "count": res["count"],
                "error": res["error"],
                "diag": res.get("diag") or {},
            })

        # Mark duplicates against existing _data.js + dedupe within this batch.
        # Verbose logging — when the user reports "everything looks like a
        # duplicate", server logs tell us whether _data.js already has those
        # chars or the LLM is duplicating across photos.
        known = _known_chars()
        print(f"[dedupe] {len(all_entries)} new entries vs {len(known)} chars "
              f"already in {DATA_JS_PATH.name}")
        seen_in_batch: Set[str] = set()
        already_in_data = []
        repeated = []
        for e in all_entries:
            ch = e.get("char", "")
            if not ch:
                continue
            if ch in known:
                e["is_duplicate"] = True
                e["duplicate_reason"] = "already in _data.js"
                already_in_data.append(ch)
            elif ch in seen_in_batch:
                e["is_duplicate"] = True
                e["duplicate_reason"] = "repeated in this batch"
                repeated.append(ch)
            seen_in_batch.add(ch)
        if already_in_data:
            preview = ", ".join(already_in_data[:10])
            extra = f" (+{len(already_in_data) - 10} more)" if len(already_in_data) > 10 else ""
            print(f"[dedupe] already in _data.js: {preview}{extra}")
        if repeated:
            print(f"[dedupe] repeated within batch: {', '.join(repeated)}")
        if not already_in_data and not repeated:
            print(f"[dedupe] no duplicates")

        yield _sse({
            "type": "complete",
            "entries": all_entries,
            "total": len(all_entries),
            "duplicates": sum(1 for e in all_entries if e.get("is_duplicate")),
            "had_simplified": sum(1 for e in all_entries if e.get("had_simplified")),
            "pinyin_corrected": sum(1 for e in all_entries if e.get("py_was_changed")),
            "per_image": per_image,
            # Diagnostic context — surfaced in the UI so the user can see
            # what the dedupe was actually checking against, and the
            # breakdown between "in _data.js" vs "repeated in this batch".
            "known_chars_count": len(known),
            "data_js": str(DATA_JS_PATH),
            "data_js_exists": DATA_JS_PATH.exists(),
            "already_in_data": already_in_data,
            "repeated_in_batch": repeated,
        })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            # Prevent buffering by intermediate proxies (nginx etc.). Won't
            # matter on localhost but harmless to set.
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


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
    calls just queue) — ~3-5s per entry.

    Returns Server-Sent Events so the UI can show which word is being
    processed and update rows as each one completes.

    Event types:
      started     {total, to_enrich}   — how many will actually be called
      enriching   {index, char, done, total}  — before each LLM call
      entry_done  {index, char, ok, entry, error?}  — after each call
      complete    {total, enriched, failed, entries}  — all done, staging saved
    """
    if not STAGING_PATH.exists():
        raise HTTPException(400, detail="No staged entries. Stage first.")
    entries: List[Dict] = json.loads(STAGING_PATH.read_text(encoding="utf-8"))
    if not entries:
        raise HTTPException(400, detail="staging.json is empty.")

    # Snapshot for the generator closure — the list is mutated in place.
    work_entries = list(entries)

    async def event_stream():
        todo = [
            (i, e) for i, e in enumerate(work_entries)
            if not (e.get("mnemonic") and e.get("example_zh"))
        ]
        yield _sse({"type": "started", "total": len(work_entries), "to_enrich": len(todo)})

        enriched = 0
        failed = 0
        for done_count, (i, e) in enumerate(todo):
            char = (e.get("char") or "").strip()
            yield _sse({
                "type": "enriching",
                "index": i,
                "char": char,
                "done": done_count,
                "total": len(todo),
            })
            try:
                result = await _enrich_entry(dict(e))
                work_entries[i] = result
                ok = bool(result.get("mnemonic") and result.get("example_zh"))
                if ok:
                    enriched += 1
                else:
                    failed += 1
                yield _sse({
                    "type": "entry_done",
                    "index": i,
                    "char": char,
                    "ok": ok,
                    "error": result.get("enrich_error") if not ok else None,
                    "entry": result,
                })
            except Exception as ex:
                work_entries[i]["enrich_error"] = str(ex)
                failed += 1
                yield _sse({
                    "type": "entry_done",
                    "index": i,
                    "char": char,
                    "ok": False,
                    "error": str(ex),
                    "entry": work_entries[i],
                })

        STAGING_PATH.write_text(
            json.dumps(work_entries, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        yield _sse({
            "type": "complete",
            "total": len(work_entries),
            "enriched": enriched,
            "failed": failed,
            "entries": work_entries,
        })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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


@app.get("/known-chars")
def get_known_chars():
    """Debug endpoint — returns the set of vocab chars currently in _data.js.

    The dedupe check during /extract compares against this set. When users
    report "everything got flagged as duplicate," this is the first thing
    to inspect: `curl localhost:7777/known-chars | jq` should match what
    you'd expect to find in _data.js. If it's empty, the file isn't being
    read (check DATA_JS_PATH env). If it contains the chars you just tried
    to import, they really are already there.
    """
    chars = sorted(_known_chars())
    return {
        "data_js": str(DATA_JS_PATH),
        "data_js_exists": DATA_JS_PATH.exists(),
        "count": len(chars),
        "chars": chars,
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
