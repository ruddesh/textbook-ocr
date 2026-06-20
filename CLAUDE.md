# Vocab Importer — project context

A FastAPI tool that turns textbook photos into properly-shaped vocab
entries inside the project's canonical `_data.js`. Local-only, single user.

The flow is **photo → vision model → review/edit → enrich → splice into
`_data.js`**. There is no cloud option here (unlike `voice-buddy/`); the
whole pipeline runs on the user's Mac via Ollama.

## What's here

- `importer.py` — FastAPI server. Routes images through `qwen2.5vl:7b`,
  normalizes the model's output (Trad-only, POS taxonomy, pinyin auto-fix,
  dedupe), persists staged entries, and splices them into `_data.js`
  respecting existing `// ── Lesson N ──` markers.
- `index.html` — single-file UI. Drop zone, review table with inline
  flag pills, lesson metadata form, Enrich + Append buttons.
- `staging.json` — the in-flight batch, between Stage and Append. Merged
  on subsequent stages (`/stage` with `replace: false` by default).
- `setup.sh` — one-shot macOS installer (brew + venv + pulls qwen2.5vl).
- `run.sh` — start/stop/restart/status/logs wrapper for the server.
- `requirements.txt`, `README.md`.

## Run it

```bash
./setup.sh                # one-time
./run.sh start            # http://localhost:7777
./run.sh logs             # tail -f .server.log
```

`_data.js` defaults to `../_data.js` (sibling of `vocab-importer/`).
Override with an env var when the file lives elsewhere:

```bash
DATA_JS_PATH=/opt/homebrew/var/www/personal/chinese-study/_data.js ./run.sh restart
```

## Conventions

- **Traditional characters only.** `_data.js` is the Taiwan-curriculum
  source of truth — never write Simplified into it. `_normalize_entry()`
  uses OpenCC `s2t` to auto-convert if the model returns Simplified, and
  the affected row gets a `had_simplified` flag so the user can verify.
- **POS taxonomy is canonical to `_data.js`.** The full set is
  `N V Vs Vst Vi Vp Vaux V-sep Adv Conj Prep Det Ptc M Phrase Name Num`
  — audited from real data. **`Ptc`** is canonical (9 entries in
  `_data.js`), **not** `Particle` (1 stray entry). Unknown POS values
  fall back to `Phrase` and the row is flagged `pos_was_unknown` for review.
- **Pinyin is ground truth from characters, not the LLM.** `_normalize_entry()`
  runs `pypinyin` (`Style.TONE`) against the Chinese characters and overwrites
  the LLM's pinyin when they disagree (after light whitespace/case
  normalization). The original pinyin is preserved in `py_was_changed`
  for polyphone double-checks.
- **Dedupe before staging.** `_known_chars()` caches the char-set already
  in `_data.js` (mtime-invalidated). Duplicates are flagged
  `is_duplicate` + reason (`"already in _data.js"` or `"repeated in this
  batch"`) — first occurrence kept, repeats marked.
- **Append is lesson-aware and idempotent.** `_splice_into_block()`
  respects existing `// ── Lesson N ──` markers in both `vocab[]` and
  `vocabExamples{}`. If the marker exists, entries land inside that block;
  if not, a new marker block is created at the end. Same-lesson re-append
  is a no-op for `lessonMeta` and merges into the existing vocab block.
- **Always back up before mutating.** `/append` writes
  `_data.js.bak` (one-step rollback) before any edit. Don't add a code
  path that mutates `_data.js` without this snapshot.
- **Vision-only extraction.** The PaddleOCR + "Fast/Auto" code path was
  removed — on Apple Silicon it was slower than `qwen2.5vl:7b` AND less
  robust on angled/messy photos. If you find yourself wanting OCR back,
  add a *cloud* OCR provider (e.g. Google Vision) behind a flag — don't
  reintroduce paddlepaddle.
- **HEIC → JPEG conversion is server-side.** iPhone defaults to HEIC and
  `qwen2.5vl` can't decode it. `_preprocess_image_bytes()` uses
  `pillow_heif` to open + Pillow to re-encode to JPEG (with EXIF
  orientation applied). Any new image format support should go through
  this same function.
- **`/enrich` uses a different model from `/extract`.** `OLLAMA_TEXT_MODEL`
  (default `qwen2.5:14b-instruct`) does mnemonic + example generation;
  `OLLAMA_VISION_MODEL` (default `qwen2.5vl:7b`) does extraction. Keep
  them separately env-overridable. Don't merge.

## Data flow (one batch)

```
   Photos (JPG/PNG/HEIC, any size)
        │
        ▼
   _preprocess_image_bytes()  ─── HEIC→JPEG, EXIF-rotate, resize to 1600 px max
        │
        ▼
   /extract (SSE)              ─── one event stream per request
     │
     ├── for each image (semaphore-bounded, default 3 concurrent):
     │     │
     │     ▼
     │   _ollama_vision_streaming()  ─── qwen2.5vl reads photo, emits chunks
     │     │
     │     ▼
     │   _parse_json_response()  ─── tolerant JSON array extraction
     │     │
     │     ▼
     │   _normalize_entry()  ─── Trad-only, POS snap, pinyin auto-fix
     │
     ▼
   Dedupe sweep (vs _known_chars + within-batch)
        │
        ▼
   /stage     ─── persists staging.json (merges with prior batch by char)
        │
        ▼
   /enrich    ─── (optional) Qwen2.5 fills mnemonic[] + example_zh/py/en
        │
        ▼
   /append   ─── lesson-aware splice into _data.js  + .bak snapshot
                  + lessonMeta row if new lesson
```

## API surface

- `GET /` — serves `index.html`.
- `GET /health` — Ollama text + vision model availability, `_data.js` path
  + known-chars count. UI status chips read from here.
- `GET /lesson-meta` — current `lessonMeta` entries + a `by_number` lookup
  used by the UI to pre-fill labels/titles when the user types an existing
  lesson number.
- `POST /extract` — multipart `images: List[UploadFile]`. Returns
  `text/event-stream` (SSE). Events:
    - `{type: "batch_started", total: N}`
    - `{type: "image_started", filename, index, total}`
    - `{type: "image_progress", filename, stage: "preprocessing"|"vision"|"normalizing", chars?: N}`
    - `{type: "image_done", filename, count, error, diag}`
    - `{type: "complete", entries, total, duplicates, had_simplified, pinyin_corrected, per_image}`
- `POST /stage` — JSON `{entries: [...], replace?: bool}`. Merges with
  existing staging by char unless `replace: true`.
- `GET /staging` — current staging.json contents (for page-load resume).
- `POST /enrich` — runs Qwen text model over each staged entry, fills
  `mnemonic` + `example_zh/py/en`. Sequential — `~3-5s` per word.
- `POST /append` — JSON `{lesson_meta?: {lessons, label, emoji, title}}`.
  Splices entries into `_data.js`. Creates a new `lessonMeta` row only
  when the lesson number isn't already present. Writes `_data.js.bak`
  before any mutation.

## Known limitations

- `qwen2.5vl` JSON output occasionally misses entries on dense pages with
  small fonts. If `/extract` keeps returning low counts, **crop the photo
  to just the vocab table** — the model handles cropped pages much better
  than full-page scans.
- Lesson-marker detection in `_splice_into_block()` matches
  `// ── Lesson \d+` only. Adding entries to the supplementary blocks
  ("Drinks", "Tones") works but creates a fresh `// ── Lesson 6 ──` style
  marker rather than appending to the bespoke heading. Acceptable today;
  worth structuring better if we add more themed supplementaries.
- Append is line-based regex splicing, not a real JS parser. It assumes
  `_data.js` keeps `const vocab = [`, `const vocabExamples = {`, and
  `const lessonMeta = [` as top-level declarations. If anyone restructures
  `_data.js` (e.g. wraps it in IIFE or moves to ESM), the splice will
  break — be ready to update the regex anchors.
- `/enrich` does one LLM call per word and processes serially. ~3-5 s per
  word on M4 Pro, so a 30-word batch takes ~2 minutes. Acceptable for the
  batch sizes this tool sees; not worth parallelizing on a single GPU.

## What to remember when editing

- **Don't touch `_data.js`'s schema invariants.** `vocab[]` entries are
  `{ char, py, pos, meaning, lesson, mnemonic }`. `vocabExamples` keys are
  the Chinese chars; values are `{ zh, py, en }`. `lessonMeta` entries are
  `{ lessons, label, emoji, title }`. The splice + parsing code in
  `importer.py` assumes exactly this shape — adding fields means updating
  the formatters too.
- **`vocab.html`, `flashcards.html`, `quiz.html` all read `_data.js` directly.**
  Whatever you write through `/append` lands in production for the
  user's study UI immediately. There's no separate publish step. So a
  malformed entry breaks the study guide until manually fixed. Lean on
  the .bak snapshot when in doubt.
- **`voice-buddy/` has its own data path.** It does NOT read `_data.js`.
  This importer doesn't keep them in sync — the voice tutor's `vocab.json`
  is derived separately. If the user asks "why isn't the new word in the
  voice tutor," that's the explanation.
- **Don't reintroduce paddlepaddle.** It was removed because it was
  slower than vision on Apple Silicon AND brittle to install. If you
  need OCR for a specific reason (e.g. a future cloud-only flow),
  prefer Google Vision or a hosted OCR API — keep the local stack lean.
- **Don't fork the append logic.** If you find yourself adding a new
  endpoint that also writes to `_data.js`, route it through
  `_splice_into_block()` + the .bak snapshot — don't duplicate the
  edit-and-write code.
