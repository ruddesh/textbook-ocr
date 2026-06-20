# Vocab Importer

Drag-and-drop textbook photos → AI extracts vocab → review & edit → append to `_data.js`.

All processing runs locally on your Mac via Ollama. No cloud, no API keys.

---

## Setup

```bash
cd vocab-importer
./setup.sh        # one-time: venv + pip install + optional qwen2.5vl pull
```

Two Ollama models are used:

| Model | Purpose | Size |
|-------|---------|------|
| `qwen2.5vl:7b` | Reads textbook photos, extracts vocab | ~6 GB |
| `qwen2.5:14b-instruct` | Enrich step (mnemonics + examples) | ~9 GB (shared with voice-buddy) |

---

## Run

```bash
./run.sh start      # http://localhost:7777
./run.sh stop
./run.sh restart
./run.sh logs       # tail the server log
```

By default the server looks for `_data.js` at `../_data.js`. If yours is elsewhere:

```bash
DATA_JS_PATH=/path/to/_data.js ./run.sh restart
```

---

## Workflow

### 1. Upload Photos

Drop textbook photos onto the upload zone. Supported formats: **JPG, PNG, WEBP, HEIC** (iPhone photos work directly — HEIC is converted server-side).

### 2. Extract Vocab

Click **Extract Vocab**. The server sends each photo to `qwen2.5vl:7b` which reads the page and returns structured entries. A live progress panel shows each photo as it processes.

The normalizer then automatically:
- Converts any Simplified characters → Traditional
- Fixes pinyin using `pypinyin` (ground truth from the characters, not the model)
- Snaps unknown POS values to the closest valid type
- Flags duplicate entries (already in `_data.js` or repeated in this batch)

Flag pills on each row tell you what was touched:

| Pill | Meaning |
|------|---------|
| `dup` | Already exists in `_data.js` — hidden by default |
| `simp` | Simplified → Traditional conversion was applied |
| `pyfix` | Pinyin was corrected |
| `posfix` | POS was guessed/snapped |

### 3. Review & Edit

Click any cell in the table to edit inline. Delete bad rows with ✕. Add missing rows with **+ Add Row**.

Fill in the **Lesson** form above the table (lesson number, label, emoji, title) and click **Apply to all rows** to set the lesson on every entry at once.

> **Tip:** If the model returns low counts on dense pages, crop the photo to just the vocab table and re-extract — the model handles cropped pages much better than full-page scans.

### 4. Stage Entries

Click **Stage Entries**. This saves to `staging.json` and merges with anything previously staged (so you can process multiple photos across sessions before appending).

### 5. Enrich (optional)

Click **Enrich Staged Entries**. Qwen2.5:14b generates:
- `mnemonic` — character component breakdown with memory tips
- `example_zh` / `example_py` / `example_en` — one example sentence

Takes ~3–5 seconds per word. Entries without enrichment still append correctly — they just show without mnemonics or examples in the study UI.

### 6. Append to _data.js

Click **Append to _data.js**. The server:
1. Writes `_data.js.bak` as a one-step rollback
2. Splices vocab entries into the correct `// ── Lesson N ──` block (creates one if it doesn't exist)
3. Adds example sentences to `vocabExamples{}`
4. Adds a new `lessonMeta` entry if it's a new lesson number
5. Clears `staging.json`

After appending, run `git diff ../_data.js` to review before committing.

---

## Recovery

If an append goes wrong:

```bash
cp ../_data.js.bak ../_data.js
```

---

## Tips

- **Dense pages with small fonts** — crop to just the vocab table before uploading
- **Multiple pages of the same lesson** — upload all at once; the batch dedupes across photos
- **Check `/health`** in the browser to see which models Ollama has available before extracting
- **Staged entries persist** across server restarts — `staging.json` is only cleared after a successful append
