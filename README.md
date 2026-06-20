# Vocab Importer

Drag-and-drop textbook photos → extract vocab → review → append to `_data.js`.

## Setup

```bash
cd vocab-importer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For vision fallback mode, pull qwen2.5vl (one-time, ~6GB):
```bash
ollama pull qwen2.5vl:7b
```

## Run

```bash
python importer.py
# Open http://localhost:7777
```

If `_data.js` is not at `../_data.js`, set the path:
```bash
DATA_JS_PATH=/path/to/_data.js python importer.py
```

## Extraction Modes

| Mode | How it works | Best for |
|------|-------------|----------|
| **Auto** | Tries Fast first, falls back to Vision | Default — let it decide |
| **Fast** | PaddleOCR → Qwen2.5 (text only) | Clean, flat textbook pages |
| **Vision** | qwen2.5vl reads image directly | Angled photos, messy layouts |

## Workflow

1. Drop photos → choose mode → **Extract Vocab**
2. Review the table — click any cell to edit, delete bad rows, add missing rows
3. **Stage Entries** → saves to `staging.json`
4. **Append to _data.js** → inserts into the `vocab` array
5. `git diff _data.js` to review before committing
