# JournalBot — local, private, and actually useful ._.

JournalBot is a local AI journaling app. It helps you:
- make sense of your feelings (Reflective)
- spot themes/metaphors in your writing (Creative)
- pull in relevant past entries on demand (Context)

No cloud. No API keys. No surprise bills. Just your laptop and some neural nets.

## Why this exists (and why local)
- Privacy: entries never leave your machine
- Cost: $0 in API spend (college‑budget‑friendly)
- Quality: strong local models + retrieval + multi‑pass when you want depth

## What it does
- Reflective mode: direct, second‑person reflections that don’t talk “about” you like a lab specimen
- Creative mode: succinct insights into motifs, tone, and emotional undercurrents
- Analyze with Past Context: semantic search over your saved entries; also let you hand‑pick context
- Quality mode: longer outputs + optional draft → critique → polish (slower, better)

## Tech (short and sweet)
- Backend: FastAPI (Python)
- UI: Streamlit
- Neural nets: GPT4All (local LLM, GGUF), Hugging Face Transformers (emotion), sentence‑transformers (embeddings)
- NLP: spaCy (cause cues)
- Storage: JSONL under `data/` (DB later when it matters)

## Features
- Save entries; browse and select specific past entries as context
- Reflective and Creative analyses with second‑person tone
- Retrieval‑augmented generation for context continuity
- Quality mode (multi‑pass draft→critique→polish, longer outputs, more emotions)
- Readiness check and model warmup on API start

## Requirements
- Python 3.12+
- Local LLM file (GGUF) for GPT4All (e.g., `nous-hermes-llama2-13b.Q4_0.gguf`)
- macOS/Windows/Linux; runs CPU‑only by default (PyTorch optional MPS on macOS)

## Setup
```bash
# 1) Create and activate a virtualenv
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3) Install spaCy English model
python -m spacy download en_core_web_sm

# 4) Place your GPT4All model file (GGUF)
# Example: put it in ./models and set the environment variable
export GPT4ALL_MODEL=./models/nous-hermes-llama2-13b.Q4_0.gguf
```

## Run
### Start the API (FastAPI)
```bash
uvicorn api:app --host 127.0.0.1 --port 8000
# health:   curl http://127.0.0.1:8000/healthz
# ready?:   curl http://127.0.0.1:8000/readyz
```
- UI (Streamlit):
```bash
streamlit run journalBotApp.py
# if prompted: API Base URL = http://127.0.0.1:8000
```

## Use it (flow)
1) Pick Reflective or Creative
2) Type your entry
3) Save (it goes to `data/` locally)
4) In the sidebar, optionally select past entries for context
5) Analyze (or Analyze with Past Context)
6) Flip Quality mode when you want extra depth (it’s slower, worth it)

## API quicklook
- GET `/` → `{ name, ready }`
- GET `/healthz` → `{ ok }`
- GET `/readyz` → `{ ready }`
- POST `/entries` → `{ id }` (body: `{ mode, text, quality_mode? }`)
- GET `/entries?mode=&limit=&offset=` → `{ items: [...] }`
- POST `/analyze` → `{ output }`
  - Body fields:
    - `mode`: `reflective` | `creative`
    - `text`: the entry to analyze
    - `use_context`: include retrieved/selected context
    - `quality_mode`: toggle longer outputs + multi‑pass
    - `context_entry_ids?`: explicit entry IDs to use as context

## Performance notes (no fluff)
- Single LLM instance behind a tiny queue (stability > chaos)
- Quality mode = more tokens + multi‑pass (draft → critique → polish)
- Retrieval uses normalized embeddings + cosine similarity; small LRU cache makes repeats snappy

## Data & privacy
- Entries live in `data/*.jsonl`, on your machine
- No external calls for analysis, period

## Troubleshooting
- “Model won’t load” → Check `GPT4ALL_MODEL` path to your GGUF file
- “UI can’t find entries” → Is API running? Is `/readyz` true?
- macOS note: MPS isn’t used inside Docker; stick with venv locally

## CLI (if you like terminals)
```bash
python journalBotLogic.py
```
Same brain as the UI, just text‑only.

---

I built this to keep journals private, fast, and helpful without vendor vibes. If you want Docker, a DB, or per‑user memory next, say the word. :'P
