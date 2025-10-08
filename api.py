"""FastAPI for JournalBot — the local brain that answers nicely.

Endpoints are small, predictable, and boring (on purpose). The interesting
bits live in `analysis`, `retrieval`, and `storage`. We keep:
- readiness/warmup so the UI doesn't hit cold models
- a tiny lock around LLM calls (stability > chaos)
- minimal shapes in/out so the UI stays lightweight
"""
from typing import List, Optional
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from storage import save_entry, load_recent_entries, load_all_entries
from analysis import reflective, creative
from models import get_emotion_classifier, get_nlp, get_llm
from retrieval import embed_texts
from config import WARMUP_ON_STARTUP, CORS_ALLOW_ORIGINS


app = FastAPI(title="JournalBot API")

# Allow configured origins (local UI). Keep this tight unless you *need* to widen it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ready flag flips after warmup (models touched, embeddings primed)
_ready = False


class EntryIn(BaseModel):
    """Payload for saving an entry. Mode is "reflective" or "creative"."""
    mode: str
    text: str
    quality_mode: Optional[bool] = True


class AnalyzeIn(BaseModel):
    """Payload for analysis. Context can be implicit (retrieve) or explicit (IDs)."""
    mode: str
    text: str
    use_context: bool = False
    quality_mode: Optional[bool] = True
    context_entry_ids: Optional[List[str]] = None


@app.get("/")
def root():
    return {"name": "JournalBot API", "ready": _ready}


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/readyz")
def readyz():
    return {"ready": _ready}


@app.on_event("startup")
def warmup():
    """Touch models and embedding stack so first request isn't a buzzkill."""
    global _ready
    if not WARMUP_ON_STARTUP:
        _ready = True
        return
    try:
        get_emotion_classifier()
        get_nlp()
        get_llm()
        embed_texts(["warmup"])  # prime the embedder path
        _ready = True
    except Exception:
        _ready = False


@app.post("/entries")
def create_entry(payload: EntryIn):
    entry_id = save_entry(payload.mode, payload.text, meta={"quality_mode": payload.quality_mode})
    return {"id": entry_id}


@app.get("/entries")
def list_entries(mode: Optional[str] = None, limit: int = 50, offset: int = 0):
    """Return newest-first entries (thin view) so the UI can render a quick list."""
    items = load_all_entries(mode) if mode else (load_all_entries("reflective") + load_all_entries("creative"))
    items = items[::-1]
    sliced = items[offset:offset+limit]
    return {"items": [{"id": x.get("id"), "mode": x.get("mode"), "text": x.get("text"), "created_at": x.get("created_at")} for x in sliced]}


# Serialize LLM calls with a global lock. One model, one lane, no head-on collisions.
_generation_lock = threading.Lock()


@app.post("/analyze")
def analyze(payload: AnalyzeIn):
    # If explicit context IDs are provided, prefer them over retrieval
    selected_texts: Optional[List[str]] = None
    if payload.context_entry_ids:
        all_items = load_all_entries(payload.mode)
        id_to_text = {it.get("id"): it.get("text", "") for it in all_items}
        selected_texts = [id_to_text.get(i, "") for i in payload.context_entry_ids if id_to_text.get(i)]

    with _generation_lock:
        if payload.mode == "reflective":
            output = reflective(payload.text, use_context=payload.use_context, quality_mode=bool(payload.quality_mode), past_texts_override=selected_texts)
        else:
            output = creative(payload.text, use_context=payload.use_context, quality_mode=bool(payload.quality_mode), past_texts_override=selected_texts)
    return {"output": output}


@app.get("/entries/recent")
def recent(mode: str, limit: int = 5):
    items = load_recent_entries(mode, limit=limit)
    return {"items": items}
