import os
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from config import DATA_DIR_NAME

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, DATA_DIR_NAME)


def ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _file_for_mode(mode: str) -> str:
    sanitized = "reflective" if mode == "reflective" else "creative"
    return os.path.join(DATA_DIR, f"{sanitized}_entries.jsonl")


def save_entry(mode: str, text: str, meta: Optional[Dict] = None) -> str:
    ensure_data_dir()
    entry_id = str(uuid.uuid4())
    record = {
        "id": entry_id,
        "mode": mode,
        "text": text,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    if meta:
        record.update(meta)
    path = _file_for_mode(mode)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return entry_id


def load_recent_entries(mode: str, limit: int = 5) -> List[str]:
    path = _file_for_mode(mode)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        recent = [json.loads(line).get("text", "") for line in lines[-limit:]]
        return [t for t in recent if t]
    except Exception:
        return []


def load_all_entries(mode: str) -> List[Dict]:
    path = _file_for_mode(mode)
    if not os.path.exists(path):
        return []
    out: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out
