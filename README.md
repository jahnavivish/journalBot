# JournalBot

A journaling app that runs entirely on your laptop. Write an entry, pick **reflective** (for feelings) or **creative** (for writing), and a local language model responds. Nothing leaves your machine.

## How it works

- **Reflective:** an emotion classifier finds the strongest feelings in your entry, a simple keyword check looks for a likely cause, and the model replies to the details you actually wrote.
- **Creative:** the model looks for themes, metaphors and patterns, and suggests ways to develop the piece.
- **Patterns over time:** every analysis looks back at your saved entries, finds the most similar ones with sentence embeddings, and points out what keeps coming back, with dates. You can also check specific entries in the sidebar to compare against.
- **Quality mode:** the model drafts a reply, critiques it, then rewrites it. Slower.

Models: Llama 3.1 8B through [Ollama](https://ollama.com), [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) for emotions, and all-MiniLM-L6-v2 for embeddings.

## Setup

Needs Python 3.12, [Ollama](https://ollama.com), and about 6 GB of free disk space.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the model (about 5 GB):

```bash
ollama pull llama3.1:8b
```

To try a different model, pull it and change `MODEL` at the top of `journalBotLogic.py`.

The emotion and embedding models download automatically the first time you run the app.

## Run

```bash
streamlit run journalBotApp.py
```

The first analysis takes a while because the models are loading. After that, a reply takes about 10–20 seconds on an M2 Pro. Quality mode takes about 30 seconds.

## Where your entries go

`data/entries.jsonl`, in this folder. It's in `.gitignore`, so it never gets committed.
