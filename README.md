# JournalBot

Journaling has been a very important tool for me creatively and emotionally, and it's helped so many people I know. I thought it would be fun to mix my love for NLP/comp ling and emotion and art to get something like a journal that helps you understand yourself and find patterns maybe you weren't looking at or aware of or didn't know were noticeable.

A journaling app that runs on your laptop. Write an entry, pick reflective (for feelings) or creative (for writing), and a local language model responds. Your entries never leave your machine.

## How it works

In reflective mode, the model replies to the details you actually wrote. In creative mode, it looks for themes, metaphors and images, and suggests where the piece could go next.

Every analysis also looks back at your saved entries. Sentence embeddings find the most similar ones, and the model points out what keeps coming back, with dates. You can also check specific entries in the sidebar to compare against.

When you save a reflective entry, an emotion classifier scores it and spaCy pulls out what it's about (the nouns, in their base form, minus filler words and dates). The sidebar charts your mood over time and lists what keeps coming up, with the mood attached, like "mom: 4 entries, mostly sadness".

Quality mode has the model draft a reply, critique it, then rewrite it. It's slower.

Models: Llama 3.1 8B through [Ollama](https://ollama.com), [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) for emotions, spaCy's `en_core_web_sm` for topics, and all-MiniLM-L6-v2 for embeddings.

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

## What it gets wrong

The emotion classifier works best on short text. On longer entries with mixed feelings it can latch onto the wrong thing. An entry about cramming for midterms scored as joy, and calling yourself a fraud reads as disgust.

Topics are just nouns, so one word can mean two things. "Note" counts study notes and a note from your mom as the same topic.

The embeddings are better at matching entries that use the same words than entries about the same thing. Looking back sometimes misses connections a person would catch.

Llama 3.1 8B's tone changes from run to run. Quality mode helps sometimes, not always.
