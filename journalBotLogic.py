import json
import os
import uuid
from datetime import datetime, timezone
from functools import cache

import numpy as np
import ollama
import spacy
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# any model you've pulled with `ollama pull` works here
MODEL = "llama3.1:8b"
ENTRIES_FILE = os.path.join(os.path.dirname(__file__), "data", "entries.jsonl")

# past entries scoring below this were mostly unrelated in testing
MIN_SIMILARITY = 0.25

NORMAL = {"emotions": 2, "pastEntries": 3, "maxTokens": 600, "polish": False}
QUALITY = {"emotions": 3, "pastEntries": 5, "maxTokens": 800, "polish": True}


# models load the first time they're used, then stay in memory

@cache
def emotionModel():
    return pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None)


@cache
def nlp():
    return spacy.load("en_core_web_sm")


@cache
def embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# saving entries

def saveEntry(mode, text):
    os.makedirs(os.path.dirname(ENTRIES_FILE), exist_ok=True)
    entry = {
        "id": str(uuid.uuid4()),
        "mode": mode,
        "text": text.strip(),
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(ENTRIES_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def loadEntries(mode):
    if not os.path.exists(ENTRIES_FILE):
        return []
    with open(ENTRIES_FILE, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    return [e for e in entries if e["mode"] == mode][::-1]  # newest first


def similarEntries(text, mode, howMany):
    # skip the entry itself if it's already been saved
    past = [e for e in loadEntries(mode) if e["text"] != text.strip()]
    if not past:
        return []
    vectors = embedder().encode([text] + [e["text"] for e in past], normalize_embeddings=True)
    scores = vectors[1:] @ vectors[0]  # normalized, so dot product = cosine similarity
    best = [i for i in np.argsort(-scores)[:howMany] if scores[i] >= MIN_SIMILARITY]
    return [past[i] for i in best]


def niceDate(isoDate):
    d = datetime.fromisoformat(isoDate).astimezone()
    return f"{d:%b} {d.day}"


# reading the entry

def getEmotions(text, howMany):
    scores = emotionModel()(text, truncation=True)
    if isinstance(scores[0], list):  # some transformers versions wrap single inputs in an extra list
        scores = scores[0]
    strong = [s for s in scores if s["label"] != "neutral" and s["score"] > 0.2]
    return [s["label"] for s in sorted(strong, key=lambda s: s["score"], reverse=True)[:howMany]]


def detectCause(text):
    # maybe unnecessary? find a way to build this into main code without specifically looking for key words?
    for sentence in nlp()(text).sents:
        words = [token.text.lower() for token in sentence]
        if "because" in words or "since" in words or "as" in words or "feel" in sentence.text.lower():
            return sentence.text.strip()
    return ""


# prompts

REFLECTIVE_RULES = """You're replying to someone's private journal entry. Talk to them directly, using "you". Be warm but honest, like a perceptive friend, not a coach or a therapist.

- Be specific. Mention concrete details they actually wrote, so it's obvious you read it closely.
- If earlier entries are included and something clearly keeps coming back (a feeling, a habit, a person, a situation), name that pattern plainly and say roughly when it showed up before. Don't stretch to connect entries that aren't really about the same thing, and don't guess at feelings they didn't write about.
- Match their mood. If the entry is light or happy, keep your reply light and short, and don't go looking for problems.
- No generic advice or reassurance, like "it's completely normal", "everyone makes mistakes", "be kind to yourself", or "practice self-care". Only suggest professional help if they describe being in danger or crisis.
- Don't start with "It sounds like" or "It's okay".
- Plain text, no headings or lists. Two short paragraphs at most.
- End with one honest question that's specific to what they wrote."""

CREATIVE_RULES = """You're responding to a piece of personal creative writing. Speak naturally to the writer using "you" and "your".

- Identify deeper meanings, hidden themes, metaphors, emotional undertones, or recurring patterns they might not be consciously aware of.
- Be specific. Point to particular images, words, or choices in the piece, not general praise. Avoid summarizing it back to them.
- If earlier pieces are included and an image or theme clearly keeps showing up across them, point it out. That's often the most interesting thing to notice. Don't stretch to connect pieces that aren't really related.
- Give 2-3 concrete ideas for expanding the motifs or developing the story further.
- Use a curious and compassionate tone. Do not mention that you are a literary assistant, don't preface the response with any labels, and don't wrap it in quotation marks. Plain text, no headings. Keep it under 250 words."""


def pastEntriesBlock(pastEntries):
    if not pastEntries:
        return ""
    oldestFirst = sorted(pastEntries, key=lambda e: e["createdAt"])
    listed = "\n".join(f"- {niceDate(e['createdAt'])}: {e['text']}" for e in oldestFirst)
    return f"Some of their earlier entries:\n{listed}\n\n"


def reflectiveRequest(text, pastEntries, howManyEmotions):
    emotions = getEmotions(text, howManyEmotions)
    cause = detectCause(text)
    return (
        f"Today is {niceDate(datetime.now(timezone.utc).isoformat())}.\n\n"
        f"{pastEntriesBlock(pastEntries)}"
        f'Their entry today:\n"""\n{text.strip()}\n"""\n\n'
        + (f"Emotions detected: {', '.join(emotions)}.\n" if emotions else "")
        + (f"A possible reason: {cause}\n" if cause else "")
    )


def creativeRequest(text, pastEntries):
    return f'{pastEntriesBlock(pastEntries)}Their new piece:\n"""\n{text.strip()}\n"""\n'


# talking to the model

def generate(rules, request, maxTokens):
    reply = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": rules}, {"role": "user", "content": request}],
        options={"num_predict": maxTokens},
    )
    return reply["message"]["content"].strip()


def polish(rules, request, draft, maxTokens):
    # quality mode: draft -> critique -> rewrite. slower, sometimes sharper
    critique = generate(
        "You review replies to journal entries. Be blunt and brief.",
        f"{request}\nDraft reply:\n\"\"\"\n{draft}\n\"\"\"\n\n"
        "List 2-3 ways the draft is generic, vague, or preachy, or misses specific details or patterns in the entries. Don't rewrite it.",
        200,
    )
    return generate(
        rules,
        f"{request}\nA first draft of your reply:\n\"\"\"\n{draft}\n\"\"\"\n\n"
        f"Feedback on that draft:\n\"\"\"\n{critique}\n\"\"\"\n\n"
        "Write the final reply, fixing what the feedback points out. Output only the reply.",
        maxTokens,
    )


def analyze(mode, text, quality=False, pickedEntries=None):
    # returns the reply plus the past entries it looked at, so the app can show them
    settings = QUALITY if quality else NORMAL

    # entries picked by hand win, otherwise use the most similar saved ones
    pastEntries = pickedEntries or similarEntries(text, mode, settings["pastEntries"])

    if mode == "creative":
        rules, request = CREATIVE_RULES, creativeRequest(text, pastEntries)
    else:
        rules, request = REFLECTIVE_RULES, reflectiveRequest(text, pastEntries, settings["emotions"])

    reply = generate(rules, request, settings["maxTokens"])
    if settings["polish"]:
        reply = polish(rules, request, reply, settings["maxTokens"])
    return reply, pastEntries
