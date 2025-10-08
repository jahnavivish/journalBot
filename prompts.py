"""Prompt templates for reflective and creative responses.

Templates enforce:
- Second-person, compassionate tone (speak to the writer)
- No meta/role labels
- Optional inclusion of past-context snippets
- Optional critique→polish refinement prompts
"""

def reflection_prompt(text: str, emotion: str, cause: str | None, past_texts: list[str] | None) -> str:
    """Build a reflective prompt that orients around the dominant emotion.

    We include one gentle cause cue if available and optionally list short
    past-context snippets to help the model maintain continuity.
    """
    context = "\n".join([f"- {p}" for p in (past_texts or [])])
    cause_line = f"A possible reason for this feeling is: {cause}" if cause else ""
    past_line = f"Here are some of their recent related entries for context:\n{context}" if context else ""
    body_text = (text or '').strip()
    return (
        "You are a compassionate reflection companion.\n\n"
        "Speak directly to the person using 'you' and 'your'. Avoid third-person phrases like 'the writer' or 'they'.\n"
        "Do not analyze their writing as an object; talk to them. Do not use labels like 'Reflection:'.\n\n"
        "They wrote the following journal entry:\n"
        "\"\"\"\n"
        f"{body_text}\n"
        "\"\"\"\n\n"
        f"The main emotion detected is: \"{emotion}\".\n"
        f"{cause_line}\n"
        f"{past_line}\n\n"
        "Write a brief, compassionate response that helps them process the emotion, offers gentle perspective, and suggests one small next step."
    )


def creative_prompt(text: str, past_texts: list[str] | None) -> str:
    """Prompt aimed at surfacing themes, motifs, and subtle emotional patterns."""
    context = "\n".join([f"- {p}" for p in (past_texts or [])])
    past_line = f"Consider the following recent related entries for additional context:\n{context}\n" if context else ""
    body_text = (text or '').strip()
    return (
        "The following is a personal piece of writing:\n"
        "\"\"\"\n"
        f"{body_text}\n"
        "\"\"\"\n\n"
        "Write a thoughtful, personalized reflection that speaks directly to the writer. Identify deeper meanings, hidden themes, metaphors, emotional undertones, or recurring patterns they might not be consciously aware of.\n\n"
        "Try to find ways of expanding motifs and interesting aspects of the writing and give some future ideas to develop the story.\n\n"
        "Use a curious and compassionate tone. Offer subtle insights to help them reflect more deeply on their writing and themselves. Avoid summarizing. Avoid repeating their exact phrasing.\n\n"
        "Do not mention that you are a literary assistant, and do not preface the response with any labels. Speak naturally to the writer using \"you\" and \"your.\" Do not wrap the reflection in quotation marks.\n\n"
        f"{past_line}"
    )


def critique_prompt(draft: str) -> str:
    """Ask for a concise critique focusing on clarity, compassion, and specificity."""
    draft_text = (draft or '').strip()
    return (
        "You are reviewing the following draft response for clarity, compassion, specificity, and usefulness.\n"
        "Provide a concise critique listing concrete improvements, without rewriting the entire piece.\n\n"
        "Draft:\n"
        "\"\"\"\n"
        f"{draft_text}\n"
        "\"\"\"\n"
    )


def polish_prompt(draft: str, critique: str) -> str:
    """Instruct the model to rewrite the draft addressing the critique only."""
    draft_text = (draft or '').strip()
    critique_text = (critique or '').strip()
    return (
        "Rewrite the response, addressing the critique to improve clarity, compassion, specificity, and usefulness.\n"
        "Speak directly to the person using 'you' and 'your'. Avoid third-person references to 'the writer' or 'they'.\n"
        "Output ONLY the improved response text with no preface, no labels, and no quotation marks.\n\n"
        "Critique:\n"
        "\"\"\"\n"
        f"{critique_text}\n"
        "\"\"\"\n\n"
        "Draft to improve:\n"
        "\"\"\"\n"
        f"{draft_text}\n"
        "\"\"\"\n"
    )
