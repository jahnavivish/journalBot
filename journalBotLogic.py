"""Simple CLI wrapper for JournalBot.

This file intentionally avoids loading models directly. Instead, it
reuses the shared modules:
- analysis: orchestrates emotion detection, prompts, and generation
- storage: persists and lists entries

Run this script if you want a quick terminal interaction with the bot.
"""

from typing import Optional

from analysis import reflective, creative
from storage import save_entry, load_recent_entries


def choose_mode() -> str:
    """Prompt the user to choose a mode; return "reflective" or "creative"."""
    print("Choose a mode:")
    print("1. Reflective Journal")
    print("2. Creative Writing Insight")
    while True:
        mode = input("✍️  > Enter 1 or 2: ").strip()
        if mode == "1":
            return "reflective"
        if mode == "2":
            return "creative"
        print("Please enter '1' or '2'.")


def prompt_bool(label: str, default: bool = True) -> bool:
    """Tiny yes/no reader; defaults keep flow fast."""
    suffix = "[Y/n]" if default else "[y/N]"
    ans = input(f"{label} {suffix}: ").strip().lower()
    if ans == "":
        return default
    return ans in {"y", "yes"}


def main() -> None:
    print("🧠  Welcome to Your Reflective Journal Assistant (CLI)")
    print("Type 'exit' or 'quit' at any prompt to leave.\n")

    while True:
        mode = choose_mode()
        quality_mode = prompt_bool("Enable quality mode (multi-pass, more context)?", default=True)

        entry = input("📝  Your entry:\n> ").strip()
        if entry.lower() in ["exit", "quit"]:
            print("Goodbye. Take care. 🌿")
            break
        if not entry:
            continue

        # Save entry first so it becomes available for context
        save_entry(mode, entry, meta={"quality_mode": quality_mode})
        use_context = prompt_bool("Analyze with past context?", default=True)

        print("\n🔍  Reflecting on your entry...\n")
        if mode == "reflective":
            output = reflective(entry, use_context=use_context, quality_mode=quality_mode)
        else:
            output = creative(entry, use_context=use_context, quality_mode=quality_mode)

        print(output)
        print("\n🌱  Ready for your next thought...\n")


if __name__ == "__main__":
    main()
