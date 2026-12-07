import html
import platform
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

import journalBotLogic


st.set_page_config(page_title="JournalBot!", layout="centered")

st.title("JournalBot!")
st.divider()
st.header("Welcome! _Take a Deep Breath!_")

st.markdown(
    """
    Choose whether you're feeling **:rainbow[creative]** or **:blue-background[reflective]** and let's do some deep diving!
    """
)

st.markdown(
    """
    <style>
    textarea {
        font-size: 20px;
        line-height: 1.6
    }
    body {
        background-image: url("https://i.pinimg.com/originals/d0/e2/a8/d0e2a8ae4195b8105ceb7477267367e1.gif");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        background-repeat: no-repeat;
    }
    .stApp {
        background-color: rgba(255,255,255, 0.6);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

modeLabels = {"reflective": "**:blue-background[reflective]**", "creative": "**:rainbow[creative]**"}
mode = st.radio("Choose:", ["reflective", "creative"], format_func=modeLabels.get)

entry = st.text_area("Type away!")

cols = st.columns(3)
quality = cols[0].toggle("Quality mode", help="Drafts, critiques, then rewrites. Slower.")
analyzeClicked = cols[1].button("Analyze")
saveClicked = cols[2].button("Save Entry")

if saveClicked:
    if entry.strip():
        journalBotLogic.saveEntry(mode, entry)
        st.success("Saved!")
    else:
        st.warning("Write something before saving.")

# sidebar comes after saving so a new entry shows up right away
savedEntries = journalBotLogic.loadEntries(mode)

# mood + topics only exist for reflective entries saved after they were added
scored = [e for e in savedEntries if "emotions" in e][::-1]  # oldest first
if mode == "reflective" and len(scored) >= 2:
    st.sidebar.header("Mood over time")
    moods = pd.DataFrame(
        [e["emotions"] for e in scored],
        index=[journalBotLogic.localTime(e["createdAt"]) for e in scored],  # real dates, so the chart sorts by time
    )
    st.sidebar.line_chart(moods.drop(columns="neutral"), height=220)

    recurring = journalBotLogic.recurringTopics(scored)
    if recurring:
        st.sidebar.header("Keeps coming up")
        for topic, count, emotion in recurring[:8]:
            st.sidebar.markdown(f"**{topic}**: {count} entries, mostly {emotion}")

st.sidebar.header("Saved Entries")
st.sidebar.caption("JournalBot compares new entries with similar saved ones. Check entries to choose them yourself.")
pickedEntries = []
for saved in savedEntries:
    label = f"{journalBotLogic.niceDate(saved['createdAt'])} — {saved['text'][:60]}"
    if st.sidebar.checkbox(label, key=saved["id"]):
        pickedEntries.append(saved)
if not savedEntries:
    st.sidebar.info("No saved entries yet for this mode.")


def reportLink(error):
    # never put the entry text in here, just enough to debug
    body = (
        f"**Error:** `{type(error).__name__}: {error}`\n\n"
        f"Mode: {mode}, quality mode: {quality}, model: {journalBotLogic.MODEL}\n"
        f"Python {platform.python_version()} on {platform.platform()}\n\n"
        "(journal entry not included)"
    )
    return "https://github.com/jahnavivish/journalBot/issues/new?" + urlencode(
        {"title": f"Error: {type(error).__name__}", "body": body}
    )


if analyzeClicked:
    if not entry.strip():
        st.warning("Write something to analyze.")
    else:
        try:
            with st.spinner("Reflecting on your entry..."):
                reply, pastEntries = journalBotLogic.analyze(mode, entry, quality, pickedEntries)
            reply = html.escape(reply).replace("\n", "<br>")
            st.markdown(
                f"<div style='background-color:#778fb5; padding: 20px; border-radius: 10px;'>"
                f"<p style='font-size:18px; line-height:1.6;'>{reply}</p></div>",
                unsafe_allow_html=True,
            )
            if pastEntries:
                dates = ", ".join(journalBotLogic.niceDate(e["createdAt"]) for e in pastEntries)
                st.caption(f"Compared with your entries from {dates}")
        except Exception as error:
            st.error(f"Something went wrong: {error}")
            st.link_button("Report this problem", reportLink(error))
