import os
import streamlit as st
import requests

st.set_page_config(page_title = "JournalBot!", layout = "centered")

st.title("JournalBot!")
st.divider()
st.header("Welcome! _Take a Deep Breath!_")

st.markdown(
    """
    
    Choose whether you're feeling **:rainbow[creative]** or **:blue-background[reflective]** and let's do some deep diving!
    
    """
)

# API configuration
API_BASE_DEFAULT = "http://127.0.0.1:8000"
api_base = st.text_input("API Base URL", os.getenv("JOURNALBOT_API", API_BASE_DEFAULT))

mode_label_to_key = {
    "Reflective": "reflective",
    "Creative": "creative",
}
mode_label = st.radio("Choose:", list(mode_label_to_key.keys()))
mode = mode_label_to_key[mode_label]

st.markdown(
    """
    <style>
    textarea {
        font-size: 20px;
        line-height: 1.6
    }
    </style>
    
    """, unsafe_allow_html = True)

st.markdown(
    """
    <style>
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
    unsafe_allow_html=True
)

entry = st.text_area("Type away!")

cols = st.columns(4)
quality_mode = cols[0].toggle("Quality mode", value=True)
analyze_clicked = cols[1].button("Analyze")
analyze_with_context_clicked = cols[2].button("Analyze with Past Context")
save_clicked = cols[3].button("Save Entry")


def api_post(path: str, json: dict):
    url = f"{api_base.rstrip('/')}{path}"
    resp = requests.post(url, json=json, timeout=120)
    resp.raise_for_status()
    return resp.json()


def api_get(path: str, params: dict | None = None):
    url = f"{api_base.rstrip('/')}{path}"
    resp = requests.get(url, params=params or {}, timeout=30)
    resp.raise_for_status()
    return resp.json()


# Sidebar: past entries and selection
st.sidebar.header("Saved Entries")
selected_ids: list[str] = []
try:
    listing = api_get("/entries", params={"mode": mode, "limit": 100})
    items = listing.get("items", [])
    if items:
        for it in items:
            label = f"{it.get('created_at','')[:16]} — {it.get('text','')[:60]}"
            checked = st.sidebar.checkbox(label, value=False, key=it.get("id"))
            if checked:
                selected_ids.append(it.get("id"))
    else:
        st.sidebar.info("No saved entries yet for this mode.")
except requests.RequestException:
    st.sidebar.warning("Unable to load entries. Is the API running?")


if save_clicked:
    if not entry.strip():
        st.warning("Please write something before saving.")
    else:
        try:
            data = {"mode": mode, "text": entry, "quality_mode": quality_mode}
            res = api_post("/entries", data)
            st.success(f"Saved entry ({mode}) with id: {res.get('id')}")
        except requests.RequestException as e:
            st.error(f"Failed to save entry: {e}")

if analyze_clicked or analyze_with_context_clicked:
    if not entry.strip():
        st.warning("Please write something to analyze.")
    else:
        st.write("Processing your entry...")
        try:
            data = {
                "mode": mode,
                "text": entry,
                "use_context": bool(analyze_with_context_clicked) or bool(selected_ids),
                "quality_mode": bool(quality_mode),
            }
            if selected_ids:
                data["context_entry_ids"] = selected_ids
            res = api_post("/analyze", data)
            output = res.get("output", "")
            st.markdown(
                f"<div style='background-color:#778fb5; padding: 20px; border-radius: 10px;'>"
                f"<p style='font-size:18px; line-height:1.6;'>{output}</p></div>", 
                unsafe_allow_html=True
            )
        except requests.RequestException as e:
            st.error(f"Failed to analyze: {e}")
        

