import streamlit as st
import journalBotLogic


st.set_page_config(page_title = "JournalBot!", layout = "centered")

st.title("JournalBot!")
st.divider()
st.header("Welcome! _Take a Deep Breath!_")

st.markdown(
    """
    
    Choose whether you're feeling **:rainbow[creative]** or **:blue-background[reflective]** and let's do some deep diving!
    
    """
)

mode = st.radio("Choose:",["**:blue-background[reflective]**", "**:rainbow[creative]**"])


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

if st.button("Reflect"):
    st.write("Processing your entry...")
    
    if mode == "**:blue-background[reflective]**":
        output = journalBotLogic.response(entry)
    elif mode == "**:rainbow[creative]**":
        output = journalBotLogic.creativeResponse(entry)
    
    
    st.markdown(
        f"<div style='background-color:#778fb5; padding: 20px; border-radius: 10px;'>"
        f"<p style='font-size:18px; line-height:1.6;'>{output}</p></div>", 
        unsafe_allow_html=True
    )
    
#    st.write(output)
        

