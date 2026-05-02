import os
os.environ['STREAMLIT_CONFIG_DIR'] = r'F:.streamlit'
import streamlit as st
from brain import get_answer

st.set_page_config(page_title="HDFC RM Support", layout="centered")
st.title("🏦 Banking RM Support Bot")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Chat Input
if prompt := st.chat_input():
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    
    with st.spinner("Analyzing reports..."):
        response = get_answer(prompt)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.chat_message("assistant").write(response)