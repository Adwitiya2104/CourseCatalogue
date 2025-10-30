import streamlit as st
import requests

st.set_page_config(page_title="Course Catalog Navigator", layout="centered")

st.title(" Course Catalog Assistant")
st.caption("Ask about courses, credits, or subjects — powered by Local Hybrid RAG")

BACKEND_URL = "http://127.0.0.1:8000/query"  # replace with your backend URL later

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for chat in st.session_state.messages:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

if prompt := st.chat_input("Type your question about the course catalog..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("⏳ Searching...")

        try:
            response = requests.post(BACKEND_URL, json={"query": prompt}, timeout=60)
            if response.status_code == 200:
                data = response.json()
                answer = data.get("answer", "No answer found.")
            else:
                answer = f"⚠️ Error: {response.status_code}"
        except Exception as e:
            answer = f"❌ Connection error: {e}"

        message_placeholder.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})