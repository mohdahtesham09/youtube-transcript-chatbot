"""Streamlit UI: paste a YouTube URL, index it, and chat with the video.

Run:  streamlit run app.py
The Groq API key is read from the environment / .env file — never hardcoded.
"""

import streamlit as st
from dotenv import load_dotenv

from youtube_chatbot import YouTubeChatbot
from youtube_chatbot.core import format_timestamp

load_dotenv()

st.set_page_config(page_title="YouTube Transcript Chatbot", page_icon="🎬")
st.title("🎬 YouTube Transcript Chatbot")
st.caption(
    "Ask questions about any captioned YouTube video. Answers are grounded "
    "only in the video transcript (RAG: FAISS + MiniLM embeddings + Groq LLM)."
)

url = st.text_input(
    "YouTube URL or video ID",
    placeholder="https://www.youtube.com/watch?v=...",
)

if st.button("Index video", type="primary") and url.strip():
    with st.spinner("Fetching transcript, chunking, embedding and indexing..."):
        try:
            bot = YouTubeChatbot.from_url(url)
        except Exception as exc:  # surfaced to the user, not swallowed
            st.error(str(exc))
        else:
            st.session_state["bot"] = bot
            st.session_state["messages"] = []
            st.success(f"Indexed {bot.chunk_count} transcript chunks. Ask away!")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the video")
if question:
    bot = st.session_state.get("bot")
    if bot is None:
        st.warning("Index a video first.")
    else:
        st.session_state.setdefault("messages", []).append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                answer = bot.ask(question)
            st.markdown(answer.text)
            with st.expander("Sources (retrieved transcript chunks)"):
                for doc in answer.sources:
                    stamp = format_timestamp(doc.metadata.get("start_seconds"))
                    st.markdown(f"**~{stamp}** — {doc.page_content[:300]}...")
        st.session_state["messages"].append(
            {"role": "assistant", "content": answer.text}
        )
