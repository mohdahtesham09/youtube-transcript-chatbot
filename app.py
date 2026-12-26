"""Streamlit UI: load a real YouTube video and chat with its transcript.

Run:  streamlit run app.py
The Groq API key is read from the environment / .env file — never hardcoded.
No sample video or transcript is built in: everything shown comes from the
exact video the user loads.
"""

import streamlit as st
from dotenv import load_dotenv

from youtube_chatbot.core import (
    YouTubeChatbot,
    build_llm,
    build_vector_store,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
    format_citation,
    format_timestamp,
    split_transcript,
)

load_dotenv()

st.set_page_config(
    page_title="YouTube Video Chatbot",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .source-line {font-size: 0.9rem; color: #8b949e;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🎬 Video Chatbot")
    st.caption(
        "Chat with any captioned YouTube video. Answers come only from that "
        "video's transcript, with clickable timestamp citations."
    )
    url_input = st.text_input(
        "YouTube URL or video ID",
        placeholder="https://www.youtube.com/watch?v=...",
        key="url_input",
    )
    load_clicked = st.button("Load Video", type="primary", use_container_width=True)

    status_box = st.empty()
    if st.session_state.get("video"):
        video = st.session_state["video"]
        st.divider()
        st.image(video.thumbnail_url, use_container_width=True)
        st.markdown(f"**{video.title}**")
        if video.author:
            st.caption(video.author)
        st.caption(f"Video ID: `{video.video_id}`")
        st.caption(
            f"{st.session_state.get('segment_count', 0)} caption segments · "
            f"{st.session_state.get('chunk_count', 0)} indexed chunks"
        )

    st.divider()
    st.caption(
        "Pipeline: transcript → timestamp chunking → MiniLM embeddings → "
        "FAISS → Groq LLM. API key from environment only."
    )

# ---------------------------------------------------------------- loading
if load_clicked:
    if not url_input.strip():
        st.error("Paste a YouTube URL or video ID first.")
    else:
        # A new video always resets chat + index so videos never mix.
        for key in ("bot", "video", "segments", "messages",
                    "segment_count", "chunk_count"):
            st.session_state.pop(key, None)
        try:
            with st.status("Loading video…", expanded=True) as status:
                st.write("Extracting video ID…")
                video_id = extract_video_id(url_input)

                st.write("Fetching video title and thumbnail…")
                metadata = fetch_video_metadata(video_id)

                st.write("Fetching transcript (with timestamps)…")
                segments = fetch_transcript(video_id)
                st.write(f"Transcript fetched: {len(segments)} caption segments.")

                st.write("Chunking at segment boundaries (timestamps preserved)…")
                chunks = split_transcript(segments)
                st.write(f"Created {len(chunks)} timestamped chunks.")

                st.write("Embedding chunks and building FAISS index…")
                vector_store = build_vector_store(chunks)
                retriever = vector_store.as_retriever(
                    search_type="similarity", search_kwargs={"k": 4}
                )

                st.write("Connecting to Groq LLM…")
                bot = YouTubeChatbot(
                    retriever=retriever,
                    llm=build_llm(),
                    chunk_count=len(chunks),
                    video_id=video_id,
                    segments=segments,
                )
                status.update(label="Video loaded and indexed ✅", state="complete")

            st.session_state["bot"] = bot
            st.session_state["video"] = metadata
            st.session_state["segments"] = segments
            st.session_state["messages"] = []
            st.session_state["segment_count"] = len(segments)
            st.session_state["chunk_count"] = len(chunks)
            st.rerun()
        except ValueError as exc:
            st.error(f"Invalid YouTube URL or video ID: {exc}")
        except RuntimeError as exc:
            # Disabled captions / no transcript / unavailable / network:
            # show the real reason, never pretend processing succeeded.
            st.error(str(exc))
        except Exception as exc:  # surfaced to the user, not swallowed
            st.error(f"Could not load this video: {exc}")

# ---------------------------------------------------------------- main
video = st.session_state.get("video")
bot = st.session_state.get("bot")

if video is None or bot is None:
    st.title("Chat with a YouTube video")
    st.info(
        "Paste a YouTube URL or video ID in the sidebar and click "
        "**Load Video**. The original video, its real transcript, and a "
        "chat grounded only in that transcript will appear here."
    )
    st.stop()

st.title(video.title)
if video.author:
    st.caption(f"by {video.author}")

# Embed the original video exactly as loaded by the user.
st.video(video.url)

# Transcript viewer (actual fetched captions, with timestamps)
segments = st.session_state.get("segments", [])
with st.expander(f"📜 Transcript ({len(segments)} segments, with timestamps)"):
    for segment in segments:
        start = format_timestamp(segment.metadata.get("start_seconds"))
        st.markdown(f"`{start}` {segment.page_content}")

st.divider()
st.subheader("💬 Ask about this video")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            st.markdown(
                "Source: " + " · ".join(message["citations"]),
                help="Timestamps from the retrieved transcript chunks. "
                "Click to jump to that moment in the original video.",
            )

question = st.chat_input("Ask a question about the loaded video")
if question:
    history = list(st.session_state.get("messages", []))
    st.session_state.setdefault("messages", []).append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving transcript context and answering…"):
            try:
                answer = bot.ask(question, history=history)
            except Exception as exc:
                st.error(f"Could not answer: {exc}")
                st.stop()
        st.markdown(answer.text)
        citations = answer.citations
        if citations:
            st.markdown("Source: " + " · ".join(citations))
        if answer.sources and citations:
            with st.expander("Retrieved transcript chunks"):
                for doc in answer.sources:
                    st.markdown(
                        f"**{format_citation(doc)}** — {doc.page_content[:400]}"
                    )
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": answer.text,
            "citations": citations,
        }
    )
