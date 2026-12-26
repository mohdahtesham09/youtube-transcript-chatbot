"""Unit tests for the YouTube Transcript Chatbot core (no network, no API key)."""

import os
import sys

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from youtube_chatbot.core import (  # noqa: E402
    PROMPT,
    REFUSAL,
    YouTubeChatbot,
    build_llm,
    build_retrieval_query,
    chunk_segments,
    citation_link,
    extract_video_id,
    fetch_video_metadata,
    format_citation,
    format_docs,
    format_timestamp,
    parse_oembed,
    split_transcript,
    thumbnail_url,
)

VIDEO_ID = "01zrKLXiaFc"


@pytest.mark.parametrize(
    "value",
    [
        VIDEO_ID,
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://www.youtube.com/watch?v={VIDEO_ID}&t=42s",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}",
    ],
)
def test_extract_video_id_accepts_urls_and_bare_id(value):
    assert extract_video_id(value) == VIDEO_ID


@pytest.mark.parametrize("value", ["", "not a url", "https://example.com/video"])
def test_extract_video_id_rejects_invalid(value):
    with pytest.raises(ValueError):
        extract_video_id(value)


def test_split_transcript_joins_with_spaces_and_chunks():
    segments = [
        Document(
            page_content="Agentic MLOps is about autonomous agents",
            metadata={"video_id": VIDEO_ID, "start_seconds": 0.0},
        ),
        Document(
            page_content="managing the ML lifecycle end to end",
            metadata={"video_id": VIDEO_ID, "start_seconds": 30.0},
        ),
    ]
    chunks = split_transcript(segments, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) == 1
    # Words across caption boundaries must not merge together.
    assert "agents managing" in chunks[0].page_content
    assert chunks[0].metadata["video_id"] == VIDEO_ID


def test_split_transcript_empty_raises():
    with pytest.raises(ValueError):
        split_transcript([])


def test_format_timestamp():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(None) == "--:--"


def test_format_docs_labels_chunks_with_timestamps():
    docs = [
        Document(page_content="a", metadata={"start_seconds": 0, "end_seconds": 30}),
        Document(page_content="b", metadata={"start_seconds": 65, "end_seconds": 95}),
    ]
    assert format_docs(docs) == "[00:00–00:30] a\n\n[01:05–01:35] b"


def test_build_llm_requires_env_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        build_llm()


class FakeRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager=None):
        return [
            Document(
                page_content="Agentic MLOps uses agents to run ML workflows.",
                metadata={"chunk_id": f"{VIDEO_ID}_chunk_0000", "video_id": VIDEO_ID, "start_seconds": 12.0, "end_seconds": 42.0, "start_timestamp": "00:12", "end_timestamp": "00:42"},
            )
        ]


def test_chain_answers_and_returns_sources():
    llm = FakeListChatModel(responses=["Agentic MLOps uses agents for ML workflows."])
    bot = YouTubeChatbot(retriever=FakeRetriever(), llm=llm, chunk_count=1)
    answer = bot.ask("What is Agentic MLOps?")
    assert "agents" in answer.text
    assert len(answer.sources) == 1
    assert answer.sources[0].metadata["start_seconds"] == 12.0


def test_ask_rejects_empty_question():
    llm = FakeListChatModel(responses=["unused"])
    bot = YouTubeChatbot(retriever=FakeRetriever(), llm=llm, chunk_count=1)
    with pytest.raises(ValueError):
        bot.ask("   ")


# --- Timestamp chunking, citations, refusal, metadata (Task 2) ---


def test_chunk_segments_exact_boundaries_and_metadata():
    segments = [
        {"text": "first segment text here", "start": 0.0, "duration": 4.0},
        {"text": "second segment text here", "start": 4.0, "duration": 5.0},
        {"text": "third segment text here", "start": 9.0, "duration": 6.0},
    ]
    chunks = chunk_segments(segments, VIDEO_ID, max_chars=1000, overlap_chars=200)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == f"{VIDEO_ID}_chunk_0000"
    assert chunk.video_id == VIDEO_ID
    assert chunk.start_seconds == 0.0
    assert chunk.end_seconds == 15.0  # last segment start + duration, exact
    assert chunk.start_timestamp == "00:00"
    assert chunk.end_timestamp == "00:15"
    meta = chunk.to_metadata()
    assert meta["chunk_id"] == chunk.chunk_id
    assert meta["start_seconds"] == 0.0 and meta["end_seconds"] == 15.0


def test_chunk_segments_overlap_advances_and_covers_all():
    segments = [
        {"text": "word " * 20, "start": float(i * 2), "duration": 2.0}
        for i in range(100)
    ]
    chunks = chunk_segments(segments, VIDEO_ID, max_chars=500, overlap_chars=200)
    assert len(chunks) > 1
    assert all(
        chunks[i].start_seconds < chunks[i + 1].start_seconds
        for i in range(len(chunks) - 1)
    )
    assert chunks[0].segment_start_index == 0
    assert chunks[-1].segment_end_index == 99
    assert chunks[-1].end_seconds == 200.0
    # Every chunk boundary is a real segment boundary.
    starts = {s["start"] for s in segments}
    ends = {s["start"] + s["duration"] for s in segments}
    assert all(c.start_seconds in starts for c in chunks)
    assert all(c.end_seconds in ends for c in chunks)


def test_split_transcript_preserves_chunk_metadata():
    segments = [
        Document(
            page_content="alpha beta gamma",
            metadata={"video_id": VIDEO_ID, "start_seconds": 135.0,
                      "duration_seconds": 10.0},
        ),
        Document(
            page_content="delta epsilon zeta",
            metadata={"video_id": VIDEO_ID, "start_seconds": 145.0,
                      "duration_seconds": 8.0},
        ),
    ]
    chunks = split_transcript(segments)
    assert len(chunks) == 1
    meta = chunks[0].metadata
    assert meta["chunk_id"] == f"{VIDEO_ID}_chunk_0000"
    assert meta["video_id"] == VIDEO_ID
    assert meta["start_seconds"] == 135.0
    assert meta["end_seconds"] == 153.0
    assert meta["start_timestamp"] == "02:15"
    assert meta["end_timestamp"] == "02:33"


def test_format_timestamp_hours():
    assert format_timestamp(3661) == "01:01:01"
    assert format_timestamp(10461) == "02:54:21"


def test_citation_link_and_format():
    assert citation_link(VIDEO_ID, 135.7) == (
        f"https://www.youtube.com/watch?v={VIDEO_ID}&t=135s"
    )
    doc = Document(
        page_content="x",
        metadata={"video_id": VIDEO_ID, "start_seconds": 135.0,
                  "end_seconds": 168.0},
    )
    assert format_citation(doc) == (
        f"[02:15–02:48](https://www.youtube.com/watch?v={VIDEO_ID}&t=135s)"
    )


def test_refusal_sentence_exact_in_prompt():
    assert REFUSAL == "I don't know based on the provided video."
    assert REFUSAL in PROMPT.template


def test_answer_citations_only_from_sources_and_empty_on_refusal():
    llm = FakeListChatModel(responses=["Grounded answer.", REFUSAL])
    bot = YouTubeChatbot(retriever=FakeRetriever(), llm=llm, chunk_count=1)
    answer = bot.ask("What is Agentic MLOps?")
    assert answer.citations == [
        f"[00:12–00:42](https://www.youtube.com/watch?v={VIDEO_ID}&t=12s)"
    ]
    refusal = bot.ask("Something absent?")
    assert refusal.text == REFUSAL
    assert refusal.citations == []


def test_parse_oembed_and_thumbnail_fallback():
    meta = parse_oembed(
        {"title": "Real Title", "author_name": "Real Author",
         "thumbnail_url": "https://i.ytimg.com/vi/x/hqdefault.jpg"},
        VIDEO_ID,
    )
    assert meta.title == "Real Title"
    assert meta.author == "Real Author"
    assert meta.url == f"https://www.youtube.com/watch?v={VIDEO_ID}"
    empty = parse_oembed({}, VIDEO_ID)
    assert empty.thumbnail_url == thumbnail_url(VIDEO_ID)
    assert VIDEO_ID in empty.title  # fallback never invents a real title


def test_fetch_video_metadata_fallback_on_network_error(monkeypatch):
    import youtube_chatbot.core as core

    def boom(*args, **kwargs):
        raise OSError("network blocked")

    monkeypatch.setattr(core.urllib.request, "urlopen", boom)
    meta = fetch_video_metadata(VIDEO_ID)
    assert meta.video_id == VIDEO_ID
    assert meta.thumbnail_url == thumbnail_url(VIDEO_ID)


def test_followup_retrieval_query_uses_history():
    history = [
        {"role": "user", "content": "What is Genesis in the video?"},
        {"role": "assistant", "content": "A harness library."},
    ]
    assert build_retrieval_query("Why is it needed?", history).startswith(
        "What is Genesis"
    )
    standalone = "Which tool is mentioned for experiment tracking in detail?"
    assert build_retrieval_query(standalone, history) == standalone
    assert build_retrieval_query("Why?", []) == "Why?"
