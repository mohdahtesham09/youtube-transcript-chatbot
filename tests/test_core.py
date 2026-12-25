"""Unit tests for the YouTube Transcript Chatbot core (no network, no API key)."""

import os
import sys

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from youtube_chatbot.core import (  # noqa: E402
    YouTubeChatbot,
    build_llm,
    extract_video_id,
    format_docs,
    format_timestamp,
    split_transcript,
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


def test_format_docs_joins_chunks():
    docs = [Document(page_content="a"), Document(page_content="b")]
    assert format_docs(docs) == "a\n\nb"


def test_build_llm_requires_env_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        build_llm()


class FakeRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager=None):
        return [
            Document(
                page_content="Agentic MLOps uses agents to run ML workflows.",
                metadata={"video_id": VIDEO_ID, "start_seconds": 12.0},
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
