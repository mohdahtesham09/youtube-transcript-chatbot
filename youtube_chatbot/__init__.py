"""YouTube Transcript Chatbot — chat with any captioned YouTube video using RAG."""

from .core import (
    REFUSAL,
    Answer,
    TimestampedChunk,
    VideoMetadata,
    YouTubeChatbot,
    chunk_segments,
    citation_link,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
    format_citation,
    format_timestamp,
    split_transcript,
)

__all__ = [
    "REFUSAL",
    "Answer",
    "TimestampedChunk",
    "VideoMetadata",
    "YouTubeChatbot",
    "chunk_segments",
    "citation_link",
    "extract_video_id",
    "fetch_transcript",
    "fetch_video_metadata",
    "format_citation",
    "format_timestamp",
    "split_transcript",
]
