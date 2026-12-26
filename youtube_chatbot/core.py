"""Core RAG pipeline for the YouTube Transcript Chatbot.

Flow: YouTube URL -> transcript segments (timestamps preserved) ->
timestamp-based chunks -> embeddings -> FAISS -> retriever -> grounded
prompt -> Groq LLM -> answer with clickable timestamp citations.

Chunking happens at caption-segment boundaries, never on a flattened
string, so every chunk keeps the exact start of its first segment and
the exact end (start + duration) of its last segment. That metadata
survives embedding and FAISS retrieval, which is what makes real
timestamp citations possible.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
URL_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?[^#]*\bv=)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtu\.be/)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtube\.com/(?:shorts|embed|live)/)([A-Za-z0-9_-]{11})"),
]

REFUSAL = "I don't know based on the provided video."

PROMPT = PromptTemplate(
    template="""You are a helpful assistant answering questions about a YouTube video.
Answer ONLY from the provided transcript context below.
If the context is insufficient to answer, say exactly:
"I don't know based on the provided video."
Do not use outside knowledge. Do not refuse if the answer is present in the context.
Keep the answer clear and concise.

Context:
{context}

Question: {question}
Answer:""",
    input_variables=["context", "question"],
)


def extract_video_id(url_or_id: str) -> str:
    """Accept a full YouTube URL (watch/shorts/embed/live/youtu.be) or a bare ID."""
    value = (url_or_id or "").strip()
    if VIDEO_ID_PATTERN.match(value):
        return value
    for pattern in URL_PATTERNS:
        match = pattern.search(value)
        if match:
            return match.group(1)
    raise ValueError(
        "Could not find a YouTube video ID. Paste a valid YouTube URL or 11-character video ID."
    )


def format_timestamp(seconds: float | int | None) -> str:
    if seconds is None:
        return "--:--"
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def citation_link(video_id: str, start_seconds: float | int | None) -> str:
    """Clickable link to the exact position in the original video."""
    start = int(start_seconds or 0)
    return f"https://www.youtube.com/watch?v={video_id}&t={start}s"


def format_citation(document: Document) -> str:
    """Markdown citation like [02:15–02:48](https://youtube.com/watch?v=..&t=135s).

    Built only from a retrieved chunk's own metadata — never invented.
    """
    meta = document.metadata
    start = format_timestamp(meta.get("start_seconds"))
    end = format_timestamp(meta.get("end_seconds"))
    link = citation_link(meta.get("video_id", ""), meta.get("start_seconds"))
    return f"[{start}–{end}]({link})"


# --------------------------------------------------------------------------
# Video metadata (real title/author/thumbnail via oEmbed, no API key)
# --------------------------------------------------------------------------


@dataclass
class VideoMetadata:
    video_id: str
    title: str
    author: str
    thumbnail_url: str

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


def thumbnail_url(video_id: str) -> str:
    return f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"


def parse_oembed(data: dict, video_id: str) -> VideoMetadata:
    return VideoMetadata(
        video_id=video_id,
        title=(data.get("title") or "").strip() or f"YouTube video {video_id}",
        author=(data.get("author_name") or "").strip(),
        thumbnail_url=data.get("thumbnail_url") or thumbnail_url(video_id),
    )


def fetch_video_metadata(video_id: str, timeout: float = 10.0) -> VideoMetadata:
    """Fetch real title/author/thumbnail from YouTube oEmbed.

    Graceful fallback: if oEmbed is unreachable, return the video ID as
    title and the standard thumbnail URL pattern. Never fabricates a title.
    """
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    oembed_url = "https://www.youtube.com/oembed?" + urllib.parse.urlencode(
        {"url": watch_url, "format": "json"}
    )
    try:
        request = urllib.request.Request(
            oembed_url, headers={"User-Agent": "youtube-transcript-chatbot"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return parse_oembed(data, video_id)
    except Exception:
        return VideoMetadata(
            video_id=video_id,
            title=f"YouTube video {video_id}",
            author="",
            thumbnail_url=thumbnail_url(video_id),
        )


# --------------------------------------------------------------------------
# Transcript fetching
# --------------------------------------------------------------------------


def fetch_transcript(video_id: str, languages: tuple[str, ...] = ("en",)) -> list[Document]:
    """Fetch captions and return one Document per caption segment, keeping timestamps."""
    from youtube_transcript_api import (
        NoTranscriptFound,
        TranscriptsDisabled,
        VideoUnavailable,
        YouTubeTranscriptApi,
    )

    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    except TranscriptsDisabled as exc:
        raise RuntimeError(
            "Captions are disabled for this video, so no transcript can be fetched."
        ) from exc
    except NoTranscriptFound as exc:
        raise RuntimeError(
            f"No transcript found in languages {languages} for this video. "
            "Try a video with English captions."
        ) from exc
    except VideoUnavailable as exc:
        raise RuntimeError("This video is unavailable or private.") from exc
    except Exception as exc:  # network failure, YouTube IP block / rate limit, etc.
        raise RuntimeError(
            "Could not fetch the transcript (network error or YouTube blocked "
            "the request). Check your connection and try again; cloud IPs are "
            "sometimes rate-limited by YouTube."
        ) from exc

    documents = [
        Document(
            page_content=snippet.text.strip(),
            metadata={
                "video_id": video_id,
                "start_seconds": float(snippet.start),
                "duration_seconds": float(snippet.duration),
                "end_seconds": float(snippet.start) + float(snippet.duration),
            },
        )
        for snippet in fetched
        if snippet.text and snippet.text.strip()
    ]
    if not documents:
        raise RuntimeError("The transcript was empty.")
    return documents


# --------------------------------------------------------------------------
# Timestamp-based chunking (segment boundaries, exact timestamps)
# --------------------------------------------------------------------------


@dataclass
class TimestampedChunk:
    chunk_id: str
    video_id: str
    start_seconds: float
    end_seconds: float
    text: str
    segment_start_index: int
    segment_end_index: int  # inclusive

    @property
    def start_timestamp(self) -> str:
        return format_timestamp(self.start_seconds)

    @property
    def end_timestamp(self) -> str:
        return format_timestamp(self.end_seconds)

    def to_metadata(self) -> dict:
        """Metadata dict attached to the LangChain Document for FAISS."""
        return {
            "chunk_id": self.chunk_id,
            "video_id": self.video_id,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
        }


def chunk_segments(
    segments: list[dict],
    video_id: str,
    max_chars: int = 1000,
    overlap_chars: int = 200,
) -> list[TimestampedChunk]:
    """Split caption segments into timestamped chunks.

    segments: [{"text": str, "start": float, "duration": float}, ...]
    Chunks never split a segment, so start/end timestamps are exact
    segment boundaries from the source captions — never interpolated.
    Overlap is also in whole segments.
    """
    clean = [s for s in segments if s.get("text", "").strip()]
    if not clean:
        return []

    chunks: list[TimestampedChunk] = []
    start_idx = 0
    n = len(clean)
    while start_idx < n:
        end_idx = start_idx
        length = 0
        while end_idx < n:
            seg_len = len(clean[end_idx]["text"].strip()) + 1
            if end_idx > start_idx and length + seg_len > max_chars:
                break
            length += seg_len
            end_idx += 1
        end_idx -= 1  # last included segment

        first, last = clean[start_idx], clean[end_idx]
        chunks.append(
            TimestampedChunk(
                chunk_id=f"{video_id}_chunk_{len(chunks):04d}",
                video_id=video_id,
                start_seconds=float(first["start"]),
                end_seconds=float(last["start"]) + float(last.get("duration", 0)),
                text=" ".join(
                    clean[i]["text"].strip() for i in range(start_idx, end_idx + 1)
                ),
                segment_start_index=start_idx,
                segment_end_index=end_idx,
            )
        )
        if end_idx >= n - 1:
            break
        # Overlap: walk back whole segments totalling ~overlap_chars,
        # but always advance at least one segment to guarantee progress.
        overlap = 0
        next_start = end_idx + 1
        while next_start > start_idx + 1 and overlap < overlap_chars:
            next_start -= 1
            overlap += len(clean[next_start]["text"].strip()) + 1
        start_idx = max(next_start, start_idx + 1)
    return chunks


def chunks_to_documents(chunks: list[TimestampedChunk]) -> list[Document]:
    """Convert to LangChain Documents so FAISS retrieval returns timestamps."""
    return [
        Document(page_content=c.text, metadata=c.to_metadata()) for c in chunks
    ]


def split_transcript(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Chunk caption-segment Documents at segment boundaries.

    Each returned chunk Document carries chunk_id, video_id,
    start_seconds, end_seconds and formatted start/end timestamps —
    exact caption boundaries, preserved through embedding and retrieval.
    """
    if not documents:
        raise ValueError("No transcript documents to split.")
    video_id = documents[0].metadata.get("video_id", "")
    segments = []
    for i, doc in enumerate(documents):
        start = float(doc.metadata.get("start_seconds", 0))
        duration = doc.metadata.get("duration_seconds")
        if duration is None:
            # Infer from the next segment's start when duration is absent.
            if i + 1 < len(documents):
                duration = max(
                    float(documents[i + 1].metadata.get("start_seconds", start)) - start,
                    0,
                )
            else:
                duration = 0
        segments.append(
            {"text": doc.page_content, "start": start, "duration": float(duration)}
        )
    chunks = chunk_segments(
        segments, video_id, max_chars=chunk_size, overlap_chars=chunk_overlap
    )
    return chunks_to_documents(chunks)


def format_docs(documents: list[Document]) -> str:
    """Context for the prompt, each chunk labelled with its real timestamps."""
    parts = []
    for doc in documents:
        start = format_timestamp(doc.metadata.get("start_seconds"))
        end = format_timestamp(doc.metadata.get("end_seconds"))
        parts.append(f"[{start}–{end}] {doc.page_content}")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# Embeddings / vector store / LLM / chain (existing stack, unchanged)
# --------------------------------------------------------------------------


def build_vector_store(chunks: list[Document]):
    """Embed chunks locally with MiniLM and index them in FAISS (in memory)."""
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(documents=chunks, embedding=embeddings)


def build_llm(model: str = "openai/gpt-oss-120b", temperature: float = 0.2):
    """Create the Groq chat model. The key comes from the environment only."""
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export GROQ_API_KEY in your shell. Never hardcode the key in code."
        )
    from langchain_groq import ChatGroq

    return ChatGroq(model=model, temperature=temperature)


def build_chain(retriever, llm):
    """LCEL chain: parallel retrieval + question -> prompt -> LLM -> text."""
    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )
    return parallel_chain | PROMPT | llm | StrOutputParser()


# --------------------------------------------------------------------------
# Chatbot
# --------------------------------------------------------------------------

_FOLLOWUP_MARKERS = {
    "it", "that", "this", "they", "them", "he", "she", "those", "these",
    "more", "else", "why", "how", "what about", "and", "so",
}


def build_retrieval_query(question: str, history: list[dict] | None = None) -> str:
    """Expand follow-up questions with the previous user question for retrieval.

    Only the retrieval query uses history; the answer is still generated
    solely from retrieved transcript chunks of the currently loaded video.
    """
    question = (question or "").strip()
    if not history:
        return question
    words = re.findall(r"[a-z']+", question.lower())
    is_followup = len(words) <= 6 or any(
        marker in question.lower() for marker in ("what about", "how about")
    ) or (words and words[0] in _FOLLOWUP_MARKERS) or any(
        w in _FOLLOWUP_MARKERS for w in words[:3]
    )
    if not is_followup:
        return question
    previous = [m["content"] for m in history if m.get("role") == "user"]
    if not previous:
        return question
    return f"{previous[-1]} {question}"


@dataclass
class Answer:
    text: str
    sources: list[Document] = field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        """Clickable timestamp citations, only from retrieved chunks."""
        if self.text.strip() == REFUSAL:
            return []
        seen: list[str] = []
        for doc in self.sources:
            citation = format_citation(doc)
            if citation not in seen:
                seen.append(citation)
        return seen


class YouTubeChatbot:
    """Index one video, then answer grounded questions about it.

    One instance = one video. Loading a new video creates a new instance
    (and the UI resets chat history), so videos never mix.
    """

    def __init__(
        self,
        retriever,
        llm,
        chunk_count: int,
        video_id: str = "",
        segments: list[Document] | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.chain = build_chain(retriever, llm)
        self.chunk_count = chunk_count
        self.video_id = video_id
        self.segments = segments or []

    @classmethod
    def from_url(cls, url_or_id: str, k: int = 4) -> "YouTubeChatbot":
        video_id = extract_video_id(url_or_id)
        segments = fetch_transcript(video_id)
        chunks = split_transcript(segments)
        vector_store = build_vector_store(chunks)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": k}
        )
        return cls(
            retriever=retriever,
            llm=build_llm(),
            chunk_count=len(chunks),
            video_id=video_id,
            segments=segments,
        )

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question must not be empty.")
        retrieval_query = build_retrieval_query(question, history)
        sources = self.retriever.invoke(retrieval_query)
        prompt_value = PROMPT.invoke(
            {"context": format_docs(sources), "question": question}
        )
        text = StrOutputParser().invoke(self.llm.invoke(prompt_value))
        return Answer(text=text.strip(), sources=sources)
