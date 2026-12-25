"""Core RAG pipeline for the YouTube Transcript Chatbot.

Flow: YouTube URL -> transcript -> chunks -> embeddings -> FAISS -> retriever
-> grounded prompt -> Groq LLM -> answer with timestamped sources.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
URL_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?[^#]*\bv=)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtu\.be/)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtube\.com/(?:shorts|embed|live)/)([A-Za-z0-9_-]{11})"),
]

PROMPT = PromptTemplate(
    template="""You are a helpful assistant answering questions about a YouTube video.
Answer ONLY from the provided transcript context below.
If the context is insufficient to answer, say exactly:
"I don't know based on the video transcript."
Do not use outside knowledge. Keep the answer clear and concise.

Context:
{context}

Question: {question}
Answer:""",
    input_variables=["context", "question"],
)


@dataclass
class Answer:
    text: str
    sources: list[Document]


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
        raise RuntimeError("Captions are disabled for this video.") from exc
    except NoTranscriptFound as exc:
        raise RuntimeError(
            f"No transcript found in languages {languages} for this video."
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
            },
        )
        for snippet in fetched
        if snippet.text and snippet.text.strip()
    ]
    if not documents:
        raise RuntimeError("The transcript was empty.")
    return documents


def split_transcript(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Join caption segments (with spaces) and split into overlapping chunks.

    The first segment's timestamp is kept as chunk metadata so answers can
    point back to roughly where in the video the context came from.
    """
    if not documents:
        raise ValueError("No transcript documents to split.")
    full_text = " ".join(doc.page_content for doc in documents)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.create_documents([full_text])
    video_id = documents[0].metadata.get("video_id", "")
    # Approximate each chunk's start time by its position in the full text.
    total_duration = max(
        (d.metadata.get("start_seconds", 0) for d in documents), default=0
    )
    cursor = 0
    for chunk in chunks:
        position = full_text.find(chunk.page_content[:60], cursor)
        if position >= 0:
            cursor = position
            ratio = position / max(len(full_text), 1)
            chunk.metadata["start_seconds"] = round(ratio * total_duration, 1)
        chunk.metadata["video_id"] = video_id
    return chunks


def format_timestamp(seconds: float | int | None) -> str:
    if seconds is None:
        return "--:--"
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def format_docs(documents: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)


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


class YouTubeChatbot:
    """Index one video, then answer grounded questions about it."""

    def __init__(self, retriever, llm, chunk_count: int):
        self.retriever = retriever
        self.chain = build_chain(retriever, llm)
        self.chunk_count = chunk_count

    @classmethod
    def from_url(cls, url_or_id: str, k: int = 4) -> "YouTubeChatbot":
        video_id = extract_video_id(url_or_id)
        segments = fetch_transcript(video_id)
        chunks = split_transcript(segments)
        vector_store = build_vector_store(chunks)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": k}
        )
        return cls(retriever=retriever, llm=build_llm(), chunk_count=len(chunks))

    def ask(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question must not be empty.")
        sources = self.retriever.invoke(question)
        text = self.chain.invoke(question)
        return Answer(text=text, sources=sources)
