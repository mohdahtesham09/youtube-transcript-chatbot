# YouTube Transcript Chatbot 🎬

Chat with any captioned YouTube video using Retrieval-Augmented Generation (RAG).
Paste a video URL, the app indexes its transcript, and answers your questions
**only from what the video actually says** — with the retrieved source chunks
shown for every answer.

Built by **Mohd Ahtesham** after completing AI / GenAI engineering training,
as a hands-on RAG project: transcript ingestion → chunking → embeddings →
vector search → grounded LLM generation.

## How it works

```
YouTube URL
   │
   ▼
youtube-transcript-api ──► caption segments (with timestamps)
   │
   ▼
Timestamp-based chunking at caption-segment boundaries
(chunk_id + exact start/end timestamps preserved as metadata)
   │
   ▼
sentence-transformers/all-MiniLM-L6-v2 embeddings (local, free)
   │
   ▼
FAISS vector index ──► similarity retriever (top k=4)
   │
   ▼
Grounded prompt ("answer ONLY from the transcript; otherwise say
'I don't know based on the provided video.'")
   │
   ▼
Groq LLM (openai/gpt-oss-120b, temperature=0.2) ──► answer + clickable
timestamp citations linking to the exact moment in the original video
```

The chain is built with LangChain LCEL:
`RunnableParallel({context: retriever | format_docs, question: passthrough}) | prompt | llm | StrOutputParser`.

## Features

- Accepts full YouTube URLs (watch / shorts / embed / live / youtu.be) or a bare video ID
- Grounded answers with an explicit refusal for out-of-scope questions
  ("I don't know based on the provided video.")
- **Exact timestamp citations** on every answer, e.g.
  [02:15–02:48](https://www.youtube.com/watch?v=VIDEO_ID&t=135s) — clicking
  jumps to that moment in the original video. Citations come only from
  retrieved chunks; chunk timestamps are exact caption-segment boundaries,
  never interpolated.
- Professional Streamlit UI (`app.py`): sidebar URL/ID input + Load Video
  with step-by-step processing status, real video title/author/thumbnail
  (YouTube oEmbed, no API key), embedded original video, expandable
  timestamped transcript viewer, and chat with follow-up support. Loading a
  new video resets chat and index, so videos never mix.
- A cleaned Colab notebook (`notebooks/youtube_Chatbot.ipynb`)
- Clear errors for disabled captions, missing English transcript, or unavailable videos
- API keys only from environment / `.env` — never hardcoded

## Tech stack

Python · LangChain (LCEL) · Groq API · Hugging Face sentence-transformers ·
FAISS · youtube-transcript-api · Streamlit

## Run it

```bash
git clone https://github.com/mohdahtesham09/youtube-transcript-chatbot.git
cd youtube-transcript-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then add your GROQ_API_KEY to .env
streamlit run app.py
```

Get a free Groq API key from [console.groq.com](https://console.groq.com).
In Google Colab, store `GROQ_API_KEY` in **Secrets** instead of `.env`.

## Tests

```bash
pip install pytest langchain-core langchain-text-splitters youtube-transcript-api
pytest -q
```

Unit tests (27) cover URL/ID parsing, exact timestamp-chunk boundaries and
metadata, citation link formatting, the exact refusal sentence, oEmbed
parsing/fallback (mocked), follow-up retrieval queries, the missing-key
guard, and the full chain with a fake retriever/LLM — no network or API
key needed.

## Limitations (honest ones)

- English captions only; videos without captions can't be indexed.
- Top-4 chunk retrieval suits focused questions; it is not a reliable
  whole-video summarizer (that needs a map-reduce/full-transcript path).
- The FAISS index is in memory and rebuilt per video/session.
- Answer quality depends on caption quality and the LLM.

## Security

No API keys are in this repository. Keys are loaded from environment
variables or a gitignored `.env` file. If a key was ever hardcoded or
shared anywhere, rotate it before use.
