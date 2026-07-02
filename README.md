# QA Copilot

A RAG-powered chatbot for software quality assurance, built with FastAPI, ChromaDB, and your choice of OpenAI or Google Gemini.

## Features

- **RAG Q&A** — answer questions from your ingested documents
- **Streaming** — token-by-token responses via SSE
- **Test case generation** — produce structured test cases from a feature description
- **Bug report generation** — create formatted bug reports from a short description
- **Document ingestion** — upload PDF, DOCX, TXT, or MD files; or submit raw text

---

## Project Structure

```
qa-copilot/
├── app/
│   ├── main.py             # FastAPI app & router registration
│   ├── config.py           # Settings (pydantic-settings + .env)
│   ├── ingestion/
│   │   ├── loader.py       # File/text/directory loaders
│   │   ├── chunker.py      # Text splitting
│   │   ├── embedder.py     # Embedding model factory
│   │   └── ingest.py       # High-level ingestion pipeline
│   ├── retrieval/
│   │   ├── vector_store.py # ChromaDB singleton
│   │   └── retriever.py    # Similarity search + formatting
│   ├── prompts/
│   │   ├── templates.py    # Prompt template strings
│   │   └── builder.py      # Message list builders
│   ├── llm/
│   │   └── client.py       # OpenAI / Gemini client factory
│   └── routes/
│       ├── health.py
│       ├── chat.py         # /chat — Q&A & streaming
│       ├── ingest.py       # /ingest — file & text upload
│       └── generate.py     # /generate — test cases & bug reports
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set your API keys and provider
```

### 3. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

Visit **http://localhost:8000/docs** for the interactive API docs.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/ingest/file` | Upload a document (PDF, DOCX, TXT, MD) |
| POST | `/ingest/text` | Ingest raw text |
| DELETE | `/ingest/reset` | Clear the vector store |
| POST | `/chat/` | RAG Q&A (non-streaming) |
| POST | `/chat/stream` | RAG Q&A (SSE streaming) |
| POST | `/generate/test-cases` | Generate test cases |
| POST | `/generate/bug-report` | Generate a bug report |

---

## Configuration

All settings are in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` |
| `OPENAI_API_KEY` | — | Required if using OpenAI |
| `OPENAI_MODEL` | `gpt-4o` | Chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `GEMINI_API_KEY` | — | Required if using Gemini |
| `GEMINI_MODEL` | `gemini-1.5-pro` | Chat model |
| `GEMINI_EMBEDDING_MODEL` | `models/text-embedding-004` | Embedding model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `CHROMA_COLLECTION_NAME` | `qa_copilot` | Collection name |
| `RETRIEVAL_TOP_K` | `5` | Default number of retrieved chunks |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.3` | Minimum relevance score |
