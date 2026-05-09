# Gemini-Pinecone RAG Assistant

A Retrieval-Augmented Generation (RAG) system for querying a technical PDF (`Dsa.pdf`) using **Google Gemini** embeddings/LLM and **Pinecone** as the vector store. Ships with both an interactive CLI (`query.py`) and a FastAPI HTTP service (`api.py`) suitable for integration with tools like n8n.

## Overview

The pipeline:
- Loads and chunks the PDF with parameters tuned for technical content.
- Embeds chunks using Gemini `models/gemini-embedding-001` (3072-dim vectors).
- Stores vectors in a Pinecone serverless index (`rag-gemini-index`).
- Answers questions with `gemini-2.5-flash` (CLI) / `gemini-1.5-flash` (API), grounding responses in retrieved context.
- Maintains conversational memory so follow-up questions are contextualized into standalone queries before retrieval.

## Architecture

- **Loader / Splitter**: `PyPDFLoader` → `RecursiveCharacterTextSplitter` (`chunk_size=1500`, `chunk_overlap=300`).
- **Embeddings**: `GoogleGenerativeAIEmbeddings` with `models/gemini-embedding-001` (3072 dimensions).
- **Vector store**: Pinecone serverless (`aws / us-east-1`), cosine metric.
- **Retriever**: top-5 similarity search, history-aware reformulation.
- **LLM**:
  - `query.py` → `gemini-2.5-flash` (temperature 0).
  - `api.py` → `gemini-1.5-flash` (temperature 0, used to conserve quota).
- **Memory**: sliding window — last 10 messages in CLI, last 6 in API.

## Project Layout

| File | Purpose |
| --- | --- |
| `indexing.py` | Loads `Dsa.pdf`, chunks it, (re)creates the Pinecone index, batch-uploads embeddings with retry/backoff. |
| `query.py` | Interactive terminal chat using LCEL chains and chat history. |
| `api.py` | FastAPI server exposing `POST /chat` with optional `reset_history`. |
| `cleanup_index.py` | Deletes the existing Pinecone index (use when changing embedding dimensions). |
| `check_models.py` | Lists available Gemini models (and flags embedding models) for the configured API key. |
| `test_embedding.py` | Sanity-checks the embedding model and prints output dimension. |
| `Dsa.pdf` | Source document indexed by the pipeline. |
| `spec.md` | Original project specification. |
| `FIXES_SUMMARY.md` | Notes on fixes applied during development. |

## Setup

1. **Navigate to the project**:
   ```bash
   cd D:/RAG/RAG_gemini_pinecone
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate     # Windows
   source .venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   You may also need: `python-dotenv`, `fastapi`, `uvicorn`, `google-generativeai`, `langchain-classic` (used by `api.py`).

4. **Configure API keys** — create a `.env` file in the project root:
   ```env
   GOOGLE_API_KEY=your_google_gemini_key
   PINECONE_API_KEY=your_pinecone_key
   ```
   - Gemini key: <https://makersuite.google.com/app/apikey>
   - Pinecone key: <https://app.pinecone.io/>

5. **Add the source PDF**: place `Dsa.pdf` in the project root.

## Usage

### 1. Index the PDF (run once, or whenever the PDF changes)
```bash
python indexing.py
```
- Creates `rag-gemini-index` (3072 dims, cosine, serverless `aws/us-east-1`) if missing.
- If the index already exists, **clears all vectors** before re-indexing.
- Uploads in batches of 30 with 5-second pacing and exponential backoff on 429 / `RESOURCE_EXHAUSTED` errors.

### 2. Query via CLI
```bash
python query.py
```
Type a question; `exit` to quit. The CLI maintains a sliding window of the last 10 messages so follow-ups (e.g., "explain in detail") are reformulated into standalone questions before retrieval.

### 3. Query via HTTP API
```bash
python api.py
```
Server starts on `http://localhost:8000`.

`POST /chat`:
```json
{
  "question": "What is a linked list?",
  "reset_history": false
}
```
Set `"reset_history": true` to clear conversation state. The server keeps the last 6 messages in memory (resets on restart).

### Utility scripts
```bash
python check_models.py      # list models available to your Gemini key
python test_embedding.py    # verify embeddings work and print dimension
python cleanup_index.py     # delete the Pinecone index (e.g., before changing dims)
```

## Configuration

| Setting | Value | Where |
| --- | --- | --- |
| Chunk size | 1500 | `indexing.py` |
| Chunk overlap | 300 | `indexing.py` |
| Embedding model | `models/gemini-embedding-001` (3072 dims) | `indexing.py`, `query.py`, `api.py` |
| Index name | `rag-gemini-index` | all |
| Pinecone region | `aws / us-east-1` | `indexing.py` |
| Batch size | 30 | `indexing.py` |
| Retry backoff | 30s × attempt, 3 retries | `indexing.py` |
| Top-K | 5 | `query.py`, `api.py` |
| Memory window | 10 msgs (CLI), 6 msgs (API) | `query.py`, `api.py` |
| LLM | `gemini-2.5-flash` (CLI) / `gemini-1.5-flash` (API) | `query.py`, `api.py` |

## Troubleshooting

- **`429 RESOURCE_EXHAUSTED`**: Gemini free-tier rate limit. Indexing already retries with backoff; otherwise wait or upgrade your plan.
- **Dimension mismatch on Pinecone**: a previous index may have been created with 768 dims. Run `python cleanup_index.py`, then re-run `python indexing.py`.
- **`GOOGLE_API_KEY not found`**: ensure `.env` exists in the project root and the working directory matches.
- **Empty / irrelevant answers**: confirm `Dsa.pdf` was indexed (re-run `indexing.py`) and the question is in scope; the prompt forbids external knowledge.
- **Unable to list models**: run `python check_models.py` to confirm the key has Gemini API access.

## Dependencies

`requirements.txt` (in repo):
```
langchain==0.1.0
langchain-google-genai==1.0.1
langchain-pinecone==0.1.0
langchain-community==0.0.13
langchain-text-splitters==0.0.1
pypdf==4.0.0
pinecone==7.3.0
```
Also required at runtime (install separately if not already present): `python-dotenv`, `fastapi`, `uvicorn`, `google-generativeai`, `langchain-classic`.

## License

MIT — for educational and technical querying use.
