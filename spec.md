# Specification: Gemini-Pinecone RAG Assistant

## 1. Goal
Build a high-performance Retrieval-Augmented Generation (RAG) system that allows users to query a 120-page technical PDF ("Dsa.pdf") using natural language.

## 2. Technical Stack (Constraints)
- **Language:** Python 3.10+
- **LLM:** Google Gemini 2.0 Flash (via `langchain-google-genai`)
- **Vector Database:** Pinecone (Free Tier, Serverless Index)
- **Embeddings:** Google Gemini `text-embedding-004` (768 dimensions)
- **Orchestration:** LangChain (using LCEL or `create_retrieval_chain`)

## 3. Data Processing Requirements
- **Loader:** `PyPDFLoader` to extract text from 120 pages.
- **Chunking Strategy:** `RecursiveCharacterTextSplitter`.
  - **Chunk Size:** 1000 characters (to preserve complex technical context).
  - **Chunk Overlap:** 100 characters (to maintain continuity between chunks).
- **Batching:** Documents must be uploaded to Pinecone in batches of 50 chunks to avoid `429 RESOURCE_EXHAUSTED` errors.

## 4. Retrieval & Logic Rules
- **Top-K:** Retrieve the top 5 most relevant chunks (`k=5`).
- **Temperature:** Set to `0` for deterministic, factual answers.
- **Hallucination Prevention:** The system prompt must explicitly state: "If the answer is not contained in the provided context, state that you do not know. Do not use external knowledge."

## 5. Implementation Tasks (Success Checks)
- [ ] Successfully load and split a 120-page PDF.
- [ ] Connect to Pinecone and upsert vectors without exceeding API quotas.
- [ ] Respond to a query within 3 seconds.
- [ ] Cite the source page number in the final answer.