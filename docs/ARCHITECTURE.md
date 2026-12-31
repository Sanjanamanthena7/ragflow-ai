# Architecture

RAGFlow AI is two processes that talk over HTTP, plus a local language-model server:

| Process | Technology | Port | Job |
|---|---|---|---|
| **Frontend** | Streamlit | 8501 | Pages, forms, charts. Holds no business logic and never touches the database. |
| **Backend API** | FastAPI + Uvicorn | 8000 | Authentication, document ingestion, retrieval, answer generation, analytics. |
| **Ollama** | Ollama + `qwen3:4b` (configurable) | 11434 | Runs the language model locally. Optional: without it the app still searches and shows passages. |

Everything is stored on local disk under `DATA_DIR` (`./data` by default): a SQLite file for
users/documents/conversations, a ChromaDB folder for the vector index, and the uploaded files.

![Architecture diagram](architecture.svg)

## System overview

```mermaid
flowchart LR
    U([User in browser]) --> FE[Streamlit frontend<br/>:8501]
    FE -- HTTP + Bearer token --> API[FastAPI backend<br/>:8000]
    API --> SVC[Services<br/>auth · documents · chat · analytics · settings]
    SVC --> DB[(SQLite<br/>users, documents,<br/>conversations, logs)]
    SVC --> FS[(Upload folder<br/>UUID-named files)]
    SVC --> RAG[RAG layer]
    RAG --> VS[(ChromaDB<br/>vectors + metadata)]
    RAG --> BM[BM25 keyword index<br/>built from chunk text]
    RAG --> EMB[Sentence Transformers<br/>all-MiniLM-L6-v2]
    RAG -. optional .-> RR[Cross-encoder reranker]
    RAG --> LLM[Ollama LLM<br/>qwen3:4b]
```

## Layers in the code

| Folder | Responsibility |
|---|---|
| `app/config.py` | One typed `Settings` object. Every value can be set from the environment or `.env`. |
| `app/core/` | Logging (with secrets/e-mails masked), exception types and JSON error handlers, password hashing and token helpers. |
| `app/models/` | `domain.py` (plain dataclasses used inside the app) and `schemas.py` (Pydantic request/response models). |
| `app/database/` | SQLite connection management and repository classes (all SQL lives here, always parameterised). |
| `app/rag/` | Everything about documents and answers, with no web or database code. See below. |
| `app/services/` | Use-case logic that combines repositories and the RAG layer. `container.py` wires everything together once at startup. |
| `app/api/` | Thin FastAPI routers: parse the request, call a service, return a schema. |
| `frontend/` | `api_client.py` (HTTP wrapper), `ui.py` (theme and helpers), `views/` (one module per page). |
| `evaluation/` | Metrics, the question set and the runner that writes `evaluation/results/`. |

## Document ingestion flow

```mermaid
flowchart TD
    A[Upload request] --> B{Validate}
    B -- bad type 415, too big 413,<br/>empty or wrong content 422 --> X[Rejected: HTTP error for one file,<br/>per-file result for several]
    B --> C[Sanitise file name,<br/>store as UUID.ext]
    C --> D{Same SHA-256<br/>already uploaded<br/>by this user?}
    D -- yes --> Y[Return the existing record<br/>outcome = duplicate]
    D -- no --> E[(documents row:<br/>status = queued)]
    E --> F[Background worker]
    F --> G[Load: PyMuPDF / python-docx / text+markdown]
    G --> H[Clean: Unicode NFKC, strip control chars and soft hyphens,<br/>repair hyphenated line breaks, re-join hard-wrapped lines]
    H --> I[Recursive chunking<br/>size + overlap, keeps headings and page numbers]
    I --> J[Embed chunks in batches]
    J --> K[(ChromaDB: vector + metadata)]
    K --> L[status = ready<br/>chunk count + timings saved]
    G -. unreadable / empty .-> M[status = failed<br/>readable reason saved]
```

Chunk metadata stored with every vector: `document_id`, `owner_id`, `filename`, `file_type`, `page`,
`section`, `chunk_index`. The owner id is what keeps one user's documents out of another user's results.

## Question answering flow

```mermaid
flowchart TD
    Q[User question] --> R{Follow-up?<br/>pronouns, very short}
    R -- yes --> RW[Rewrite into a standalone question<br/>LLM, with heuristic fallback]
    R -- no --> S
    RW --> S[Retrieve]
    S --> S1[Semantic search<br/>top candidates from ChromaDB]
    S --> S2[Keyword search<br/>BM25 over the user's chunks]
    S1 --> F[Reciprocal Rank Fusion]
    S2 --> F
    F --> RR{Rerank<br/>enabled?}
    RR -- yes --> CE[Cross-encoder rescoring]
    RR -- no --> G
    CE --> G{Best relevance<br/>≥ MIN_RELEVANCE?}
    G -- no --> NA[Return the 'could not find' message<br/>LLM is not called]
    G -- yes --> CTX[Build context within the token budget<br/>de-duplicate, keep order]
    CTX --> P[Prompt: rules + last N turns + numbered excerpts]
    P --> L[LLM generates]
    L --> V[Validate citations:<br/>keep only real excerpt numbers]
    V --> OUT[Answer + sources + confidence + timings]
    L -. Ollama down .-> DG[Degraded mode:<br/>return passages with a notice]
```

### Why these choices

* **Hybrid retrieval.** Embeddings find paraphrases ("time off" ↔ "annual leave") but are weak on exact
  tokens such as error codes (`E2004`); BM25 is the opposite. Reciprocal Rank Fusion merges the two rankings
  without having to compare their different score scales.
* **A relevance gate before the LLM.** If nothing retrieved is relevant enough, the app says so instead of
  asking a language model to improvise. The threshold (`MIN_RELEVANCE`) was chosen from measured scores;
  see `evaluation/results/report.md`.
* **Citations are checked.** The model is told to cite excerpts as `[1]`, `[2]`. Markers that do not
  correspond to a retrieved excerpt are removed, and sources the model did not cite are still listed, labelled
  "retrieved, not cited".
* **Graceful degradation.** If Ollama is not running, `/api/chat` still returns HTTP 200 with
  `status: "llm_unavailable"` and the retrieved passages, so retrieval can be inspected without a model.

## Confidence

Each answer carries a relevance score in `[0, 1]` computed from the best passage
(`0.7 × semantic similarity + 0.3 × share of query words found` in hybrid mode; just the semantic or just the
keyword part in those modes). The optional cross-encoder reranker only changes the *order* of the top
candidates; the confidence number still comes from this fused relevance score. Labels: **high** ≥
`CONFIDENCE_HIGH` (0.55), **medium** ≥ `CONFIDENCE_MEDIUM` (0.38), otherwise **low**. These are heuristics
for orientation, not calibrated probabilities.

## Security model

* Passwords: scrypt (standard library) with a random salt per user; constant-time comparison.
* Sessions: random 256-bit tokens; only an HMAC-SHA256 of the token is stored, so a leaked database cannot be
  replayed. Sessions expire (`SESSION_TTL_HOURS`) and logout revokes them on the server.
* Failed logins are rate-limited per e-mail + client address (`LOGIN_MAX_ATTEMPTS`, `LOGIN_LOCKOUT_SECONDS`).
  The counter lives in memory, so it resets when the API restarts and is not shared between several API processes.
* Every data route requires a token, and every query filters by the signed-in user's id.
* Uploads: extension allow-list, size limit enforced while streaming, magic-byte check, sanitised display name,
  server-chosen storage name (no user-controlled paths), duplicate detection by SHA-256.
* HTML shown in the UI is escaped; document text is never rendered as markup.
* Log lines carry ids, statuses and timings, not document or question text, and a log filter additionally masks
  bearer tokens, `password=`/`token=`-style values and e-mail addresses.
* Production mode refuses to start without a `SECRET_KEY` of 32+ characters and hides the interactive API docs.

## HTTP API (all under `/api`)

| Method & path | Purpose |
|---|---|
| `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me` | Accounts and sessions. The first account becomes administrator. |
| `POST /documents` | Upload one or more files (multipart). Returns a result per file. |
| `GET /documents`, `GET /documents/{id}` | List / fetch documents with processing status. |
| `POST /documents/{id}/reprocess` | Re-index with new chunk size / overlap. |
| `DELETE /documents/{id}` | Remove the file, its vectors and its record. |
| `POST /chat` | Ask a question (optional filters, mode, top-k, rerank, conversation id). |
| `POST /retrieval/debug` | Run retrieval only and return all scores (used by the Retrieval Lab). |
| `GET/DELETE /conversations`, `GET /conversations/{id}/messages`, `DELETE /conversations/{id}` | Chat history. |
| `GET /analytics/summary` | Usage and latency numbers (administrators see all users). |
| `GET/PUT/DELETE /settings` | Per-user RAG parameters. |
| `GET /system`, `GET /health` | Component status and limits; liveness probe. |

Errors always have the shape `{"error": {"code", "message", "request_id", "details"?}}`.
