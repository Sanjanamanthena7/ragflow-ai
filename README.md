# RAGFlow AI – Intelligent Knowledge Assistant

**Turn Your Documents into Intelligent Conversations.**

Upload PDF, Word, text and Markdown files, then ask questions in plain language. RAGFlow AI finds the
relevant passages, asks a **local** language model (through [Ollama](https://ollama.com)) to answer from
them only, and shows you exactly which file, page and snippet each answer came from. Nothing leaves your
computer.

> **Status:** a complete, working learning and portfolio project. It has been run end to end and tested
> (see [Run the tests](#21-run-the-tests) and [Run the evaluation](#22-run-the-evaluation) for the real
> numbers), but it has **not** had an independent security review or a production deployment test, so do not
> expose it to the internet as-is. See [Known limitations](#known-limitations).

## Screenshots

Taken from the running app (Streamlit dashboard + FastAPI + ChromaDB + Ollama) with the five synthetic sample
documents indexed using the real embedding model. The answer was written by the real `qwen3:4b` model on a
CPU-only laptop; the sign-in is a throw-away demo account.

![Chat: a cited answer with its sources](docs/screenshots/04-chat.png)

*Chat – the answer cites `[3]` (`hr_policy.pdf`, page 1) and shows the matching passage, the other passages that
were retrieved but not used, a confidence label and timings. This answer took 409 s because `qwen3:4b` is a
reasoning model running on a CPU (see [section 12](#12-download-a-model)); a non-reasoning model is much faster.*

| | |
|---|---|
| ![Dashboard](docs/screenshots/02-dashboard.png)<br>**Dashboard** – service status, totals, recent documents and questions | ![Documents](docs/screenshots/03-documents.png)<br>**Documents** – upload, live status, chunk counts, reprocess and delete |
| ![Retrieval Lab](docs/screenshots/05-retrieval-lab.png)<br>**Retrieval Lab** – semantic, keyword (BM25) and fused scores for every passage | ![Analytics](docs/screenshots/06-analytics.png)<br>**Analytics** – usage and latency (the numbers come from just two demo questions) |
| ![Dark theme](docs/screenshots/07-chat-dark.png)<br>**Dark theme** – a question the documents cannot answer is refused in 23 ms, before the model is called | ![Sign in](docs/screenshots/01-login.png)<br>**Sign in / create account** |

## Contents

1. [Introduction](#1-introduction) · 2. [The problem](#2-the-problem) · 3. [The solution](#3-the-solution) ·
4. [Features](#4-features) · 5. [Technology stack](#5-technology-stack) · 6. [Architecture](#6-architecture) ·
7. [RAG workflow](#7-rag-workflow) · 8. [Folder structure](#8-folder-structure) · 9. [Prerequisites](#9-prerequisites) ·
10. [Install Python](#10-install-python) · 11. [Install Ollama](#11-install-ollama) · 12. [Download a model](#12-download-a-model) ·
13. [Virtual environment](#13-create-a-virtual-environment) · 14. [Install dependencies](#14-install-the-dependencies) ·
15. [Configuration](#15-configure-the-environment-env) · 16. [ChromaDB](#16-chromadb-setup) · 17. [Start the backend](#17-start-the-backend) ·
18. [Start the frontend](#18-start-the-frontend) · 19. [Upload documents](#19-upload-documents) · 20. [Ask questions](#20-ask-questions) ·
21. [Run the tests](#21-run-the-tests) · 22. [Run the evaluation](#22-run-the-evaluation) · 23. [Docker](#23-run-with-docker) ·
24. [Troubleshooting](#24-troubleshooting) · 25. [Upload to GitHub](#25-upload-the-project-to-github) · 26. [Future improvements](#26-future-improvements)

---

## 1. Introduction

RAGFlow AI is a *Retrieval-Augmented Generation* (RAG) application: a web app with a FastAPI backend, a
Streamlit dashboard, a ChromaDB vector database and a local LLM. It was built as a hands-on way to learn how
real GenAI systems are put together, from document parsing and chunking to hybrid search, citations,
evaluation and a usable interface.

## 2. The problem

Language models do not know the contents of *your* files (policies, manuals, contracts, notes), and when they
are asked anyway they tend to invent plausible answers. Searching with Ctrl+F only finds exact words, and
pasting whole documents into a chat does not scale or keep sources visible.

## 3. The solution

1. **Index** your documents once: extract text, clean it, split it into overlapping chunks, turn each chunk
   into a vector (embedding) and store it in ChromaDB.
2. **Retrieve** at question time: find the chunks that match by meaning (semantic search) *and* by exact
   words (BM25 keyword search), merge the two rankings, optionally rerank.
3. **Generate** an answer from only those chunks, with numbered citations. If nothing relevant was found, say
   so instead of guessing.

## 4. Features

**Accounts** – register / sign in, scrypt password hashing, server-side sessions that can be revoked, login
rate limiting, the first account becomes administrator, per-user data separation.

**Documents** – upload PDF, DOCX, TXT, MD (several at once); type, size and content checks; duplicate
detection (SHA-256); background processing with live status (queued → processing → ready / failed with a
readable reason); delete; reprocess with different chunk settings; search and filter the list.

**RAG pipeline** – cleaning, recursive chunking with configurable size and overlap, local embeddings
(`all-MiniLM-L6-v2`), ChromaDB with metadata (file, page, section), hybrid retrieval (semantic + BM25 fused
with Reciprocal Rank Fusion), optional cross-encoder reranking, context-window budgeting, query rewriting for
follow-up questions, conversation memory, citation validation, a confidence label and a "could not find it"
answer when evidence is weak.

**Chat** – history, follow-up questions, clear history, per-question filters (documents, file types, mode,
top-k, reranking), sources with page and snippet, "How this answer was found" panel.

**Retrieval Lab** – run retrieval alone and compare semantic, keyword and hybrid scores side by side.

**Analytics** – documents, chunks, queries, answered vs. not found, latency (average and p95), queries per day.

**Evaluation** – a 32-question labelled set plus unanswerable and follow-up questions; precision, recall, hit
rate, MRR, threshold calibration, optional LLM answer checks; a written report.

**Interface** – light and dark theme, sidebar navigation, loading indicators, notifications, responsive layout.

## 5. Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Backend | FastAPI, Pydantic v2, Uvicorn |
| Frontend | Streamlit |
| RAG | LangChain (`langchain-core`, text splitters, `langchain-ollama`), Sentence Transformers, ChromaDB, rank-bm25 |
| Local LLM | Ollama (default model `qwen3:4b`) |
| Documents | PyMuPDF (PDF), python-docx (DOCX), built-in readers for TXT and MD |
| Storage | SQLite (users, documents, chats), ChromaDB (vectors), local folder (uploads) |
| Quality | Pytest, type hints, docstrings |
| Packaging | Docker and Docker Compose (written, not tested – see [section 23](#23-run-with-docker)) |

## 6. Architecture

```mermaid
flowchart LR
    U([Browser]) --> FE[Streamlit frontend :8501]
    FE -- HTTP --> API[FastAPI backend :8000]
    API --> DB[(SQLite)]
    API --> FS[(Uploaded files)]
    API --> RAG[RAG layer]
    RAG --> VS[(ChromaDB)]
    RAG --> EMB[Sentence Transformers]
    RAG --> LLM[Ollama :11434]
```

A diagram, the code layers, the ingestion and question flows, the security model and the full API list are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ([SVG diagram](docs/architecture.svg)).

## 7. RAG workflow

```text
Upload ─► validate ─► extract text ─► clean ─► chunk ─► embed ─► ChromaDB
                                                                    │
Question ─► (rewrite if follow-up) ─► semantic + keyword search ────┤
                                                                    ▼
          answer + citations ◄─ LLM ◄─ prompt ◄─ context ◄─ fuse (RRF) ─► (rerank)
```

If the best passage scores below `MIN_RELEVANCE`, the LLM is **not** called and the app answers that it could
not find the information. If Ollama is not running, the app still returns the retrieved passages with a notice.

## 8. Folder structure

```text
ragflow-ai/
├── app/                      Backend
│   ├── main.py               FastAPI application factory
│   ├── config.py             All settings (environment / .env)
│   ├── core/                 Logging (with redaction), errors, password + token security
│   ├── models/               Domain dataclasses and Pydantic schemas
│   ├── database/             SQLite connection and repositories
│   ├── rag/                  Loaders, cleaning, chunking, embeddings, vector store, BM25,
│   │                         retriever, reranker, prompts, LLM client, rewriter, citations, pipeline
│   ├── services/             Auth, documents, chat, analytics, settings
│   ├── api/                  FastAPI routers
│   └── utils/                File safety, text helpers, timing
├── frontend/                 Streamlit app
│   ├── streamlit_app.py      Entry point and navigation
│   ├── api_client.py         HTTP client for the backend
│   ├── ui.py                 Theme, cards, badges, session helpers
│   └── views/                Login, Dashboard, Documents, Chat, Analytics, Retrieval Lab, Settings
├── evaluation/               Metrics, labelled questions, runner, results/report.md
├── sample_documents/         Five synthetic documents (PDF, DOCX, TXT, MD, MD)
├── scripts/                  Sample-document generator, ZIP builder
├── tests/                    Pytest suites
├── docs/                     Architecture notes and diagram, publishing guide, screenshots/
├── data/                     Created at run time (database, uploads, vectors) – never committed
├── .streamlit/config.toml    Light and dark themes
├── .env.example              Every setting, documented
├── requirements*.txt         Dependencies
├── Dockerfile, docker-compose.yml, LICENSE (MIT)
```

## 9. Prerequisites

| Need | Why | Check |
|---|---|---|
| Python **3.11 or newer** | runs everything | `python --version` |
| Git | to clone / publish | `git --version` |
| ~8 GB RAM, ~10 GB free disk | LLM (~2.5 GB) + embedding model + Python packages | |
| Internet, once | download packages and models; afterwards everything runs offline | |
| [Ollama](https://ollama.com) | the local language model (optional – search works without it) | `ollama --version` |

A GPU is **not** required. Without one, answers are slow (see [section 12](#12-download-a-model)).

## 10. Install Python

**Windows (PowerShell):**

```powershell
winget install Python.Python.3.12
```

or download the installer from <https://www.python.org/downloads/> and tick **"Add python.exe to PATH"**.
Close and reopen PowerShell, then check:

```powershell
python --version
```

**Linux (Debian/Ubuntu):** `sudo apt install python3 python3-venv python3-pip`  **macOS:** `brew install python`

> Verified with **Python 3.15.0**. The pinned versions in `requirements.txt` target Python 3.11–3.13 and are
> expected to install there, but that exact path was not run during development.

## 11. Install Ollama

Download the installer from <https://ollama.com/download> (Windows, macOS, Linux) and run it. On Windows the
installer starts Ollama in the background (look for the llama icon in the system tray). Check:

```powershell
ollama --version
```

If you ever need to start it by hand: `ollama serve` (it listens on `http://localhost:11434`; an "address
already in use" message just means it is already running).

## 12. Download a model

```powershell
ollama pull qwen3:4b
```

(about 2.5 GB, once). This is the default (`OLLAMA_MODEL=qwen3:4b`) and the model used for all verification.

**Please read – speed on a laptop.** `qwen3:4b` as currently published by Ollama is a *reasoning* model: it
writes a long "thinking" section before every answer and ignores the switch that turns that off. Measured on
the development machine (Windows, CPU only, 7.4 GB RAM): **≈ 3.3 tokens per second, and about 5½ minutes for one
complete answer.** The answer was correct and cited, only slow. The app handles reasoning output safely (it is
never shown as the answer, and `LLM_MAX_TOKENS` / `LLM_TIMEOUT_SECONDS` are configurable).

For a much faster experience on CPU, a *non-reasoning* model is the better choice. Ollama publishes
`qwen3:4b-instruct` for this purpose:

```powershell
ollama pull qwen3:4b-instruct
```

then set `OLLAMA_MODEL=qwen3:4b-instruct` in `.env`. **This model was not tested in this project**; any other
Ollama chat model (for example `llama3.2:3b`) can be used the same way. Questions that find nothing relevant
never wait for the model at all.

## 13. Create a virtual environment

From the project folder (the one that contains `app/` and `frontend/`):

**Windows (PowerShell):**

```powershell
cd ragflow-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell says *"running scripts is disabled on this system"*, allow scripts for this window only and
retry:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
cd ragflow-ai
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`.

## 14. Install the dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This downloads PyTorch (large) and several libraries; it can take several minutes.

**If it stops with `No matching distribution found for onnxruntime`** (this happens on very new Python
versions such as 3.15), use the fallback. ChromaDB lists `onnxruntime` as a dependency but only needs it for
its *built-in* embedding model, which this project never uses:

```powershell
pip install -r requirements-no-onnx.txt
pip install --no-deps chromadb==1.5.9
```

(run both lines, in this order). For development tools (pytest, httpx): `pip install -r requirements-dev.txt`.

The first time the app embeds text it downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) from
Hugging Face and caches it. The optional reranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`, about 90 MB)
is downloaded the first time reranking is switched on. After that the app works offline.

## 15. Configure the environment (.env)

```powershell
Copy-Item .env.example .env          # Linux/macOS: cp .env.example .env
```

The defaults work as they are. Open `.env` to change anything; every option is explained in the file. The
most useful ones:

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:4b` | model name from `ollama list` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 120 | characters per chunk and overlap |
| `TOP_K` | 5 | passages given to the model |
| `RETRIEVAL_MODE` | `hybrid` | `semantic`, `keyword` or `hybrid` |
| `USE_RERANKER` | `false` | cross-encoder reranking (slower, sometimes better order) |
| `MIN_RELEVANCE` | 0.30 | below this the app says "not found" without calling the model |
| `MAX_UPLOAD_MB` | 25 | per-file upload limit |
| `ALLOW_REGISTRATION` | `true` | set `false` after creating your account |
| `SECRET_KEY` | empty | in development a random key is created in `data/.secret_key`; **required (32+ characters) when `ENVIRONMENT=production`** |

Generate a secret key: `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Never commit `.env` (it is already in `.gitignore`).

## 16. ChromaDB setup

There is nothing to install or start: ChromaDB runs inside the backend and stores its files in
`data/chroma_db/`, created automatically on first use. To wipe everything (accounts, documents, vectors) and
start fresh, stop the app and delete the `data` folder's contents.

## 17. Start the backend

Terminal 1 (virtual environment active, project folder):

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check <http://127.0.0.1:8000/api/health> – it should show `"status":"ok"`. In development mode the interactive
API documentation is at <http://127.0.0.1:8000/docs>. Add `--reload` while editing the code.

## 18. Start the frontend

Terminal 2 (activate the virtual environment again in this window):

```powershell
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
streamlit run frontend/streamlit_app.py
```

Open <http://localhost:8501>. The dashboard listens on this computer only (`address = "127.0.0.1"` in
`.streamlit/config.toml`); the API does the same by default. The sidebar menu has Dashboard, Documents, Chat, Analytics, Retrieval Lab and
Settings. For dark mode use the **⋮** menu (top right) → **Settings** → **Theme**. If the backend is on another
address, set `API_BASE_URL` in `.env`.

Refreshing the page keeps you signed in (a browser cookie holds the same revocable session token; **Sign out**
removes it).

## 19. Upload documents

1. On the login page choose **Create account** (the first account becomes the administrator).
2. Open **Documents**, click the upload box and select the five files in `sample_documents/`
   (you can pick several at once), then press **Upload and process**.
3. Watch the status change from *queued* to *processing* to *ready* (the list refreshes by itself).

The samples describe a fictional company, "Lumina Dynamics": an HR policy (PDF), a recruitment process (DOCX),
a company overview (TXT), an employee handbook (MD) and technical documentation (MD). To regenerate them:
`python scripts/generate_sample_documents.py`.

Scanned, image-only PDFs have no text to read and are rejected with an explanation (there is no OCR).

## 20. Ask questions

Open **Chat** and try these (answers come from the sample documents):

| Question | Expected fact | Document |
|---|---|---|
| How many days of paid annual leave does a full-time employee get each year? | 24 days | `hr_policy.pdf` |
| What does error code E2004 mean? | workflow run timed out after 15 minutes | `technical_documentation.md` |
| How many characters must a password have at minimum? | 14 | `employee_handbook.md` |
| What average interview score does a candidate need to move forward? | 3.0 | `recruitment_process.docx` |
| Who won the football World Cup in 2022? | *not in the documents*: "I couldn't find that information…" | – |

Then ask a follow-up such as *"Can unused days be carried forward?"* – the app rewrites it into a standalone
question using the conversation. Open **Sources** under an answer to see file, page and snippet, and
**How this answer was found** to see the retrieval scores. **Search options** lets you filter by document or
file type and change mode, top-k and reranking per question.

## 21. Run the tests

```powershell
pip install -r requirements-dev.txt
python -m pytest -m "not slow"
```

These tests need **no internet, no Ollama and no model downloads**: they use a deterministic stand-in for the
embedder and a scripted fake LLM, and cover the API, security, loaders, chunking, retrieval, the pipeline, the
evaluation metrics and the Streamlit pages (using Streamlit's `AppTest` against a real running API server).

Optional, slower checks:

```powershell
python -m pytest -m slow                                  # real embedding model (needs the cached download)
$env:RUN_OLLAMA_TESTS = "1"; python -m pytest tests/test_ollama_integration.py -v   # real Ollama + model
```

(Linux/macOS: `RUN_OLLAMA_TESTS=1 python -m pytest tests/test_ollama_integration.py -v`.)

**Last results (31 Dec 2026, Windows 10, Python 3.15.0):**

- `python -m pytest` (everything except the opt-in Ollama tests): **211 passed, 2 skipped** in 1½–2½ minutes (re-run after the final changes: 85 s)
  (the 2 skipped are the Ollama integration tests, which need `RUN_OLLAMA_TESTS=1`).
- The Ollama integration tests (`RUN_OLLAMA_TESTS=1`, real `qwen3:4b` + real embeddings + ChromaDB through the
  API): **2 passed** in 8½ minutes.

These counts are from real runs on the machine the project was built on; Python 3.11–3.13 and Docker were not
exercised.

## 22. Run the evaluation

```powershell
python -m evaluation.run_evaluation                  # retrieval only: no LLM needed, about 2 minutes
python -m evaluation.run_evaluation --llm            # also generate answers with Ollama (slow on CPU)
python -m evaluation.run_evaluation --llm --limit 3  # answer only the first 3 questions
```

Options: `--top-k`, `--chunk-size`, `--chunk-overlap`, `--embedder real|hash`, `--judge` (ask the LLM to grade
faithfulness and relevance), `--skip-llm-rewrite`, `--output`. The report is written to
`evaluation/results/report.md` (and `.json`). The report states what was measured, what is only a proxy and what
was not run. Results are for **comparing settings on this small synthetic set**, not a claim of general accuracy.

### Results of the last run (31 Dec 2026)

Machine: Windows 10 laptop, CPU only. Corpus: the 5 sample documents (62 chunks, chunk size 800, overlap 120).
Retrieval was measured on **all 32** labelled answerable questions with the real embedding and reranker models:

| Method (k = 5) | Precision@5 | Recall@5 | Hit rate | MRR | Avg latency |
|---|---|---|---|---|---|
| semantic only | 0.194 | 0.969 | 0.969 | 0.922 | 64 ms |
| keyword only (BM25) | 0.194 | 0.969 | 0.969 | 0.917 | 1 ms |
| **hybrid** (default) | 0.200 | 1.000 | 1.000 | 0.927 | 83 ms |
| hybrid + rerank | 0.200 | 1.000 | 1.000 | 0.977 | 990 ms |

Precision@5 cannot approach 1.0 here because most questions have only one or two relevant chunks and five are
returned. The corpus is tiny, so high hit rates are expected; they say little about large collections.

Follow-up questions ("Can unused days be carried forward?"): searching with the raw follow-up gave MRR 0.646,
with the built-in rewrite 1.000 (4 follow-ups).

**Answers from the real model (`qwen3:4b`) – only 3 of the 32 answerable questions plus all 6 unanswerable ones**,
because each answer takes about 5 minutes on this CPU: all 3 answers contained the expected facts, cited the
correct document and scored 0.96 on the word-overlap groundedness proxy; all 6 unanswerable questions (including
four that sound like they could be in the documents, such as "How many stock options does a new joiner
receive?") were refused with "I couldn't find that information". With 3 and 6 questions these are anecdotes, not statistics.

**Not measured:** LLM-judged faithfulness and answer relevance (`--judge` was not run: a reasoning model cannot
produce the short verdicts it asks for), and LLM query rewriting (`--skip-llm-rewrite`). Context relevance and
groundedness are cheap proxies, not human judgement. Full details: [`evaluation/results/report.md`](evaluation/results/report.md).

## 23. Run with Docker

> **Not tested.** Docker was not installed on the machine where the project was developed, so the
> `Dockerfile` and `docker-compose.yml` were written following the standard pattern but never built or run.
> Expect to fix small things the first time.

1. Create a file named `.env` next to `docker-compose.yml` containing one line (production mode requires it):
   `SECRET_KEY=<a random string of 32+ characters>`
2. Start everything:

   ```powershell
   docker compose up --build
   ```

3. Download the model into the Ollama container (first time only):

   ```powershell
   docker compose exec ollama ollama pull qwen3:4b
   ```

4. Open <http://localhost:8501>. Data lives in Docker volumes (`app_data`, `hf_cache`, `ollama_models`).

## 24. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `running scripts is disabled` when activating the venv | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. |
| `No matching distribution found for onnxruntime` | Use the two-step install in [section 14](#14-install-the-dependencies). |
| Streamlit shows "Cannot reach the API" | The backend is not running, or `API_BASE_URL` is wrong. Start section 17 and open `/api/health`. |
| Dashboard says the language model is unavailable; chat shows passages and a notice | Ollama is not running (`ollama serve`) or the model is missing (`ollama pull qwen3:4b`). Search still works. |
| Answers take minutes | Expected with a reasoning model on CPU – see [section 12](#12-download-a-model). Use a non-reasoning model, a smaller `TOP_K`, or close other programs. |
| Notice "ran out of its token limit while still reasoning" | A reasoning model used all of `LLM_MAX_TOKENS` before answering. Raise `LLM_MAX_TOKENS` (and `LLM_TIMEOUT_SECONDS`) or use a non-reasoning model. |
| First upload is slow / errors about Hugging Face | The embedding model is being downloaded (~90 MB). Check your internet connection and retry. Once cached you may set `HF_HUB_OFFLINE=1`. |
| Upload rejected: "not a valid PDF/DOCX" or "No readable text" | The content does not match the extension, the file is damaged, or it is a scanned image-only PDF (no OCR). |
| A file is shown as *failed* | The status line gives the reason. Fix the file and upload it again. |
| Port 8000 or 8501 already in use | Start with another port (`--port 8001`, `--server.port 8502`) and update `API_BASE_URL`. |
| Memory errors or a very slow PC | Close other programs; the model alone needs about 3 GB of RAM. Try a smaller model. |
| Forgot the password | There is no reset flow. Stop the app and delete `data/ragflow.db` (this removes all accounts and document records; also delete `data/chroma_db` and `data/uploads` contents). |
| Want a clean start | Stop the app and delete everything inside `data/` except the `.gitkeep` files. |

## 25. Upload the project to GitHub

Full checklist (repository description, topics, suggested first commit message) in
[`docs/PUBLISHING.md`](docs/PUBLISHING.md). In short:

1. Create an **empty** repository on <https://github.com/new> (no README, no .gitignore, no license – the project already has them).
2. In the project folder:

   ```powershell
   git init -b main
   git add .
   git status                      # check: no .env, no data/ files, no .venv
   git commit -m "Initial commit: RAGFlow AI - local RAG assistant with FastAPI, Streamlit, ChromaDB and Ollama"
   git remote add origin https://github.com/<your-username>/ragflow-ai.git
   git push -u origin main
   ```

3. When Git asks you to sign in, use the browser window it opens (Git Credential Manager) or a personal access
   token. **Never paste a token or password into a file in the project.**

`.gitignore` already excludes `.env`, the virtual environment, `data/`, caches and ZIP files.

## 26. Future improvements

- Stream answers token by token, and show a progress indicator for long generations.
- OCR for scanned PDFs; support for PPTX, HTML and spreadsheets.
- Per-document or per-collection chats, shared workspaces and roles beyond administrator/user.
- Persistent rate limiting and session storage (Redis), database migrations (Alembic), PostgreSQL with pgvector.
- Smarter chunking (by headings and tables), parent-child retrieval, a stronger reranker.
- A larger, human-reviewed evaluation set, LLM-as-judge with a stronger model, and a CI workflow.
- Document-level access control, audit log, e-mail verification and password reset.

## Known limitations

- Answers are generated by a small local model: they can be wrong, incomplete or badly phrased. Always check the
  cited sources. Confidence labels are heuristics, not probabilities.
- The default `qwen3:4b` is a reasoning model and is very slow on CPU (see section 12).
- Docker files are untested; Python 3.11–3.13 installs are untested (3.15 was used).
- The evaluation set is small and synthetic, and the "not found" threshold was tuned on the same questions.
- No OCR, no streaming, no password reset, and the login rate limiter is in memory only.
- Passwords and sessions follow good practice but the app has **not** been security-audited; keep it on
  `localhost` or a trusted network.

## License

MIT – see [LICENSE](LICENSE). The sample documents are fictional and were written for this project.
