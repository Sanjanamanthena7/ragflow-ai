# Publishing RAGFlow AI on GitHub

## Repository settings

**Repository name:** `ragflow-ai`

**Description** (the "About" box, under 350 characters):

> Local-first RAG assistant: upload PDF/DOCX/TXT/MD files and chat with them. FastAPI + Streamlit + ChromaDB + Sentence Transformers + Ollama, with hybrid search, citations, a retrieval debugger and an evaluation harness.

**Topics:**
`rag` `retrieval-augmented-generation` `llm` `ollama` `fastapi` `streamlit` `chromadb` `langchain`
`sentence-transformers` `hybrid-search` `bm25` `vector-database` `document-qa` `python` `generative-ai`

**Visibility:** public is fine – the repository contains no secrets, no personal data and only synthetic
sample documents (see the checklist below).

## Before the first push – checklist

- [ ] `git status` shows **no** `.env`, `data/` contents, `.venv/`, `*.zip`, or `.demo_data/`.
- [ ] `python scripts/make_zip.py` finishes without "Refusing to build" (it scans for API keys, private keys and
      absolute home-directory paths).
- [ ] `python -m pytest -m "not slow"` passes.
- [ ] You are happy with the author name and e-mail on the commit. To avoid publishing a personal address, use
      the private address GitHub gives you (Settings → Emails → "Keep my email addresses private"):

      ```powershell
      git config user.name  "Your Name"
      git config user.email "<id>+<username>@users.noreply.github.com"
      ```

      (without `--global`, so it applies to this project only).
- [ ] Optional for a portfolio: add 3–4 screenshots (Dashboard, Chat with sources, Retrieval Lab, dark theme)
      under `docs/screenshots/` and link them near the top of `README.md`.

## Suggested first commit

```text
Initial commit: RAGFlow AI - local RAG assistant

FastAPI backend, Streamlit dashboard, ChromaDB vector store, hybrid
(semantic + BM25) retrieval with optional reranking, cited answers from a
local Ollama model, retrieval debugger, analytics, evaluation harness,
sample documents and tests.
```

## Push steps (PowerShell)

1. On GitHub: **New repository** → name `ragflow-ai` → leave "Add a README", ".gitignore" and "license"
   **unchecked** (the project already has them) → **Create repository**.
2. In the project folder:

   ```powershell
   git init -b main
   git add .
   git status
   git commit -m "Initial commit: RAGFlow AI - local RAG assistant"
   git remote add origin https://github.com/<your-username>/ragflow-ai.git
   git push -u origin main
   ```

3. Sign in when the browser window opens. Do not put tokens or passwords in any project file or in a chat.

## After pushing

- Set the description and topics above (repository page → ⚙ next to **About**).
- Optional: create a release `v1.0.0` and attach `dist/RAGFlow_AI_Complete_Project.zip`
  (`python scripts/make_zip.py` creates it).
- Optional: add a GitHub Actions workflow that installs `requirements-dev.txt` and runs
  `python -m pytest -m "not slow"` on every push (the offline tests need no models).
