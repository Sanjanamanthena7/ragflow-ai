# RAGFlow AI - evaluation report

Generated 2026-12-31 09:03 UTC by `python -m evaluation.run_evaluation` --llm.

## Setup

- Corpus: 5 synthetic documents, 62 chunks (chunk size 800, overlap 120).
- Questions: 32 answerable, 6 unanswerable, 4 follow-ups (`evaluation/dataset.json`).
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`. Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- LLM: `qwen3:4b` through Ollama. top-k = 5.
- Machine: Windows 10, CPU only. Python 3.15.0.

## Retrieval quality (k = 5, 32 answerable questions)

A returned chunk is *relevant* if it comes from the right document and contains an evidence phrase (see `evaluation/metrics.py`).

| Method | Precision@k | Recall@k | Hit rate@k | MRR | Context relevance (proxy) | Avg latency | p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| semantic | 0.194 | 0.969 | 0.969 | 0.922 | 0.403 | 63.9 ms | 153.6 ms |
| keyword (BM25) | 0.194 | 0.969 | 0.969 | 0.917 | 0.341 | 1.1 ms | 0.9 ms |
| hybrid | 0.200 | 1.000 | 1.000 | 0.927 | 0.379 | 83.4 ms | 205.4 ms |
| hybrid + rerank | 0.200 | 1.000 | 1.000 | 0.977 | 0.373 | 990.3 ms | 1367.1 ms |

Precision@5 is capped well below 1.0 here because most questions have only one or two truly relevant chunks while 5 chunks are returned. Recall@k is the share of a question's evidence phrases present in the returned chunks.

### Hybrid retrieval by question type

| Type | Questions | Hit rate | MRR |
| --- | --- | --- | --- |
| exact_term | 2 | 1.000 | 1.000 |
| factual | 23 | 1.000 | 0.949 |
| multi_fact | 3 | 1.000 | 0.778 |
| paraphrase | 4 | 1.000 | 0.875 |

Hybrid misses (0): none.

## Confidence and the "not found" threshold

The app refuses to call the model when the best retrieved chunk scores below `MIN_RELEVANCE`. These are the best relevance scores (hybrid, 0-1) measured on this dataset:

| | n | min | median | max |
| --- | --- | --- | --- | --- |
| Answerable questions | 32 | 0.397 | 0.646 | 0.786 |
| Unanswerable questions | 6 | 0.060 | 0.356 | 0.629 |

| Threshold | Answerable questions kept | Unanswerable questions refused | Balanced accuracy |
| --- | --- | --- | --- |
| 0.10 | 100.0% | 16.7% | 58.3% |
| 0.15 | 100.0% | 16.7% | 58.3% |
| 0.20 | 100.0% | 33.3% | 66.7% |
| 0.25 | 100.0% | 33.3% | 66.7% |
| 0.30 | 100.0% | 33.3% | 66.7% |
| 0.35 | 100.0% | 33.3% | 66.7% |
| 0.40 | 96.9% | 66.7% | 81.8% |
| 0.45 | 93.8% | 83.3% | 88.5% |
| 0.50 | 93.8% | 83.3% | 88.5% |
| 0.55 | 87.5% | 83.3% | 85.4% |
| 0.60 | 75.0% | 83.3% | 79.2% |

Configured: `MIN_RELEVANCE=0.3`, `CONFIDENCE_MEDIUM=0.38`, `CONFIDENCE_HIGH=0.55`.
Confidence labels on answerable questions: {'high': 28, 'medium': 4, 'low': 0, 'none': 0}; on unanswerable questions: {'high': 1, 'medium': 1, 'low': 4, 'none': 0}.

## Follow-up questions (query rewriting)

Hit rate@5 when searching with each strategy (4 follow-ups):

| Strategy | Hit rate | MRR |
| --- | --- | --- |
| raw follow-up (no rewriting) | 1.000 | 0.646 |
| heuristic (previous question + follow-up) | 1.000 | 1.000 |
LLM rewriting was **not evaluated** in this run (`--skip-llm-rewrite`).

## Answer quality

Run with `qwen3:4b` on 3 answerable and 6 unanswerable questions. **Only the first 3 of 32 answerable questions were answered** (`--limit`), because generation is slow on a CPU-only laptop; with this few questions the percentages are anecdotes, not statistics.

| Metric | Result | How it is measured |
| --- | --- | --- |
| Answer rate on answerable questions | 100.0% | status = answered |
| Answer coverage | 1.000 | expected keywords found in the answer |
| Groundedness (proxy) | 0.956 | share of answer words present in the retrieved context |
| Answers with a citation | 100.0% | answer contains a valid [n] marker |
| Cites the expected document | 100.0% | a cited source is the labelled document |
| Correct refusal on unanswerable questions | 100.0% | status = no_answer |
| LLM latency (avg) | 314.0 s | generation only |
| End-to-end latency (avg / p95) | 316.4 s / 464.0 s | rewrite + retrieval + generation |

Answers that were refused or missed an expected keyword:

- none

Unanswerable questions that were answered anyway:

- none

## What was and was not measured

| Metric | Status |
| --- | --- |
| Retrieval precision, recall, hit rate, MRR | Measured (labels derived from evidence phrases) |
| Context relevance | Proxy only: embedding cosine similarity between question and chunks |
| Faithfulness | Proxy only (word overlap with the context); LLM judging not run |
| Answer relevance | Keyword coverage only; LLM judging not run |

## Limitations

- The dataset is small and synthetic; use it to compare settings, not to claim general accuracy.
- The corpus is tiny (62 chunks), so returning 5 chunks already covers a large share of it; hit rates will be lower on a large document collection.
- The confidence and `MIN_RELEVANCE` thresholds were chosen from these same questions, so they are tuned to this data and should be re-checked on your own documents.
- Evidence-phrase labels judge chunks by text; a relevant chunk that words a fact differently is counted as a miss.
- Proxy metrics (context relevance, groundedness) are cheap approximations, not human judgement.
- LLM judging with a small local model is noisy and tends to be lenient; treat it as indicative.
- Latencies depend entirely on the machine; reasoning models are much slower than non-reasoning ones on CPU.
