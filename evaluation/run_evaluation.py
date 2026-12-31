"""Run the RAG evaluation and write ``evaluation/results/report.md`` and ``report.json``.

Examples (from the project root, with the virtual environment active)::

    python -m evaluation.run_evaluation                 # retrieval metrics only (no LLM needed)
    python -m evaluation.run_evaluation --llm           # + answer quality with your Ollama model
    python -m evaluation.run_evaluation --llm --judge   # + LLM-judged faithfulness / answer relevance
    python -m evaluation.run_evaluation --embedder hash # fast offline smoke run (not a real quality result)

Nothing in the report is invented: every number comes from this run, and metrics that were
not measured are listed as "not run" together with the reason.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT, Settings, get_settings
from app.models.domain import HistoryTurn, QueryOptions
from app.rag.embeddings import HashEmbedder
from app.rag.llm import ChatMessage, FakeLLM
from app.rag.query_rewriter import QueryRewriter
from app.services.container import ServiceContainer, build_container
from evaluation import metrics as m

EVAL_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "sample_documents"
OWNER_ID = 1
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(11)]  # 0.10 ... 0.60


# --------------------------------------------------------------------------- setup
def build_eval_container(args: argparse.Namespace, work_dir: Path) -> ServiceContainer:
    base = get_settings()
    settings: Settings = base.model_copy(
        update={
            "data_dir": work_dir,
            "ingest_sync": True,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "top_k": args.top_k,
            "environment": "test",
        }
    )
    embedder = HashEmbedder() if args.embedder == "hash" else None
    llm = None if args.llm else FakeLLM()  # without --llm the model is never called
    container = build_container(settings, embedder=embedder, llm=llm)
    for path in sorted(SAMPLE_DIR.iterdir()):
        suffix = path.suffix.lstrip(".").lower()
        if suffix in ("pdf", "docx", "txt", "md"):
            container.pipeline.ingest_file(
                path=path, document_id=path.stem, owner_id=OWNER_ID, filename=path.name,
                file_type=suffix, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
            )
    return container


def _pairs(retrieval) -> list[tuple[str, str]]:
    return [(c.chunk.filename, c.chunk.text) for c in retrieval.chunks]


# ------------------------------------------------------------------ retrieval metrics
def evaluate_retrieval(container: ServiceContainer, dataset: dict[str, Any], k: int) -> dict[str, Any]:
    configs = {
        "semantic": QueryOptions(top_k=k, mode="semantic"),
        "keyword (BM25)": QueryOptions(top_k=k, mode="keyword"),
        "hybrid": QueryOptions(top_k=k, mode="hybrid"),
        "hybrid + rerank": QueryOptions(top_k=k, mode="hybrid", use_reranker=True),
    }
    pipeline, embedder, store = container.pipeline, container.embedder, container.store
    results: dict[str, Any] = {}
    for name, options in configs.items():
        print(f"  retrieval config: {name}", flush=True)
        rows = []
        for q in dataset["questions"]:
            retrieval = pipeline.retrieve(q["question"], OWNER_ID, options)
            pairs = _pairs(retrieval)
            flags = m.chunk_flags(pairs, q["document"], q["evidence"])
            question_vector = embedder.embed_query(q["question"])
            vectors = store.get_embeddings([c.chunk.id for c in retrieval.chunks])
            similarities = [sum(a * b for a, b in zip(question_vector, v)) for v in vectors.values()]
            rows.append({
                "id": q["id"], "category": q["category"], "question": q["question"],
                "precision": m.precision_at_k(flags, k), "recall": m.evidence_recall(pairs, q["document"], q["evidence"]),
                "hit": m.hit_at_k(flags, k), "rr": m.reciprocal_rank(flags),
                "context_relevance": m.mean(similarities), "best_relevance": retrieval.confidence_score,
                "confidence": retrieval.confidence, "latency_ms": retrieval.latency_ms,
                "retrieved": [{"file": f, "relevant": flag} for (f, _), flag in zip(pairs, flags)],
            })
        latencies = [r["latency_ms"] for r in rows]
        results[name] = {
            "precision@k": m.mean(r["precision"] for r in rows), "recall@k": m.mean(r["recall"] for r in rows),
            "hit_rate@k": m.mean(r["hit"] for r in rows), "mrr": m.mean(r["rr"] for r in rows),
            "context_relevance_proxy": m.mean(r["context_relevance"] for r in rows),
            "avg_latency_ms": m.mean(latencies), "p95_latency_ms": m.percentile(latencies, 95),
            "rows": rows,
        }
    return results


def hybrid_by_category(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for category in sorted({r["category"] for r in rows}):
        part = [r for r in rows if r["category"] == category]
        out[category] = {"n": len(part), "hit_rate": m.mean(r["hit"] for r in part) or 0.0, "mrr": m.mean(r["rr"] for r in part) or 0.0}
    return out


# ------------------------------------------------------------------------- calibration
def evaluate_thresholds(container: ServiceContainer, dataset: dict[str, Any], k: int, answerable_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Best retrieval relevance for questions the documents CAN answer vs ones they cannot."""
    answerable = [r["best_relevance"] for r in answerable_rows]
    unanswerable_rows = []
    for u in dataset["unanswerable"]:
        retrieval = container.pipeline.retrieve(u["question"], OWNER_ID, QueryOptions(top_k=k))
        unanswerable_rows.append({"id": u["id"], "category": u["category"], "question": u["question"],
                                  "best_relevance": retrieval.confidence_score, "confidence": retrieval.confidence})
    scores_un = [r["best_relevance"] for r in unanswerable_rows]
    settings = container.settings
    return {
        "answerable": {"n": len(answerable), "min": min(answerable), "median": m.percentile(answerable, 50), "max": max(answerable)},
        "unanswerable": {"n": len(scores_un), "min": min(scores_un), "median": m.percentile(scores_un, 50), "max": max(scores_un)},
        "table": m.threshold_table(answerable, scores_un, THRESHOLDS),
        "configured": {"min_relevance": settings.min_relevance, "confidence_medium": settings.confidence_medium, "confidence_high": settings.confidence_high},
        "confidence_labels_answerable": _label_counts(r["confidence"] for r in answerable_rows),
        "confidence_labels_unanswerable": _label_counts(r["confidence"] for r in unanswerable_rows),
        "unanswerable_rows": unanswerable_rows,
    }


def _label_counts(labels) -> dict[str, int]:
    counts = {"high": 0, "medium": 0, "low": 0, "none": 0}
    for label in labels:
        counts[label] += 1
    return counts


# ------------------------------------------------------------------- follow-up rewrite
def evaluate_followups(container: ServiceContainer, dataset: dict[str, Any], k: int, use_llm: bool) -> dict[str, Any]:
    heuristic = QueryRewriter(_OfflineLLM())
    strategies: dict[str, Any] = {
        "raw follow-up (no rewriting)": lambda q, h: q,
        "heuristic (previous question + follow-up)": heuristic.rewrite,
    }
    if use_llm:
        strategies["LLM rewrite"] = container.pipeline.rewriter.rewrite
    results: dict[str, Any] = {}
    for name, rewrite in strategies.items():
        rows = []
        for f in dataset["followups"]:
            history = [HistoryTurn(role, text) for role, text in f["history"]]
            standalone = rewrite(f["question"], history)
            retrieval = container.pipeline.retrieve(standalone, OWNER_ID, QueryOptions(top_k=k))
            flags = m.chunk_flags(_pairs(retrieval), f["document"], f["evidence"])
            rows.append({"id": f["id"], "question": f["question"], "rewritten": standalone, "hit": m.hit_at_k(flags, k), "rr": m.reciprocal_rank(flags)})
        results[name] = {"hit_rate@k": m.mean(r["hit"] for r in rows), "mrr": m.mean(r["rr"] for r in rows), "rows": rows}
    return results


class _OfflineLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__()
        self.available = False


# ---------------------------------------------------------------------- answer quality
def evaluate_answers(container: ServiceContainer, dataset: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    pipeline = container.pipeline
    options = QueryOptions(top_k=args.top_k, mode="hybrid", use_reranker=False)
    questions = dataset["questions"][: args.limit] if args.limit else dataset["questions"]
    answer_rows, refusal_rows = [], []
    for i, q in enumerate(questions, start=1):
        print(f"  answering {i}/{len(questions)}: {q['id']}", flush=True)
        result = pipeline.answer(q["question"], OWNER_ID, [], options)
        context = [c.snippet for c in result.citations]
        full_context = [r.chunk.text for r in result.retrieval.chunks[: result.context_chunks]]
        row = {
            "id": q["id"], "question": q["question"], "status": result.status, "answer": result.answer,
            "answer_coverage": m.keyword_coverage(result.answer, q["keywords"]),
            "groundedness": m.groundedness(result.answer, full_context) if result.status == "answered" else None,
            "has_citation": any(c.cited for c in result.citations), "sources": [c.filename for c in result.citations if c.cited],
            "cited_expected_doc": any(c.filename == q["document"] and c.cited for c in result.citations),
            "llm_ms": result.llm_ms, "total_ms": result.total_ms, "snippets": len(context),
        }
        if args.judge and result.status == "answered":
            row["judge_faithful"] = _judge(container, "faithful", q["question"], result.answer, "\n\n".join(full_context))
            row["judge_relevant"] = _judge(container, "relevant", q["question"], result.answer, "")
        answer_rows.append(row)

    for u in dataset["unanswerable"]:
        print(f"  unanswerable: {u['id']}", flush=True)
        result = pipeline.answer(u["question"], OWNER_ID, [], options)
        refusal_rows.append({"id": u["id"], "category": u["category"], "question": u["question"], "status": result.status,
                             "refused": result.status == "no_answer", "answer": result.answer})
    answered = [r for r in answer_rows if r["status"] == "answered"]
    summary = {
        "n_answerable": len(answer_rows), "n_unanswerable": len(refusal_rows),
        "answer_rate_on_answerable": len(answered) / len(answer_rows) if answer_rows else None,
        "answer_coverage": m.mean(r["answer_coverage"] for r in answer_rows),
        "groundedness_proxy": m.mean(r["groundedness"] for r in answered),
        "citation_rate": m.mean(1.0 if r["has_citation"] else 0.0 for r in answered),
        "cited_expected_document_rate": m.mean(1.0 if r["cited_expected_doc"] else 0.0 for r in answered),
        "correct_refusal_rate": m.mean(1.0 if r["refused"] else 0.0 for r in refusal_rows),
        "avg_llm_ms": m.mean(r["llm_ms"] for r in answered), "avg_total_ms": m.mean(r["total_ms"] for r in answer_rows),
        "p95_total_ms": m.percentile([r["total_ms"] for r in answer_rows], 95),
        "rows": answer_rows, "refusal_rows": refusal_rows,
    }
    if args.judge:
        summary["judge_faithfulness"] = m.mean(1.0 if r.get("judge_faithful") else 0.0 for r in answered if "judge_faithful" in r)
        summary["judge_answer_relevance"] = m.mean(1.0 if r.get("judge_relevant") else 0.0 for r in answered if "judge_relevant" in r)
    return summary


def _judge(container: ServiceContainer, kind: str, question: str, answer: str, context: str) -> bool:
    if kind == "faithful":
        prompt = (f"Context:\n{context[:3500]}\n\nAnswer:\n{answer}\n\nIs every factual claim in the Answer supported by the Context? "
                  "Reply with exactly one word: YES or NO.")
    else:
        prompt = f"Question: {question}\n\nAnswer: {answer}\n\nDoes the Answer directly address the Question? Reply with exactly one word: YES or NO."
    reply = container.llm.generate([ChatMessage("user", prompt)], temperature=0.0, max_tokens=8)
    return reply.strip().upper().startswith("YES")


# ---------------------------------------------------------------------------- report
def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def write_report(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")


def render_markdown(r: dict[str, Any]) -> str:
    meta, k = r["meta"], r["meta"]["top_k"]
    lines = [
        "# RAGFlow AI - evaluation report", "",
        f"Generated {meta['generated_at']} by `python -m evaluation.run_evaluation`"
        + (" --llm" if meta["llm_run"] else "") + (" --judge" if meta["judge_run"] else "") + ".", "",
        "## Setup", "",
        f"- Corpus: {meta['documents']} synthetic documents, {meta['chunks']} chunks (chunk size {meta['chunk_size']}, overlap {meta['chunk_overlap']}).",
        f"- Questions: {meta['n_answerable']} answerable, {meta['n_unanswerable']} unanswerable, {meta['n_followups']} follow-ups (`evaluation/dataset.json`).",
        f"- Embedding model: `{meta['embedder']}`. Reranker: `{meta['reranker']}`.",
        f"- LLM: {('`' + meta['llm'] + '` through Ollama') if meta['llm_run'] else 'not used in this run'}. top-k = {k}.",
        f"- Machine: {meta['machine']}. Python {meta['python']}.", "",
    ]
    if meta["embedder"].startswith("hash"):
        lines += ["> **Warning:** this run used the offline *hash* embedder, which is only a test stand-in. Do not quote these numbers as quality results.", ""]
    ret = r["retrieval"]
    lines += [
        f"## Retrieval quality (k = {k}, {meta['n_answerable']} answerable questions)", "",
        "A returned chunk is *relevant* if it comes from the right document and contains an evidence phrase (see `evaluation/metrics.py`).", "",
        "| Method | Precision@k | Recall@k | Hit rate@k | MRR | Context relevance (proxy) | Avg latency | p95 latency |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, v in ret.items():
        lines.append(f"| {name} | {num(v['precision@k'])} | {num(v['recall@k'])} | {num(v['hit_rate@k'])} | {num(v['mrr'])} | "
                     f"{num(v['context_relevance_proxy'])} | {num(v['avg_latency_ms'], 1)} ms | {num(v['p95_latency_ms'], 1)} ms |")
    lines += ["", f"Precision@{k} is capped well below 1.0 here because most questions have only one or two truly relevant chunks while {k} chunks are returned. "
              "Recall@k is the share of a question's evidence phrases present in the returned chunks.", ""]
    lines += ["### Hybrid retrieval by question type", "", "| Type | Questions | Hit rate | MRR |", "| --- | --- | --- | --- |"]
    for cat, v in r["hybrid_by_category"].items():
        lines.append(f"| {cat} | {v['n']} | {num(v['hit_rate'])} | {num(v['mrr'])} |")
    misses = [row for row in ret["hybrid"]["rows"] if not row["hit"]]
    lines += ["", f"Hybrid misses ({len(misses)}): " + (", ".join(f"{x['id']} ({x['question']})" for x in misses) if misses else "none") + ".", ""]

    cal = r["calibration"]
    lines += [
        "## Confidence and the \"not found\" threshold", "",
        "The app refuses to call the model when the best retrieved chunk scores below `MIN_RELEVANCE`. "
        "These are the best relevance scores (hybrid, 0-1) measured on this dataset:", "",
        "| | n | min | median | max |", "| --- | --- | --- | --- | --- |",
        f"| Answerable questions | {cal['answerable']['n']} | {num(cal['answerable']['min'])} | {num(cal['answerable']['median'])} | {num(cal['answerable']['max'])} |",
        f"| Unanswerable questions | {cal['unanswerable']['n']} | {num(cal['unanswerable']['min'])} | {num(cal['unanswerable']['median'])} | {num(cal['unanswerable']['max'])} |", "",
        "| Threshold | Answerable questions kept | Unanswerable questions refused | Balanced accuracy |", "| --- | --- | --- | --- |",
    ]
    for row in cal["table"]:
        lines.append(f"| {row['threshold']:.2f} | {pct(row['answerable_accepted'])} | {pct(row['unanswerable_refused'])} | {pct(row['balanced_accuracy'])} |")
    c = cal["configured"]
    lines += ["", f"Configured: `MIN_RELEVANCE={c['min_relevance']}`, `CONFIDENCE_MEDIUM={c['confidence_medium']}`, `CONFIDENCE_HIGH={c['confidence_high']}`.",
              f"Confidence labels on answerable questions: {cal['confidence_labels_answerable']}; on unanswerable questions: {cal['confidence_labels_unanswerable']}.", ""]

    fu = r.get("followups")
    if fu:
        lines += ["## Follow-up questions (query rewriting)", "", f"Hit rate@{k} when searching with each strategy ({meta['n_followups']} follow-ups):", "",
                  "| Strategy | Hit rate | MRR |", "| --- | --- | --- |"]
        for name, v in fu.items():
            lines.append(f"| {name} | {num(v['hit_rate@k'])} | {num(v['mrr'])} |")
        if meta["llm_run"] and not meta["llm_rewrite_run"]:
            lines.append("LLM rewriting was **not evaluated** in this run (`--skip-llm-rewrite`).")
        lines.append("")

    ans = r.get("answers")
    lines += ["## Answer quality", ""]
    if ans:
        lines += [
            f"Run with `{meta['llm']}` on {ans['n_answerable']} answerable and {ans['n_unanswerable']} unanswerable questions."
            + (f" **Only the first {meta['answer_limit']} of {meta['n_answerable']} answerable questions were answered** (`--limit`), because generation is slow on a CPU-only laptop; "
               "with this few questions the percentages are anecdotes, not statistics." if meta.get("answer_limit") else ""), "",
            "| Metric | Result | How it is measured |", "| --- | --- | --- |",
            f"| Answer rate on answerable questions | {pct(ans['answer_rate_on_answerable'])} | status = answered |",
            f"| Answer coverage | {num(ans['answer_coverage'])} | expected keywords found in the answer |",
            f"| Groundedness (proxy) | {num(ans['groundedness_proxy'])} | share of answer words present in the retrieved context |",
            f"| Answers with a citation | {pct(ans['citation_rate'])} | answer contains a valid [n] marker |",
            f"| Cites the expected document | {pct(ans['cited_expected_document_rate'])} | a cited source is the labelled document |",
            f"| Correct refusal on unanswerable questions | {pct(ans['correct_refusal_rate'])} | status = no_answer |",
            f"| LLM latency (avg) | {num(ans['avg_llm_ms'] / 1000 if ans['avg_llm_ms'] else None, 1)} s | generation only |",
            f"| End-to-end latency (avg / p95) | {num(ans['avg_total_ms'] / 1000 if ans['avg_total_ms'] else None, 1)} s / {num(ans['p95_total_ms'] / 1000 if ans['p95_total_ms'] else None, 1)} s | rewrite + retrieval + generation |",
        ]
        if "judge_faithfulness" in ans:
            lines += [f"| Faithfulness (LLM-judged) | {pct(ans['judge_faithfulness'])} | `{meta['llm']}` asked whether every claim is supported by the context |",
                      f"| Answer relevance (LLM-judged) | {pct(ans['judge_answer_relevance'])} | `{meta['llm']}` asked whether the answer addresses the question |"]
        bad = [x for x in ans["rows"] if x["status"] != "answered" or (x["answer_coverage"] or 0) < 1.0]
        lines += ["", "Answers that were refused or missed an expected keyword:", ""]
        lines += [f"- {x['id']} ({x['status']}, coverage {num(x['answer_coverage'])}): {x['question']}" for x in bad] or ["- none"]
        wrong = [x for x in ans["refusal_rows"] if not x["refused"]]
        lines += ["", "Unanswerable questions that were answered anyway:", ""]
        lines += [f"- {x['id']}: {x['question']} -> {x['answer'][:160]}" for x in wrong] or ["- none"]
    else:
        lines += ["Not run in this report (needs a local LLM). Run `python -m evaluation.run_evaluation --llm` with Ollama running.", ""]

    lines += ["", "## What was and was not measured", "", "| Metric | Status |", "| --- | --- |",
              "| Retrieval precision, recall, hit rate, MRR | Measured (labels derived from evidence phrases) |",
              "| Context relevance | Proxy only: embedding cosine similarity between question and chunks |",
              f"| Faithfulness | {'Proxy (word overlap) plus LLM-judged by a small local model' if meta['judge_run'] else ('Proxy only (word overlap with the context); LLM judging not run' if meta['llm_run'] else 'Not run (needs --llm)')} |",
              f"| Answer relevance | {'Keyword coverage plus LLM-judged by a small local model' if meta['judge_run'] else ('Keyword coverage only; LLM judging not run' if meta['llm_run'] else 'Not run (needs --llm)')} |",
              "", "## Limitations", "",
              "- The dataset is small and synthetic; use it to compare settings, not to claim general accuracy.",
              f"- The corpus is tiny ({meta['chunks']} chunks), so returning {k} chunks already covers a large share of it; "
              "hit rates will be lower on a large document collection.",
              "- The confidence and `MIN_RELEVANCE` thresholds were chosen from these same questions, so they are tuned to this data and should be re-checked on your own documents.",
              "- Evidence-phrase labels judge chunks by text; a relevant chunk that words a fact differently is counted as a miss.",
              "- Proxy metrics (context relevance, groundedness) are cheap approximations, not human judgement.",
              "- LLM judging with a small local model is noisy and tends to be lenient; treat it as indicative.",
              "- Latencies depend entirely on the machine; reasoning models are much slower than non-reasoning ones on CPU.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAGFlow AI retrieval and answers.")
    parser.add_argument("--llm", action="store_true", help="also generate answers with the configured Ollama model")
    parser.add_argument("--judge", action="store_true", help="also ask the LLM to judge faithfulness and answer relevance (implies --llm)")
    parser.add_argument("--embedder", choices=["real", "hash"], default="real", help="'hash' is a fast offline stand-in for smoke runs")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--limit", type=int, default=0, help="only answer the first N answerable questions (end-to-end run)")
    parser.add_argument("--skip-llm-rewrite", action="store_true",
                        help="do not evaluate LLM query rewriting (reasoning models cannot finish the tiny rewrite prompt within its token cap)")
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)
    if args.judge:
        args.llm = True
    use_llm_rewrite = args.llm and not args.skip_llm_rewrite

    dataset = json.loads((EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))
    work_dir = Path(tempfile.mkdtemp(prefix="ragflow-eval-"))
    started = time.time()
    try:
        print("Indexing sample documents ...", flush=True)
        container = build_eval_container(args, work_dir)
        print("Retrieval ...", flush=True)
        retrieval = evaluate_retrieval(container, dataset, args.top_k)
        hybrid_rows = retrieval["hybrid"]["rows"]
        report: dict[str, Any] = {
            "meta": {
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "documents": len(list(SAMPLE_DIR.glob("*.*"))), "chunks": container.store.count(),
                "chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap, "top_k": args.top_k,
                "n_answerable": len(dataset["questions"]), "n_unanswerable": len(dataset["unanswerable"]), "n_followups": len(dataset["followups"]),
                "embedder": container.embedder.name, "reranker": getattr(container.pipeline.retriever.reranker, "name", "n/a"),
                "llm": container.llm.name, "llm_run": args.llm, "judge_run": args.judge,
                "llm_rewrite_run": use_llm_rewrite, "answer_limit": args.limit,
                "machine": f"{platform.system()} {platform.release()}, CPU only", "python": platform.python_version(),
            },
            "retrieval": retrieval,
            "hybrid_by_category": hybrid_by_category(hybrid_rows),
            "calibration": evaluate_thresholds(container, dataset, args.top_k, hybrid_rows),
            "followups": evaluate_followups(container, dataset, args.top_k, use_llm_rewrite),
        }
        if args.llm:
            print("Answers (this can take several minutes on CPU) ...", flush=True)
            report["answers"] = evaluate_answers(container, dataset, args)
        report["meta"]["duration_s"] = round(time.time() - started, 1)
        write_report(report, args.output)
        container.shutdown()
        print(f"Done in {report['meta']['duration_s']} s. Report: {args.output / 'report.md'}")
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
