"""Tests for the evaluation toolkit: metric maths and the integrity of the evaluation dataset."""

from __future__ import annotations

import json
import math

import pytest

from app.rag.loaders import load_document
from evaluation import metrics
from tests.conftest import SAMPLE_DIR, PROJECT_ROOT

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"


# ----------------------------------------------------------------------- metric maths
def test_normalize_ignores_case_and_layout():
    assert metrics.normalize("  24 DAYS\n of   paid\tleave ") == "24 days of paid leave"


def test_chunk_flags_require_the_right_document_and_a_phrase():
    chunks = [("a.md", "Employees get 24 days of leave."), ("b.md", "24 days of leave"), ("a.md", "Unrelated text")]
    assert metrics.chunk_flags(chunks, "a.md", ["24 days of leave"]) == [True, False, False]
    assert metrics.chunk_flags(chunks, "a.md", ["nope"]) == [False, False, False]


def test_evidence_recall_counts_phrases_found_in_the_right_document():
    chunks = [("a.md", "alpha beta"), ("a.md", "gamma"), ("b.md", "delta")]
    assert metrics.evidence_recall(chunks, "a.md", ["alpha", "gamma"]) == 1.0
    assert metrics.evidence_recall(chunks, "a.md", ["alpha", "delta"]) == 0.5  # delta is in the wrong document
    assert metrics.evidence_recall(chunks, "a.md", []) == 0.0


def test_precision_hit_rate_and_mrr():
    flags = [False, True, False, True, False]
    assert metrics.precision_at_k(flags, 5) == pytest.approx(0.4)
    assert metrics.precision_at_k(flags, 2) == pytest.approx(0.5)
    assert metrics.precision_at_k(flags, 0) == 0.0
    assert metrics.hit_at_k(flags, 1) == 0.0 and metrics.hit_at_k(flags, 2) == 1.0
    assert metrics.reciprocal_rank(flags) == pytest.approx(0.5)
    assert metrics.reciprocal_rank([False, False]) == 0.0
    assert metrics.reciprocal_rank([]) == 0.0


def test_groundedness_is_the_share_of_answer_words_found_in_the_context():
    context = ["Full-time employees receive 24 days of paid annual leave."]
    assert metrics.groundedness("Employees receive 24 days of annual leave [1]", context) == 1.0
    partial = metrics.groundedness("Employees receive 24 days plus a free pony", context)
    assert partial is not None and 0.0 < partial < 1.0
    assert metrics.groundedness("[1]", context) is None  # no content words to judge


def test_keyword_coverage():
    assert metrics.keyword_coverage("You get 24 days", ["24", "days"]) == 1.0
    assert metrics.keyword_coverage("You get 24 days", ["24", "weeks"]) == 0.5
    assert metrics.keyword_coverage("anything", []) is None


def test_mean_skips_missing_values():
    assert metrics.mean([1.0, None, 3.0]) == 2.0
    assert metrics.mean([None, None]) is None
    assert metrics.mean([]) is None


def test_percentile():
    values = list(range(1, 101))
    assert metrics.percentile(values, 50) in (50, 51)
    assert metrics.percentile(values, 95) in (95, 96)
    assert metrics.percentile([7], 95) == 7
    assert metrics.percentile([], 95) is None


def test_threshold_table_trades_off_coverage_against_refusals():
    rows = metrics.threshold_table([0.9, 0.7, 0.5], [0.6, 0.2], [0.0, 0.55, 1.0])
    by_threshold = {r["threshold"]: r for r in rows}
    assert by_threshold[0.0]["answerable_accepted"] == 1.0 and by_threshold[0.0]["unanswerable_refused"] == 0.0
    assert by_threshold[0.55]["answerable_accepted"] == pytest.approx(2 / 3)
    assert by_threshold[0.55]["unanswerable_refused"] == 0.5
    assert by_threshold[1.0]["answerable_accepted"] == 0.0 and by_threshold[1.0]["unanswerable_refused"] == 1.0
    assert math.isclose(by_threshold[0.55]["balanced_accuracy"], (2 / 3 + 0.5) / 2)


def test_threshold_table_handles_empty_inputs():
    rows = metrics.threshold_table([], [], [0.5])
    assert rows[0]["answerable_accepted"] == 0.0 and rows[0]["unanswerable_refused"] == 0.0


# ----------------------------------------------------------------- dataset integrity
@pytest.fixture(scope="module")
def dataset() -> dict:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def document_texts() -> dict[str, str]:
    """The cleaned, normalised text of every sample document, exactly as the indexer sees it."""
    texts = {}
    for path in sorted(SAMPLE_DIR.iterdir()):
        parsed = load_document(path, path.suffix.lstrip("."))
        texts[path.name] = metrics.normalize(" ".join(s.text for s in parsed.segments))
    return texts


def test_dataset_has_the_expected_sections(dataset):
    assert len(dataset["questions"]) >= 30 and len(dataset["unanswerable"]) >= 5 and len(dataset["followups"]) >= 3


def test_question_ids_are_unique(dataset):
    ids = [item["id"] for key in ("questions", "unanswerable", "followups") for item in dataset[key]]
    assert len(ids) == len(set(ids))


def test_every_answerable_question_points_at_real_evidence(dataset, document_texts):
    """If a phrase is not in its document, the metric would silently score a correct retrieval as a miss."""
    problems = []
    for item in dataset["questions"] + dataset["followups"]:
        if item["document"] not in document_texts:
            problems.append(f"{item['id']}: unknown document {item['document']}")
            continue
        assert item["evidence"], f"{item['id']} has no evidence phrases"
        for phrase in item["evidence"]:
            if metrics.normalize(phrase) not in document_texts[item["document"]]:
                problems.append(f"{item['id']}: phrase not found in {item['document']}: {phrase!r}")
    assert not problems, "\n".join(problems)


def test_every_answerable_question_has_expected_keywords(dataset):
    for item in dataset["questions"]:
        assert item["keywords"], f"{item['id']} has no keywords"
        assert item["question"].strip().endswith("?")


def test_unanswerable_questions_are_not_answered_by_any_document(dataset, document_texts):
    """A crude guard: none of the unanswerable questions may quote a long phrase that a document contains."""
    for item in dataset["unanswerable"]:
        question = metrics.normalize(item["question"]).rstrip("?")
        assert all(question not in text for text in document_texts.values())
        assert item["category"] in {"in_domain", "out_of_domain"}


def test_followups_carry_a_conversation_history(dataset):
    for item in dataset["followups"]:
        assert item["history"] and all(role in {"user", "assistant"} for role, _ in item["history"])
        assert item["history"][0][0] == "user"
