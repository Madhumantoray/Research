"""Tests for the ranking pipeline: SemanticRanker, DiversityRanker and HybridRanker.

Embeddings are passed in as fixed numpy arrays, so the tests are deterministic
and do not download or load the sentence-transformers model.
"""

import numpy as np
import pytest

from app.services import ranking_service
from app.services.ranking_service import (
    DiversityRanker,
    HybridRanker,
    SemanticRanker,
    _assign_confidence,
    _build_reason,
)

# Query points along the x axis.
QUERY = np.array([1.0, 0.0])

# A is the best match, B is a near-duplicate of A, C is orthogonal to the query.
PAPER_VECTORS = np.array(
    [
        [1.0, 0.0],    # A: cosine 1.00 with the query
        [0.99, 0.14],  # B: cosine ~0.99 with the query, ~0.99 with A
        [0.0, 1.0],    # C: cosine 0.00 with the query
    ]
)


def make_papers():
    return [
        {"title": "A", "snippet": "paper a"},
        {"title": "B", "snippet": "paper b"},
        {"title": "C", "snippet": "paper c"},
    ]


def titles(papers):
    return [p["title"] for p in papers]


@pytest.fixture
def fixed_embeddings(monkeypatch):
    """Serve the fixed vectors from the embedding service singleton."""

    def use():
        monkeypatch.setattr(
            ranking_service.embedding_service, "encode_query", lambda query: QUERY
        )
        monkeypatch.setattr(
            ranking_service.embedding_service, "encode", lambda texts: PAPER_VECTORS
        )

    return use


# --------------------------------------------------------------------------- #
# DiversityRanker
# --------------------------------------------------------------------------- #


def test_diversity_ranker_returns_empty_for_no_papers():
    assert DiversityRanker().rank("q", [], query_embedding=QUERY, paper_embeddings=PAPER_VECTORS) == []


def test_lambda_one_reproduces_pure_relevance_order():
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=1.0,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(ranked) == ["A", "B", "C"]


def test_lambda_half_pushes_the_near_duplicate_down():
    """B is almost the same document as A, so the diversity term should demote it."""
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=0.5,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(ranked) == ["A", "C", "B"]


@pytest.mark.parametrize("lambda_param", [0.0, 0.5, 1.0])
def test_first_result_is_always_the_most_relevant_paper(lambda_param):
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=lambda_param,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(ranked)[0] == "A"
    assert ranked[0]["_diversity_penalty"] == 0.0


def test_every_paper_is_ranked_exactly_once():
    ranked = DiversityRanker().rank(
        "query", make_papers(), query_embedding=QUERY, paper_embeddings=PAPER_VECTORS
    )
    assert titles(ranked) == ["A", "C", "B"]
    assert [p["mmr_rank"] for p in ranked] == [1, 2, 3]


def test_similarity_scores_are_shifted_cosine_similarities():
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=1.0,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    scores = {p["title"]: p["similarity_score"] for p in ranked}
    assert scores["A"] == pytest.approx(1.0, abs=1e-4)
    assert scores["B"] == pytest.approx(0.995, abs=1e-3)
    assert scores["C"] == pytest.approx(0.5, abs=1e-4)
    assert all(0.0 <= s <= 1.0 for s in scores.values())


def test_diversity_penalty_records_similarity_to_the_best_selected_paper():
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=1.0,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    penalties = {p["title"]: p["_diversity_penalty"] for p in ranked}
    assert penalties["A"] == 0.0
    assert penalties["B"] == pytest.approx(0.99, abs=1e-2)   # B is a near-duplicate of A
    assert penalties["C"] == pytest.approx(0.14, abs=1e-2)   # C only overlaps with B


def test_input_papers_are_not_mutated():
    papers = make_papers()
    DiversityRanker().rank(
        "query", papers, query_embedding=QUERY, paper_embeddings=PAPER_VECTORS
    )
    assert papers == make_papers()
    assert all("mmr_rank" not in p for p in papers)


def test_papers_are_returned_unchanged_when_embeddings_are_unavailable(monkeypatch):
    monkeypatch.setattr(ranking_service.embedding_service, "encode_query", lambda q: None)
    monkeypatch.setattr(ranking_service.embedding_service, "encode", lambda texts: None)

    papers = make_papers()
    ranked = DiversityRanker().rank("query", papers)
    assert ranked == papers
    assert all("mmr_rank" not in p for p in ranked)


def test_embeddings_are_used_when_not_supplied(fixed_embeddings):
    fixed_embeddings()
    ranker = DiversityRanker()
    with_service = ranker.rank("query", make_papers(), lambda_param=0.5)
    with_explicit = ranker.rank(
        "query", make_papers(), lambda_param=0.5,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(with_service) == titles(with_explicit) == ["A", "C", "B"]


# --------------------------------------------------------------------------- #
# SemanticRanker
# --------------------------------------------------------------------------- #


def test_semantic_ranker_sorts_by_similarity():
    ranked = SemanticRanker().rank(
        "query", make_papers(), query_embedding=QUERY, paper_embeddings=PAPER_VECTORS
    )
    assert titles(ranked) == ["A", "B", "C"]
    assert ranked[0]["similarity_score"] == pytest.approx(1.0, abs=1e-4)
    assert [p["embedding_index"] for p in ranked] == [0, 1, 2]


def test_semantic_ranker_keeps_embedding_index_with_its_paper():
    """embedding_index points at the row of the input matrix, not the rank position."""
    papers = [make_papers()[2], make_papers()[0], make_papers()[1]]  # C, A, B
    embeddings = PAPER_VECTORS[[2, 0, 1]]
    ranked = SemanticRanker().rank(
        "query", papers, query_embedding=QUERY, paper_embeddings=embeddings
    )
    assert [(p["title"], p["embedding_index"]) for p in ranked] == [
        ("A", 1),
        ("B", 2),
        ("C", 0),
    ]


def test_semantic_ranker_returns_empty_for_no_papers():
    assert SemanticRanker().rank("query", []) == []


def test_semantic_ranker_scores_zero_when_embeddings_are_unavailable(monkeypatch):
    monkeypatch.setattr(ranking_service.embedding_service, "encode_query", lambda q: None)
    monkeypatch.setattr(ranking_service.embedding_service, "encode", lambda texts: None)

    ranked = SemanticRanker().rank("query", make_papers())
    assert titles(ranked) == ["A", "B", "C"]
    assert all(p["similarity_score"] == 0.0 for p in ranked)


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "score,expected",
    [
        (1.0, "⭐ High relevance"),
        (0.75, "⭐ High relevance"),
        (0.74, "⚠️ Medium relevance"),
        (0.50, "⚠️ Medium relevance"),
        (0.49, "🔵 Low relevance"),
        (0.0, "🔵 Low relevance"),
    ],
)
def test_assign_confidence_bands(score, expected):
    assert _assign_confidence(score) == expected


def test_build_reason_mentions_similarity_and_diversity():
    reason = _build_reason(0.9, 0.1, "en")
    assert reason.startswith("Matched because:")
    assert "high semantic similarity" in reason
    assert "unique source" in reason
    assert "non-English" not in reason


def test_build_reason_flags_a_non_english_source():
    reason = _build_reason(0.3, 0.7, "Spanish")
    assert "some topical overlap" in reason
    assert "non-English (Spanish) source" in reason


# --------------------------------------------------------------------------- #
# HybridRanker
# --------------------------------------------------------------------------- #


def test_hybrid_ranker_attaches_transparency_fields(fixed_embeddings, monkeypatch):
    fixed_embeddings()
    monkeypatch.setattr(ranking_service.settings, "DEBUG_RANKING", True)

    ranked = HybridRanker().rank("query", make_papers(), lambda_param=0.5)

    assert titles(ranked) == ["A", "C", "B"]
    for paper in ranked:
        assert paper["confidence"] == _assign_confidence(paper["semantic_score"])
        assert paper["reason"].startswith("Matched because:")
        expected_final = round(
            0.5 * paper["semantic_score"] - (1 - 0.5) * paper["diversity_score"], 4
        )
        assert paper["final_score"] == expected_final


def test_hybrid_ranker_hides_transparency_fields_when_debug_is_off(fixed_embeddings, monkeypatch):
    fixed_embeddings()
    monkeypatch.setattr(ranking_service.settings, "DEBUG_RANKING", False)

    ranked = HybridRanker().rank("query", make_papers())

    for paper in ranked:
        assert "confidence" not in paper
        assert "reason" not in paper
        assert "final_score" not in paper
        assert paper["mmr_rank"] >= 1


def test_hybrid_ranker_respects_lambda_param(fixed_embeddings):
    fixed_embeddings()
    ranker = HybridRanker()
    relevance_only = ranker.rank("query", make_papers(), lambda_param=1.0)
    balanced = ranker.rank("query", make_papers(), lambda_param=0.5)

    assert titles(relevance_only) == ["A", "B", "C"]
    assert titles(balanced) == ["A", "C", "B"]


def test_hybrid_ranker_does_not_mutate_input_papers(fixed_embeddings):
    fixed_embeddings()
    papers = make_papers()
    HybridRanker().rank("query", papers)
    assert papers == make_papers()


def test_hybrid_ranker_returns_empty_for_no_papers():
    assert HybridRanker().rank("query", []) == []
