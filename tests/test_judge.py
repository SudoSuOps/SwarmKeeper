"""Tests for SwarmJudge memory evaluation."""

import pytest

from swarmkeeper import SwarmKeeper, evaluate_retrieval, MemoryEvalResult


@pytest.fixture
def populated_keeper(tmp_path):
    keeper = SwarmKeeper(agent_id="judge-test", db_path=str(tmp_path / "test.db"))
    keeper.remember("Project deadline is March 15, 2026", importance=0.9, tags=["deadline"])
    keeper.remember("Budget is $50,000 for Q1", importance=0.8, tags=["budget"])
    keeper.remember("Team size is 5 engineers", importance=0.6, tags=["team"])
    keeper.remember("Tech stack: Python, PostgreSQL, Redis", importance=0.7, tags=["tech"])
    keeper.remember("Sprint reviews happen every Friday", importance=0.5, tags=["process"])
    return keeper


class TestEvaluateRetrieval:
    def test_basic_evaluation(self, populated_keeper):
        result = evaluate_retrieval(
            keeper=populated_keeper,
            query="When is the deadline?",
            expected_content=["deadline", "March 15"],
        )
        assert isinstance(result, MemoryEvalResult)
        assert 0 <= result.health_score <= 100
        assert result.verdict in ("PASS", "FAIL")
        assert "retrieval_precision" in result.scores
        assert "context_fidelity" in result.scores
        assert "conflict_health" in result.scores

    def test_empty_memory_evaluation(self, tmp_path):
        empty_keeper = SwarmKeeper(agent_id="empty", db_path=str(tmp_path / "empty.db"))
        result = evaluate_retrieval(
            keeper=empty_keeper,
            query="anything",
            expected_content=["expected"],
        )
        assert result.health_score < 50
        assert result.verdict == "FAIL"
        assert len(result.issues) > 0

    def test_to_dict(self, populated_keeper):
        result = evaluate_retrieval(
            keeper=populated_keeper,
            query="What's the budget?",
            expected_content=["$50,000"],
        )
        d = result.to_dict()
        assert "scores" in d
        assert "health_score" in d
        assert "verdict" in d
        assert "issues" in d
        assert "fixes" in d
