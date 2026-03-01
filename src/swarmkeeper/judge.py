"""
SwarmJudge Memory Evaluation
=============================

Evaluates agent memory quality across 5 dimensions:

  1. Retrieval Precision — Did recall return relevant memories?
  2. Context Fidelity    — Does the built context match the query?
  3. Conflict Health     — Are contradictions detected and resolved?
  4. Decay Calibration   — Are stale memories properly downranked?
  5. Coverage            — Does the memory pool cover the agent's domain?

Produces a Memory Health Score (0-100) compatible with SwarmJudge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .embeddings import cosine_similarity
from .memory import SwarmKeeper
from .tokenizer import count_tokens
from .types import MemoryTier, RetrievalResult


@dataclass
class MemoryEvalResult:
    """Result of a SwarmJudge memory evaluation."""

    scores: dict[str, float] = field(default_factory=dict)
    health_score: float = 0.0
    verdict: str = "FAIL"
    issues: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "scores": self.scores,
            "health_score": self.health_score,
            "verdict": self.verdict,
            "issues": self.issues,
            "fixes": self.fixes,
        }


def evaluate_retrieval(
    keeper: SwarmKeeper,
    query: str,
    expected_content: list[str],
    top_k: int = 10,
) -> MemoryEvalResult:
    """
    Evaluate memory retrieval quality for a specific query.

    Args:
        keeper: The SwarmKeeper instance to evaluate
        query: The query to test retrieval against
        expected_content: List of content strings that SHOULD be retrieved
        top_k: Number of results to consider
    """
    results = keeper.recall(query, top_k=top_k)
    issues = []
    fixes = []

    # 1. Retrieval Precision (weight: 30%)
    retrieved_content = [r.memory.content for r in results]
    hits = sum(1 for exp in expected_content if any(exp in rc for rc in retrieved_content))
    precision = hits / len(expected_content) if expected_content else 1.0
    precision_score = precision * 5.0

    if precision < 0.8:
        issues.append(f"Low retrieval precision: {precision:.0%} of expected memories retrieved")
        fixes.append("Improve embedding quality or adjust relevance/importance weights")

    # 2. Context Fidelity (weight: 25%)
    context = keeper.build_context(query, token_budget=2000)
    context_tokens = count_tokens(context)

    # Check if context actually relates to query
    if context and results:
        avg_relevance = sum(r.relevance_score for r in results[:5]) / min(5, len(results))
        fidelity_score = min(5.0, avg_relevance * 6.0)  # Scale 0-1 to 0-5
    else:
        fidelity_score = 0.0
        issues.append("Empty context generated")
        fixes.append("Ensure memories are stored with embeddings")

    # 3. Conflict Health (weight: 20%)
    stats = keeper.stats()
    if stats.conflicts_detected > 0:
        resolution_rate = stats.conflicts_resolved / stats.conflicts_detected
        conflict_score = resolution_rate * 5.0
        if resolution_rate < 0.5:
            issues.append(
                f"{stats.conflicts_detected - stats.conflicts_resolved} unresolved conflicts"
            )
            fixes.append("Run detect_conflicts() and resolve contradictions")
    else:
        conflict_score = 5.0  # No conflicts is good

    # 4. Decay Calibration (weight: 15%)
    if results:
        # Check that more important/recent memories rank higher
        importances = [r.importance_score for r in results]
        monotonic_violations = sum(
            1 for i in range(len(importances) - 1) if importances[i] < importances[i + 1]
        )
        decay_score = max(0.0, 5.0 - monotonic_violations * 0.5)
    else:
        decay_score = 3.0  # Neutral if no results

    # 5. Coverage (weight: 10%)
    total = stats.total_memories
    if total >= 10:
        coverage_score = min(5.0, len(stats.by_tier) * 1.5 + min(2.0, total / 50))
    elif total > 0:
        coverage_score = 2.5
    else:
        coverage_score = 0.0
        issues.append("Empty memory pool")
        fixes.append("Populate memories before evaluation")

    # Compute weighted health score
    scores = {
        "retrieval_precision": round(precision_score, 2),
        "context_fidelity": round(fidelity_score, 2),
        "conflict_health": round(conflict_score, 2),
        "decay_calibration": round(decay_score, 2),
        "coverage": round(coverage_score, 2),
    }

    # Weighted: precision 30%, fidelity 25%, conflict 20%, decay 15%, coverage 10%
    # Each score is 0-5. Max weighted sum = 5*100 = 500. Divide by 5 for 0-100 scale.
    health = (
        precision_score * 30
        + fidelity_score * 25
        + conflict_score * 20
        + decay_score * 15
        + coverage_score * 10
    ) / 5.0

    health = min(100.0, max(0.0, health))

    verdict = "PASS" if health >= 75 and precision_score >= 3.0 else "FAIL"

    return MemoryEvalResult(
        scores=scores,
        health_score=round(health, 1),
        verdict=verdict,
        issues=issues,
        fixes=fixes,
    )
