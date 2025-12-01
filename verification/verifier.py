"""Verification agent that cross-checks analysis and summary outputs."""

from __future__ import annotations

import asyncio
import logging
from statistics import variance
from typing import Dict, List, Sequence, Tuple

from config import (
    VERIFICATION_ALIGNMENT_THRESHOLD,
    VERIFICATION_COVERAGE_THRESHOLD,
)
from models import AnalysisOutput, SummaryOutput, TaskContext, VerificationResult
from verification.base import BaseVerifier, VerifierResult, retry_with_backoff


class CoverageAlignmentVerifier(BaseVerifier):
    """Checks coverage of key points and alignment with analysis stance."""

    verifier_id = "coverage_alignment"

    async def verify(
        self, output: Tuple[AnalysisOutput, SummaryOutput], context: TaskContext
    ) -> VerifierResult:
        analysis, summary = output
        coverage = self._measure_coverage(analysis.key_points, summary)
        alignment = self._measure_alignment(analysis.stance, summary.summary)
        missing = self._find_missing_points(analysis.key_points, summary)
        risk_gap = analysis.risks and not self._mentions_risk(summary)

        issues: List[str] = []
        if missing:
            issues.append(f"Missing key points: {', '.join(missing)}")
        if coverage < VERIFICATION_COVERAGE_THRESHOLD:
            issues.append("Coverage below threshold")
        if alignment < VERIFICATION_ALIGNMENT_THRESHOLD:
            issues.append("Summary tone misaligned with analysis stance")
        if risk_gap:
            issues.append("Risks from analysis are not reflected in summary")

        score = max(0.0, min(1.0, (coverage + alignment) / 2))
        passed = not issues and score >= VERIFICATION_COVERAGE_THRESHOLD
        reasoning_parts = [
            f"coverage={coverage:.2f}",
            f"alignment={alignment:.2f}",
            f"risks_included={not risk_gap}",
        ]
        if issues:
            reasoning_parts.append("; ".join(issues))

        return VerifierResult(
            score=score,
            passed=passed,
            reasoning=" | ".join(reasoning_parts),
            verifier_id=self.verifier_id,
        )

    def _measure_coverage(self, key_points: List[str], summary: SummaryOutput) -> float:
        if not key_points:
            return 1.0
        hits = 0
        summary_text = summary.summary.lower()
        highlight_texts = [h.lower() for h in summary.highlights]

        for point in key_points:
            snippet = point.lower().split(".")[0]
            if snippet and (snippet in summary_text or any(snippet in h for h in highlight_texts)):
                hits += 1
        return hits / len(key_points)

    def _find_missing_points(self, key_points: List[str], summary: SummaryOutput) -> List[str]:
        summary_text = summary.summary.lower()
        highlight_texts = [h.lower() for h in summary.highlights]
        missing: List[str] = []
        for point in key_points:
            snippet = point.lower().split(".")[0]
            if snippet and not (snippet in summary_text or any(snippet in h for h in highlight_texts)):
                missing.append(snippet[:60])
        return missing

    def _measure_alignment(self, stance: str, summary_text: str) -> float:
        """Score how closely the summary tone matches the analysis stance."""
        text = summary_text.lower()
        optimistic_signals = sum(text.count(word) for word in ("benefit", "advantage", "promising"))
        cautious_signals = sum(text.count(word) for word in ("risk", "concern", "guardrail", "caution"))

        if stance == "optimistic":
            return 1.0 if optimistic_signals >= cautious_signals else 0.6
        if stance == "cautious":
            return 1.0 if cautious_signals >= optimistic_signals else 0.55
        return 0.9 if abs(optimistic_signals - cautious_signals) <= 1 else 0.65

    def _mentions_risk(self, summary: SummaryOutput) -> bool:
        text = summary.summary.lower()
        return "risk" in text or any("risk" in highlight.lower() for highlight in summary.highlights)


class VerificationAgent:
    """
    Cross-verifies the analysis and summary layers for consistency and coverage.

    The design mirrors the described pattern: async verifiers share a common
    interface, the orchestrator runs them concurrently, combines weighted
    scores, and handles disagreements and failures gracefully.
    """

    agent_id = "VerificationAgent"

    def __init__(
        self,
        verifiers: Sequence[BaseVerifier] | None = None,
        weights: Dict[str, float] | None = None,
        disagreement_threshold: float = 0.3,
    ) -> None:
        self.verifiers = list(verifiers) if verifiers else [CoverageAlignmentVerifier()]
        self.weights = weights or {verifier.verifier_id: 1.0 for verifier in self.verifiers}
        self.disagreement_threshold = disagreement_threshold
        self.logger = logging.getLogger(self.agent_id)

    def process(self, outputs: Sequence[object], context: TaskContext | None = None) -> VerificationResult:
        """Convenience entry point to satisfy the Agent interface."""
        if len(outputs) != 2:
            raise ValueError("Verification requires analysis and summary outputs")
        analysis, summary = outputs
        if not isinstance(analysis, AnalysisOutput) or not isinstance(summary, SummaryOutput):
            raise TypeError("Verification inputs must be AnalysisOutput and SummaryOutput")
        return self.verify(analysis, summary, context)

    def verify(
        self, analysis: AnalysisOutput, summary: SummaryOutput, context: TaskContext | None = None
    ) -> VerificationResult:
        ctx = context or TaskContext(query=getattr(analysis, "query", ""), agent_trace=[])
        return asyncio.run(self.verify_async(analysis, summary, ctx))

    async def verify_async(
        self, analysis: AnalysisOutput, summary: SummaryOutput, context: TaskContext
    ) -> VerificationResult:
        payload = (analysis, summary)
        issues: List[str] = []
        results: List[VerifierResult] = []

        tasks = [
            self._run_with_retries(verifier, payload, context)
            for verifier in self.verifiers
        ]
        gathered = await asyncio.gather(*tasks, return_exceptions=True)

        for result in gathered:
            if isinstance(result, Exception):
                issues.append(f"Verifier failed: {result}")
                continue
            results.append(result)

        if not results:
            return VerificationResult(
                agent_id=self.agent_id,
                confidence=0.1,
                passed=False,
                score=0.0,
                issues=issues or ["All verifiers failed"],
                disagreement=True,
                verifier_results=[],
                status="flagged",
            )

        weighted_score = self._weighted_average(results)
        disagreement = self._has_disagreement(results)
        majority_pass = sum(1 for r in results if r.passed) >= (len(results) / 2)

        if disagreement:
            issues.append("Verifier disagreement above threshold")
        for result in results:
            if not result.passed:
                issues.append(f"{result.verifier_id} flagged: {result.reasoning}")

        passed = majority_pass and not disagreement and weighted_score >= VERIFICATION_COVERAGE_THRESHOLD
        confidence = max(0.1, 1.0 - (self._variance(results) or 0))
        status = "verified" if passed else "flagged"

        self.logger.debug(
            "Verification weighted_score=%.2f disagreement=%s passed=%s",
            weighted_score,
            disagreement,
            passed,
        )
        return VerificationResult(
            agent_id=self.agent_id,
            confidence=confidence,
            passed=passed,
            score=weighted_score,
            issues=issues,
            disagreement=disagreement,
            verifier_results=[r.model_dump() for r in results],
            status=status,
        )

    async def _run_with_retries(
        self,
        verifier: BaseVerifier,
        payload: Tuple[AnalysisOutput, SummaryOutput],
        context: TaskContext,
    ) -> VerifierResult:
        async def call() -> VerifierResult:
            return await verifier.verify(payload, context)

        return await retry_with_backoff(call)

    def _weighted_average(self, results: List[VerifierResult]) -> float:
        numerator = 0.0
        denominator = 0.0
        for result in results:
            weight = self.weights.get(result.verifier_id, 1.0)
            numerator += result.score * weight
            denominator += weight
        return numerator / denominator if denominator else 0.0

    def _variance(self, results: List[VerifierResult]) -> float:
        if len(results) <= 1:
            return 0.0
        scores = [r.score for r in results]
        return variance(scores)

    def _has_disagreement(self, results: List[VerifierResult]) -> bool:
        return self._variance(results) > self.disagreement_threshold
