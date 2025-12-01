import asyncio

import pytest

from agents import AnalysisAgent, ResearchAgent, SummaryAgent
from models import AnalysisOutput, SummaryOutput
from orchestrator.orchestrator import Orchestrator
from verification import VerificationAgent
from verification.base import BaseVerifier, VerifierResult


@pytest.fixture
def orchestrator() -> Orchestrator:
    return Orchestrator()


def test_end_to_end_flow(orchestrator: Orchestrator) -> None:
    result = orchestrator.run("Benefits of geometric multi-agent systems")

    assert "final_summary" in result and result["final_summary"]
    assert "verification_passed" in result
    assert result["agent_trace"]
    assert len(result["agent_trace"]) == 4


def test_end_to_end_flow_async(orchestrator: Orchestrator) -> None:
    result = asyncio.run(orchestrator.run_async("Benefits of geometric multi-agent systems"))

    assert "final_summary" in result and result["final_summary"]
    assert "verification_passed" in result
    assert result["agent_trace"]
    assert len(result["agent_trace"]) == 4


def test_research_agent_produces_findings() -> None:
    agent = ResearchAgent()
    output = agent.process("Coordination strategies in robotics")
    assert len(output.findings) >= 1
    assert output.agent_id == "ResearchAgent"
    assert output.sources
    assert "(Prompted:" in output.findings[0]


def test_verification_detects_missing_points() -> None:
    analysis = AnalysisOutput(
        agent_id="AnalysisAgent",
        confidence=0.9,
        key_points=["Coordination improves coverage", "Risk of overfitting behaviors"],
        risks=["Over coordination may cause rigidity"],
        stance="balanced",
    )
    summary = SummaryOutput(
        agent_id="SummaryAgent",
        confidence=0.7,
        summary="Coordination improves coverage but needs oversight.",
        highlights=["Coordination improves coverage"],
    )
    verification = VerificationAgent().verify(analysis, summary)
    assert not verification.passed
    assert verification.score < 1.0
    assert any("missing" in issue.lower() for issue in verification.issues)


def test_orchestrator_rejects_empty_query(orchestrator: Orchestrator) -> None:
    with pytest.raises(ValueError):
        orchestrator.run("   ")


def test_analysis_summary_require_valid_json() -> None:
    analysis_agent = AnalysisAgent()
    summary_agent = SummaryAgent()

    with pytest.raises(ValueError):
        analysis_agent.process("not-json")

    valid_analysis = analysis_agent.process(
        ResearchAgent().process("Signal integrity in drones").model_dump_json()
    )
    with pytest.raises(ValueError):
        summary_agent.process("not-json")
    summary = summary_agent.process(valid_analysis.model_dump_json())
    assert summary.summary


class _HighScoreVerifier(BaseVerifier):
    verifier_id = "high"

    async def verify(self, output, context) -> VerifierResult:  # type: ignore[override]
        return VerifierResult(score=1.0, passed=True, reasoning="high", verifier_id=self.verifier_id)


class _LowScoreVerifier(BaseVerifier):
    verifier_id = "low"

    async def verify(self, output, context) -> VerifierResult:  # type: ignore[override]
        return VerifierResult(score=0.1, passed=False, reasoning="low", verifier_id=self.verifier_id)


def test_verification_disagreement_flags() -> None:
    analysis = AnalysisOutput(
        agent_id="AnalysisAgent",
        confidence=0.9,
        key_points=["Point A", "Point B"],
        risks=[],
        stance="balanced",
    )
    summary = SummaryOutput(
        agent_id="SummaryAgent",
        confidence=0.7,
        summary="Point A included.",
        highlights=["Point A included."],
    )
    verifier = VerificationAgent(verifiers=[_HighScoreVerifier(), _LowScoreVerifier()], disagreement_threshold=0.05)
    result = verifier.verify(analysis, summary)
    assert result.disagreement is True
    assert result.passed is False
    assert any("disagreement" in issue.lower() for issue in result.issues)
