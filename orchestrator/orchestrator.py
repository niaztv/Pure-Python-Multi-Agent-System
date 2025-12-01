"""Simple orchestrator coordinating the multi-agent workflow."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Tuple

from agents import AnalysisAgent, ResearchAgent, SummaryAgent
from config import DEFAULT_CONFIDENCE
from models import (
    AgentMessage,
    AnalysisOutput,
    ResearchOutput,
    SummaryOutput,
    TaskContext,
    VerificationResult,
)
from pydantic import BaseModel, ConfigDict
from verification import VerificationAgent


class Orchestrator:
    """Runs the research → analysis → summary → verification pipeline."""

    def __init__(
        self,
        research_agent: ResearchAgent | None = None,
        analysis_agent: AnalysisAgent | None = None,
        summary_agent: SummaryAgent | None = None,
        verification_agent: VerificationAgent | None = None,
    ) -> None:
        self.research_agent = research_agent or ResearchAgent()
        self.analysis_agent = analysis_agent or AnalysisAgent()
        self.summary_agent = summary_agent or SummaryAgent()
        self.verification_agent = verification_agent or VerificationAgent()
        self.logger = logging.getLogger("Orchestrator")
        self.plan: Tuple[PlanStep, ...] = (
            PlanStep(name="research", deps=(), runner=self._run_research),
            PlanStep(name="analysis", deps=("research",), runner=self._run_analysis),
            PlanStep(name="summary", deps=("analysis",), runner=self._run_summary),
            PlanStep(name="verification", deps=("analysis", "summary"), runner=self._run_verification),
        )

    def run(self, query: str) -> Dict[str, Any]:
        """Execute the orchestrated pipeline synchronously for a user query."""
        return asyncio.run(self.run_async(query))

    async def run_async(self, query: str) -> Dict[str, Any]:
        """Execute the orchestrated pipeline asynchronously for a user query."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("User query cannot be empty")

        self.logger.info("Starting orchestration for query: %s", cleaned)
        outputs: Dict[str, AgentMessage] = {}
        for step in self.plan:
            self._ensure_dependencies(outputs, step)
            if step.name == "verification":
                outputs[step.name] = await self._run_verification_async(outputs, cleaned)
            else:
                # Keep agent interfaces sync but avoid blocking event loop by offloading to threads.
                outputs[step.name] = await asyncio.to_thread(step.runner, outputs, cleaned)

        research_output = outputs["research"]
        analysis_output = outputs["analysis"]
        summary_output = outputs["summary"]
        verification_result = outputs["verification"]

        final = self._assemble_response(
            cleaned,
            summary_output,
            verification_result,
            [research_output, analysis_output, summary_output, verification_result],
        )
        self.logger.info("Orchestration complete")
        return final

    def _run_research(self, _: Dict[str, AgentMessage], query: str) -> ResearchOutput:
        try:
            return self.research_agent.process(query)
        except Exception as exc:  # pragma: no cover - defensive guard
            self.logger.exception("Research agent failed")
            raise RuntimeError(f"Research agent failed: {exc}") from exc

    def _run_analysis(self, outputs: Dict[str, AgentMessage], _: str) -> AnalysisOutput:
        research = self._expect_output(outputs, "research", ResearchOutput)
        try:
            return self.analysis_agent.process(research.model_dump_json())
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Analysis agent failed")
            raise RuntimeError(f"Analysis agent failed: {exc}") from exc

    def _run_summary(self, outputs: Dict[str, AgentMessage], _: str) -> SummaryOutput:
        analysis = self._expect_output(outputs, "analysis", AnalysisOutput)
        try:
            return self.summary_agent.process(analysis.model_dump_json())
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Summary agent failed")
            raise RuntimeError(f"Summary agent failed: {exc}") from exc

    def _run_verification(
        self, outputs: Dict[str, AgentMessage], query: str
    ) -> VerificationResult:
        analysis = self._expect_output(outputs, "analysis", AnalysisOutput)
        summary = self._expect_output(outputs, "summary", SummaryOutput)
        trace = self._build_trace([outputs["research"], analysis, summary])
        context = TaskContext(query=query, agent_trace=trace)
        return self.verification_agent.verify(analysis, summary, context)

    async def _run_verification_async(
        self, outputs: Dict[str, AgentMessage], query: str
    ) -> VerificationResult:
        analysis = self._expect_output(outputs, "analysis", AnalysisOutput)
        summary = self._expect_output(outputs, "summary", SummaryOutput)
        trace = self._build_trace([outputs["research"], analysis, summary])
        context = TaskContext(query=query, agent_trace=trace)
        return await self.verification_agent.verify_async(analysis, summary, context)

    def _ensure_dependencies(self, outputs: Dict[str, AgentMessage], step: "PlanStep") -> None:
        missing = [dep for dep in step.deps if dep not in outputs]
        if missing:
            raise RuntimeError(f"Plan step {step.name} is missing dependencies: {', '.join(missing)}")

    def _build_trace(self, outputs: List[AgentMessage]) -> List[dict[str, str]]:
        return [
            {"agent": output.agent_id, "timestamp": output.timestamp.isoformat(), "status": output.status}
            for output in outputs
        ]

    def _assemble_response(
        self,
        query: str,
        summary: SummaryOutput,
        verification: VerificationResult,
        outputs: List[AgentMessage],
    ) -> Dict[str, Any]:
        agent_trace = self._build_trace(outputs)
        return {
            "query": query,
            "final_summary": summary.summary,
            "verification_passed": verification.passed,
            "verification_confidence": verification.confidence,
            "verification_score": verification.score,
            "verification_disagreement": verification.disagreement,
            "verifier_results": verification.verifier_results,
            "agent_trace": agent_trace,
            "raw_outputs": [self._safe_asdict(output) for output in outputs],
        }

    def _safe_asdict(self, output: AgentMessage) -> Dict[str, Any]:
        """Convert dataclass outputs to dicts without losing nested metadata."""
        if hasattr(output, "model_dump"):
            return output.model_dump()
        return {"agent_id": getattr(output, "agent_id", "unknown"), "confidence": getattr(output, "confidence", DEFAULT_CONFIDENCE)}

    def _expect_output(self, outputs: Dict[str, AgentMessage], key: str, expected_type: type) -> AgentMessage:
        output = outputs.get(key)
        if not isinstance(output, expected_type):
            raise TypeError(f"Expected {expected_type.__name__} for step '{key}' but got {type(output).__name__}")
        return output


class PlanStep(BaseModel):
    """Declarative description of an orchestration step."""

    name: str
    deps: Tuple[str, ...]
    runner: Callable[[Dict[str, AgentMessage], str], AgentMessage]

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
