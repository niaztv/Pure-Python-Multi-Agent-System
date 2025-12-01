"""Summary agent that crafts a concise narrative from the analysis."""

from __future__ import annotations

from typing import List

from config import DEFAULT_CONFIDENCE
from models import AnalysisOutput, SummaryOutput
from prompts import PromptTemplate

from .base import BaseAgent


class SummaryAgent(BaseAgent[str, SummaryOutput]):
    """Produces a readable summary and surfaced highlights."""

    def __init__(self) -> None:
        super().__init__("SummaryAgent")
        self.prompt = PromptTemplate(
            template="Summarize analysis points: {points}", name="summary_prompt"
        )

    def process(self, task_input: str) -> SummaryOutput:
        analysis = self._coerce_analysis(task_input)
        if not analysis.key_points:
            raise ValueError("Analysis must include key points for summarization")

        rendered_prompt = self.prompt.render(points="; ".join(analysis.key_points))
        summary = self._compose_summary(analysis)
        highlights = self._collect_highlights(analysis)

        self.logger.debug(
            "Summary generated %d highlights using prompt: %s", len(highlights), rendered_prompt
        )
        return SummaryOutput(
            agent_id=self.agent_id,
            confidence=DEFAULT_CONFIDENCE,
            summary=summary,
            highlights=highlights,
        )

    def _coerce_analysis(self, analysis_json: str) -> AnalysisOutput:
        try:
            return AnalysisOutput.model_validate_json(analysis_json)
        except Exception as exc:
            raise ValueError("SummaryAgent requires serialized AnalysisOutput JSON") from exc

    def _compose_summary(self, analysis: AnalysisOutput) -> str:
        tone = {
            "optimistic": "promising advantages emerge",
            "cautious": "key considerations and guardrails surface",
            "balanced": "both strengths and limitations are evident",
        }.get(analysis.stance, "several aspects are noted")

        first_point = analysis.key_points[0]
        additional = "; ".join(analysis.key_points[1:])
        risk_clause = (
            f" Risks include {analysis.risks[0].lower()}" if analysis.risks else ""
        )
        remainder = f" Additional points: {additional}." if additional else ""
        return f"{tone}: {first_point}.{remainder}{risk_clause}".strip()

    def _collect_highlights(self, analysis: AnalysisOutput) -> List[str]:
        highlights = list(analysis.key_points)
        if analysis.risks:
            highlights.append(f"Risk note: {analysis.risks[0]}")
        return highlights[:5]
