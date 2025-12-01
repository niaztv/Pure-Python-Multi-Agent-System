"""Analysis agent that distills research outputs into key points."""

from __future__ import annotations

from typing import List

from config import DEFAULT_CONFIDENCE
from models import AnalysisOutput, ResearchOutput
from prompts import PromptTemplate

from .base import BaseAgent


class AnalysisAgent(BaseAgent[str, AnalysisOutput]):
    """Transforms raw research findings into prioritized insights."""

    def __init__(self) -> None:
        super().__init__("AnalysisAgent")
        self.prompt = PromptTemplate(
            template="Analyze findings for stance and risks: {findings}", name="analysis_prompt"
        )

    def process(self, task_input: str) -> AnalysisOutput:
        research = self._coerce_research(task_input)
        if not research.findings:
            raise ValueError("Research findings required for analysis")

        rendered_prompt = self.prompt.render(findings="; ".join(research.findings))
        key_points = self._prioritize_findings(research.findings)
        risks = self._derive_risks(research.findings)
        stance = self._infer_stance(research.query)
        confidence = min(1.0, DEFAULT_CONFIDENCE + 0.05)

        self.logger.debug(
            "Analysis derived %d key points and %d risks using prompt: %s",
            len(key_points),
            len(risks),
            rendered_prompt,
        )
        return AnalysisOutput(
            agent_id=self.agent_id,
            confidence=confidence,
            key_points=key_points,
            risks=risks,
            stance=stance,
        )

    def _coerce_research(self, research_json: str) -> ResearchOutput:
        try:
            return ResearchOutput.model_validate_json(research_json)
        except Exception as exc:
            raise ValueError("AnalysisAgent requires serialized ResearchOutput JSON") from exc

    def _prioritize_findings(self, findings: List[str]) -> List[str]:
        """Extract concise key points in stable order."""
        unique_points: List[str] = []
        for finding in findings:
            cleaned = finding.strip()
            if cleaned and cleaned not in unique_points:
                unique_points.append(cleaned)
        return unique_points[:3]

    def _derive_risks(self, findings: List[str]) -> List[str]:
        """Surface lightweight risks to feed verification and summaries."""
        risks: List[str] = []
        for finding in findings[:2]:
            keyword = finding.split()[0]
            risks.append(f"Potential misalignment if {keyword.lower()} is over-emphasized.")
        if not risks:
            risks.append("Limited evidence may reduce confidence.")
        return risks

    def _infer_stance(self, query: str) -> str:
        """Guess a stance to allow alignment checks in verification."""
        lowered = query.lower()
        if any(token in lowered for token in ("benefit", "advantage", "value")):
            return "optimistic"
        if any(token in lowered for token in ("risk", "concern", "challenge")):
            return "cautious"
        return "balanced"
