"""Research agent that mocks information gathering for a query."""

from __future__ import annotations

import logging
from typing import List

from config import DEFAULT_CONFIDENCE, MAX_FINDINGS
from models import ResearchOutput
from prompts import PromptTemplate

from .base import BaseAgent


class ResearchAgent(BaseAgent[str, ResearchOutput]):
    """Generates structured mock findings from a user query."""

    def __init__(self) -> None:
        super().__init__("ResearchAgent")
        self.prompt = PromptTemplate(
            template="List concise findings for: {query}", name="research_prompt"
        )

    def process(self, query: str) -> ResearchOutput:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty")

        prompt_text = self.prompt.render(query=cleaned)
        keywords = self._extract_keywords(cleaned)
        findings = self._build_findings(cleaned, keywords, prompt_text)
        sources = self._mock_sources(keywords)

        self.logger.debug("Research produced %d findings", len(findings))
        return ResearchOutput(
            agent_id=self.agent_id,
            confidence=DEFAULT_CONFIDENCE,
            query=cleaned,
            findings=findings,
            sources=sources,
        )

    def _extract_keywords(self, query: str) -> List[str]:
        """Pull a few keywords from the query for deterministic mock output."""
        tokens = [token.strip(",.?!") for token in query.split() if len(token) > 4]
        unique = []
        for token in tokens:
            lowered = token.lower()
            if lowered not in unique:
                unique.append(lowered)
        return unique[: MAX_FINDINGS + 1] or [query.lower()]

    def _build_findings(self, query: str, keywords: List[str], prompt_text: str) -> List[str]:
        """Assemble mock findings that look plausible for downstream agents."""
        context = query.lower()
        findings = [f"(Prompted: {prompt_text})"]
        for keyword in keywords[:MAX_FINDINGS]:
            findings.append(
                f"{keyword.title()} is highlighted as a driver in {context} research."
            )
        if len(findings) == 1:
            findings.append(f"General overview related to '{query}'.")
        return findings

    def _mock_sources(self, keywords: List[str]) -> List[str]:
        """Create stable pseudo-sources to mimic research provenance."""
        base = "https://example.com"
        sources = [f"{base}/{keyword.replace(' ', '-')}" for keyword in keywords[:MAX_FINDINGS]]
        if not sources:
            sources = [f"{base}/overview"]
        return sources
