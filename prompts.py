"""Lightweight prompt abstraction to mirror LLM-style templating without dependencies."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class PromptTemplate(BaseModel):
    """Simple string formatter for mock prompt rendering."""

    template: str
    name: str | None = None

    model_config = ConfigDict(frozen=True)

    def render(self, **kwargs: str) -> str:
        return self.template.format(**kwargs)
