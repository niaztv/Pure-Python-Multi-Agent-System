"""Verification interfaces and models."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from models import TaskContext


class VerifierResult(BaseModel):
    """Structured verifier response with score and reasoning."""

    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reasoning: str
    verifier_id: str


class BaseVerifier(ABC):
    """Abstract verifier interface for async verification."""

    verifier_id: str

    @abstractmethod
    async def verify(self, output: Any, context: TaskContext) -> VerifierResult:
        """Perform verification over an agent output and contextual data."""
        raise NotImplementedError


async def retry_with_backoff(
    coro_factory: callable, *, attempts: int = 3, base_delay: float = 0.05
) -> Any:
    """
    Retry a coroutine factory with increasing delay.

    The coro_factory is called on every attempt to support idempotent creation of the coroutine.
    """
    for attempt in range(attempts):
        try:
            return await coro_factory()
        except Exception:  # pragma: no cover - defensive, exercised in tests
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(base_delay * (attempt + 1))
