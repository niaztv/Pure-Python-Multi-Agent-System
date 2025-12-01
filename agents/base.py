"""Shared base classes and typing helpers for agents."""

from __future__ import annotations

import logging
from typing import Generic, Protocol, TypeVar

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class AgentProtocol(Protocol[InputT, OutputT]):
    """Interface describing a synchronous agent."""

    agent_id: str

    def process(self, task_input: InputT) -> OutputT:  # pragma: no cover - interface only
        ...


class BaseAgent(Generic[InputT, OutputT]):
    """Lightweight base agent with logging support."""

    agent_id: str

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.logger = logging.getLogger(agent_id)

    def process(self, task_input: InputT) -> OutputT:  # pragma: no cover - override required
        raise NotImplementedError("Agents must implement process()")
