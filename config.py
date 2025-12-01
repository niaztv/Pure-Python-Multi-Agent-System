"""
Core configuration constants for the pure-Python multi-agent system.
"""

from __future__ import annotations

DEFAULT_CONFIDENCE: float = 0.75
"""Fallback confidence score used by agents when no better signal exists."""

VERIFICATION_COVERAGE_THRESHOLD: float = 0.65
"""Minimum portion of analysis points the summary should reflect to pass verification."""

VERIFICATION_ALIGNMENT_THRESHOLD: float = 0.6
"""Minimum alignment score between analysis stance and summary tone."""

MAX_FINDINGS: int = 4
"""Upper bound for how many mock findings the research agent emits."""
