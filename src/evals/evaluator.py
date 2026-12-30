"""Deterministic automated evaluation framework for research agents.

Why deterministic evals?
Before adding an LLM-as-a-judge, fast deterministic checks catch the most
common regressions immediately: missing expected facts/keywords, skipped tool
calls, fabricated or absent citation links, and runaway step counts.

This module defines Pydantic schemas for evaluation cases and results, a
pure :func:`score_response` function for unit-testable grading, and an async
:func:`run_evals` runner that executes a dataset against any engine exposing
``run(prompt, model=...) -> AsyncIterator[AgentEvent]``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(https?://[^\s)]+\)")
_RAW_URL_RE = re.compile(r"https?://\S+")


class EvalCase(BaseModel):
    """A single benchmark task with deterministic acceptance criteria."""

    id: str
    prompt: str
    expected_keywords: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    require_citations: bool = False
    max_steps: int | None = None
    tags: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    """Outcome and diagnostic breakdown for a single evaluated case."""

    case_id: str
    passed: bool
    score: float
    keyword_hits: list[str]
    keyword_misses: list[str]
    tools_called: list[str]
    tool_hits: list[str]
    has_citations: bool
    steps_used: int
    latency_ms: float
    total_tokens: int
    answer_preview: str
    error: str | None = None


class EvalSuiteResult(BaseModel):
    """Aggregate metrics across all cases executed for one engine and model."""

    engine: str
    model: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_score: float
    avg_latency_ms: float
    total_tokens: int
    results: list[EvalResult]


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load and validate evaluation cases from a JSON array file."""
    dataset_path = Path(path)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array of eval cases in {dataset_path}")
    return [EvalCase.model_validate(item) for item in raw]


def _contains_citations(text: str) -> bool:
    """Return ``True`` if ``text`` contains a markdown or raw HTTP(S) URL."""
    return bool(_MARKDOWN_LINK_RE.search(text) or _RAW_URL_RE.search(text))


def score_response(
    case: EvalCase,
    answer: str,
    tools_called: list[str],
    steps_used: int,
    latency_ms: float,
    total_tokens: int = 0,
    error: str | None = None,
) -> EvalResult:
    """Grade an agent response deterministically against an :class:`EvalCase`.

    Checks performed (each weighted equally when enabled):
    - Case-insensitive keyword coverage (``expected_keywords``).
    - Expected tool invocations (``expected_tools``).
    - Presence of markdown or HTTP(S) citation links (``require_citations``).
    - Step budget compliance (``max_steps``).
    """
    answer_text = answer or ""
    answer_lower = answer_text.lower()

    keyword_hits: list[str] = []
    keyword_misses: list[str] = []
    for kw in case.expected_keywords:
        if kw.lower() in answer_lower:
            keyword_hits.append(kw)
        else:
            keyword_misses.append(kw)

    called_set = set(tools_called)
    tool_hits = [tool for tool in case.expected_tools if tool in called_set]
    has_citations = _contains_citations(answer_text)
    within_step_budget = case.max_steps is None or steps_used <= case.max_steps

    if error or not answer_text.strip():
        score = 0.0
        passed = False
    else:
        checks: list[float] = []
        if case.expected_keywords:
            checks.append(len(keyword_hits) / len(case.expected_keywords))
        if case.expected_tools:
            checks.append(len(tool_hits) / len(case.expected_tools))
        if case.require_citations:
            checks.append(1.0 if has_citations else 0.0)
        if case.max_steps is not None:
            checks.append(1.0 if within_step_budget else 0.0)

        score = round(sum(checks) / len(checks), 4) if checks else 1.0
        passed = (
            not keyword_misses
            and len(tool_hits) == len(case.expected_tools)
            and (not case.require_citations or has_citations)
            and within_step_budget
        )

    return EvalResult(
        case_id=case.id,
        passed=passed,
        score=score,
        keyword_hits=keyword_hits,
        keyword_misses=keyword_misses,
        tools_called=list(tools_called),
        tool_hits=tool_hits,
        has_citations=has_citations,
        steps_used=steps_used,
        latency_ms=round(latency_ms, 2),
        total_tokens=total_tokens,
        answer_preview=answer_text.strip()[:240],
        error=error,
    )


async def run_evals(
    engine: Any,
    cases: list[EvalCase],
    *,
    engine_name: str = "scratch",
    model: str = "local-model",
) -> EvalSuiteResult:
    """Run every :class:`EvalCase` through ``engine.run`` and aggregate metrics."""
    results: list[EvalResult] = []

    for case in cases:
        t0 = time.perf_counter()
        answer = ""
        tools_called: list[str] = []
        steps_used = 0
        total_tokens = 0
        error: str | None = None

        try:
            async for event in engine.run(case.prompt, model=model):
                if event.step > steps_used:
                    steps_used = event.step
                if event.type == "tool_call":
                    tool_name = event.data.get("name")
                    if isinstance(tool_name, str) and tool_name:
                        tools_called.append(tool_name)
                elif event.type == "final_answer":
                    answer = str(event.data.get("content", ""))
                    if isinstance(event.data.get("steps_used"), int):
                        steps_used = max(steps_used, event.data["steps_used"])
                    usage = event.data.get("usage")
                    if isinstance(usage, dict):
                        total_tokens = int(
                            usage.get("total_tokens")
                            or (
                                int(usage.get("prompt_tokens") or 0)
                                + int(usage.get("completion_tokens") or 0)
                            )
                        )
                elif event.type == "error":
                    error = str(
                        event.data.get("error") or event.data.get("message") or "Unknown error"
                    )
        except Exception as exc:
            error = str(exc)

        latency_ms = (time.perf_counter() - t0) * 1000
        results.append(
            score_response(
                case=case,
                answer=answer,
                tools_called=tools_called,
                steps_used=steps_used,
                latency_ms=latency_ms,
                total_tokens=total_tokens,
                error=error,
            )
        )

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0
    avg_score = round(sum(r.score for r in results) / total_cases, 4) if total_cases else 0.0
    avg_latency_ms = (
        round(sum(r.latency_ms for r in results) / total_cases, 2) if total_cases else 0.0
    )
    total_tokens = sum(r.total_tokens for r in results)

    return EvalSuiteResult(
        engine=engine_name,
        model=model,
        total_cases=total_cases,
        passed_cases=passed_cases,
        pass_rate=pass_rate,
        avg_score=avg_score,
        avg_latency_ms=avg_latency_ms,
        total_tokens=total_tokens,
        results=results,
    )
