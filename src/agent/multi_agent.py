"""3-stage Multi-Agent Orchestrator: Planner -> Researcher -> Writer.

Separating planning, tool-using research, and final writing into distinct LLM
roles keeps prompts focused and makes the reasoning pipeline easier to inspect:

1. **Planner**: Decomposes the user's question into a concise 3–4 step plan.
2. **Researcher**: Runs a bounded tool-calling loop guided by the plan to
   collect real evidence from web/RAG/note tools.
3. **Writer**: Synthesizes the gathered findings into a polished Markdown
   summary with clickable source citations.

For local-first runtimes like **LM Studio** (often 4K–8K context windows), each
stage **optimizes and compacts** its output before handing it to the next stage:

- Planner receives only recent user/assistant turns (trimmed further on retry).
- Planner -> Researcher passes a clean, line-bounded numbered plan.
- Researcher -> Writer passes the Researcher's synthesis plus deduplicated,
  plain-text compacted tool evidence within a hard character budget.

Every LLM call across all three stages also has built-in **retry logic** (up to
2 retries = 3 total attempts). While retrying, the orchestrator emits
``thinking`` events (not ``error``) so the UI continues to show active
processing/thinking. Only after both retries are exhausted does it emit
``error`` and ``done``.

Every emitted :class:`AgentEvent` sets ``data["agent"]`` to ``"planner"``,
``"researcher"``, or ``"writer"`` so streaming UIs can highlight the active role.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from src.agent.events import AgentEvent
from src.config import Settings, get_settings
from src.engines.base import AgentEngine
from src.llm.provider import LLMProvider
from src.memory.conversation import BaseMemory, InMemoryConversation

PLANNER_SYSTEM_PROMPT = (
    "You are a research planning specialist. Given a user question, produce a concise "
    "numbered research plan with 3 to 4 actionable steps or sub-queries. "
    "Do not answer the question yet and do not call tools. Output only the numbered plan."
)

RESEARCHER_SYSTEM_PROMPT = (
    "You are a thorough research assistant executing a research plan. "
    "Use the available tools (such as web_search, web_fetch, search_documents, or notes) "
    "to gather accurate facts and real URLs/sources for each step of the plan. "
    "Never fabricate URLs, facts, or quotes. Once you have gathered sufficient evidence, "
    "reply with a concise bullet list of key findings and their exact source URLs."
)

WRITER_SYSTEM_PROMPT = (
    "You are a technical writer producing the final answer for the user. "
    "Using ONLY the original question, the research plan, and the gathered findings below, "
    "write a polished, structured Markdown summary with clear headings and concise bullet "
    "points. Include clickable source citations formatted as `[Title](URL)` for every URL "
    "actually present in the findings. Do not invent citations or facts."
)

DEFAULT_MAX_STAGE_RETRIES = 2
DEFAULT_RETRY_DELAY_SECONDS = 1.0
MAX_PLAN_CHARS = 1200
MAX_TOOL_MSG_CHARS = 3000
MAX_COMPACT_TOOL_CHARS = 1200
MAX_WRITER_FINDINGS_CHARS = 6000


def _truncate_clean(text: str, max_chars: int) -> str:
    """Truncate ``text`` to ``max_chars`` preferring a newline or space boundary."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = max(0, max_chars - 3)
    nl = cleaned.rfind("\n", 0, cutoff)
    if nl > max_chars // 2:
        return cleaned[:nl].rstrip() + "..."
    sp = cleaned.rfind(" ", 0, cutoff)
    if sp > max_chars // 2:
        return cleaned[:sp].rstrip() + "..."
    return cleaned[:cutoff].rstrip() + "..."


def _trim_history_for_planner(
    history: list[dict[str, Any]],
    user_message: str,
    *,
    attempt: int = 0,
    max_turns: int = 4,
    max_chars_per_msg: int = 800,
) -> list[dict[str, Any]]:
    """Build a compact message list for the Planner stage.

    Drops raw tool turns and older messages so local models stay comfortably
    within their context window. On retry (``attempt >= 1``), falls back to the
    current ``user_message`` alone for maximum reliability.
    """
    if attempt >= 1:
        return [{"role": "user", "content": _truncate_clean(user_message, 1500)}]

    filtered: list[dict[str, Any]] = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"user", "assistant"} or not content:
            continue
        filtered.append(
            {
                "role": role,
                "content": _truncate_clean(str(content), max_chars_per_msg),
            }
        )

    trimmed = filtered[-max_turns:] if max_turns > 0 else []
    if not trimmed or trimmed[-1].get("role") != "user":
        trimmed.append({"role": "user", "content": _truncate_clean(user_message, 1500)})
    return trimmed


def _optimize_plan(raw_plan: str, max_chars: int = MAX_PLAN_CHARS) -> str:
    """Clean and bound the Planner's output before handing it to the Researcher."""
    text = (raw_plan or "").strip()
    if not text:
        return ""
    # Strip wrapping markdown code fences if a local model added them.
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return _truncate_clean("\n".join(lines), max_chars)


def _compact_tool_result(
    tool_name: str,
    result_str: str,
    max_chars: int = MAX_COMPACT_TOOL_CHARS,
) -> str:
    """Convert raw tool JSON into concise, plain-text evidence for the Writer."""
    raw = (result_str or "").strip()
    if not raw:
        return ""

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return _truncate_clean(raw, max_chars)

    if isinstance(parsed, dict):
        if parsed.get("error"):
            err_msg = str(parsed.get("message") or parsed.get("error"))
            return f"(Tool '{tool_name}' failed: {_truncate_clean(err_msg, 180)})"

        if tool_name == "web_search" and isinstance(parsed.get("results"), list):
            lines: list[str] = []
            for item in parsed["results"][:5]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "Untitled").strip()
                url = str(item.get("url") or "").strip()
                snippet = _truncate_clean(str(item.get("snippet") or ""), 220)
                if url:
                    lines.append(f"- {title} ({url}): {snippet}")
                elif snippet:
                    lines.append(f"- {title}: {snippet}")
            if lines:
                return _truncate_clean("\n".join(lines), max_chars)

        if tool_name == "web_fetch" and parsed.get("content"):
            title = str(parsed.get("title") or "").strip()
            url = str(parsed.get("url") or "").strip()
            header = f"Source: {title} ({url})" if title and url else f"Source: {url or title}"
            excerpt = _truncate_clean(str(parsed["content"]), max(200, max_chars - len(header) - 2))
            return f"{header}\n{excerpt}"

        if tool_name == "search_documents" and isinstance(parsed.get("results"), list):
            doc_lines: list[str] = []
            for item in parsed["results"][:5]:
                if not isinstance(item, dict):
                    continue
                source = str(item.get("source") or "document").strip()
                chunk_idx = item.get("chunk_index", "")
                text = _truncate_clean(str(item.get("text") or ""), 260)
                doc_lines.append(f"- [{source} #{chunk_idx}] {text}")
            if doc_lines:
                return _truncate_clean("\n".join(doc_lines), max_chars)

        return _truncate_clean(json.dumps(parsed, ensure_ascii=False), max_chars)

    return _truncate_clean(raw, max_chars)


def _optimize_findings_for_writer(
    researcher_summary: str | None,
    tool_evidence: list[str],
    *,
    max_chars: int = MAX_WRITER_FINDINGS_CHARS,
) -> str:
    """Assemble deduplicated, context-budgeted findings for the Writer stage.

    Places the Researcher's own bullet summary first (highest signal-to-token
    ratio), then fills remaining budget with unique compacted tool evidence.
    """
    sections: list[str] = []
    seen: set[str] = set()
    used = 0

    def _append(block: str) -> None:
        nonlocal used
        cleaned = block.strip()
        if not cleaned or cleaned in seen:
            return
        remaining = max_chars - used
        if remaining <= 40:
            return
        if len(cleaned) > remaining:
            cleaned = _truncate_clean(cleaned, remaining)
        seen.add(cleaned)
        sections.append(cleaned)
        used += len(cleaned) + 2

    if researcher_summary:
        _append(f"Researcher summary:\n{researcher_summary}")

    for item in tool_evidence:
        _append(item)

    if not sections:
        return "(No external findings gathered.)"
    return "\n\n".join(sections)


class MultiAgentOrchestrator(AgentEngine):
    """Runs a sequential Planner -> Researcher -> Writer agent pipeline."""

    name = "multi_agent"
    description = "3-stage Planner -> Researcher -> Writer pipeline with role-attributed events."

    def __init__(
        self,
        provider: LLMProvider,
        registry: Any,
        settings: Settings | None = None,
        max_stage_retries: int = DEFAULT_MAX_STAGE_RETRIES,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.settings = settings or get_settings()
        self.max_stage_retries = max(0, max_stage_retries)
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)

    def _retry_thinking_event(
        self,
        role: str,
        step: int,
        retry_num: int,
        exc: Exception,
    ) -> AgentEvent:
        """Build a ``thinking`` event so the UI keeps showing active processing."""
        short_err = _truncate_clean(str(exc) or type(exc).__name__, 180)
        return AgentEvent(
            type="thinking",
            step=step,
            data={
                "agent": role,
                "engine": self.name,
                "message": (
                    f"{role.title()} is still processing "
                    f"(retry {retry_num}/{self.max_stage_retries}): {short_err}"
                ),
                "retry": retry_num,
                "max_retries": self.max_stage_retries,
            },
        )

    def _stage_error_events(
        self,
        role: str,
        step: int,
        exc: Exception,
    ) -> tuple[AgentEvent, AgentEvent]:
        """Build terminal ``error`` and ``done`` events after retries are exhausted."""
        err_text = str(exc)
        retries_label = (
            f" after {self.max_stage_retries} "
            f"{'retry' if self.max_stage_retries == 1 else 'retries'}"
            if self.max_stage_retries > 0
            else ""
        )
        error_event = AgentEvent(
            type="error",
            step=step,
            data={
                "agent": role,
                "engine": self.name,
                "message": f"{role.title()} request failed{retries_label}: {err_text}",
                "error": err_text,
            },
        )
        done_event = AgentEvent(
            type="done",
            step=step,
            data={"status": "error", "engine": self.name},
        )
        return error_event, done_event

    async def _sleep_before_retry(self, retry_num: int) -> None:
        if self.retry_delay_seconds > 0:
            await asyncio.sleep(self.retry_delay_seconds * retry_num)

    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Execute Planner, Researcher, and Writer stages, streaming events."""
        conversation = memory if memory is not None else InMemoryConversation()
        conversation.add_message("user", user_message)

        active_model = model or self.provider.default_model
        tools = self.registry.to_openai_tools() if self.registry is not None else []
        history = conversation.get_messages()

        # --- Stage 1: Planner ---
        plan_response = None
        last_exc: Exception | None = None
        for attempt in range(self.max_stage_retries + 1):
            planner_messages: list[dict[str, Any]] = [
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                *_trim_history_for_planner(history, user_message, attempt=attempt),
            ]
            try:
                plan_response = await self.provider.chat(
                    messages=planner_messages,
                    tools=None,
                    model=active_model,
                    temperature=self.settings.llm_temperature,
                    max_tokens=self.settings.llm_max_tokens,
                )
                break
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_stage_retries:
                    retry_num = attempt + 1
                    yield self._retry_thinking_event("planner", 0, retry_num, exc)
                    await self._sleep_before_retry(retry_num)
                else:
                    err_ev, done_ev = self._stage_error_events("planner", 0, last_exc)
                    yield err_ev
                    yield done_ev
                    return

        plan_text = _optimize_plan(plan_response.content if plan_response else "")

        yield AgentEvent(
            type="thinking",
            step=0,
            data={
                "agent": "planner",
                "engine": self.name,
                "message": plan_text or "Research plan created.",
                "plan": plan_text,
            },
        )

        # --- Stage 2: Researcher ---
        research_prompt = (
            f"User question:\n{_truncate_clean(user_message, 1500)}\n\n"
            f"Research plan:\n{plan_text or '(No plan provided; research directly.)'}\n\n"
            "Execute the plan using available tools and collect verified findings and sources."
        )
        research_messages: list[dict[str, Any]] = [
            {"role": "system", "content": RESEARCHER_SYSTEM_PROMPT},
            {"role": "user", "content": research_prompt},
        ]

        researcher_summary: str | None = None
        tool_evidence: list[str] = []
        steps_used = 0
        for step in range(1, self.settings.max_steps + 1):
            steps_used = step
            yield AgentEvent(
                type="thinking",
                step=step,
                data={
                    "agent": "researcher",
                    "engine": self.name,
                    "message": f"Step {step}: researching with {active_model}...",
                },
            )

            response = None
            last_exc = None
            for attempt in range(self.max_stage_retries + 1):
                try:
                    response = await self.provider.chat(
                        messages=research_messages,
                        tools=tools or None,
                        model=active_model,
                        temperature=self.settings.llm_temperature,
                        max_tokens=self.settings.llm_max_tokens,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < self.max_stage_retries:
                        retry_num = attempt + 1
                        yield self._retry_thinking_event("researcher", step, retry_num, exc)
                        await self._sleep_before_retry(retry_num)
                    else:
                        err_ev, done_ev = self._stage_error_events("researcher", step, last_exc)
                        yield err_ev
                        yield done_ev
                        return

            assert response is not None
            if not response.tool_calls:
                if response.content and response.content.strip():
                    researcher_summary = response.content.strip()
                break

            research_messages.append(response.raw_message)

            for tc in response.tool_calls:
                yield AgentEvent(
                    type="tool_call",
                    step=step,
                    data={
                        "agent": "researcher",
                        "engine": self.name,
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    },
                )

                t0 = time.perf_counter()
                is_error = False
                try:
                    result_raw = await asyncio.wait_for(
                        self.registry.execute(tc.name, tc.arguments),
                        timeout=self.settings.tool_timeout_seconds,
                    )
                    result_str = (
                        result_raw if isinstance(result_raw, str) else json.dumps(result_raw)
                    )
                except TimeoutError:
                    is_error = True
                    result_str = json.dumps(
                        {
                            "error": "timeout",
                            "tool": tc.name,
                            "message": (
                                f"Tool '{tc.name}' timed out after "
                                f"{self.settings.tool_timeout_seconds}s."
                            ),
                        }
                    )
                except Exception as exc:
                    is_error = True
                    result_str = json.dumps(
                        {
                            "error": type(exc).__name__,
                            "tool": tc.name,
                            "message": str(exc),
                        }
                    )

                duration_ms = round((time.perf_counter() - t0) * 1000, 1)

                yield AgentEvent(
                    type="tool_result",
                    step=step,
                    data={
                        "agent": "researcher",
                        "engine": self.name,
                        "id": tc.id,
                        "name": tc.name,
                        "result": result_str,
                        "preview": result_str[:300],
                        "duration_ms": duration_ms,
                        "is_error": is_error,
                    },
                )

                compact_evidence = _compact_tool_result(tc.name, result_str)
                if compact_evidence and not is_error:
                    tool_evidence.append(f"[{tc.name}]\n{compact_evidence}")

                tool_msg_content = _truncate_clean(result_str, MAX_TOOL_MSG_CHARS)
                research_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": tool_msg_content,
                    }
                )

        # --- Stage 3: Writer ---
        writer_step = steps_used + 1
        yield AgentEvent(
            type="thinking",
            step=writer_step,
            data={
                "agent": "writer",
                "engine": self.name,
                "message": f"Synthesizing final answer with {active_model}...",
            },
        )

        # Shrink findings budget progressively on retries to recover from context errors.
        writer_budgets = [
            MAX_WRITER_FINDINGS_CHARS,
            MAX_WRITER_FINDINGS_CHARS // 2,
            MAX_WRITER_FINDINGS_CHARS // 3,
        ]
        writer_response = None
        last_exc = None
        for attempt in range(self.max_stage_retries + 1):
            budget = writer_budgets[min(attempt, len(writer_budgets) - 1)]
            gathered_text = _optimize_findings_for_writer(
                researcher_summary,
                tool_evidence,
                max_chars=budget,
            )
            writer_messages: list[dict[str, Any]] = [
                {"role": "system", "content": WRITER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Original question:\n{_truncate_clean(user_message, 1500)}\n\n"
                        f"Research plan:\n{plan_text or '(None)'}\n\n"
                        f"Gathered findings:\n{gathered_text}\n\n"
                        "Write the final structured Markdown summary with clickable "
                        "source citations."
                    ),
                },
            ]
            try:
                writer_response = await self.provider.chat(
                    messages=writer_messages,
                    tools=None,
                    model=active_model,
                    temperature=self.settings.llm_temperature,
                    max_tokens=self.settings.llm_max_tokens,
                )
                break
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_stage_retries:
                    retry_num = attempt + 1
                    yield self._retry_thinking_event("writer", writer_step, retry_num, exc)
                    await self._sleep_before_retry(retry_num)
                else:
                    err_ev, done_ev = self._stage_error_events("writer", writer_step, last_exc)
                    yield err_ev
                    yield done_ev
                    return

        assert writer_response is not None
        answer = writer_response.content or ""
        conversation.add_message("assistant", answer)

        yield AgentEvent(
            type="final_answer",
            step=writer_step,
            data={
                "content": answer,
                "model": writer_response.model,
                "usage": writer_response.usage,
                "steps_used": steps_used,
                "engine": self.name,
                "plan": plan_text,
                "agent": "writer",
            },
        )
        yield AgentEvent(
            type="done",
            step=writer_step,
            data={"status": "completed", "engine": self.name},
        )
