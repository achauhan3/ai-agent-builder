"""Command-line runner for the automated agent evaluation suite.

Usage::

    python -m src.evals.cli --engine scratch --dataset src/evals/dataset.json
    python -m src.evals.cli --engine scratch --dataset src/evals/dataset.json --output eval.json
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from src.agent.loop import ResearchAgent
from src.config import Settings, get_settings
from src.evals.evaluator import EvalSuiteResult, load_eval_cases, run_evals
from src.llm.provider import LLMProvider
from src.tools.registry import create_default_registry


def _build_engine(engine_name: str, settings: Settings, model: str) -> Any:
    """Instantiate the requested agent engine with fallback to ``scratch``.

    When the v2 engine factory is present in ``src.engines``, this delegates to
    it so all engines can be benchmarked uniformly. Otherwise it constructs the
    built-in :class:`ResearchAgent` directly.
    """
    try:
        from src.engines import create_engine  # type: ignore[attr-defined]

        provider = LLMProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            default_model=model,
        )
        registry = create_default_registry(settings)
        return create_engine(engine_name, provider=provider, registry=registry, settings=settings)
    except (ImportError, AttributeError):
        pass

    if engine_name != "scratch":
        raise RuntimeError(
            f"Engine '{engine_name}' is not available because src.engines.create_engine "
            "is not installed."
        )

    provider = LLMProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        default_model=model,
    )
    registry = create_default_registry(settings)
    return ResearchAgent(provider=provider, registry=registry, settings=settings)


def format_report(suite: EvalSuiteResult) -> str:
    """Render a compact ASCII summary table for terminal output."""
    header = (
        f"Evaluation Suite Results | engine={suite.engine} | model={suite.model}\n"
        f"Pass rate: {suite.passed_cases}/{suite.total_cases} ({suite.pass_rate * 100:.1f}%) | "
        f"Avg score: {suite.avg_score:.2f} | "
        f"Avg latency: {suite.avg_latency_ms:.1f} ms | "
        f"Total tokens: {suite.total_tokens}"
    )

    col_id = max([len("Case ID"), *(len(r.case_id) for r in suite.results)], default=7)
    divider = f"{'-' * col_id}-+--------+-------+----------+--------+-------+-------"
    lines = [
        header,
        "",
        f"{'Case ID':<{col_id}} | {'Status':<6} | {'Score':>5} | {'Latency':>8} | "
        f"{'Tokens':>6} | {'Steps':>5} | Tools",
        divider,
    ]

    for r in suite.results:
        status = "PASS" if r.passed else "FAIL"
        tools_str = ",".join(r.tools_called) if r.tools_called else "-"
        if r.error:
            tools_str = f"ERR: {r.error[:40]}"
        lines.append(
            f"{r.case_id:<{col_id}} | {status:<6} | {r.score:>5.2f} | "
            f"{r.latency_ms:>6.0f}ms | {r.total_tokens:>6} | {r.steps_used:>5} | {tools_str}"
        )

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m src.evals.cli``."""
    parser = argparse.ArgumentParser(
        description="Run deterministic evaluations against an AI research agent engine."
    )
    parser.add_argument(
        "--engine",
        default="scratch",
        help="Agent engine name to evaluate (default: scratch).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier override (defaults to LLM_MODEL from settings).",
    )
    parser.add_argument(
        "--dataset",
        default="src/evals/dataset.json",
        help="Path to evaluation dataset JSON file (default: src/evals/dataset.json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write full JSON evaluation results.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    model = args.model or settings.llm_model
    cases = load_eval_cases(args.dataset)
    engine = _build_engine(args.engine, settings, model)
    suite = await run_evals(engine, cases, engine_name=args.engine, model=model)

    print(format_report(suite))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(suite.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {output_path}")

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
