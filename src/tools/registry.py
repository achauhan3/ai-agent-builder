"""Tool registry with automatic OpenAI JSON Schema generation.

Translates Python functions and their type annotations into OpenAI-compatible
function-calling schemas and executes both sync and async tools safely.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, Field

from src.tools.web_fetch import fetch_web_page
from src.tools.web_search import search_web

if TYPE_CHECKING:
    from src.config import Settings


class ToolSpec(BaseModel):
    """Metadata and callable reference for a single registered tool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any] = Field(exclude=True)


def _python_type_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type hint into a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}

    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (Union, types.UnionType):
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_schema(non_none[0])
        if non_none:
            return {"anyOf": [_python_type_to_schema(arg) for arg in non_none]}
        return {}

    if origin is list:
        schema: dict[str, Any] = {"type": "array"}
        if args:
            item_schema = _python_type_to_schema(args[0])
            if item_schema:
                schema["items"] = item_schema
        return schema

    if origin is dict:
        schema = {"type": "object"}
        if len(args) == 2:
            value_schema = _python_type_to_schema(args[1])
            if value_schema:
                schema["additionalProperties"] = value_schema
        return schema

    if annotation is list:
        return {"type": "array"}
    if annotation is dict:
        return {"type": "object"}

    return {"type": "string"}


def build_parameters_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Generate an OpenAI-compatible JSON Schema from a function signature.

    Args:
        fn: Callable whose signature and type hints describe tool inputs.

    Returns:
        JSON Schema object with ``type``, ``properties``, and ``required``.
    """
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in {"self", "cls"}:
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        annotation = hints.get(param_name, param.annotation)
        prop_schema = _python_type_to_schema(annotation)
        if param.default is not inspect.Parameter.empty:
            if isinstance(param.default, (str, int, float, bool)) or param.default is None:
                prop_schema["default"] = param.default
        else:
            required.append(param_name)

        properties[param_name] = prop_schema

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


class ToolRegistry:
    """Registry that exposes Python callables as OpenAI function-calling tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable[..., Any]:
        """Register a tool function.

        Usable both as ``@registry.register`` and as
        ``@registry.register(name="custom", description="...")``.
        """

        def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or func.__name__
            tool_description = description or inspect.getdoc(func) or tool_name
            spec = ToolSpec(
                name=tool_name,
                description=tool_description,
                parameters=build_parameters_schema(func),
                fn=func,
            )
            self._tools[tool_name] = spec
            return func

        if fn is not None:
            return _decorator(fn)
        return _decorator

    def get(self, name: str) -> ToolSpec | None:
        """Return the ``ToolSpec`` for ``name``, or ``None`` if unregistered."""
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        """Return the list of registered tool names."""
        return list(self._tools.keys())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Serialize all registered tools to OpenAI ``tools`` payload format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool by name and return a JSON-serializable string.

        Args:
            name: Registered tool name.
            arguments: Parsed argument dictionary from the LLM tool call.

        Returns:
            JSON string (or raw string if the tool itself returned a ``str``).
        """
        spec = self.get(name)
        if spec is None:
            return json.dumps(
                {
                    "error": f"Unknown tool: {name}",
                    "available_tools": self.list_names(),
                },
                ensure_ascii=False,
            )

        if not isinstance(arguments, dict):
            return json.dumps(
                {"error": f"Invalid arguments for '{name}': expected a JSON object."},
                ensure_ascii=False,
            )

        if "_parse_error" in arguments:
            return json.dumps(
                {"error": f"Failed to parse arguments for '{name}': {arguments['_parse_error']}"},
                ensure_ascii=False,
            )

        try:
            if inspect.iscoroutinefunction(spec.fn):
                result = await spec.fn(**arguments)
            else:
                result = await asyncio.to_thread(spec.fn, **arguments)
        except TypeError as exc:
            return json.dumps(
                {"error": f"Invalid arguments for '{name}': {exc}"},
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {"error": f"Tool '{name}' failed: {exc}"},
                ensure_ascii=False,
            )

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)


def create_default_registry(
    settings: Settings,
    notes_store: Any | None = None,
    rag_store: Any | None = None,
) -> ToolRegistry:
    """Create a ``ToolRegistry`` pre-populated with default research tools.

    Always registers ``web_search`` and ``web_fetch``. When ``notes_store`` or
    ``rag_store`` are supplied, the corresponding notes and RAG tools are
    registered as well.

    Args:
        settings: Application settings supplying default limits and timeouts.
        notes_store: Optional notes store enabling persistent note tools.
        rag_store: Optional vector RAG store enabling local knowledge tools.

    Returns:
        Configured ``ToolRegistry``.
    """
    registry = ToolRegistry()
    default_max_results = settings.max_search_results
    default_max_chars = settings.max_fetch_chars
    default_timeout = float(settings.tool_timeout_seconds)

    @registry.register(
        name="web_search",
        description=(
            "Search the web using DuckDuckGo and return relevant results containing "
            "title, url, and snippet. Use this first to discover sources."
        ),
    )
    def web_search(query: str, max_results: int = default_max_results) -> dict[str, Any]:
        """Search the web for a query and return structured results."""
        return search_web(query=query, max_results=max_results)

    @registry.register(
        name="web_fetch",
        description=(
            "Fetch an http or https web page and extract its main readable text. "
            "Use this to read promising URLs returned by web_search."
        ),
    )
    async def web_fetch(url: str, max_chars: int = default_max_chars) -> dict[str, Any]:
        """Fetch a web page and return extracted readable content."""
        return await fetch_web_page(
            url=url,
            max_chars=max_chars,
            timeout=default_timeout,
        )

    if notes_store is not None:
        from src.tools.notes_tools import register_notes_tools

        register_notes_tools(registry, notes_store)

    if rag_store is not None:
        from src.tools.rag_tools import register_rag_tools

        register_rag_tools(registry, rag_store, default_top_k=settings.rag_top_k)

    return registry
