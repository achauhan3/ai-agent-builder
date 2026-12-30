# Application Context (`ai-agent-builder`)

> **Single source of truth** for the project's purpose, design decisions, stack, conventions, and runtime details.  
> **Maintenance Rule:** Keep `CONTEXT.md`, [`PROJECT_MAP.md`](PROJECT_MAP.md), [`PLAN.md`](PLAN.md), and [`CHANGELOG.md`](CHANGELOG.md) up to date with every feature, refactor, or configuration change before committing/pushing.

---

## 1. Project Purpose

**`ai-agent-builder`** is a personal productivity & research AI agent **built from scratch in Python** as a learn-by-building capstone project. It combines:

1. A working **local-first, multi-model** research assistant (configured for **LM Studio** by default).
2. A **zero-build browser chat UI** with live SSE observability and a 4-tab Workspace Drawer (Sessions, Notes, Knowledge/RAG, Traces).
3. An **11-chapter interactive HTML capstone learning portal** (`docs/`, served at `/learn/`) explaining every concept, diagram, and line of code with quizzes and progress tracking.

---

## 2. Locked-In Design Decisions (Discovery Summary)

| Decision | Choice | Rationale |
|---|---|---|
| **Domain / Goal** | Personal productivity & research assistant | Practical, broad coverage of agent concepts (search, fetch, synthesize, notes, RAG) |
| **Language** | Python 3.11+ (tested on 3.12) | Standard AI/agent ecosystem |
| **Build Approach** | From scratch first, modular enough for frameworks | Deep understanding of loops, schemas, tool dispatch, and guardrails before using LangGraph/PydanticAI |
| **LLM Strategy** | Multi-model, **local-first** (**LM Studio**) | Runs on 16–32 GB RAM laptops/desktops (3B–14B models) via OpenAI-compatible API (`http://localhost:1234/v1`) with easy cloud switching |
| **v1 Tools** | Free DuckDuckGo web search (`ddgs`) + clean page reader (`httpx` + `trafilatura`/BS4) | Zero API keys required |
| **Memory** | v1: short-term in-memory → v2: persistent **SQLite** sessions + **NotesStore** | Clean `BaseMemory` interface made persistence drop-in |
| **Local RAG (v2)** | **Full vector DB stack**: `pypdf` + `sentence-transformers` (`all-MiniLM-L6-v2`) + **ChromaDB** | Realistic semantic retrieval pipeline, lazy-loaded so startup/tests stay fast |
| **Multi-Agent (v2)** | **Planner → Researcher → Writer** orchestrator | Demonstrates role decomposition over the same `LLMProvider` and `ToolRegistry` |
| **Framework Comparison (v2)** | **LangGraph** (`StateGraph`) + **PydanticAI** (`Agent`) | Side-by-side comparison behind one unified `AgentEngine` adapter |
| **Observability & Evals (v2)** | SQLite `TraceStore` + rule-based `evaluator.py` + `evals/cli.py` | Measures latency, tokens, steps, tool usage, keyword hits, and citations |
| **UI** | Vanilla HTML/CSS/JS + FastAPI SSE streaming | No Node/npm build step; live collapsible step-by-step trace cards & safe Markdown citations |
| **Guardrails** | `llm_timeout_seconds=180`, `llm_max_retries=1`, `max_steps=6`, `tool_timeout_seconds=30`, `max_fetch_chars=8000`, graceful fallback summary | Prevents premature local-model timeouts, infinite loops, hangs, and context overflow |
| **Documentation** | Multi-page static HTML portal in `docs/` | Works both offline from disk and at `/learn/`; 11 chapters, SVG diagrams, quizzes, `localStorage` progress |
| **Local Setup** | Python `venv` + one-click launchers (`start.command`, `start.sh`, `start.bat`) | Simple local setup with no Docker required |

---

## 3. Current Environment & Verification Baseline

- **Repository:** `https://github.com/achauhan3/ai-agent-builder.git` (default branch: `main`)
- **Python:** 3.12 (`.venv/`)
- **LLM Default Endpoint:** `http://localhost:1234/v1` (LM Studio Local Server; API key placeholder: `lm-studio`)
- **Test Baseline:** `pytest -v` → **75 passed, 0 failed, 0 skipped** (100% offline; 1 harmless `urllib3` PySocks optional-dependency warning)
- **Lint & Format Baseline:** `ruff check src tests` (0 issues), `ruff format --check src tests` (42 files formatted)
- **JS Syntax Baseline:** `node --check web/app.js && node --check docs/assets/app.js` (passed)
- **Runtime Data Directory:** `data/` (gitignored — holds `agent.db` SQLite DB, `chroma/` vector DB, and `knowledge/` uploaded files)

---

## 4. Key Conventions & Guardrails

1. **Pure Python formatting:** `ruff` with `line-length = 100`, `target-version = "py311"`, rules `["E", "F", "I", "UP", "B"]` (see `pyproject.toml`).
2. **Offline-first tests:** Every test in `tests/` must run without internet access, GPU, or a live LM Studio server. Use mocked `LLMProvider`, `httpx.MockTransport`, `tmp_path` SQLite DBs, and fake `embed_fn` for ChromaDB.
3. **Lazy heavy imports:** Keep `chromadb`, `sentence_transformers`, `pypdf`, `langgraph`, and `pydantic_ai` lazily imported inside methods/factories so app startup and CLI imports stay instant.
4. **Unified event contract:** Every engine (`scratch`, `multi_agent`, `langgraph`, `pydantic_ai`) must yield `AgentEvent` objects (`thinking`, `tool_call`, `tool_result`, `final_answer`, `error`, `done`) so the SSE UI and `TraceStore` work identically across engines.
5. **Defensive local-model parsing:** Small local models can emit malformed tool JSON; `LLMProvider` captures `{"_raw": ..., "_parse_error": ...}` rather than crashing the loop.
6. **Docs stay in sync with code:** Any new module, route, engine, or chapter should be reflected in `CONTEXT.md`, `PROJECT_MAP.md`, `PLAN.md`, `CHANGELOG.md`, and the matching `docs/` HTML page(s).
