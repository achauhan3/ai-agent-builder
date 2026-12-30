# Changelog

All notable changes to `ai-agent-builder` are recorded here in reverse chronological order.

## [Unreleased]

### Added
- Living documentation & context files: `CONTEXT.md`, `PROJECT_MAP.md`, `PLAN.md`, and `CHANGELOG.md` (`c96fce4`).
- Linked living context files from `README.md`.

### Fixed
- `start.bat`: removed unescaped parentheses inside `if/else` `echo` statements (which caused `... was unexpected at this time.` in Windows `cmd.exe`), switched `where python` check inside `else` block to `if not errorlevel 1`, and fixed browser auto-open quoting (removed bash-style `\"` escapes) (`27eff88`).
- Agent timeouts for local LM Studio runs: added configurable `LLM_TIMEOUT_SECONDS` (default `180s`, up from hardcoded `60s`) and `LLM_MAX_RETRIES` (default `1`) in `src/config.py`, `src/llm/provider.py`, `src/server.py`, and `.env.example`; bumped `TOOL_TIMEOUT_SECONDS` default from `15s` to `30s` (helps first-run embedding/model loads and slow web fetches); improved LLM timeout error hint in `src/agent/loop.py` (`d5d7093`).
- Multi-agent (`Planner -> Researcher -> Writer`) LM Studio reliability: optimized and compacted inter-stage handoffs (trimmed planner history, cleaned/bounded plans, plain-text compacted tool evidence instead of raw JSON dumps, deduplicated/budgeted writer findings that shrink on retry); added built-in stage retry logic (max 2 retries = 3 total attempts) emitting `thinking` events while retrying and `error` only after both retries fail; updated `web/app.js` to display active `processing (retry X/Y)` status while retrying.

## [0.2.1] — One-Click Launchers (`76afc61`)

### Added
- `start.sh` for Linux/macOS terminals (auto-creates `.venv`, installs/syncs deps via `.deps_stamp`, ensures `.env`, checks LM Studio reachability, auto-opens browser, runs `uvicorn`).
- `start.command` macOS double-clickable wrapper delegating to `start.sh`.
- `start.bat` Windows double-clickable launcher.
- One-Click Start instructions in `README.md`.

## [0.2.0] — v2 Production Capstone Extensions (`2901b7e`)

### Added
- Persistent SQLite conversation memory (`SQLiteMemory`) and structured notes (`NotesStore`) in `src/memory/sqlite_store.py`.
- Note tools (`save_note`, `search_notes`, `list_notes`) in `src/tools/notes_tools.py`.
- Local file RAG pipeline (`pypdf`/MD/TXT loader + overlapping chunker in `src/rag/ingestion.py`, lazy `sentence-transformers` + persistent ChromaDB in `src/rag/vector_store.py`, `search_documents` tool in `src/tools/rag_tools.py`).
- Multi-agent orchestrator (**Planner → Researcher → Writer**) in `src/agent/multi_agent.py`.
- Unified `AgentEngine` adapter (`src/engines/base.py`, `factory.py`) with `LangGraphEngine` and `PydanticAIEngine`.
- SQLite `TraceStore` (`src/tracing/store.py`) and rule-based evaluation suite + CLI (`src/evals/`).
- v2 REST API endpoints (`/api/engines`, `/api/sessions*`, `/api/notes*`, `/api/rag/*`, `/api/traces*`) and `engine` selection on `POST /api/chat`.
- Header Engine Selector, agent role badges in trace cards, and 4-tab Workspace Drawer (Sessions, Notes, Knowledge/RAG, Traces) in `web/`.
- Interactive HTML learning portal Chapters 07–11 (`docs/chapters/07-*` through `11-*`), updated `docs/index.html`, and synced sidebars across Chapters 01–06.
- 5 new offline test modules (`tests/test_sqlite_memory_notes.py`, `tests/test_rag.py`, `tests/test_multi_agent_and_engines.py`, `tests/test_tracing_and_evals.py`, `tests/test_server_v2.py`).

### Fixed
- Updated `TOTAL_CHAPTERS = 11` in `docs/assets/app.js` so the progress bar matches Chapters 01–11.
- Isolated SQLite test sessions in `tests/test_server.py` so repeated test runs stay deterministic.
- Formatted 2 test files to pass `ruff format --check`.

### Verified
- `pytest -v`: **75 passed, 0 failed, 0 skipped**.
- `ruff check src tests` & `ruff format --check src tests`: **passed (42 files)**.
- All 19 HTTP/static/portal routes verified returning HTTP 200.

## [0.1.0] — v1 Core Research Agent (`3e09f23`)

### Added
- Project scaffold (`.gitignore`, `.env.example`, `requirements.txt`, `pyproject.toml`, `README.md`).
- Core agent layer (`src/config.py`, `src/llm/provider.py`, `src/memory/conversation.py`, `src/agent/events.py`, `src/agent/loop.py`).
- Tool registry & free web research tools (`src/tools/registry.py`, `web_search.py`, `web_fetch.py`).
- FastAPI SSE server (`src/server.py`).
- Zero-build browser chat UI with collapsible live trace panel (`web/`).
- Multi-page interactive HTML capstone learning portal Chapters 01–06 (`docs/`).
- Offline `pytest` suite (`43 passed`).
