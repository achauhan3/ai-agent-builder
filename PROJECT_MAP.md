# Project Map (`ai-agent-builder`)

A complete architectural map of files, modules, responsibilities, API routes, and data flows.  
Keep this file up to date whenever files, classes, tools, routes, or chapters are added, renamed, or removed.

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    UI["Browser UI (web/)<br/>Chat + Trace Panel + Workspace Drawer"] -->|POST /api/chat SSE| API["FastAPI Server (src/server.py)"]
    UI -->|REST /api/*| API
    LEARN["HTML Learning Portal (docs/)<br/>11 Chapters + Quizzes"] -.->|/learn/| API

    API --> TRACE["TraceStore (SQLite)"]
    TRACE --> ENGINE["AgentEngine Factory (src/engines/)"]

    ENGINE --> SCRATCH["ScratchEngine (ResearchAgent)"]
    ENGINE --> MULTI["MultiAgentOrchestrator<br/>Planner → Researcher → Writer"]
    ENGINE --> LG["LangGraphEngine (StateGraph)"]
    ENGINE --> PAI["PydanticAIEngine (Agent)"]

    SCRATCH & MULTI & LG & PAI --> LLM["LLMProvider (OpenAI-compatible)<br/>LM Studio / Ollama / OpenAI / Gemini"]
    SCRATCH & MULTI & LG & PAI --> TOOLS["ToolRegistry (src/tools/)"]
    SCRATCH & MULTI & LG & PAI --> MEM["BaseMemory<br/>InMemory / SQLiteMemory"]

    TOOLS --> WEB["web_search (ddgs) & web_fetch (httpx/trafilatura)"]
    TOOLS --> NOTES["save_note / search_notes / list_notes<br/>(NotesStore SQLite)"]
    TOOLS --> RAG["search_documents<br/>(VectorRAGStore ChromaDB + MiniLM)"]
```

---

## 2. Repository Layout & File Responsibilities

### Root Files & Launchers
| File | Purpose |
|---|---|
| `.env.example` | Environment template for LM Studio, guardrails, v2 stores, engine, and server |
| `.gitignore` | Ignores `.venv/`, `.env`, caches, and runtime `data/` |
| `pyproject.toml` | `pytest` config (`asyncio_mode = "auto"`, `asyncio_default_fixture_loop_scope = "function"`) and `ruff` rules |
| `requirements.txt` | All v1 + v2 Python dependencies |
| `start.sh` | One-click launcher for Linux/macOS (venv, deps stamp, `.env`, LM Studio check, auto-open browser, uvicorn) |
| `start.command` | macOS double-clickable wrapper delegating to `start.sh` |
| `start.bat` | Windows double-clickable one-click launcher |
| `README.md` | Quick-start guide, feature overview, and links to living docs |
| `CONTEXT.md` | Design decisions, conventions, and current verification baseline |
| `PROJECT_MAP.md` | This architectural file and route map |
| `PLAN.md` | Milestone status, completed updates log, and future backlog |
| `CHANGELOG.md` | Commit-by-commit release history |

### Backend Source (`src/`)
| File | Key Symbols | Responsibility |
|---|---|---|
| `src/config.py` | `Settings`, `get_settings()` | Pydantic settings loaded from `.env` (LLM, guardrails, SQLite/Chroma paths, engine, tracing) |
| `src/llm/provider.py` | `ToolCall`, `LLMResponse`, `LLMProvider` | OpenAI-compatible async client (`chat`, `list_models`, `health_check`) with safe JSON tool-arg recovery |
| `src/memory/conversation.py` | `BaseMemory`, `InMemoryConversation` | Abstract memory contract + bounded in-memory chat history with shallow-copy isolation |
| `src/memory/sqlite_store.py` | `SQLiteMemory`, `NotesStore` | Persistent SQLite sessions/messages (`list_sessions`, `delete_session`) and structured notes CRUD + search |
| `src/rag/ingestion.py` | `SUPPORTED_EXTENSIONS`, `DocumentChunk`, `load_text_from_file()`, `chunk_text()`, `ingest_file()` | Loads `.pdf` (`pypdf`), `.md`, `.txt`, splits with overlap, generates SHA-256 chunk IDs |
| `src/rag/vector_store.py` | `SentenceTransformerEmbedder`, `VectorRAGStore` | Lazy `all-MiniLM-L6-v2` embeddings + persistent ChromaDB cosine collection (`index_file`, `search`, `list_sources`, `delete_source`, `stats`) |
| `src/tools/registry.py` | `ToolSpec`, `build_parameters_schema()`, `ToolRegistry`, `create_default_registry()` | `@register` decorator, JSON Schema generation, sync/async dispatch, optional notes/RAG tool registration |
| `src/tools/web_search.py` | `search_web()` | Free DuckDuckGo search (`ddgs` with fallback import), normalized `{title, url, snippet}` |
| `src/tools/web_fetch.py` | `validate_url()`, `fetch_web_page()` | Scheme validation, async `httpx` fetch, MIME check, `trafilatura` + BeautifulSoup fallback, truncation |
| `src/tools/notes_tools.py` | `register_notes_tools()` | Registers `save_note`, `search_notes`, `list_notes` tools |
| `src/tools/rag_tools.py` | `register_rag_tools()` | Registers `search_documents` tool |
| `src/agent/events.py` | `AgentEvent`, `to_sse()` | Standard event schema (`thinking`, `tool_call`, `tool_result`, `final_answer`, `error`, `done`) & SSE encoder |
| `src/agent/loop.py` | `SYSTEM_PROMPT`, `ResearchAgent` | From-scratch ReAct/tool-calling loop with `max_steps`, timeouts, error recovery, citations, fallback summary |
| `src/agent/multi_agent.py` | `MultiAgentOrchestrator` | 3-stage **Planner → Researcher → Writer** pipeline with `data["agent"]` role tagging |
| `src/engines/base.py` | `AgentEngine`, `ScratchEngine` | Unified engine ABC and wrapper around `ResearchAgent` |
| `src/engines/langgraph_engine.py` | `LangGraphEngine` | `langgraph.graph.StateGraph` (`agent → tools → agent → END`) emitting `AgentEvent`s |
| `src/engines/pydantic_ai_engine.py` | `PydanticAIEngine` | `pydantic_ai.Agent` wrapper with `agent_override` support for offline tests |
| `src/engines/factory.py` | `ENGINE_METADATA`, `list_available_engines()`, `create_engine()` | Engine discovery (with import availability checks) and instantiation |
| `src/tracing/store.py` | `TraceStore` | SQLite `traces` & `trace_events` store + transparent async `trace_stream()` wrapper |
| `src/evals/evaluator.py` | `EvalCase`, `EvalResult`, `EvalSuiteResult`, `load_eval_cases()`, `score_response()`, `run_evals()` | Rule-based evaluation scoring (keywords, tools, citations, `max_steps`) |
| `src/evals/dataset.json` | 5 sample cases | Default research, comparison, RAG, notes, and synthesis eval dataset |
| `src/evals/cli.py` | `main()` | CLI runner (`python -m src.evals.cli --engine scratch --dataset src/evals/dataset.json`) |
| `src/server.py` | `app`, `ChatRequest`, `get_session()`, `get_registry()`, `get_rag_store()` | FastAPI backend serving REST API, SSE stream, `/learn/`, `/`, and `/api/docs` |

### Frontend UI (`web/`)
| File | Responsibility |
|---|---|
| `web/index.html` | App shell, header (LM Studio status, model & engine selectors, Workspace toggle, `/learn/` link), welcome starters, composer, 4-tab Workspace Drawer |
| `web/styles.css` | Dark/slate developer theme, trace cards, role badges (`Planner`/`Researcher`/`Writer`), Markdown typography, responsive drawer |
| `web/app.js` | Session persistence, `/api/health`/`/api/models`/`/api/engines` sync, chunked SSE parser, `AbortController`, safe Markdown rendering (`marked` + `DOMPurify` + offline fallback), Workspace CRUD for Sessions/Notes/RAG/Traces |

### Interactive HTML Capstone Portal (`docs/`)
| File | Topic |
|---|---|
| `docs/assets/style.css` | Shared light/dark docs theme, sidebar, callouts, SVG frames, quiz cards |
| `docs/assets/app.js` | Theme toggle, `localStorage` chapter progress (`TOTAL_CHAPTERS = 11`), copy buttons, quiz engine, mobile drawer |
| `docs/index.html` | Capstone overview, system SVG diagram, quick start, 11-chapter roadmap |
| `docs/chapters/01-foundations.html` | Agent vs. chatbot, `src/config.py`, project anatomy |
| `docs/chapters/02-llm-provider.html` | LM Studio multi-model `LLMProvider`, safe JSON parsing, `BaseMemory` |
| `docs/chapters/03-tools-and-schemas.html` | JSON Schema tool calling, `ToolRegistry`, `web_search`, `web_fetch` |
| `docs/chapters/04-agent-loop-and-guardrails.html` | From-scratch loop, `AgentEvent`/SSE, guardrails & citations |
| `docs/chapters/05-web-ui-and-streaming.html` | FastAPI SSE streaming & live trace UI |
| `docs/chapters/06-testing-and-next-steps.html` | Offline `pytest` testing, LM Studio troubleshooting, bridge to v2 |
| `docs/chapters/07-persistent-memory-and-notes.html` | `SQLiteMemory`, sessions, `NotesStore` & tools |
| `docs/chapters/08-local-rag-chromadb.html` | PDF/MD/TXT ingestion, chunking, `all-MiniLM-L6-v2` + ChromaDB |
| `docs/chapters/09-multi-agent-workflows.html` | Planner → Researcher → Writer orchestration |
| `docs/chapters/10-tracing-and-evals.html` | SQLite `TraceStore`, `trace_stream()`, rule-based evals & CLI |
| `docs/chapters/11-framework-comparison.html` | `AgentEngine` adapter, LangGraph vs. PydanticAI vs. from-scratch |

### Offline Test Suite (`tests/`)
| File | Coverage |
|---|---|
| `tests/test_config_and_memory.py` | `Settings` defaults/overrides, `InMemoryConversation` |
| `tests/test_llm_provider.py` | `LLMProvider.chat()` (text, tool calls, malformed JSON), `health_check()` |
| `tests/test_tools.py` | `ToolRegistry`, `validate_url`, `search_web`, `fetch_web_page` |
| `tests/test_agent_loop.py` | `to_sse()`, `ResearchAgent` loop, `max_steps` fallback, timeouts, error recovery |
| `tests/test_server.py` | v1 API routes (`/api/health`, `/api/models`, `/api/chat` SSE, reset) |
| `tests/test_sqlite_memory_notes.py` | `SQLiteMemory`, `NotesStore`, notes tools |
| `tests/test_rag.py` | `chunk_text`, `ingest_file`, `VectorRAGStore` (fake embeddings), `search_documents` |
| `tests/test_multi_agent_and_engines.py` | `MultiAgentOrchestrator`, `LangGraphEngine`, `PydanticAIEngine`, factory |
| `tests/test_tracing_and_evals.py` | `TraceStore`, `trace_stream()`, `load_eval_cases`, `score_response`, `run_evals` |
| `tests/test_server_v2.py` | v2 API routes (engines, sessions, notes CRUD, RAG upload/reject, traces) |

---

## 3. HTTP & Static Routes (`src/server.py`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Status, LM Studio health, registered tools, `max_steps`, active engine, memory backend, tracing flag |
| `GET` | `/api/models` | Default model, base URL, discovered models, reachability |
| `GET` | `/api/engines` | List of engines (`scratch`, `multi_agent`, `langgraph`, `pydantic_ai`) with availability |
| `POST` | `/api/chat` | SSE stream from selected engine (wrapped in `TraceStore.trace_stream` when enabled) |
| `POST` | `/api/sessions/{session_id}/reset` | Clears messages for a session |
| `GET` | `/api/sessions` | Lists persistent SQLite sessions |
| `GET` | `/api/sessions/{session_id}/messages` | Returns messages for a session |
| `DELETE` | `/api/sessions/{session_id}` | Deletes a session and removes from cache |
| `GET` | `/api/notes` | Lists or searches (`?q=`) saved notes |
| `POST` | `/api/notes` | Creates a note (201) |
| `DELETE` | `/api/notes/{note_id}` | Deletes a note (404 if missing) |
| `GET` | `/api/rag/sources` | Lists indexed ChromaDB sources and stats |
| `POST` | `/api/rag/upload` | Uploads & indexes `.pdf`, `.md`, or `.txt` (400 on unsupported extension) |
| `DELETE` | `/api/rag/sources/{source_name}` | Removes chunks for a source from ChromaDB |
| `GET` | `/api/traces` | Lists recent traces (`?limit=&engine=`) + summary stats |
| `GET` | `/api/traces/{trace_id}` | Full trace + ordered event timeline (404 if missing) |
| `GET` | `/api/docs` | FastAPI Swagger UI |
| `GET` | `/api/redoc` | FastAPI ReDoc |
| `GET` | `/learn/` | Interactive HTML Capstone Learning Portal (`docs/`) |
| `GET` | `/` | Browser Chat UI + Workspace Drawer (`web/`) |
