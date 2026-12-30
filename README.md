# AI Agent Builder — Local-First Research Agent Capstone (v1 + v2)

A personal productivity & research AI agent **built from scratch in Python**, powered by a **multi-model, local-first** adapter (configured for **LM Studio** by default), paired with a lightweight live-streaming web UI and an **11-chapter interactive HTML capstone learning portal** (`docs/`).

## Features

### v1 — Core Agent (From Scratch)
- **From-scratch agent loop** (`src/agent/loop.py`): ReAct / OpenAI tool-calling loop with max step caps, per-tool timeouts, error recovery, and graceful fallback summaries.
- **Multi-model, local-first** (`src/llm/provider.py`): Works out of the box with **LM Studio** (`http://localhost:1234/v1`) and switches easily to Ollama, OpenAI, Gemini, or any OpenAI-compatible endpoint.
- **Free web research tools** (`src/tools/`):
  - `web_search` — free DuckDuckGo search via `ddgs` (no API key required).
  - `web_fetch` — clean article extraction via `httpx` + `trafilatura` (with BeautifulSoup fallback) and safe context truncation.
- **Live observability web UI** (`web/`): Clean browser chat interface streaming step-by-step tool calls, reasoning, timing, and structured Markdown answers with clickable citations via Server-Sent Events (SSE).

### v2 — Production Capstone Extensions
- **Persistent SQLite Memory & Research Notes** (`src/memory/sqlite_store.py`, `src/tools/notes_tools.py`): Durable per-session chat history with auto-titles plus `save_note`, `search_notes`, and `list_notes` tools.
- **Local File RAG (ChromaDB + sentence-transformers)** (`src/rag/`, `src/tools/rag_tools.py`): Ingest `.pdf`, `.md`, and `.txt` files, chunk with overlap, embed locally with `all-MiniLM-L6-v2`, store in persistent ChromaDB, and query via `search_documents`.
- **Multi-Agent Workflow** (`src/agent/multi_agent.py`): Role-based **Planner → Researcher → Writer** orchestrator streaming agent-attributed trace events (`planner`, `researcher`, `writer`).
- **Tracing & Automated Evaluations** (`src/tracing/store.py`, `src/evals/`): SQLite trace store capturing latency, tokens, steps, tool calls, and full event timelines, plus a deterministic evaluation suite & CLI (`python -m src.evals.cli`).
- **Framework Comparison Mode** (`src/engines/`): Unified `AgentEngine` interface allowing instant switching in the UI or config between `scratch`, `multi_agent`, **LangGraph** (`StateGraph`), and **PydanticAI** (`Agent`).
- **Workspace Drawer UI** (`web/`): Switch engines, browse/switch SQLite sessions, manage notes, upload RAG documents, and inspect trace timelines directly in the browser.
- **Interactive HTML Learning Portal** (`docs/`): 11-chapter capstone textbook served at `/learn/` with SVG architecture diagrams, annotated code walkthroughs, copy buttons, light/dark toggle, persistent checklists, and 33 interactive quiz checks.

## Quick Start (One-Click or Manual)

### One-Click Start
- **macOS:** Double-click `start.command` (or run `./start.sh` in Terminal)
- **Linux:** Run `./start.sh`
- **Windows:** Double-click `start.bat`

The launcher automatically creates `.venv`, installs dependencies on first run, copies `.env.example` → `.env`, checks if LM Studio is reachable, opens `http://127.0.0.1:8000/`, and starts the server. Set `NO_OPEN=1` if you don't want it to auto-open a browser tab.

### Manual Setup (Python `venv`)

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env if needed (defaults to LM Studio at http://localhost:1234/v1)

# 4. Start LM Studio's Local Server
# Load a tool-calling capable model (e.g., qwen2.5-7b-instruct or llama-3.1-8b-instruct)
# and start the server on port 1234.

# 5. Run the app
uvicorn src.server:app --reload --host 127.0.0.1 --port 8000
```

Then open:
- **Chat UI + Workspace Drawer:** `http://127.0.0.1:8000/`
- **Interactive Learning Portal (11 Chapters):** `http://127.0.0.1:8000/learn/`
- **API Swagger Docs:** `http://127.0.0.1:8000/api/docs`

## Running Tests & Evaluations

```bash
# Run offline unit & API test suite
pytest -v

# Run automated evaluation suite against a configured engine
python -m src.evals.cli --engine scratch --dataset src/evals/dataset.json
```

## Project Structure

```text
ai-agent-builder/
├── .env.example
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── config.py             # Pydantic settings (model, guardrails, v2 stores, engine)
│   ├── llm/provider.py       # Multi-model OpenAI-compatible client (LM Studio default)
│   ├── memory/
│   │   ├── conversation.py   # BaseMemory interface + short-term in-memory store
│   │   └── sqlite_store.py   # SQLiteMemory + NotesStore
│   ├── rag/
│   │   ├── ingestion.py      # PDF/MD/TXT loader + overlapping chunker
│   │   └── vector_store.py   # ChromaDB + sentence-transformers RAG store
│   ├── tools/
│   │   ├── registry.py       # @register decorator & JSON schema generator
│   │   ├── web_search.py     # Free DuckDuckGo search tool
│   │   ├── web_fetch.py      # Clean web page text extractor
│   │   ├── notes_tools.py    # save_note, search_notes, list_notes
│   │   └── rag_tools.py      # search_documents
│   ├── agent/
│   │   ├── events.py         # Structured trace events for UI & tracing
│   │   ├── loop.py           # From-scratch tool-calling loop + guardrails
│   │   └── multi_agent.py    # Planner → Researcher → Writer orchestrator
│   ├── engines/
│   │   ├── base.py           # AgentEngine ABC + ScratchEngine
│   │   ├── langgraph_engine.py
│   │   ├── pydantic_ai_engine.py
│   │   └── factory.py        # Engine registry & availability checks
│   ├── tracing/store.py      # SQLite TraceStore + transparent stream wrapper
│   ├── evals/                # Evaluator, sample dataset.json, and CLI
│   └── server.py             # FastAPI backend (SSE + v2 Workspace API + static mounts)
├── web/                      # Browser chat UI + 4-tab Workspace Drawer
├── docs/                     # 11-chapter interactive HTML capstone portal
└── tests/                    # Offline pytest suite (v1 + v2)
```

## Project Context & Living Docs

Keep these files up to date with every change to the application:
- [`CONTEXT.md`](CONTEXT.md) — Design decisions, tech stack, conventions, and verification baseline
- [`PROJECT_MAP.md`](PROJECT_MAP.md) — Mermaid architecture diagram, file map, and HTTP route table
- [`PLAN.md`](PLAN.md) — Completed milestones, v3 backlog, and update checklist
- [`CHANGELOG.md`](CHANGELOG.md) — Commit-by-commit release history
