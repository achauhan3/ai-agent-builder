# Project Plan & Roadmap (`ai-agent-builder`)

Tracks completed milestones, active work, and future enhancement ideas.  
Update statuses and append new items whenever a feature or refactor lands.

---

## Completed Milestones

### ✅ v1 — Core Local-First Research Agent (Commit `3e09f23`)
- [x] Interactive discovery Q&A and tech stack approval (LM Studio local-first, Python `venv`, from-scratch loop)
- [x] Repository scaffold (`.gitignore`, `.env.example`, `requirements.txt`, `pyproject.toml`, `README.md`)
- [x] Core agent layer (`config.py`, `llm/provider.py`, `memory/conversation.py`, `agent/events.py`, `agent/loop.py`)
- [x] Free web research tools (`registry.py`, `web_search.py`, `web_fetch.py`)
- [x] FastAPI SSE backend (`src/server.py`)
- [x] Lightweight browser chat UI with collapsible live trace panel (`web/`)
- [x] Multi-page HTML capstone learning portal — Chapters 01–06 (`docs/`)
- [x] Offline `pytest` suite (43/43 passing) + `ruff` lint/format checks

### ✅ v2 — Production Capstone Extensions (Commit `2901b7e`)
- [x] Persistent SQLite conversation memory & session management (`src/memory/sqlite_store.py`)
- [x] Structured research notes store & tools (`save_note`, `search_notes`, `list_notes`)
- [x] Local file RAG pipeline: `pypdf`/MD/TXT ingestion + `sentence-transformers` (`all-MiniLM-L6-v2`) + ChromaDB (`src/rag/`, `src/tools/rag_tools.py`)
- [x] Multi-agent orchestrator: **Planner → Researcher → Writer** (`src/agent/multi_agent.py`)
- [x] Unified `AgentEngine` adapter + **LangGraph** & **PydanticAI** comparison engines (`src/engines/`)
- [x] SQLite `TraceStore` + transparent `trace_stream()` wrapper (`src/tracing/store.py`)
- [x] Automated rule-based evaluation runner, sample dataset, and CLI (`src/evals/`)
- [x] v2 REST API routes + Engine Selector + 4-tab Workspace Drawer UI (`web/`)
- [x] HTML learning portal expanded to 11 chapters (Chapters 07–11, 33 interactive quizzes, `TOTAL_CHAPTERS = 11`)
- [x] Full dependency install in `.venv` + expanded offline `pytest` suite (**75/75 passing, 0 skipped**)

### ✅ Developer Experience — One-Click Launchers (Commit `76afc61`)
- [x] `start.sh` (Linux/macOS terminal), `start.command` (macOS double-click), `start.bat` (Windows double-click)
- [x] Auto-creates `.venv`, installs/syncs deps via `.deps_stamp`, copies `.env.example` → `.env`, checks LM Studio reachability, auto-opens browser

### ✅ Living Project Context & Documentation
- [x] `CONTEXT.md` (design decisions, conventions, baseline)
- [x] `PROJECT_MAP.md` (Mermaid architecture diagram, full file map, API route table)
- [x] `PLAN.md` (this roadmap and status tracker)
- [x] `CHANGELOG.md` (commit-by-commit release history)
- [x] Cross-linked from `README.md`

---

## Future Backlog (v3 Ideas — Not Started)

- [ ] **Streaming tokens in final answer:** Token-by-token streaming from LM Studio during the final synthesis step (instead of waiting for full answer text)
- [ ] **Human-in-the-loop approval mode:** Optional UI toggle to pause before executing `web_fetch`, `save_note`, or future write tools
- [ ] **Export conversations & notes:** One-click export of a research session or note collection to Markdown / PDF
- [ ] **LLM-as-a-Judge evals:** Optional secondary rubric scoring in `src/evals/evaluator.py` alongside deterministic keyword/citation checks
- [ ] **Side-by-side Engine Comparison UI:** Run the same prompt against two engines (e.g., `scratch` vs. `langgraph`) and compare latency, tokens, steps, and answers directly in the browser
- [ ] **GitHub Actions CI:** Run `ruff check`, `ruff format --check`, `node --check`, and offline `pytest` automatically on every push/PR
- [ ] **Chapter 12 (Optional):** Deployment, packaging, and local-model benchmarking notes (Qwen vs. Llama vs. Mistral tool-calling accuracy on 16–32 GB RAM)
- [ ] **Optional `PySocks` / warning cleanup:** Keep test output completely warning-free

---

## Update Workflow Checklist (For Every Future Change)

Whenever making an update to the repo:
1. Implement the change and add/update offline tests in `tests/`.
2. Run `.venv/bin/pytest -v`, `.venv/bin/ruff check src tests`, `.venv/bin/ruff format --check src tests`, and `node --check` on touched JS files.
3. Update `docs/` HTML learning portal if a user-facing concept, engine, or module changed.
4. Update `PROJECT_MAP.md`, `PLAN.md`, `CONTEXT.md` (if baseline/decisions changed), and `CHANGELOG.md`.
5. Commit with a clear conventional commit message and push to `origin/main`.
