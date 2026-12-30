# AI Agent Builder — Local-First Research Agent Capstone

A personal productivity & research AI agent **built from scratch in Python**, powered by a **multi-model, local-first** adapter (configured for **LM Studio** by default), paired with a lightweight live-streaming web UI and a **multi-page interactive HTML capstone learning portal** (`docs/`).

## Features

- **From-scratch agent loop** (`src/agent/loop.py`): ReAct / OpenAI tool-calling loop with max step caps, per-tool timeouts, error recovery, and graceful fallback summaries.
- **Multi-model, local-first** (`src/llm/provider.py`): Works out of the box with **LM Studio** (`http://localhost:1234/v1`) and switches easily to Ollama, OpenAI, Gemini, or any OpenAI-compatible endpoint.
- **Free web research tools** (`src/tools/`):
  - `web_search` — free DuckDuckGo search via `ddgs` (no API key required).
  - `web_fetch` — clean article extraction via `httpx` + `trafilatura` (with BeautifulSoup fallback) and safe context truncation.
- **Live observability web UI** (`web/`): Clean browser chat interface streaming step-by-step tool calls, reasoning, timing, and structured Markdown answers with clickable citations via Server-Sent Events (SSE).
- **Interactive HTML Learning Portal** (`docs/`): Multi-page capstone textbook served at `/learn/` covering every step with architecture diagrams, code walkthroughs, interactive quizzes, and checklists.

## Quick Start (Python `venv`)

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
- **Chat UI:** `http://127.0.0.1:8000/`
- **Interactive Learning Portal:** `http://127.0.0.1:8000/learn/`
- **API Swagger Docs:** `http://127.0.0.1:8000/api/docs`

## Running Tests

```bash
pytest -v
```

## Project Structure

```text
ai-agent-builder/
├── .env.example
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── config.py             # Pydantic settings (model, guardrails, server)
│   ├── llm/provider.py       # Multi-model OpenAI-compatible client (LM Studio default)
│   ├── tools/
│   │   ├── registry.py       # @tool decorator & JSON schema generator
│   │   ├── web_search.py     # Free DuckDuckGo search tool
│   │   └── web_fetch.py      # Clean web page text extractor
│   ├── memory/conversation.py# BaseMemory interface + short-term in-memory store
│   ├── agent/
│   │   ├── events.py         # Structured trace events for UI & future evals
│   │   └── loop.py           # From-scratch tool-calling loop + guardrails
│   └── server.py             # FastAPI backend (SSE streaming + static UI & portal)
├── web/                      # Lightweight browser chat UI (HTML/CSS/JS)
├── docs/                     # Multi-page interactive HTML capstone portal
│   ├── index.html
│   ├── assets/
│   └── chapters/
└── tests/                    # Unit tests with mocked LLM & HTTP
```
