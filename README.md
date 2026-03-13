# 🧠 Prompt Router

Intent-based LLM routing system — classifies a user's message into an expert domain and routes it to a specialised AI persona.

## Architecture

```
User
 │  HTTP
 ▼
┌────────────────────────────────┐
│  Streamlit Frontend  :8501     │  Chat · Analytics · Logs
└──────────────┬─────────────────┘
               │ REST / SSE
┌──────────────▼─────────────────┐
│  FastAPI Backend     :8000     │  /chat  /chat/stream  /analytics  /logs
│  ┌────────────────────────┐    │
│  │  LRU Cache (256 slots) │    │  ← skip LLM for repeated queries
│  └────────────────────────┘    │
│  ┌────────────────────────┐    │
│  │  classify_intent()     │    │  ← GPT call → { intent, confidence }
│  │  route_and_respond()   │    │  ← GPT call with persona system prompt
│  │  route_and_stream()    │    │  ← streaming token generator
│  └────────────────────────┘    │
└──────────────┬─────────────────┘
               │ route_log.jsonl (Docker volume)
```

## Supported intents

| Intent    | Persona                                              |
|-----------|------------------------------------------------------|
| `code`    | Expert programmer — production-quality code          |
| `data`    | Data analyst — statistics, visualisation suggestions |
| `writing` | Writing coach — constructive feedback only           |
| `career`  | Career advisor — concrete, actionable steps          |
| `unclear` | Clarifier — polite disambiguation question           |

## Features

| Feature | Details |
|---|---|
| **FastAPI backend** | Async, typed, auto-docs at `/docs` |
| **Streamlit frontend** | Chat tab + Analytics tab + Logs tab |
| **Real-time streaming** | `/chat/stream` SSE endpoint, live token display in UI |
| **Session history** | Last 10 conversation turns sent as context |
| **LRU response cache** | 256-slot thread-safe cache; identical queries skip the LLM |
| **Retry + backoff** | Tenacity retries on rate-limit errors (3 attempts, exp backoff) |
| **Analytics dashboard** | Pie/bar charts, confidence trend graph, KPI cards |
| **Log viewer** | Filterable table of all logged requests |
| **Model selector** | Switch between `gpt-4o-mini`, `gpt-4o`, `gpt-4-turbo` at runtime |
| **Docker Compose** | One-command deployment with persistent log volume |

## Project structure

```
Prompt Router/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app
│   ├── router.py            # Async classify + route + stream logic
│   ├── prompts.py           # Classifier + persona prompts
│   ├── models.py            # Pydantic API models
│   ├── cache.py             # Thread-safe LRU cache
│   ├── test_router.py       # API integration tests
│   └── requirements-backend.txt
├── frontend/
│   ├── __init__.py
│   ├── app.py               # Streamlit UI
│   └── requirements-frontend.txt
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── .env.example
└── route_log.jsonl          # Auto-created on first request
```

## Quick start — Docker (recommended)

```bash
# 1. Copy and fill in your API key
cp .env.example .env
# Edit .env: set OPENAI_API_KEY=sk-...

# 2. Build and start both services
docker compose up --build

# 3. Open the UI
#    Frontend:  http://localhost:8501
#    API docs:  http://localhost:8000/docs
```

## Quick start — local (no Docker)

```bash
# Install backend dependencies
pip install -r backend/requirements-backend.txt

# Install frontend dependencies
pip install -r frontend/requirements-frontend.txt

# Set env vars (Windows PowerShell)
$env:OPENAI_API_KEY = "sk-..."

# Terminal 1 — start backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — start frontend
streamlit run frontend/app.py

# Terminal 3 — run integration tests (backend must be running)
python backend/test_router.py
```

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health + cache size |
| `POST` | `/chat` | Classify + respond (full response) |
| `POST` | `/chat/stream` | Classify + respond (SSE token stream) |
| `GET` | `/session/{id}` | Get conversation history |
| `DELETE` | `/session/{id}` | Clear conversation history |
| `GET` | `/analytics` | Aggregate stats from log |
| `GET` | `/logs` | Recent log entries |

Full interactive docs: **http://localhost:8000/docs**

### POST /chat — request body

```json
{
  "message": "how do I reverse a string in Python?",
  "session_id": "optional-uuid-for-history",
  "model": "gpt-4o-mini"
}
```

### POST /chat — response

```json
{
  "session_id": "abc-123",
  "intent": "code",
  "confidence": 0.97,
  "response": "```python\n...\n```",
  "cached": false
}
```

### SSE stream events (POST /chat/stream)

```
data: {"type":"meta",  "session_id":"...", "intent":"code", "confidence":0.97}
data: {"type":"token", "content":"Here"}
data: {"type":"token", "content":" is"}
...
data: {"type":"done"}
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI secret key |
| `ROUTER_MODEL` | `gpt-4o-mini` | Default model for both stages |
| `LOG_FILE` | `route_log.jsonl` | Path to JSONL log file |
| `BACKEND_URL` | `http://localhost:8000` | Used by the Streamlit frontend |

## Log format (`route_log.jsonl`)

Each line is a JSON object:

```json
{"timestamp":"2026-03-13T15:00:00+00:00","user_message":"how do i sort?","intent":"code","confidence":0.97,"final_response":"..."}
```

