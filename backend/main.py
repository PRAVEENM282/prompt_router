"""FastAPI entrypoint for Prompt Router backend."""

from __future__ import annotations

import json
import os
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.cache import cache_size
from backend.models import AnalyticsResponse, ChatRequest, ChatResponse, HealthResponse
from backend.router import LOG_FILE, classify_intent, route_and_respond, route_and_stream

app = FastAPI(title="Prompt Router API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_sessions: dict[str, list[dict]] = {}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model=os.getenv("ROUTER_MODEL", "gpt-4o-mini"),
        cache_size=cache_size(),
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or str(uuid.uuid4())
    history = _sessions.get(session_id, [])
    intent_info = await classify_intent(req.message, req.model)
    response_text, cached = await route_and_respond(
        req.message, intent_info, history=history if history else None, model=req.model
    )
    updated = history + [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": response_text},
    ]
    _sessions[session_id] = updated[-20:]
    return ChatResponse(
        session_id=session_id,
        intent=str(intent_info["intent"]),
        confidence=float(intent_info["confidence"]),
        response=response_text,
        cached=cached,
    )


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    session_id = req.session_id or str(uuid.uuid4())
    history = _sessions.get(session_id, [])
    intent_info = await classify_intent(req.message, req.model)

    async def event_stream():
        meta = json.dumps(
            {
                "type": "meta",
                "session_id": session_id,
                "intent": str(intent_info["intent"]),
                "confidence": float(intent_info["confidence"]),
            }
        )
        yield f"data: {meta}\n\n"
        tokens: list[str] = []
        async for token in route_and_stream(
            req.message, intent_info, history=history if history else None, model=req.model
        ):
            tokens.append(token)
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        full_response = "".join(tokens)
        _sessions[session_id] = (
            history
            + [{"role": "user", "content": req.message}, {"role": "assistant", "content": full_response}]
        )[-20:]
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/session/{session_id}", tags=["Session"])
async def get_session(session_id: str) -> dict:
    history = _sessions.get(session_id, [])
    return {"session_id": session_id, "turns": len(history) // 2, "history": history}


@app.delete("/session/{session_id}", tags=["Session"])
async def clear_session(session_id: str) -> dict:
    _sessions.pop(session_id, None)
    return {"cleared": session_id}


@app.get("/logs", tags=["Observability"])
async def get_logs(limit: int = 100) -> list[dict]:
    return _load_log_entries()[-limit:]


@app.get("/analytics", response_model=AnalyticsResponse, tags=["Observability"])
async def analytics(limit: int = 50) -> AnalyticsResponse:
    entries = _load_log_entries()
    if not entries:
        return AnalyticsResponse(total_requests=0, intent_counts={}, avg_confidence=0.0, recent_entries=[])
    intent_counts: dict[str, int] = {}
    confidences: list[float] = []
    for e in entries:
        key = str(e.get("intent", "unknown"))
        intent_counts[key] = intent_counts.get(key, 0) + 1
        confidences.append(float(e.get("confidence", 0.0)))
    return AnalyticsResponse(
        total_requests=len(entries),
        intent_counts=intent_counts,
        avg_confidence=round(sum(confidences) / len(confidences), 3),
        recent_entries=entries[-limit:],
    )


def _load_log_entries() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    out: list[dict] = []
    with LOG_FILE.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out

