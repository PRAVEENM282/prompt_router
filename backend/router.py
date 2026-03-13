"""Async intent classification and routing engine."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.cache import cache_get, cache_set
from backend.prompts import CLASSIFIER_SYSTEM_PROMPT, PERSONA_PROMPTS
from backend.llm_factory import LLMFactory

LOG_FILE = Path(os.getenv("LOG_FILE", "route_log.jsonl"))
CONFIDENCE_THRESHOLD = 0.60
VALID_INTENTS = frozenset({"code", "data", "writing", "career", "unclear"})
_FALLBACK: dict[str, object] = {"intent": "unclear", "confidence": 0.0}
CLARIFICATION_QUESTION = (
    "I’m not fully sure what you need yet. Are you asking for help with coding, "
    "data analysis, writing feedback, or career advice?"
)

logger = logging.getLogger(__name__)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(openai.RateLimitError),
    reraise=True,
)
async def classify_intent(message: str, model: str | None = None) -> dict[str, object]:
    model = model or os.getenv("ROUTER_MODEL", "gpt-4o-mini")
    cached = cache_get("classify", message, model)
    if cached is not None:
        return cached  # type: ignore[return-value]

    provider = os.getenv("LLM_PROVIDER", "openai")
    client = LLMFactory.get_client(provider)
    try:
        completion = await client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": message},
            ],
        )
        raw = completion.choices[0].message.content or ""
        
        # Strip potential markdown formatting from LLM output
        clean_json = raw.strip()
        if clean_json.startswith("```"):
            lines = clean_json.split("\n")
            if len(lines) >= 2:
                # Remove first line (e.g. ```json) and last line (```)
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].strip() == "```":
                    lines = lines[:-1]
                clean_json = "\n".join(lines).strip()
        
        try:
            result = json.loads(clean_json)
            intent = str(result.get("intent", "unclear")).lower().strip()
            if intent not in VALID_INTENTS:
                intent = "unclear"
            try:
                confidence = float(result.get("confidence", 0.0))
            except (ValueError, TypeError):
                confidence = 0.0
            output: dict[str, object] = {"intent": intent, "confidence": confidence}
            cache_set("classify", message, model, output)
            return output
        except json.JSONDecodeError as e:
            logger.error("JSONDecodeError on parsing Groq output. Raw: %r, Error: %s", clean_json, e)
            return dict(_FALLBACK)
    except openai.RateLimitError:
        raise
    except Exception as exc:
        logger.error("classify_intent error: %s", exc)
        return dict(_FALLBACK)


async def route_and_respond(
    message: str,
    intent_info: dict[str, object],
    history: list[dict] | None = None,
    model: str | None = None,
) -> tuple[str, bool]:
    model = model or os.getenv("ROUTER_MODEL", "gpt-4o-mini")
    intent, confidence = _resolve_intent(intent_info)
    if intent == "unclear":
        _log_entry(message, intent, confidence, CLARIFICATION_QUESTION)
        return CLARIFICATION_QUESTION, False

    system_prompt = PERSONA_PROMPTS[intent]

    if not history:
        cached = cache_get("respond", f"{intent}:{message}", model)
        if cached is not None:
            _log_entry(message, intent, confidence, str(cached))
            return str(cached), True

    provider = os.getenv("LLM_PROVIDER", "openai")
    messages = _build_messages(system_prompt, message, history)
    client = LLMFactory.get_client(provider)
    try:
        completion = await client.chat.completions.create(model=model, messages=messages)
        response = (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.error("route_and_respond error: %s", exc)
        response = "Sorry, an error occurred while generating a response."

    if not history:
        cache_set("respond", f"{intent}:{message}", model, response)
    _log_entry(message, intent, confidence, response)
    return response, False


async def route_and_stream(
    message: str,
    intent_info: dict[str, object],
    history: list[dict] | None = None,
    model: str | None = None,
) -> AsyncIterator[str]:
    model = model or os.getenv("ROUTER_MODEL", "gpt-4o-mini")
    intent, confidence = _resolve_intent(intent_info)
    if intent == "unclear":
        _log_entry(message, intent, confidence, CLARIFICATION_QUESTION)
        yield CLARIFICATION_QUESTION
        return

    system_prompt = PERSONA_PROMPTS[intent]
    provider = os.getenv("LLM_PROVIDER", "openai")
    messages = _build_messages(system_prompt, message, history)
    client = LLMFactory.get_client(provider)
    collected: list[str] = []
    try:
        stream = await client.chat.completions.create(model=model, messages=messages, stream=True)
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                collected.append(delta)
                yield delta
    except Exception:
        fallback = "Sorry, a streaming error occurred."
        collected.append(fallback)
        yield fallback
    _log_entry(message, intent, confidence, "".join(collected))


def _resolve_intent(intent_info: dict[str, object]) -> tuple[str, float]:
    intent = str(intent_info.get("intent", "unclear"))
    confidence = float(intent_info.get("confidence", 0.0))
    if confidence < CONFIDENCE_THRESHOLD:
        intent = "unclear"
    return intent, confidence


def _build_messages(system_prompt: str, message: str, history: list[dict] | None) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": system_prompt}]
    if history:
        msgs.extend(history[-20:])
    msgs.append({"role": "user", "content": message})
    return msgs





def _log_entry(user_message: str, intent: str, confidence: float, final_response: str) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_message": user_message,
        "intent": intent,
        "confidence": confidence,
        "final_response": final_response,
    }
    try:
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.error("Failed to write log entry: %s", exc)

