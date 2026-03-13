"""
Integration test suite for the Prompt Router API.

Run with:
    # Start the backend first:
    #   uvicorn backend.main:app --reload
    # Then in another terminal:
    python backend/test_router.py

Or with Docker:
    docker compose up -d
    python backend/test_router.py

Environment variables:
    BACKEND_URL  — defaults to http://localhost:8000
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time

import requests

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")
SEP = "─" * 72

# ---------------------------------------------------------------------------
# Test definitions
# ---------------------------------------------------------------------------

TEST_CASES: list[dict] = [
    {"label": "clear coding query",
     "message": "how do I sort a list of objects in Python by a specific attribute?",
     "expected_intent": "code"},
    {"label": "sql explanation",
     "message": "explain this sql query for me",
     "expected_intent": "code"},
    {"label": "clear data/stats query",
     "message": "what's the average of these numbers: 12, 45, 23, 67, 34?",
     "expected_intent": "data"},
    {"label": "clear writing query",
     "message": "This paragraph sounds awkward, can you help me improve it?",
     "expected_intent": "writing"},
    {"label": "clear career query",
     "message": "I'm preparing for a software engineering job interview, any tips?",
     "expected_intent": "career"},
    {"label": "vague improvement request",
     "message": "Help me make this better.",
     "expected_intent": "unclear"},
    {"label": "ambiguous mix (code + career)",
     "message": ("I need to write a function that returns a user's profile, "
                  "but I also need help with my resume."),
     "expected_intent": None},   # any non-crash is acceptable
    {"label": "nonsense / greeting",
     "message": "hey",
     "expected_intent": "unclear"},
    {"label": "poem request (unsupported domain)",
     "message": "Can you write me a poem about clouds?",
     "expected_intent": "unclear"},
    {"label": "rewrite sentence request",
     "message": "Rewrite this sentence to be more professional.",
     "expected_intent": "writing"},
    {"label": "career uncertainty",
     "message": "I'm not sure what to do with my career.",
     "expected_intent": "career"},
    {"label": "pivot table question",
     "message": "what is a pivot table",
     "expected_intent": "data"},
    {"label": "typo / casual coding",
     "message": "fxi thsi bug pls: for i in range(10) print(i)",
     "expected_intent": "code"},
    {"label": "cover letter structure",
     "message": "How do I structure a cover letter?",
     "expected_intent": "career"},
    {"label": "verbose writing feedback",
     "message": "My boss says my writing is too verbose.",
     "expected_intent": "writing"},
    {"label": "non-English input",
     "message": "¿Puedes ayudarme con mi currículum?",
     "expected_intent": None},   # may be 'career' or 'unclear'
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wait_for_backend(timeout: int = 30) -> None:
    """Block until /health responds or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{BACKEND}/health", timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    print(f"ERROR: Backend at {BACKEND} did not respond within {timeout}s.")
    sys.exit(1)


def _post_chat(message: str, session_id: str | None = None) -> dict:
    resp = requests.post(
        f"{BACKEND}/chat",
        json={"message": message, "session_id": session_id},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def _stream_chat(message: str) -> tuple[str, str, float]:
    """Returns (full_text, intent, confidence) via SSE stream."""
    full_text = ""
    intent = "unclear"
    confidence = 0.0
    with requests.post(
        f"{BACKEND}/chat/stream",
        json={"message": message},
        stream=True,
        timeout=60,
    ) as r:
        for raw_line in r.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8")
            if not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            if data["type"] == "meta":
                intent = data["intent"]
                confidence = data["confidence"]
            elif data["type"] == "token":
                full_text += data["content"]
    return full_text, intent, confidence


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

def run_tests() -> None:
    print(f"\n{'═' * 72}")
    print("  Prompt Router — API Integration Tests")
    print(f"  Backend: {BACKEND}")
    print(f"{'═' * 72}\n")

    _wait_for_backend()
    health = requests.get(f"{BACKEND}/health", timeout=3).json()
    print(f"Health: {health}\n{SEP}")

    passed = failed = skipped = 0

    for i, tc in enumerate(TEST_CASES, 1):
        label = tc["label"]
        message = tc["message"]
        expected = tc["expected_intent"]
        print(f"[{i}/{len(TEST_CASES)}] {label}")
        print(f"  INPUT : {message[:90]}")

        try:
            data = _post_chat(message)
            intent = data["intent"]
            confidence = data["confidence"]
            snippet = textwrap.shorten(data["response"], width=110, placeholder=" …")
            cached = data.get("cached", False)

            print(f"  INTENT: {intent}  |  CONF: {confidence:.2f}  |  CACHED: {cached}")
            print(f"  RESP  : {snippet}")

            if expected is None:
                status = "SKIP"
                skipped += 1
            elif intent == expected:
                status = "PASS ✓"
                passed += 1
            else:
                status = f"FAIL ✗  (expected '{expected}', got '{intent}')"
                failed += 1

        except Exception as exc:
            status = f"ERROR: {exc}"
            failed += 1

        print(f"  STATUS: {status}")
        print(SEP)

    # ── streaming smoke test ────────────────────────────────────────────────
    print("\n[STREAM] Smoke-testing /chat/stream …")
    try:
        text, s_intent, s_conf = _stream_chat("How do I open a file in Python?")
        assert len(text) > 10, "Stream returned empty response"
        assert s_intent in {"code", "data", "writing", "career", "unclear"}
        print(f"  INTENT: {s_intent}  |  CONF: {s_conf:.2f}")
        snippet = textwrap.shorten(text, width=110, placeholder=" …")
        print(f"  RESP  : {snippet}")
        print(f"  STATUS: PASS ✓")
        passed += 1
    except Exception as exc:
        print(f"  STATUS: FAIL ✗  ({exc})")
        failed += 1

    print(SEP)

    # ── analytics smoke test ────────────────────────────────────────────────
    print("\n[ANALYTICS] GET /analytics …")
    try:
        a = requests.get(f"{BACKEND}/analytics", timeout=5).json()
        print(f"  total_requests={a['total_requests']}  "
              f"avg_confidence={a['avg_confidence']:.2f}  "
              f"intents={a['intent_counts']}")
        print(f"  STATUS: PASS ✓")
        passed += 1
    except Exception as exc:
        print(f"  STATUS: FAIL ✗  ({exc})")
        failed += 1

    print(SEP)
    total = passed + failed
    print(f"\nResults: {passed}/{total} passed  |  {skipped} skipped\n")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    run_tests()
