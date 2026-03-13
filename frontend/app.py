"""
Prompt Router — Streamlit Frontend
====================================
"""

from __future__ import annotations

import json
import os
import uuid

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

INTENT_META: dict[str, dict] = {
    "code": {"emoji": "💻", "color": "#2ecc71"},
    "data": {"emoji": "📊", "color": "#3498db"},
    "writing": {"emoji": "✍️", "color": "#f1c40f"},
    "career": {"emoji": "🎯", "color": "#e67e22"},
    "unclear": {"emoji": "❓", "color": "#e74c3c"},
}

# Support a comma-separated list of models, falling back to ROUTER_MODEL or a hardcoded fallback
_env_models = os.getenv("SUPPORTED_MODELS")
if _env_models:
    SUPPORTED_MODELS = [m.strip() for m in _env_models.split(",")]
else:
    SUPPORTED_MODELS = [os.getenv("ROUTER_MODEL", "gpt-4o-mini")]

st.set_page_config(
    page_title="Prompt Router",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "model" not in st.session_state:
    st.session_state.model = SUPPORTED_MODELS[0]
if "streaming" not in st.session_state:
    st.session_state.streaming = True

with st.sidebar:
    st.title("🧠 Prompt Router")
    st.caption("Intent-based LLM routing system")
    st.divider()

    st.session_state.model = st.selectbox(
        "🤖 Model", SUPPORTED_MODELS, index=SUPPORTED_MODELS.index(st.session_state.model)
    )
    st.session_state.streaming = st.toggle("⚡ Streaming mode", value=st.session_state.streaming)

    st.divider()
    st.markdown("**Session**")
    st.code(st.session_state.session_id[:18] + "...", language=None)

    if st.button("🗑️ New conversation", use_container_width=True):
        try:
            requests.delete(f"{BACKEND_URL}/session/{st.session_state.session_id}", timeout=3)
        except Exception:
            pass
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=2).json()
        st.success(f"✅ Backend online — {health.get('model', '?')}")
        st.caption(f"Cache entries: {health.get('cache_size', '?')}")
    except Exception:
        st.error("❌ Backend offline")

tab_chat, tab_analytics, tab_logs = st.tabs(["💬 Chat", "📊 Analytics", "📋 Logs"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and "intent" in msg:
                col_resp, col_meta = st.columns([4, 1])
                with col_resp:
                    st.markdown(msg["content"])
                with col_meta:
                    _m = INTENT_META.get(msg["intent"], INTENT_META["unclear"])
                    st.markdown(
                        f"<div style='background:{_m['color']}22;border-left:4px solid {_m['color']};"
                        f"padding:6px 10px;border-radius:4px;font-size:0.85rem;'>"
                        f"{_m['emoji']} <b>{msg['intent'].upper()}</b></div>",
                        unsafe_allow_html=True,
                    )
                    st.progress(min(msg.get("confidence", 0.0), 1.0), text=f"{msg.get('confidence', 0):.0%} confidence")
                    if msg.get("cached"):
                        st.caption("⚡ cached")
            else:
                st.markdown(msg["content"])

    if prompt := st.chat_input("Ask something... (coding, data, writing, or career)"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            col_resp, col_meta = st.columns([4, 1])
            intent = "unclear"
            confidence = 0.0
            cached = False
            full_response = ""

            if st.session_state.streaming:
                with col_resp:
                    placeholder = st.empty()
                try:
                    with requests.post(
                        f"{BACKEND_URL}/chat/stream",
                        json={
                            "message": prompt,
                            "session_id": st.session_state.session_id,
                            "model": st.session_state.model,
                        },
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
                                full_response += data["content"]
                                placeholder.markdown(full_response + "▌")
                    placeholder.markdown(full_response)
                except Exception as e:
                    full_response = f"⚠️ Connection error: {e}"
                    placeholder.markdown(full_response)
            else:
                with col_resp:
                    with st.spinner("Thinking..."):
                        try:
                            resp = requests.post(
                                f"{BACKEND_URL}/chat",
                                json={
                                    "message": prompt,
                                    "session_id": st.session_state.session_id,
                                    "model": st.session_state.model,
                                },
                                timeout=60,
                            ).json()
                            full_response = resp.get("response", "")
                            intent = resp.get("intent", "unclear")
                            confidence = resp.get("confidence", 0.0)
                            cached = resp.get("cached", False)
                        except Exception as e:
                            full_response = f"⚠️ Error: {e}"
                    st.markdown(full_response)

            with col_meta:
                _m = INTENT_META.get(intent, INTENT_META["unclear"])
                st.markdown(
                    f"<div style='background:{_m['color']}22;border-left:4px solid {_m['color']};"
                    f"padding:6px 10px;border-radius:4px;font-size:0.85rem;margin-top:8px;'>"
                    f"{_m['emoji']} <b>{intent.upper()}</b></div>",
                    unsafe_allow_html=True,
                )
                st.progress(min(confidence, 1.0), text=f"{confidence:.0%} confidence")
                if cached:
                    st.caption("⚡ cached response")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_response,
                "intent": intent,
                "confidence": confidence,
                "cached": cached,
            }
        )

with tab_analytics:
    st.header("📊 Usage Analytics")
    if st.button("🔄 Refresh", key="refresh_analytics"):
        st.rerun()
    try:
        data = requests.get(f"{BACKEND_URL}/analytics?limit=200", timeout=5).json()
        if data["total_requests"] == 0:
            st.info("No requests logged yet. Start chatting to see analytics!")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Requests", data["total_requests"])
            k2.metric("Avg Confidence", f"{data['avg_confidence']:.0%}")
            k3.metric("Unique Intents", len(data["intent_counts"]))
            top_intent = max(data["intent_counts"], key=data["intent_counts"].get)
            k4.metric("Top Intent", f"{INTENT_META[top_intent]['emoji']} {top_intent}")

            df_counts = pd.DataFrame([{"Intent": k, "Count": v} for k, v in data["intent_counts"].items()])
            color_map = {k: v["color"] for k, v in INTENT_META.items()}
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    px.pie(
                        df_counts,
                        names="Intent",
                        values="Count",
                        title="Intent Distribution",
                        color="Intent",
                        color_discrete_map=color_map,
                        hole=0.4,
                    ),
                    use_container_width=True,
                )
            with c2:
                st.plotly_chart(
                    px.bar(
                        df_counts.sort_values("Count", ascending=True),
                        x="Count",
                        y="Intent",
                        orientation="h",
                        title="Requests per Intent",
                        color="Intent",
                        color_discrete_map=color_map,
                    ),
                    use_container_width=True,
                )
    except Exception as e:
        st.error(f"Could not load analytics: {e}")

with tab_logs:
    st.header("📋 Request Logs")
    if st.button("🔄 Refresh", key="refresh_logs"):
        st.rerun()
    try:
        logs = requests.get(f"{BACKEND_URL}/logs?limit=200", timeout=5).json()
        if not logs:
            st.info("No logs yet. Start chatting!")
        else:
            df = pd.DataFrame(logs)
            df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
            df["confidence"] = df["confidence"].apply(lambda x: f"{x:.0%}")
            df["user_message"] = df["user_message"].str[:80]
            df["final_response"] = df["final_response"].str[:120]
            st.dataframe(
                df[["timestamp", "intent", "confidence", "user_message", "final_response"]]
                .iloc[::-1]
                .reset_index(drop=True),
                use_container_width=True,
                height=500,
            )
    except Exception as e:
        st.error(f"Could not load logs: {e}")

