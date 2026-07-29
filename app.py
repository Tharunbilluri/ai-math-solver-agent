"""Streamlit chat UI for the AI Math Solver Agent.

Talks to the FastAPI backend over HTTP (configured via ``API_BASE_URL``). Run
with:  ``streamlit run app.py``  (start the API first).

Features: chat interface, conversation history, graph display, step-by-step
explanations, copy-response button, and clear-chat button.
"""
from __future__ import annotations

import requests
import streamlit as st

from config import get_settings

settings = get_settings()
API = settings.api_base_url.rstrip("/")

st.set_page_config(page_title=settings.app_name, page_icon="🧮", layout="centered")


def _post(path: str, payload: dict) -> dict:
    # Local models can be slow, especially on the first (cold-load) request.
    resp = requests.post(f"{API}{path}", json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()


def _api_online() -> bool:
    try:
        requests.get(f"{API}/health", timeout=5).raise_for_status()
        return True
    except requests.RequestException:
        return False


# ---- Session state ----
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of dicts: role, content, image_path, steps

# ---- Sidebar ----
with st.sidebar:
    st.title("🧮 " + settings.app_name)
    st.caption(f"API: {API}")
    online = _api_online()
    if online:
        st.success("API online")
    else:
        st.error("API offline — start the backend")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown(
        "**Examples**\n\n"
        "- Differentiate x**3 + 2x\n"
        "- Solve x**2 - 5x + 6 = 0\n"
        "- Determinant of [[1,2],[3,4]]\n"
        "- Mean of 4, 8, 15, 16, 23, 42\n"
        "- Plot sin(x)"
    )

st.title("AI Math Solver Agent")

# ---- Render history ----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("steps"):
            with st.expander("Step-by-step"):
                for j, step in enumerate(msg["steps"], start=1):
                    st.markdown(f"**{j}.** {step}")
        if msg.get("image_path"):
            fname = msg["image_path"].split("/")[-1]
            st.image(f"{API}/assets/{fname}", caption="Generated plot")
        if msg["role"] == "assistant":
            with st.expander("📋 Copy response"):
                st.code(msg["content"], language=None)  # code block has a copy icon

# ---- Input ----
if prompt := st.chat_input("Ask a math question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Solving..."):
            try:
                data = _post("/solve", {"problem": prompt})
                reply = data.get("explanation") or data.get("result") or "No answer."
                if not data.get("success", True) and data.get("error"):
                    reply = f"⚠️ {data['error']}"
                st.markdown(reply)
                steps = data.get("steps") or []
                if steps:
                    with st.expander("Step-by-step"):
                        for j, step in enumerate(steps, start=1):
                            st.markdown(f"**{j}.** {step}")
                image_path = data.get("image_path")
                if image_path:
                    fname = image_path.split("/")[-1]
                    st.image(f"{API}/assets/{fname}", caption="Generated plot")
                with st.expander("📋 Copy response"):
                    st.code(reply, language=None)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "steps": steps,
                        "image_path": image_path,
                    }
                )
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
