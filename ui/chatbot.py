"""
Valura QA Copilot — Streamlit Chat UI

Run:
    streamlit run ui/chatbot.py

Requires the FastAPI backend to be running at http://localhost:8000
"""
import time
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE = "https://valura-qa-copilot-backend.onrender.com"
CHAT_URL   = f"{API_BASE}/chat"
STREAM_URL = f"{API_BASE}/chat/stream"
HEALTH_URL = f"{API_BASE}/health"

PAGE_TITLE  = "Valura QA Copilot"
PAGE_ICON   = "🤖"
BOT_AVATAR  = "🤖"
USER_AVATAR = "👤"

FALLBACK_MSG = "No relevant context found in Valura knowledge base."

# ---------------------------------------------------------------------------
# Page setup — must be the very first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — ChatGPT-style bubbles
# ---------------------------------------------------------------------------

st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] {
    background-color: #0f0f0f;
}
[data-testid="stSidebar"] {
    background-color: #1a1a1a;
}

/* ── Chat message bubbles ── */
.user-bubble {
    background: #2b5ee8;
    color: #ffffff;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0 6px 15%;
    text-align: left;
    line-height: 1.5;
    font-size: 0.95rem;
}
.bot-bubble {
    background: #1e1e1e;
    color: #e8e8e8;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 6px 15% 6px 0;
    text-align: left;
    line-height: 1.6;
    font-size: 0.95rem;
    border: 1px solid #2a2a2a;
}
.bot-bubble.fallback {
    color: #f59e0b;
    border-color: #78350f;
    background: #1c1300;
}
.bot-bubble.error {
    color: #f87171;
    border-color: #7f1d1d;
    background: #1c0000;
}

/* ── Timestamps ── */
.msg-meta {
    font-size: 0.72rem;
    color: #666;
    margin: 2px 4px 10px 4px;
}
.msg-meta.right { text-align: right; }
.msg-meta.left  { text-align: left; }

/* ── Avatar labels ── */
.avatar-row {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 2px;
    font-size: 0.78rem;
    color: #888;
}
.avatar-row.right { flex-direction: row-reverse; }

/* ── Source pills ── */
.source-pill {
    display: inline-block;
    background: #1e3a5f;
    color: #93c5fd;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.72rem;
    margin: 3px 3px 0 0;
}

/* ── Typing indicator ── */
@keyframes blink {
    0%,80%,100% { opacity: 0; }
    40%         { opacity: 1; }
}
.typing span {
    display: inline-block;
    width: 8px; height: 8px;
    margin: 0 2px;
    background: #888;
    border-radius: 50%;
    animation: blink 1.4s infinite;
}
.typing span:nth-child(2) { animation-delay: 0.2s; }
.typing span:nth-child(3) { animation-delay: 0.4s; }

/* ── Input bar ── */
[data-testid="stChatInput"] textarea {
    background-color: #1e1e1e !important;
    color: #f0f0f0 !important;
    border: 1px solid #333 !important;
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        "messages":      [],   # list of {"role", "content", "sources", "ts"}
        "backend_ok":    None, # None = unchecked, True/False
        "use_streaming": True,
        "session_id":    "",   # server-side memory session ID
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_state()

# ---------------------------------------------------------------------------
# Backend health check
# ---------------------------------------------------------------------------

def _check_backend() -> bool:
    try:
        r = requests.get(HEALTH_URL, timeout=3)
        return r.status_code == 200
    except requests.exceptions.ConnectionError:
        return False

# ---------------------------------------------------------------------------
# API call helpers
# ---------------------------------------------------------------------------

def _call_chat(query: str, top_k: int, score_threshold: float, session_id: str) -> dict:
    """Call POST /chat and return the parsed JSON response."""
    payload = {
        "query":            query,
        "top_k":            top_k,
        "score_threshold":  score_threshold,
        "session_id":       session_id,
    }
    response = requests.post(CHAT_URL, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def _stream_chat(query: str, top_k: int, score_threshold: float, session_id: str):
    """
    Generator that yields text tokens from POST /chat/stream.
    Each SSE event arrives as  b'data: <token>\\n\\n'
    Stops on the [DONE] sentinel.
    """
    payload = {
        "query":            query,
        "top_k":            top_k,
        "score_threshold":  score_threshold,
        "session_id":       session_id,
    }
    with requests.post(
        STREAM_URL, json=payload, stream=True, timeout=120
    ) as resp:
        resp.raise_for_status()
        # Capture session_id from response headers
        new_session_id = resp.headers.get("X-Session-Id", "")
        if new_session_id:
            st.session_state.session_id = new_session_id
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data: "):
                continue
            token = line[6:]   # strip "data: "
            if token == "[DONE]":
                return
            if token.startswith("[ERROR]"):
                raise RuntimeError(token[7:].strip())
            yield token

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"## {PAGE_ICON} {PAGE_TITLE}")
    st.markdown("*RAG-powered QA assistant*")
    st.divider()

    # Backend status
    if st.button("🔄 Check backend", use_container_width=True):
        st.session_state.backend_ok = _check_backend()

    if st.session_state.backend_ok is True:
        st.success("Backend online ✅", icon="🟢")
    elif st.session_state.backend_ok is False:
        st.error("Backend offline ❌\nStart the server:\n`uvicorn app.main:app --reload`", icon="🔴")
    else:
        st.info("Click 'Check backend' to verify connection.", icon="ℹ️")

    st.divider()

    # Retrieval settings
    st.markdown("#### ⚙️ Retrieval Settings")
    top_k = st.slider("Top-K chunks", min_value=1, max_value=20, value=5)
    score_threshold = st.slider("Score threshold", min_value=0.0, max_value=1.0, value=0.3, step=0.05)

    st.divider()

    # Streaming toggle
    st.markdown("#### 📡 Response Mode")
    use_streaming = st.toggle("Stream response", value=st.session_state.use_streaming)
    st.session_state.use_streaming = use_streaming
    st.caption("Streaming shows tokens as they arrive.")

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = ""   # also reset server-side memory
        st.rerun()

    st.divider()
    st.caption("Powered by Gemini · ChromaDB · LangChain")
    if st.session_state.session_id:
        st.caption(f"Session: `{st.session_state.session_id[:16]}…`")

# ---------------------------------------------------------------------------
# Main area — header
# ---------------------------------------------------------------------------

st.markdown(f"### {PAGE_ICON} {PAGE_TITLE}")
st.caption("Ask anything about your QA knowledge base.")
st.divider()

# ---------------------------------------------------------------------------
# Chat history display
# ---------------------------------------------------------------------------

def _format_for_markdown(text: str) -> str:
    """
    Convert structured QA template output to properly rendered markdown.

    The LLM outputs field labels like:
        Title: ...\nDescription: ...\nSteps: ...\n

    This converts each field label to a bold markdown heading on its own line
    so Streamlit renders them with proper line breaks.
    """
    import re

    # Known template field labels — bold them and ensure they start on a new line
    field_labels = [
        "Title", "Description", "Environment", "Preconditions",
        "Steps", "Steps to Reproduce", "Expected Result", "Actual Result",
        "Severity", "Priority", "Issue Type", "Test Data", "Type",
        "Positive Scenarios", "Negative Scenarios", "Edge Cases",
        "Boundary Conditions", "Task Title", "Tags",
    ]

    # Sort by length descending so "Steps to Reproduce" matches before "Steps"
    field_labels.sort(key=len, reverse=True)

    # Ensure each field label is on its own line and bolded
    for label in field_labels:
        # Match "Label:" at start of line or after a newline, with optional spaces
        text = re.sub(
            rf'(?m)^\s*({re.escape(label)})\s*:',
            rf'\n**\1:**',
            text,
        )

    # Clean up: collapse 3+ consecutive newlines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Convert separator lines (────) to markdown horizontal rules
    text = re.sub(r'[─\-]{4,}', '\n---', text)

    return text.strip()


def _ts() -> str:
    return time.strftime("%H:%M")


def _render_message(msg: dict):
    role    = msg["role"]
    content = msg["content"]
    sources = msg.get("sources", [])
    ts      = msg.get("ts", "")

    if role == "user":
        st.markdown(
            f'<div class="avatar-row right">{USER_AVATAR} <span>You</span></div>'
            f'<div class="user-bubble">{content}</div>'
            f'<div class="msg-meta right">{ts}</div>',
            unsafe_allow_html=True,
        )
    else:
        is_fallback = content.strip() == FALLBACK_MSG
        is_error    = content.startswith("⚠️")
        bubble_cls  = "bot-bubble fallback" if is_fallback else ("bot-bubble error" if is_error else "bot-bubble")

        # Render markdown inside the bubble via st.markdown
        st.markdown(
            f'<div class="avatar-row left">{BOT_AVATAR} <span>Valura QA Copilot</span></div>',
            unsafe_allow_html=True,
        )
        with st.container():
            st.markdown(_format_for_markdown(content))

        # Source pills
        if sources:
            pills_html = "".join(
                f'<span class="source-pill">📄 {s}</span>' for s in sources
            )
            st.markdown(f'<div style="margin:4px 0 2px">{pills_html}</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="msg-meta left">{ts}</div>', unsafe_allow_html=True)


# Render all historical messages
for msg in st.session_state.messages:
    _render_message(msg)

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

if prompt := st.chat_input("Ask a QA question…"):

    # Check backend on first message
    if st.session_state.backend_ok is None:
        st.session_state.backend_ok = _check_backend()
    if not st.session_state.backend_ok:
        st.error("Backend is not running. Start the server first:\n`uvicorn app.main:app --reload`")
        st.stop()

    # Store user message
    user_msg = {"role": "user", "content": prompt, "sources": [], "ts": _ts()}
    st.session_state.messages.append(user_msg)
    _render_message(user_msg)

    # ---------------------------------------------------------------------------
    # Bot response
    # ---------------------------------------------------------------------------
    with st.empty():
        # Typing indicator while waiting
        st.markdown(
            '<div class="bot-bubble"><div class="typing">'
            '<span></span><span></span><span></span>'
            '</div></div>',
            unsafe_allow_html=True,
        )

        answer  = ""
        sources = []
        error   = False

        try:
            if st.session_state.use_streaming:
                # ── Streaming mode ────────────────────────────────────
                full_text = ""
                stream_placeholder = st.empty()

                for token in _stream_chat(
                    prompt, top_k, score_threshold,
                    st.session_state.session_id
                ):
                    full_text += token
                    stream_placeholder.markdown(
                        f'<div class="avatar-row left">{BOT_AVATAR} <span>Valura QA Copilot</span></div>',
                        unsafe_allow_html=True,
                    )
                    stream_placeholder.markdown(_format_for_markdown(full_text) + " ▌")

                answer = full_text.strip()
                stream_placeholder.empty()

            else:
                # ── Non-streaming mode ───────────────────────────────
                data    = _call_chat(prompt, top_k, score_threshold, st.session_state.session_id)
                answer  = data.get("answer", "").strip()
                # Update session_id from response so next turn links to same memory
                new_sid = data.get("session_id", "")
                if new_sid:
                    st.session_state.session_id = new_sid
                # Show detected intent as a small badge above the answer
                intent_label = data.get("intent_label", "")
                if intent_label and intent_label != "QA Answer":
                    answer = f"**🎯 {intent_label}**\n\n{answer}"
                sources = []

        except requests.exceptions.ConnectionError:
            answer = "⚠️ Cannot connect to the backend. Is the server running?"
            error  = True
            st.session_state.backend_ok = False
        except requests.exceptions.Timeout:
            answer = "⚠️ Request timed out. The LLM took too long to respond."
            error  = True
        except requests.exceptions.HTTPError as e:
            answer = f"⚠️ API error {e.response.status_code}: {e.response.text[:200]}"
            error  = True
        except Exception as e:
            answer = f"⚠️ Unexpected error: {e}"
            error  = True

    # Store and render the bot reply
    bot_msg = {
        "role":    "assistant",
        "content": answer,
        "sources": sources,
        "ts":      _ts(),
    }
    st.session_state.messages.append(bot_msg)
    _render_message(bot_msg)
    st.rerun()
