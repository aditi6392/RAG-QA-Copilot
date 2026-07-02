"""
Valura QA Copilot — Streamlit Chat UI  (v3)
============================================
- Proper Markdown rendering via st.markdown()
- QA fields: bold label on its own line, value on the next line
- Working Copy button (base64 JS, no template-literal corruption)
- Download .md button
- Streaming, auto-scroll, typing animation
- ChatGPT-style dark theme
"""
import base64
import re
import time
import urllib.parse
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE       = "https://rag-qa-copilot-backend.onrender.com"
CHAT_URL       = f"{API_BASE}/chat"
STREAM_URL     = f"{API_BASE}/chat/stream"
HEALTH_URL     = f"{API_BASE}/health"
PAGE_TITLE     = "Valura QA Copilot"
PAGE_ICON      = "🤖"
FALLBACK_MSG   = "No relevant context found in Valura knowledge base."

# QA template field labels — sorted longest-first to avoid partial matches
_QA_FIELDS = sorted([
    "Steps to Reproduce", "Expected Result", "Actual Result",
    "Boundary Conditions", "Positive Scenarios", "Negative Scenarios",
    "Edge Cases", "Issue Type", "Test Data", "Preconditions",
    "Description", "Environment", "Severity", "Priority",
    "Task Title", "Title", "Steps", "Type", "Tags",
], key=len, reverse=True)

# ---------------------------------------------------------------------------
# Page config  (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ── Root & layout ─────────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #212121;
    color: #ececec;
    font-family: "Söhne", ui-sans-serif, system-ui, -apple-system, sans-serif;
}
[data-testid="stSidebar"] {
    background-color: #171717;
    border-right: 1px solid #2a2a2a;
}
[data-testid="stSidebar"] * { color: #ececec !important; }

/* ── Main content area ─────────────────────────────────────────────────── */
.main .block-container {
    max-width: 860px;
    padding: 1.5rem 1rem 6rem 1rem;
    margin: 0 auto;
}

/* ── User message ──────────────────────────────────────────────────────── */
.user-msg-wrap {
    display: flex;
    justify-content: flex-end;
    margin: 1.2rem 0 0.4rem 0;
}
.user-bubble {
    background: #2f6feb;
    color: #ffffff;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    max-width: 75%;
    font-size: 1rem;
    line-height: 1.6;
    word-wrap: break-word;
}

/* ── Bot message ───────────────────────────────────────────────────────── */
.bot-msg-wrap {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin: 0.8rem 0;
}
.bot-avatar {
    font-size: 1.4rem;
    margin-top: 4px;
    flex-shrink: 0;
}
.bot-content {
    flex: 1;
    min-width: 0;
}
.bot-name {
    font-size: 0.78rem;
    font-weight: 600;
    color: #8e8ea0;
    margin-bottom: 4px;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}

/* ── Markdown inside bot response ──────────────────────────────────────── */
.bot-content p {
    font-size: 1rem;
    line-height: 1.75;
    margin: 0 0 0.75rem 0;
    color: #ececec;
}
.bot-content h1 { font-size: 1.5rem; font-weight: 700; margin: 1.2rem 0 0.5rem 0; color: #fff; }
.bot-content h2 { font-size: 1.25rem; font-weight: 600; margin: 1rem 0 0.4rem 0; color: #fff; }
.bot-content h3 { font-size: 1.05rem; font-weight: 600; margin: 0.8rem 0 0.3rem 0; color: #ddd; }
.bot-content strong { color: #fff; font-weight: 600; }
.bot-content em { color: #c9c9d3; font-style: italic; }

/* ── Lists ─────────────────────────────────────────────────────────────── */
.bot-content ul, .bot-content ol {
    padding-left: 1.5rem;
    margin: 0.4rem 0 0.8rem 0;
}
.bot-content li {
    font-size: 1rem;
    line-height: 1.7;
    margin: 0.15rem 0;
    color: #ececec;
}

/* ── Tables ─────────────────────────────────────────────────────────────── */
.bot-content table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.93rem;
    margin: 0.8rem 0;
    overflow-x: auto;
    display: block;
}
.bot-content th {
    background: #2a2a2a;
    color: #fff;
    padding: 8px 12px;
    text-align: left;
    border: 1px solid #3a3a3a;
    font-weight: 600;
}
.bot-content td {
    padding: 7px 12px;
    border: 1px solid #2e2e2e;
    color: #ddd;
    vertical-align: top;
}
.bot-content tr:nth-child(even) td { background: #1e1e1e; }

/* ── Code blocks ────────────────────────────────────────────────────────── */
.bot-content code {
    background: #1a1a1a;
    color: #e06c75;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 0.88em;
    font-family: "Fira Code", "Cascadia Code", monospace;
}
.bot-content pre {
    background: #1a1a1a;
    border: 1px solid #2e2e2e;
    border-radius: 8px;
    padding: 14px 16px;
    overflow-x: auto;
    margin: 0.8rem 0;
    position: relative;
}
.bot-content pre code {
    background: transparent;
    color: #abb2bf;
    padding: 0;
    font-size: 0.875rem;
    line-height: 1.6;
}

/* ── Blockquotes ────────────────────────────────────────────────────────── */
.bot-content blockquote {
    border-left: 3px solid #2f6feb;
    padding: 4px 0 4px 14px;
    margin: 0.6rem 0;
    color: #9e9ea8;
    font-style: italic;
}

/* ── Horizontal rule ───────────────────────────────────────────────────── */
.bot-content hr {
    border: none;
    border-top: 1px solid #2e2e2e;
    margin: 1rem 0;
}

/* ── QA field styling ──────────────────────────────────────────────────── */
.qa-field-block {
    margin: 0.9rem 0;
    padding: 0;
}
.qa-field-label {
    font-size: 0.78rem;
    font-weight: 700;
    color: #8e8ea0;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 3px;
}
.qa-field-value {
    font-size: 1rem;
    color: #ececec;
    line-height: 1.7;
    padding-left: 0;
}
.qa-section-divider {
    border-top: 1px solid #2a2a2a;
    margin: 0.6rem 0 0.8rem 0;
}

/* ── Action buttons (copy / download) ──────────────────────────────────── */
.action-bar {
    display: flex;
    gap: 8px;
    margin-top: 10px;
}
.action-btn {
    background: #2a2a2a;
    color: #9e9ea8;
    border: 1px solid #3a3a3a;
    border-radius: 6px;
    padding: 4px 12px;
    font-size: 0.78rem;
    cursor: pointer;
    transition: all 0.15s;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.action-btn:hover {
    background: #333;
    color: #ececec;
    border-color: #555;
}

/* ── Metadata row (timestamp, intent badge) ─────────────────────────────── */
.msg-meta {
    font-size: 0.72rem;
    color: #555;
    margin-top: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.intent-badge {
    background: #1e3a5f;
    color: #93c5fd;
    border-radius: 10px;
    padding: 1px 8px;
    font-size: 0.68rem;
    font-weight: 500;
}
.fallback-badge {
    background: #3b1a00;
    color: #f59e0b;
    border-radius: 10px;
    padding: 1px 8px;
    font-size: 0.68rem;
}

/* ── Typing animation ───────────────────────────────────────────────────── */
.thinking-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0.8rem 0;
    color: #8e8ea0;
    font-size: 0.92rem;
}
@keyframes blink {
    0%,80%,100% { opacity: 0.2; transform: scale(0.85); }
    40%         { opacity: 1;   transform: scale(1); }
}
.dot-wrap { display: flex; gap: 4px; align-items: center; }
.dot {
    width: 7px; height: 7px;
    background: #555;
    border-radius: 50%;
    animation: blink 1.3s infinite;
}
.dot:nth-child(2) { animation-delay: 0.2s; }
.dot:nth-child(3) { animation-delay: 0.4s; }

/* ── Chat input ─────────────────────────────────────────────────────────── */
[data-testid="stChatInput"] textarea {
    background-color: #2a2a2a !important;
    color: #ececec !important;
    border: 1px solid #3a3a3a !important;
    border-radius: 12px !important;
    font-size: 1rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #2f6feb !important;
    box-shadow: 0 0 0 2px rgba(47,111,235,0.2) !important;
}

/* ── Buttons ────────────────────────────────────────────────────────────── */
.stButton > button {
    border-radius: 8px !important;
    font-size: 0.88rem !important;
}

/* ── Scrollbar ──────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #1a1a1a; }
::-webkit-scrollbar-thumb { background: #3a3a3a; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #555; }

/* ── Auto-scroll anchor ─────────────────────────────────────────────────── */
#scroll-anchor { height: 1px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        "messages":      [],
        "backend_ok":    None,
        "use_streaming": True,
        "session_id":    "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------

def _check_backend() -> bool:
    try:
        r = requests.get(HEALTH_URL, timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def _call_chat(query, top_k, score_threshold, session_id) -> dict:
    r = requests.post(CHAT_URL, json={
        "query": query, "top_k": top_k,
        "score_threshold": score_threshold, "session_id": session_id,
    }, timeout=90)
    r.raise_for_status()
    return r.json()


def _stream_chat(query, top_k, score_threshold, session_id):
    with requests.post(STREAM_URL, json={
        "query": query, "top_k": top_k,
        "score_threshold": score_threshold, "session_id": session_id,
    }, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        new_sid = resp.headers.get("X-Session-Id", "")
        if new_sid:
            st.session_state.session_id = new_sid
        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            token = line[6:]
            if token == "[DONE]":
                return
            if token.startswith("[ERROR]"):
                raise RuntimeError(token[7:].strip())
            yield token

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------

def _is_structured(text: str) -> bool:
    """Return True if the text looks like a QA template output."""
    count = sum(1 for f in _QA_FIELDS if re.search(rf'(?m)^\s*{re.escape(f)}\s*:', text))
    return count >= 2


def _format_markdown(text: str) -> str:
    """
    Convert raw LLM output to clean, well-spaced Markdown.

    Rules:
    - Separator lines (────  or ----) → blank line (no visible HR clutter)
    - Each QA field label → **Label** on its own line, blank line before it,
      value continues on the NEXT line (blank line between label and next field)
    - Collapse 3+ newlines to exactly 2
    - Strip leading/trailing whitespace
    """
    # Remove ──── separator lines entirely (they clutter the output)
    text = re.sub(r'[─\-]{4,}', '', text)

    # Bold each QA field label and put it on its own line.
    # Pattern: optional whitespace, then "Label:" at start of line.
    # Result: blank line + **Label** + newline (value follows on next line).
    for label in _QA_FIELDS:
        text = re.sub(
            rf'(?m)^\s*{re.escape(label)}\s*:\s*',
            rf'\n\n**{label}**\n',
            text,
        )

    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _ts() -> str:
    return time.strftime("%H:%M")

# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------

def _render_user(content: str, ts: str):
    st.markdown(
        f'<div class="user-msg-wrap">'
        f'<div class="user-bubble">{content}</div>'
        f'</div>'
        f'<div style="text-align:right;font-size:0.72rem;color:#555;margin:2px 0 12px">{ts}</div>',
        unsafe_allow_html=True,
    )


def _render_bot(content: str, ts: str, intent_label: str = "", sources: list = None):
    is_fallback = FALLBACK_MSG in content
    formatted   = _format_markdown(content)

    # ── Avatar + name ──
    st.markdown(
        '<div class="bot-msg-wrap">'
        '<div class="bot-avatar">🤖</div>'
        '<div class="bot-content" id="bot-content">',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="bot-name">Valura QA Copilot</div>', unsafe_allow_html=True)

    # ── Content ──
    st.markdown(formatted)

    # ── Sources ──
    if sources:
        pills = " ".join(
            f'<span style="display:inline-block;background:#1e3a5f;color:#93c5fd;'
            f'border-radius:12px;padding:2px 10px;font-size:0.72rem;margin:2px 2px 0 0">'
            f'📄 {s}</span>'
            for s in sources
        )
        st.markdown(f'<div style="margin:8px 0 4px">{pills}</div>', unsafe_allow_html=True)

    # ── Action bar: Copy + Download ──
    # Use columns for the buttons so they sit side by side
    col1, col2, col_spacer = st.columns([1, 1.4, 6])

    with col1:
        # Encode content as base64 so no character in the response
        # (backticks, $, quotes, newlines) can corrupt the JS string.
        b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
        copy_js = f"""
<button class="action-btn" id="cpbtn_{hash(content) & 0xFFFFFF}" onclick="
    (function(btn){{
        var raw = atob('{b64}');
        navigator.clipboard.writeText(raw).then(function(){{
            btn.textContent = '✓ Copied';
            setTimeout(function(){{ btn.textContent = '📋 Copy'; }}, 2000);
        }}, function(){{
            btn.textContent = '✗ Failed';
            setTimeout(function(){{ btn.textContent = '📋 Copy'; }}, 2000);
        }});
    }})(this)
">📋 Copy</button>
"""
        st.markdown(copy_js, unsafe_allow_html=True)

    with col2:
        # Download as .md file — urllib.parse.quote handles all special chars
        filename = f"valura_qa_{ts.replace(':','')}.md"
        encoded  = urllib.parse.quote(content, safe="")
        dl_link  = (
            f'<a class="action-btn" '
            f'href="data:text/markdown;charset=utf-8,{encoded}" '
            f'download="{filename}">⬇ Download .md</a>'
        )
        st.markdown(dl_link, unsafe_allow_html=True)

    # ── Meta row ──
    badge_html = ""
    if is_fallback:
        badge_html = '<span class="fallback-badge">No context</span>'
    elif intent_label and intent_label not in ("QA Answer", ""):
        badge_html = f'<span class="intent-badge">🎯 {intent_label}</span>'

    st.markdown(
        f'<div class="msg-meta">'
        f'<span>{ts}</span>{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('</div></div>', unsafe_allow_html=True)
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)


def _render_message(msg: dict):
    if msg["role"] == "user":
        _render_user(msg["content"], msg.get("ts", ""))
    else:
        _render_bot(
            content=msg["content"],
            ts=msg.get("ts", ""),
            intent_label=msg.get("intent_label", ""),
            sources=msg.get("sources", []),
        )

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"## {PAGE_ICON} {PAGE_TITLE}")
    st.caption("RAG-powered QA assistant")
    st.divider()

    if st.button("🔄 Check backend", use_container_width=True):
        st.session_state.backend_ok = _check_backend()

    if st.session_state.backend_ok is True:
        st.success("Backend online", icon="✅")
    elif st.session_state.backend_ok is False:
        st.error("Backend offline", icon="❌")
    else:
        st.info("Click to verify connection", icon="ℹ️")

    st.divider()
    st.markdown("#### ⚙️ Retrieval")
    top_k           = st.slider("Top-K chunks", 1, 20, 5)
    score_threshold = st.slider("Score threshold", 0.0, 1.0, 0.3, 0.05)

    st.divider()
    st.markdown("#### 📡 Response Mode")
    use_streaming = st.toggle("Stream response", value=st.session_state.use_streaming)
    st.session_state.use_streaming = use_streaming

    st.divider()
    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.messages   = []
        st.session_state.session_id = ""
        st.rerun()

    st.divider()
    st.caption("Gemini · ChromaDB · LangChain")
    if st.session_state.session_id:
        st.caption(f"Session: `{st.session_state.session_id[:16]}…`")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f'<h2 style="margin:0 0 2px 0;color:#fff">{PAGE_ICON} {PAGE_TITLE}</h2>'
    f'<p style="color:#8e8ea0;font-size:0.9rem;margin:0 0 1rem 0">Ask anything about your QA knowledge base</p>',
    unsafe_allow_html=True,
)
st.markdown('<hr style="border-color:#2a2a2a;margin:0 0 1.2rem 0">', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    _render_message(msg)

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

if prompt := st.chat_input("Ask a QA question…"):

    # Check backend
    if st.session_state.backend_ok is None:
        st.session_state.backend_ok = _check_backend()
    if not st.session_state.backend_ok:
        st.error("Backend is not running. Deploy the FastAPI server first.")
        st.stop()

    # Render user message immediately
    user_msg = {"role": "user", "content": prompt, "sources": [], "ts": _ts()}
    st.session_state.messages.append(user_msg)
    _render_user(prompt, user_msg["ts"])

    # Thinking indicator
    thinking_slot = st.empty()
    thinking_slot.markdown(
        '<div class="thinking-wrap">'
        '<div class="bot-avatar" style="font-size:1.2rem">🤖</div>'
        '<span style="color:#8e8ea0;font-size:0.92rem">Thinking</span>'
        '<div class="dot-wrap">'
        '<div class="dot"></div><div class="dot"></div><div class="dot"></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    answer       = ""
    sources      = []
    intent_label = ""
    error        = False

    try:
        if use_streaming:
            # ── Streaming ──────────────────────────────────────────
            full_text    = ""
            stream_slot  = st.empty()

            for token in _stream_chat(prompt, top_k, score_threshold, st.session_state.session_id):
                full_text += token
                stream_slot.markdown(
                    '<div class="bot-msg-wrap">'
                    '<div class="bot-avatar">🤖</div>'
                    '<div class="bot-content">'
                    '<div class="bot-name">Valura QA Copilot</div>',
                    unsafe_allow_html=True,
                )
                stream_slot.markdown(_format_markdown(full_text) + " ▌")

            stream_slot.empty()
            answer = full_text.strip()

        else:
            # ── Non-streaming ──────────────────────────────────────
            data         = _call_chat(prompt, top_k, score_threshold, st.session_state.session_id)
            answer       = data.get("answer", "").strip()
            intent_label = data.get("intent_label", "")
            sources      = []
            new_sid      = data.get("session_id", "")
            if new_sid:
                st.session_state.session_id = new_sid

    except requests.exceptions.ConnectionError:
        answer = "⚠️ Cannot connect to the backend."
        error  = True
        st.session_state.backend_ok = False
    except requests.exceptions.Timeout:
        answer = "⚠️ Request timed out — the LLM took too long."
        error  = True
    except requests.exceptions.HTTPError as e:
        answer = f"⚠️ API error {e.response.status_code}: {e.response.text[:200]}"
        error  = True
    except Exception as e:
        answer = f"⚠️ Unexpected error: {e}"
        error  = True

    thinking_slot.empty()

    # Store and render the bot reply
    bot_msg = {
        "role":         "assistant",
        "content":      answer,
        "sources":      sources,
        "intent_label": intent_label,
        "ts":           _ts(),
    }
    st.session_state.messages.append(bot_msg)
    _render_bot(answer, bot_msg["ts"], intent_label, sources)

    # Auto-scroll to bottom
    st.markdown('<div id="scroll-anchor"></div>', unsafe_allow_html=True)
    st.markdown(
        '<script>document.getElementById("scroll-anchor").scrollIntoView({behavior:"smooth"});</script>',
        unsafe_allow_html=True,
    )

    st.rerun()
