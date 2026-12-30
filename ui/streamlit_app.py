"""ARTHENA AI — Intelligent Banking Assistant Streamlit interface."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from serendib_assistant import api_client  # noqa: E402

load_dotenv()

# ARTHENA mark: an "A" drawn as a bank archway with a gold keystone.
_MARK_SVG = (
    '<svg class="arthena-mark" viewBox="0 0 64 64" role="img" aria-label="ARTHENA AI">'
    '<rect width="64" height="64" rx="16" fill="#12352f"/>'
    '<path d="M16 50V30a16 16 0 0 1 32 0v20" fill="none" stroke="#5ee0c0" '
    'stroke-width="6" stroke-linecap="round"/>'
    '<path d="M18 39h28" stroke="#5ee0c0" stroke-width="5" stroke-linecap="round"/>'
    '<path d="M32 7l6 7-6 7-6-7z" fill="#e8c57a"/>'
    "</svg>"
)


def _mark_image(size: int = 256) -> Image.Image:
    """Draw the ARTHENA mark as a bitmap for the browser tab and chat avatar."""
    scale = 16  # draw large, then shrink for smooth edges
    image = Image.new("RGBA", (64 * scale, 64 * scale))
    draw = ImageDraw.Draw(image)

    def box(*values: float) -> list[float]:
        return [value * scale for value in values]

    mint, gold = "#5ee0c0", "#e8c57a"
    draw.rounded_rectangle(box(0, 0, 64, 64), radius=16 * scale, fill="#12352f")
    draw.arc(box(13, 11, 51, 49), 180, 360, fill=mint, width=6 * scale)
    for x in (16, 48):
        draw.line(box(x, 30, x, 50), fill=mint, width=6 * scale)
        draw.ellipse(box(x - 3, 47, x + 3, 53), fill=mint)
    draw.line(box(18, 39, 46, 39), fill=mint, width=5 * scale)
    draw.polygon(box(32, 7, 38, 14, 32, 21, 26, 14), fill=gold)
    return image.resize((size, size), Image.LANCZOS)


ASSISTANT_AVATAR = _mark_image()
USER_AVATAR = ":material/person:"

st.set_page_config(
    page_title="ARTHENA AI | Intelligent Banking Assistant",
    page_icon=ASSISTANT_AVATAR,
    layout="wide",
    initial_sidebar_state="auto",
)

_INLINE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_REFERENCE_IMAGE = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")


def safe_answer_text(text: str) -> str:
    """Remove Markdown image syntax before displaying model text."""
    text = _INLINE_IMAGE.sub(r"\1", text)
    return _REFERENCE_IMAGE.sub(r"\1", text)


def _safe_link(url: object) -> str:
    """Return a URL only if it is a normal HTTP or HTTPS link."""
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return url
    return ""


def source_rows(sources: list[dict]) -> list[dict[str, str]]:
    return [
        {
            "Title": str(item.get("title") or ""),
            "Publisher": str(item.get("publisher") or ""),
            "Page": str(item.get("page") or ""),
            "Section": str(item.get("section") or ""),
            "Link": _safe_link(item.get("url")),
        }
        for item in sources
    ]


def tool_call_rows(tool_calls: list[dict]) -> list[dict[str, str]]:
    return [
        {
            "Tool": str(item.get("name") or ""),
            "Status": str(item.get("status") or ""),
            "Summary": str(item.get("summary") or ""),
        }
        for item in tool_calls
    ]


def inject_styles() -> None:
    """Install ARTHENA AI visual theme."""

    st.markdown(
        """

<style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --bg: #0a0f1a;
            --panel: #101827;
            --panel-2: #152033;
            --line: #223049;
            --text: #e8eef7;
            --muted: #94a3b8;
            --mint: #5ee0c0;
            --gold: #e8c57a;
        }

        html, body, .stApp, .stApp button, .stApp textarea,
        .stApp p, .stApp h1, .stApp h2, .stApp h3 {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(
                    ellipse at 80% -10%,
                    rgba(94,224,192,.10),
                    transparent 45%
                ),
                var(--bg);
            color: var(--text);
        }

        [data-testid="stHeader"] { background: var(--bg); }
        [data-testid="stHeader"] button { color: var(--muted); }

        [data-testid="stMainBlockContainer"] {
            max-width: 980px;
            padding-top: 3.5rem;
            padding-bottom: 8rem;
        }

        [data-testid="stSidebar"] {
            background: var(--panel);
            border-right: 1px solid var(--line);
        }

        [data-testid="stMarkdownContainer"],
        [data-testid="stChatMessageContent"],
        [data-testid="stHeading"] h3 { color: var(--text); }

        [data-testid="stCaptionContainer"] { color: var(--muted); }

        /* Alerts stay readable in both Streamlit themes. */
        [data-testid="stAlertContainer"] {
            background: var(--panel-2);
            border: 1px solid var(--line);
            border-radius: 12px;
        }
        [data-testid="stAlertContainer"] * { color: var(--text); }
        [data-testid="stChatInput"] button { color: var(--mint); }

        /* Brand */
        .arthena-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 1.2rem;
        }
        .arthena-mark {
            width: 44px;
            height: 44px;
            flex: none;
        }
        .arthena-name {
            font-size: 18px;
            font-weight: 800;
            letter-spacing: 1.5px;
            line-height: 1.3;
        }
        .arthena-tagline { font-size: 11px; color: var(--muted); }

        .side-label {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1.4px;
            text-transform: uppercase;
            color: var(--muted);
            margin: 1rem 0 .2rem;
        }

        .sidebar-caption {
            font-size: 12px;
            color: var(--muted);
            line-height: 1.7;
        }

        /* Header */
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--line);
            margin-bottom: 8px;
        }
        .topbar-title {
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -.3px;
        }
        .topbar-sub { font-size: 13px; color: var(--muted); }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            border: 1px solid var(--line);
            background: var(--panel);
            border-radius: 30px;
            font-size: 12px;
            font-weight: 600;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--mint);
        }
        .status-dot.offline { background: #f0a45d; }

        /* Welcome */
        .hero {
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 34px 36px;
            background: linear-gradient(
                125deg,
                #12352f 0%,
                #101c2e 62%,
                #101827 100%
            );
            margin: 10px 0 14px;
        }
        .hero-title {
            font-size: clamp(30px, 4.4vw, 44px);
            line-height: 1.15;
            letter-spacing: -1.2px;
            font-weight: 800;
            color: #f8fafc;
        }
        .hero-title span { color: var(--mint); }
        .hero-description {
            color: #b6c4d6;
            font-size: 15px;
            line-height: 1.7;
            max-width: 560px;
            margin-top: 14px;
        }
        .section-label {
            font-size: 14px;
            font-weight: 700;
            margin: 6px 0 2px;
        }

        /* Buttons */
        .stButton > button {
            min-height: 42px;
            border-radius: 12px;
            border: 1px solid var(--line);
            background: var(--panel-2);
            color: var(--text);
            transition: border-color .2s ease, transform .2s ease;
        }
        .stButton > button p {
            font-weight: 600;
            font-size: 14px;
        }
        .stButton > button:hover,
        .stButton > button:focus-visible {
            border-color: var(--mint);
            background: var(--panel-2);
            color: var(--text);
        }
        .stButton > button[data-testid="stBaseButton-primary"] {
            background: var(--mint);
            border-color: var(--mint);
            color: #06231d;
        }
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background: #82ead0;
        }
        .stButton > button[data-testid="stBaseButton-primary"] p {
            color: #06231d;
        }

        /* Suggestion cards */
        [class*="st-key-suggestion_"] button {
            min-height: 98px;
            justify-content: flex-start;
            text-align: left;
            padding: 18px 20px;
            background: var(--panel);
            border-radius: 16px;
        }
        [class*="st-key-suggestion_"] button > div {
            justify-content: flex-start;
            gap: 14px;
        }
        [class*="st-key-suggestion_"] button > div > span:first-child {
            margin-right: 10px;
        }
        [class*="st-key-suggestion_"] button [data-testid="stIconMaterial"] {
            color: var(--mint);
            font-size: 26px;
        }
        [class*="st-key-suggestion_"] button p {
            font-weight: 400;
            color: var(--muted);
            font-size: 13px;
        }
        [class*="st-key-suggestion_"] button strong {
            display: block;
            color: var(--text);
            font-size: 15px;
            margin-bottom: 3px;
        }
        [class*="st-key-suggestion_"] button:hover {
            transform: translateY(-2px);
            background: var(--panel-2);
        }

        /* Chat */
        [data-testid="stChatMessage"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            gap: .85rem;
            animation: messageIn .3s ease both;
        }
        [data-testid="stChatMessage"]:has(
            [aria-label="Chat message from user"]
        ) {
            background: rgba(94,224,192,.08);
            border-color: rgba(94,224,192,.25);
        }

        [data-testid="stBottom"], [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] { background: var(--bg); }
        [data-testid="stBottomBlockContainer"] {
            max-width: 980px;
            padding-bottom: 1.4rem;
        }

        [data-testid="stChatInput"] > div {
            background: var(--panel-2);
            border: 1px solid var(--line);
            border-radius: 16px;
        }
        [data-testid="stChatInput"] > div:focus-within {
            border-color: var(--mint);
        }
        [data-testid="stChatInput"] div { background-color: transparent; }
        [data-testid="stChatInput"] textarea {
            color: var(--text);
            caret-color: var(--mint);
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: var(--muted);
        }

        [data-testid="stExpander"] details {
            border: 1px solid var(--line);
            border-radius: 12px;
            background: var(--bg);
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover {
            color: var(--text);
            background: transparent;
        }

        .footer-note {
            text-align: center;
            color: var(--muted);
            font-size: 11px;
            margin-top: 28px;
        }

        @keyframes messageIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media (prefers-reduced-motion: reduce) {
            * { animation: none !important; transition: none !important; }
        }

        @media (max-width: 700px) {
            [data-testid="stMainBlockContainer"] {
                padding: 3.5rem 1rem 8rem;
            }
            .hero { padding: 24px 20px; }
            [data-testid="stChatMessage"] { padding: .8rem; }
        }
</style>

        """,
        unsafe_allow_html=True,
    )


def render_brand() -> None:
    st.markdown(
        f"""
        <div class="arthena-brand">
            {_MARK_SVG}
            <div>
                <div class="arthena-name">ARTHENA AI</div>
                <div class="arthena-tagline">Intelligence with Purpose</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence(message: dict) -> None:
    """Display sources and tool calls under an assistant answer."""
    sources = message.get("sources", [])
    tool_calls = message.get("tool_calls", [])

    with st.expander(
        f"Evidence & sources  ·  {len(sources)}", icon=":material/description:"
    ):
        if sources:
            st.dataframe(
                source_rows(sources),
                hide_index=True,
                width="stretch",
                column_config={
                    "Link": st.column_config.LinkColumn("Open source"),
                },
            )
        else:
            st.caption("No source documents were returned for this answer.")

    with st.expander(
        f"Agent activity  ·  {len(tool_calls)}", icon=":material/account_tree:"
    ):
        if tool_calls:
            st.dataframe(
                tool_call_rows(tool_calls),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No tools were used for this answer.")


def render_confirmation(message: dict) -> None:
    """Display a pending complaint and require explicit user confirmation."""
    action = message.get("pending_action")
    action_id = message.get("pending_action_id")
    status = message.get("pending_status", "pending")

    if not isinstance(action, dict) or not isinstance(action_id, str) or not action_id:
        return

    st.divider()
    st.subheader("Review your complaint")
    st.warning(
        "This action requires your explicit approval. "
        "Nothing will be submitted unless you confirm."
    )

    st.write("**Category:**", str(action.get("category") or "Not provided"))
    st.write("**Description:**", str(action.get("description") or "Not provided"))

    if status == "confirmed":
        st.success("The complaint confirmation was processed.")
        result = message.get("confirmation_result")
        if isinstance(result, str) and result:
            st.markdown(safe_answer_text(result))
        return

    if status == "cancelled":
        # Success right after the click, a quieter note on later redraws.
        notice = st.success if message.pop("just_cancelled", False) else st.info
        notice("You cancelled this complaint. It was not submitted.")
        return

    if status == "failed":
        st.error(
            message.get(
                "confirmation_error",
                "Confirmation could not be processed.",
            )
        )
        return

    cancellation_error = message.get("cancellation_error")
    if isinstance(cancellation_error, str) and cancellation_error:
        st.error(f"Cancellation failed: {cancellation_error}")

    confirm_col, cancel_col = st.columns(2)

    with confirm_col:
        confirm_clicked = st.button(
            "Confirm complaint",
            key=f"confirm_{action_id}",
            type="primary",
            width="stretch",
        )

    with cancel_col:
        cancel_clicked = st.button(
            "Cancel complaint",
            key=f"cancel_{action_id}",
            width="stretch",
        )

    conversation_id = message.get("conversation_id")

    if cancel_clicked:
        if not isinstance(conversation_id, str) or not conversation_id:
            message["cancellation_error"] = (
                "The conversation ID is missing. Please start a new conversation."
            )
            st.error(message["cancellation_error"])
            return

        with st.spinner("Cancelling your complaint..."):
            try:
                reply = api_client.cancel_action(
                    api_client.get_base_url(),
                    pending_action_id=action_id,
                    conversation_id=conversation_id,
                )

                message["pending_status"] = "cancelled"
                message["just_cancelled"] = True
                message.pop("cancellation_error", None)

                if reply.conversation_id:
                    st.session_state.conversation_id = reply.conversation_id

            except api_client.ApiError as exc:
                message["cancellation_error"] = str(exc)
                st.error(f"Cancellation failed: {exc}")

        if message.get("pending_status") == "cancelled":
            st.rerun()

        return

    if confirm_clicked:
        if not isinstance(conversation_id, str) or not conversation_id:
            message["pending_status"] = "failed"
            message["confirmation_error"] = (
                "The conversation ID is missing. Please start a new conversation."
            )
            st.error(message["confirmation_error"])
            return

        with st.spinner("Processing your confirmation..."):
            try:
                reply = api_client.confirm_action(
                    api_client.get_base_url(),
                    pending_action_id=action_id,
                    conversation_id=conversation_id,
                )

                message["pending_status"] = "confirmed"
                message["confirmation_result"] = reply.answer
                message.pop("cancellation_error", None)

                if reply.conversation_id:
                    st.session_state.conversation_id = reply.conversation_id

            except api_client.ApiError as exc:
                message["pending_status"] = "failed"
                message["confirmation_error"] = str(exc)
                st.error(str(exc))

        if message.get("pending_status") == "confirmed":
            st.rerun()


def render_body(message: dict) -> None:
    """Render the content inside one chat message."""
    if message.get("error"):
        st.error(message["error"])
        return

    st.markdown(safe_answer_text(message["content"]))

    if message["role"] == "assistant":
        render_evidence(message)
        render_confirmation(message)


def render_message(message: dict) -> None:
    """Render one user or assistant chat bubble."""
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        render_body(message)


def render_welcome(api_online: bool) -> None:
    """Render the first-visit experience."""
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">
                Banking clarity.<br>
                <span>Powered by intelligence.</span>
            </div>
            <div class="hero-description">
                Explore banking products, understand fees and follow procedures,
                with the sources behind each answer.
            </div>
        </div>
        <div class="section-label">Explore what you can ask</div>
        """,
        unsafe_allow_html=True,
    )

    suggestions = [
        (
            "01",
            "account_balance",
            "Bank accounts",
            "What types of bank accounts are available?",
            "Explore account options and features.",
        ),
        (
            "02",
            "payments",
            "Fees & charges",
            "What fees and charges should I know about?",
            "Understand banking costs and charges.",
        ),
        (
            "03",
            "checklist",
            "Banking procedures",
            "How do I open a bank account?",
            "Learn about common banking procedures.",
        ),
        (
            "04",
            "badge",
            "Eligibility",
            "What documents are needed to open an account?",
            "Explore requirements and eligibility.",
        ),
    ]

    # A new row for every pair keeps the order 01-04 when columns stack on phones.
    for index, (number, icon, title, question, description) in enumerate(suggestions):
        if index % 2 == 0:
            columns = st.columns(2)
        with columns[index % 2]:
            if st.button(
                f"**{title}** {description}",
                key=f"suggestion_{number}",
                icon=f":material/{icon}:",
                width="stretch",
            ):
                st.session_state.queued_prompt = question
                st.rerun()

    if not api_online:
        st.warning(
            "The assistant API is currently offline. Start the FastAPI backend "
            "to send questions."
        )


# ---------------------------------------------------------------- state ----

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

base_url = api_client.get_base_url()

if "api_online" not in st.session_state:
    st.session_state.api_online = api_client.check_health(base_url)

inject_styles()

# -------------------------------------------------------------- sidebar ----

with st.sidebar:
    render_brand()

    if st.button("New conversation", icon=":material/add:", width="stretch"):
        st.session_state.messages = []
        st.session_state.conversation_id = None
        st.session_state.queued_prompt = None
        st.rerun()

    st.markdown('<div class="side-label">System status</div>', unsafe_allow_html=True)

    status_class = "" if st.session_state.api_online else "offline"
    status_text = "API connected" if st.session_state.api_online else "API offline"
    st.markdown(
        f'<span class="status-pill"><span class="status-dot {status_class}"></span>'
        f"{status_text}</span>",
        unsafe_allow_html=True,
    )

    if st.button("Check connection", icon=":material/refresh:", width="stretch"):
        st.session_state.api_online = api_client.check_health(base_url)
        st.rerun()

    st.markdown('<div class="side-label">About ARTHENA</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-caption">
            ARTHENA AI is an intelligent banking assistant developed
            for an academic project.<br><br>
            It uses public banking documents and synthetic data
            for its demonstrations.<br><br>
            Answers are informational and are not financial advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------- main ----

api_status_class = "" if st.session_state.api_online else "offline"
api_status_text = "Online" if st.session_state.api_online else "Offline"

st.markdown(
    f"""
    <div class="topbar">
        <div>
            <div class="topbar-title">How can I help you today?</div>
            <div class="topbar-sub">Intelligent banking assistant</div>
        </div>
        <span class="status-pill">
            <span class="status-dot {api_status_class}"></span>{api_status_text}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Read the input before drawing the page so the welcome panel hides at once.
typed_prompt = st.chat_input(
    "Ask ARTHENA anything about banking...",
)

prompt = st.session_state.queued_prompt or typed_prompt

if not st.session_state.messages and not (prompt and prompt.strip()):
    render_welcome(st.session_state.api_online)

for past_message in st.session_state.messages:
    render_message(past_message)


# --------------------------------------------------------------- chat ----

if prompt and prompt.strip():
    st.session_state.queued_prompt = None

    user_message = {
        "role": "user",
        "content": prompt.strip(),
    }

    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("ARTHENA is analysing your question..."):
            try:
                reply = api_client.send_message(
                    base_url,
                    user_message["content"],
                    st.session_state.conversation_id,
                )

                assistant_message = {
                    "role": "assistant",
                    "content": reply.answer,
                    "sources": reply.sources,
                    "tool_calls": reply.tool_calls,
                    "conversation_id": reply.conversation_id,
                }

                if reply.confirmation_required:
                    assistant_message.update(
                        {
                            "pending_action_id": reply.pending_action_id,
                            "pending_action": reply.pending_action,
                            "pending_status": "pending",
                        }
                    )

                if reply.conversation_id:
                    st.session_state.conversation_id = reply.conversation_id

                st.session_state.api_online = True

            except api_client.ApiError as exc:
                assistant_message = {
                    "role": "assistant",
                    "content": "",
                    "error": str(exc),
                }

        render_body(assistant_message)

    st.session_state.messages.append(assistant_message)

st.markdown(
    """
    <div class="footer-note">
        ARTHENA AI · INTELLIGENCE WITH PURPOSE · POWERED BY EVIDENCE
    </div>
    """,
    unsafe_allow_html=True,
)
