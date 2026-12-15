"""Streamlit interface for the Serendib Bank AI Assistant.

Run from the repository root:

    streamlit run ui/streamlit_app.py

The page only shows what the FastAPI backend returns: the answer, the sources
and the tool calls. It does not call the language model itself and it does not
invent any documents, graph data or numbers.
"""

import re
import sys
from pathlib import Path

# The project has no installable package yet, so add src/ to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from serendib_assistant import api_client  # noqa: E402

load_dotenv()

st.set_page_config(page_title="Serendib Bank AI Assistant", layout="wide")

# Markdown images can send data to another website when the page loads, so an
# answer must never be able to draw one. We keep only the alt text.
_INLINE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")  # ![alt](url)
_REFERENCE_IMAGE = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")  # ![alt][ref]


def safe_answer_text(text: str) -> str:
    """Remove markdown image syntax from model text before it is shown."""
    text = _INLINE_IMAGE.sub(r"\1", text)
    return _REFERENCE_IMAGE.sub(r"\1", text)


def _safe_link(url: object) -> str:
    """Return the URL only if it is a normal web link."""
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return url
    return ""


def source_rows(sources: list[dict]) -> list[dict[str, str]]:
    """Turn backend source items into plain table rows (all text)."""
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
    """Turn backend tool call items into plain table rows (all text)."""
    return [
        {
            "Tool": str(item.get("name") or ""),
            "Status": str(item.get("status") or ""),
            "Summary": str(item.get("summary") or ""),
        }
        for item in tool_calls
    ]


def render_evidence(message: dict) -> None:
    """Show the sources and tool calls under one assistant answer."""
    sources = message.get("sources", [])
    tool_calls = message.get("tool_calls", [])

    with st.expander(f"Sources ({len(sources)})"):
        if sources:
            st.dataframe(
                source_rows(sources),
                hide_index=True,
                width="stretch",
                column_config={"Link": st.column_config.LinkColumn("Link")},
            )
        else:
            st.caption("The backend returned no sources for this answer.")

    with st.expander(f"Tool calls ({len(tool_calls)})"):
        if tool_calls:
            st.dataframe(
                tool_call_rows(tool_calls),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No tools were used for this answer.")


def render_body(message: dict) -> None:
    """Draw the inside of one chat bubble."""
    if message.get("error"):
        st.error(message["error"])
        return
    st.markdown(safe_answer_text(message["content"]))
    if message["role"] == "assistant":
        render_evidence(message)


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        render_body(message)


# ---------------------------------------------------------------- state ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

base_url = api_client.get_base_url()
if "api_online" not in st.session_state:
    st.session_state.api_online = api_client.check_health(base_url)

# -------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.header("Backend")
    st.caption(base_url)
    if st.button("Check connection"):
        st.session_state.api_online = api_client.check_health(base_url)
    if st.session_state.api_online:
        st.success("Connected")
    else:
        st.warning("Not connected. Start the FastAPI server, then check again.")

    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.conversation_id = None
        st.rerun()

    st.divider()
    st.caption(
        "Serendib Bank is a fictional bank used for a university project. "
        "Answers come from public documents and are not financial advice."
    )

# ----------------------------------------------------------------- main ----
st.title("Serendib Bank AI Assistant")
st.caption(
    "Ask about banking products, fees and procedures. "
    "Each answer shows its sources and the tools the assistant used."
)

for past_message in st.session_state.messages:
    render_message(past_message)

prompt = st.chat_input("Ask a question")
if prompt and prompt.strip():
    user_message = {"role": "user", "content": prompt.strip()}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Working on it..."):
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
                }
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
