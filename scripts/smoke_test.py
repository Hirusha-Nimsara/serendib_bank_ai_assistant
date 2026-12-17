"""End-to-end check of a RUNNING backend (issue #15, integration).

Start the server first, in another terminal:

    uvicorn serendib_assistant.api:app --app-dir src --port 8000

Then run:

    python scripts/smoke_test.py

It asks the demo questions through the real HTTP API, like the Streamlit page
does, and prints each answer, its sources, the tools and the time taken.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from serendib_assistant import api_client  # noqa: E402

DEMO_QUESTIONS = [
    "What is the PIN replacement fee for a People's Bank credit card?",
    "Is it the same for all card types?",                      # follow-up
    "What is Serendib Bank's interest rate for a 5-year personal loan?",  # refuse
]


def main() -> int:
    base_url = api_client.get_base_url()
    if not api_client.check_health(base_url):
        print(f"FAIL: {base_url}/health is not OK. Is the server running and ready?")
        return 1
    print(f"OK: {base_url} is ready\n")

    conversation_id = None
    for question in DEMO_QUESTIONS:
        started = time.perf_counter()
        try:
            reply = api_client.send_message(base_url, question, conversation_id)
        except api_client.ApiError as exc:
            print(f"FAIL: {question}\n  {exc}")
            return 1
        seconds = time.perf_counter() - started
        conversation_id = reply.conversation_id
        print(f"Q: {question}\nA: {reply.answer}  ({seconds:.1f} s)")
        for source in reply.sources:
            print(f"   source: {source.get('title')}, page {source.get('page')}")
        tools = ", ".join(call.get("name", "") for call in reply.tool_calls)
        print(f"   tools: {tools or 'none'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
