"""End-to-end check of a RUNNING backend (issue #15, integration).

Start the server first, in another terminal:

    uvicorn serendib_assistant.api:app --app-dir src --port 8000

Then run:

    python scripts/smoke_test.py

It asks the demo questions through the real HTTP API, like the Streamlit page
does, prints each answer, its sources, the tools and the time taken, and checks
the expected result. It exits with 1 if any check fails.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from serendib_assistant import api_client  # noqa: E402
from serendib_assistant.validation import REFUSAL_MESSAGE  # noqa: E402

PIN_SOURCE = "People's Bank Credit Card Tariff"


def cites_pin_tariff(reply: api_client.ChatReply) -> bool:
    return any(
        PIN_SOURCE in str(s.get("title")) and str(s.get("page")) == "1"
        for s in reply.sources
    )


# (question, what must be true, what the check means). The questions run in one
# conversation, in order, so the second one is a follow-up. Add new demo
# questions here.
DEMO_QUESTIONS = [
    (
        "What is the PIN replacement fee for a People's Bank credit card?",
        lambda r: "200" in r.answer and cites_pin_tariff(r),
        "answer has 200 and cites page 1 of the credit card tariff",
    ),
    (
        "Is it the same for all card types?",  # follow-up
        lambda r: "200" in r.answer and r.answer != REFUSAL_MESSAGE,
        "follow-up is answered and still mentions 200",
    ),
    (
        "What is Serendib Bank's interest rate for a 5-year personal loan?",
        lambda r: r.answer == REFUSAL_MESSAGE and not r.sources,
        "refused, with no sources",
    ),
]


def main() -> int:
    base_url = api_client.get_base_url()
    if not api_client.check_health(base_url):
        print(f"FAIL: {base_url}/health is not OK. Is the server running and ready?")
        return 1
    print(f"OK: {base_url} is ready\n")

    failed = 0
    conversation_id = None
    for question, check, expected in DEMO_QUESTIONS:
        started = time.perf_counter()
        try:
            reply = api_client.send_message(base_url, question, conversation_id)
        except api_client.ApiError as exc:
            print(f"FAIL: {question}\n  {exc}\n")
            failed += 1
            continue
        seconds = time.perf_counter() - started
        conversation_id = reply.conversation_id
        print(f"Q: {question}\nA: {reply.answer}  ({seconds:.1f} s)")
        for source in reply.sources:
            print(f"   source: {source.get('title')}, page {source.get('page')}")
        tools = ", ".join(call.get("name", "") for call in reply.tool_calls)
        print(f"   tools: {tools or 'none'}")
        if check(reply):
            print(f"   PASS: {expected}\n")
        else:
            print(f"   FAIL: expected {expected}\n")
            failed += 1

    total = len(DEMO_QUESTIONS)
    print(f"{total - failed} of {total} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
