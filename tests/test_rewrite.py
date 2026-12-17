from serendib_assistant.rewrite import (
    REWRITE_PROMPT,
    make_question_rewriter,
    needs_rewrite,
)

FIRST = "What is the PIN replacement fee for a People's Bank credit card?"
REWRITTEN = (
    "Is the People's Bank credit card PIN replacement fee the same for all "
    "card types?"
)
HISTORY = [
    {"role": "user", "content": FIRST},
    {"role": "assistant", "content": "It is Rs. 200 [1]."},
]


class FakeChat:
    def __init__(self, reply=REWRITTEN):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.reply


def test_first_question_is_not_rewritten():
    chat = FakeChat()
    rewrite = make_question_rewriter(chat)
    assert rewrite("What is the PIN fee?", []) == "What is the PIN fee?"
    assert chat.calls == []


def test_follow_up_is_rewritten_with_history():
    chat = FakeChat()
    rewrite = make_question_rewriter(chat)
    result = rewrite("Is it the same for all cards?", HISTORY)
    assert "PIN replacement fee" in result
    system, user = chat.calls[0]
    assert system == ("system", REWRITE_PROMPT)
    assert "Earlier conversation" in user[1]
    assert "People's Bank" in user[1]


def test_complete_question_skips_the_llm():
    assert not needs_rewrite(
        "What is the minimum balance of a Jana Jaya savings account?",
        HISTORY,
    )


def test_bad_rewrite_falls_back_to_the_question():
    rewrite = make_question_rewriter(FakeChat(reply=""))
    assert rewrite("And for gold cards?", HISTORY) == "And for gold cards?"


def test_error_falls_back_to_the_question():
    class Broken:
        def invoke(self, messages):
            raise RuntimeError("rate limit")

    rewrite = make_question_rewriter(Broken())
    assert rewrite("What about it?", HISTORY) == "What about it?"


def test_non_question_reply_falls_back_to_original():
    rewrite = make_question_rewriter(FakeChat(reply="Yes."))
    question = "Is it the same for gold cards?"
    assert rewrite(question, HISTORY) == question


def test_default_rewriter_uses_one_retry(monkeypatch):
    chat = FakeChat()

    def fake_create_model(*, max_retries):
        assert max_retries == 1
        return chat

    monkeypatch.setattr(
        "serendib_assistant.llm.create_chat_model",
        fake_create_model,
    )

    rewrite = make_question_rewriter()
    assert rewrite("Is it the same?", HISTORY) == REWRITTEN