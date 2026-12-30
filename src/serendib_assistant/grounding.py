
"""Bank and product scope checks for grounded banking answers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

PRODUCTS: dict[str, list[str]] = {
    "loan": [r"loans?", r"(?<!cash )advances?"],
    "leasing": [r"leas(?:e|es|ing)"],
    "pawning": [r"pawn(?:ing)?", r"gold loans?"],
    "housing loan": [r"mortgages?", r"housing loans?", r"home loans?"],
    "credit card": [r"credit[- ]cards?"],
    "debit card": [r"debit[- ]cards?"],
    "fixed deposit": [r"fixed[- ]deposits?", r"term deposits?", r"FDs?"],
    "savings": [r"savings"],
    "current account": [r"current accounts?"],
    "overdraft": [r"overdrafts?"],
}

KNOWN_BANKS: dict[str, list[str]] = {
    "Serendib Bank": [r"serendib\s+bank"],
    "People's Bank": [r"people[’']?s\s+bank"],
    "Central Bank of Sri Lanka": [
        r"central\s+bank(?:\s+of\s+sri\s+lanka)?",
        r"cbsl",
    ],
    "DFCC Bank": [r"dfcc"],
    "Amana Bank": [r"amana"],
    "MCB Bank": [r"mcb"],
    "Hatton National Bank": [r"hnb", r"hatton\s+national"],
    "Commercial Bank": [r"commercial\s+bank", r"combank"],
    "Bank of Ceylon": [r"bank\s+of\s+ceylon", r"boc"],
    "Sampath Bank": [r"sampath"],
    "National Savings Bank": [r"national\s+savings\s+bank", r"nsb"],
    "Public Bank": [r"public\s+bank"],
    "Seylan Bank": [r"seylan"],
    "Nations Trust Bank": [r"nations\s+trust", r"ntb"],
    "National Development Bank": [r"national\s+development\s+bank", r"ndb"],
    "Pan Asia Bank": [r"pan\s+asia"],
}

_COMPLAINT = re.compile(r"\bcomplain(?:t|ts|ing)?\b", re.IGNORECASE)


def _regex(patterns: Iterable[str]) -> re.Pattern[str]:
    """Compile a collection of alternative word-boundary patterns."""
    return re.compile(
        r"\b(?:" + "|".join(patterns) + r")\b",
        re.IGNORECASE,
    )


def bank_patterns(
    institutions: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Include institutions found in the approved document corpus."""
    banks = {
        name: list(patterns)
        for name, patterns in KNOWN_BANKS.items()
    }

    for name in sorted(
        {item.strip() for item in institutions if item and item.strip()}
    ):
        if any(_regex(patterns).search(name) for patterns in banks.values()):
            continue

        words = [
            re.escape(word).replace("'", "[’']?")
            for word in name.split()
        ]
        banks[name] = [r"\s+".join(words)]

    return banks


def unsupported_topic(
    question: str,
    texts: Iterable[str],
    bank_texts: Iterable[str] | None = None,
    banks: dict[str, list[str]] | None = None,
) -> str | None:
    """Return the first requested product or bank missing from the evidence.

    Product coverage is checked against cited evidence.
    Bank coverage can be checked against all retrieved passages separately.
    """
    product_text = " ".join(str(item) for item in texts)
    bank_text = (
        product_text
        if bank_texts is None
        else " ".join(str(item) for item in bank_texts)
    )

    for name, patterns in PRODUCTS.items():
        regex = _regex(patterns)
        if regex.search(question) and not regex.search(product_text):
            return name

    for name, patterns in (banks or KNOWN_BANKS).items():
        regex = _regex(patterns)
        if regex.search(question) and not regex.search(bank_text):
            return name

    return None


def passage_text(item: dict[str, Any]) -> str:
    """Combine metadata and content for scope matching."""
    keys = ("title", "publisher", "institution", "section", "text")
    return " ".join(str(item.get(key) or "") for key in keys)


def is_complaint_query(question: str) -> bool:
    """Complaint requests are handled separately from product scope checks."""
    return bool(_COMPLAINT.search(question))
