"""Score the search on a fixed test set and compare three versions.

Input: a CSV test set in the format from Session 5 (one row per test case):

    question,type,reference_answer,gold_chunk_ids
    What is the late payment fee on the gold card?,normal,LKR 1500,sbs-tariff-004
    How do I escalate a complaint?,multi-hop,...,sbn-complaint-002;reg-fcp-002
    What is the bank's share price?,unanswerable,REFUSE,

- type: normal, multi-hop, unanswerable, tool or follow-up
- gold_chunk_ids: the chunk(s) that hold the answer, separated by ";".
  Leave it empty for unanswerable questions: there is nothing to find, so
  they are counted but not scored here. (Refusals are scored on the answers.)

Run from the repository root, after scripts/build_index.py:

    python scripts/evaluate_retrieval.py --questions eval/test_set.csv
    python scripts/evaluate_retrieval.py --questions eval/test_set.csv \
        --dense-weight 0.7 --remove-stopwords --out eval/retrieval_results.csv

It compares, on the same questions:
    1. BM25 only                (the simple baseline)
    2. BM25 + dense with RRF
    3. BM25 + dense + reranker  (the final system)
and prints Recall@k, MRR, context precision, how many questions found their
gold chunk ("21 of 30"), median and 95th percentile time, then scores per
question type. --out saves every question's result, so you can read the
failures and not only the averages.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv  # noqa: E402

from serendib_assistant.retrieval.config import load_config  # noqa: E402
from serendib_assistant.retrieval.metrics import (  # noqa: E402
    RetrievalScores,
    evaluate,
    percentile,
    reciprocal_rank,
)
from serendib_assistant.retrieval.search import (  # noqa: E402
    HybridRetriever,
    RetrievalSettings,
)
from serendib_assistant.retrieval.service import build_retriever  # noqa: E402

TYPES = ("normal", "multi-hop", "unanswerable", "tool", "follow-up")
COLUMNS = ("question", "type", "reference_answer", "gold_chunk_ids")


@dataclass(frozen=True)
class EvalCase:
    question: str
    type: str
    reference_answer: str
    gold: frozenset[str]


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    ranked: list[str]
    seconds: float


def load_cases(path: str | Path, known_ids: set[str]) -> list[EvalCase]:
    """Read and check the CSV. Mistakes stop the run with the row number."""
    cases: list[EvalCase] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            question = (row["question"] or "").strip()
            case_type = (row["type"] or "").strip().lower()
            gold = {i.strip() for i in (row["gold_chunk_ids"] or "").split(";")}
            gold.discard("")
            where = f"Row {row_number}"
            if not question:
                raise ValueError(f"{where}: the question is empty.")
            if case_type not in TYPES:
                raise ValueError(f"{where}: type must be one of {', '.join(TYPES)}.")
            if case_type == "unanswerable" and gold:
                raise ValueError(
                    f"{where}: an unanswerable question has no gold chunk."
                )
            if case_type not in ("unanswerable", "tool") and not gold:
                raise ValueError(f"{where}: gold_chunk_ids is required for this type.")
            unknown = sorted(gold - known_ids)
            if unknown:
                raise ValueError(f"{where}: unknown chunk id(s): {unknown}")
            cases.append(
                EvalCase(
                    question=question,
                    type=case_type,
                    reference_answer=(row["reference_answer"] or "").strip(),
                    gold=frozenset(gold),
                )
            )
    if not cases:
        raise ValueError("The CSV has no questions.")
    return cases


def variants(full: HybridRetriever) -> dict[str, HybridRetriever]:
    """The baseline and middle versions reuse the same loaded parts."""
    return {
        "BM25 only": HybridRetriever(full.chunks, full.bm25, None, None, full.settings),
        "BM25 + dense (RRF)": HybridRetriever(
            full.chunks, full.bm25, full.dense, None, full.settings
        ),
        "BM25 + dense + rerank": full,
    }


def run(retriever: HybridRetriever, cases: Sequence[EvalCase]) -> list[CaseResult]:
    results = []
    for case in cases:
        started = time.perf_counter()
        ranked = [r.chunk.chunk_id for r in retriever.retrieve(case.question)]
        results.append(CaseResult(case, ranked, time.perf_counter() - started))
    return results


def score(results: Sequence[CaseResult], k: int = 5) -> RetrievalScores | None:
    """Scores over the questions that have gold chunks (None if there are none)."""
    runs = [(r.ranked, r.case.gold) for r in results if r.case.gold]
    return evaluate(runs, k) if runs else None


def timing_ms(results: Sequence[CaseResult]) -> tuple[float, float]:
    times = [r.seconds * 1000 for r in results]
    return percentile(times, 50), percentile(times, 95)


def compare(
    retrievers: Mapping[str, HybridRetriever], cases: Sequence[EvalCase]
) -> dict[str, list[CaseResult]]:
    return {name: run(retriever, cases) for name, retriever in retrievers.items()}


def write_results(
    path: str | Path, all_results: Mapping[str, list[CaseResult]], k: int = 5
) -> None:
    """One row per (version, question): what came back and where the gold was."""
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["version", "type", "question", "gold_chunk_ids",
                         f"top_{k}", "found_in_top_k", "gold_rank", "ms"])
        for name, results in all_results.items():
            for r in results:
                gold = r.case.gold
                rr = reciprocal_rank(r.ranked, gold) if gold else 0.0
                found = ""
                if gold:
                    found = "yes" if set(r.ranked[:k]) & gold else "no"
                writer.writerow([
                    name,
                    r.case.type,
                    r.case.question,
                    ";".join(sorted(gold)),
                    ";".join(r.ranked[:k]),
                    found,
                    round(1 / rr) if rr else "",
                    round(r.seconds * 1000, 1),
                ])


def print_report(all_results: Mapping[str, list[CaseResult]], k: int = 5) -> None:
    first = next(iter(all_results.values()))
    with_gold = sum(1 for r in first if r.case.gold)
    print(f"\n{len(first)} questions ({with_gold} with a gold chunk), k = {k}\n")
    print(f"{'Version':<24}{'Recall@' + str(k):>10}{'MRR':>8}{'Ctx prec':>10}"
          f"{'Found':>10}{'Median ms':>11}{'p95 ms':>9}")
    for name, results in all_results.items():
        s = score(results, k)
        median, p95 = timing_ms(results)
        if s is None:
            print(f"{name:<24}{'-':>10}{'-':>8}{'-':>10}{'-':>10}"
                  f"{median:>11.1f}{p95:>9.1f}")
            continue
        found = f"{s.found} of {s.questions}"
        print(f"{name:<24}{s.recall_at_k:>10.3f}{s.mrr:>8.3f}"
              f"{s.context_precision:>10.3f}{found:>10}{median:>11.1f}{p95:>9.1f}")

    final_name = list(all_results)[-1]
    print(f"\nBy question type ({final_name}):")
    for case_type in TYPES:
        subset = [r for r in all_results[final_name] if r.case.type == case_type]
        if not subset:
            continue
        s = score(subset, k)
        if s is None:
            print(f"  {case_type:<13} {len(subset)} questions, no gold chunk "
                  "(not scored)")
        else:
            print(f"  {case_type:<13} found {s.found} of {s.questions}, "
                  f"MRR {s.mrr:.3f}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate the hybrid search.")
    parser.add_argument("--questions", required=True, help="CSV test set")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dense-weight", type=float,
                        help="weighted RRF: dense gets this, BM25 gets 1 minus this")
    parser.add_argument("--remove-stopwords", action="store_true",
                        help="remove common words before BM25")
    parser.add_argument("--out", help="save every question's result to this CSV")
    args = parser.parse_args(argv)

    config = load_config()
    if args.remove_stopwords:
        config = replace(config, bm25_remove_stopwords=True)
    settings = RetrievalSettings()
    if args.dense_weight is not None:
        if not 0 <= args.dense_weight <= 1:
            parser.error("--dense-weight must be between 0 and 1")
        settings = RetrievalSettings(bm25_weight=1 - args.dense_weight,
                                     dense_weight=args.dense_weight)

    full = build_retriever(config, settings)
    full.warm_up()  # load both models before timing, so the times are fair
    cases = load_cases(args.questions, set(full.chunks_by_id))
    all_results = compare(variants(full), cases)
    print_report(all_results, args.k)
    if args.out:
        write_results(args.out, all_results, args.k)
        print(f"\nSaved every result to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
