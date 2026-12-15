import importlib.util
import sys
import types
import uuid
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings
from retrieval_fakes import FakeEmbedder, FakeReranker

from serendib_assistant.retrieval import service
from serendib_assistant.retrieval.bm25 import BM25Index
from serendib_assistant.retrieval.chunks import load_chunks
from serendib_assistant.retrieval.config import RetrievalConfig
from serendib_assistant.retrieval.dense import DenseIndex
from serendib_assistant.retrieval.filters import SearchFilter
from serendib_assistant.retrieval.rerank import CrossEncoderReranker
from serendib_assistant.retrieval.search import HybridRetriever, RetrievalSettings
from serendib_assistant.retrieval.tool import make_document_search, to_tool_result
from serendib_assistant.validation import validate_answer_node

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "fixtures" / "sample_chunks.jsonl"
CHUNKS = load_chunks(SAMPLE)


@pytest.fixture(scope="module")
def dense():
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    name = f"test-{uuid.uuid4().hex[:12]}"
    return DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)


@pytest.fixture
def retriever(dense):
    return HybridRetriever(CHUNKS, BM25Index(CHUNKS), dense, FakeReranker())


def test_full_pipeline_returns_five_ranked_chunks(retriever):
    results = retriever.retrieve("What is the late payment fee on the classic card?")
    assert [r.rank for r in results] == [1, 2, 3, 4, 5]
    assert results[0].chunk.chunk_id == "sbn-tariff-006"
    assert results[0].rerank_score is not None
    assert results[0].bm25_rank is not None


def test_reranker_decides_the_final_order(dense):
    class PreferOne:
        model_name = "prefer-one"

        def score(self, query, texts):
            return [10.0 if "Card replacement" in t else 0.0 for t in texts]

    retriever = HybridRetriever(CHUNKS, BM25Index(CHUNKS), dense, PreferOne())
    results = retriever.retrieve("credit card fee")
    assert results[0].chunk.chunk_id == "sbs-tariff-005"


def test_filter_keeps_other_banks_out(retriever):
    search_filter = SearchFilter(institution="Sample Bank South")
    results = retriever.retrieve("minimum balance savings account", search_filter)
    assert results
    assert all(r.chunk.institution == "Sample Bank South" for r in results)


def test_nothing_to_find_gives_empty_list(retriever):
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve("fee", SearchFilter(institution="No Such Bank")) == []


def test_bm25_only_baseline_works_without_models():
    baseline = HybridRetriever(CHUNKS, BM25Index(CHUNKS))
    results = baseline.retrieve("premature withdrawal of a fixed deposit")
    assert results[0].chunk.chunk_id == "sbn-tariff-005"
    assert results[0].rerank_score is None
    assert results[0].dense_rank is None


def test_settings_are_checked():
    with pytest.raises(ValueError):
        RetrievalSettings(final_top_k=0)
    with pytest.raises(ValueError):
        RetrievalSettings(fused_top_k=3, final_top_k=5)
    small = HybridRetriever(CHUNKS, BM25Index(CHUNKS),
                            settings=RetrievalSettings(final_top_k=2))
    assert len(small.retrieve("credit card fee")) == 2


def test_broken_reranker_is_caught(dense):
    class Broken:
        model_name = "broken"

        def score(self, query, texts):
            return [1.0]

    retriever = HybridRetriever(CHUNKS, BM25Index(CHUNKS), dense, Broken())
    with pytest.raises(RuntimeError, match="wrong number"):
        retriever.retrieve("credit card fee")


def test_tool_result_has_matching_evidence_and_citations(retriever):
    result = to_tool_result(retriever.retrieve("children's savings account"))
    evidence, citations = result["evidence"], result["citations"]
    assert len(evidence) == len(citations) == len(result["ranking"]) == 5
    for item, citation in zip(evidence, citations):
        assert citation["evidence_id"] == item["id"]
        for field in ("source", "page", "section"):
            assert citation[field] == item[field]
    assert len({c["id"] for c in citations}) == 5


def test_tool_output_passes_the_projects_validator(retriever):
    """The answer step must be able to cite what document_search returns."""
    document_search = make_document_search(retriever)
    result = document_search("What is the late payment fee on the classic card?")
    top = result["evidence"][0]
    claim = "The classic credit card late payment fee is LKR 1,200."
    state = {
        "answer": claim,
        "claims": [{"text": claim, "evidence_ids": [top["id"]],
                    "citation_ids": [f"cite-{top['id']}"]}],
        "evidence": result["evidence"],
        "citations": result["citations"],
    }
    assert validate_answer_node(state)["validation_passed"] is True


def test_html_chunk_citation_has_section_not_page(retriever):
    question = "personal loan age salary permanent job"
    result = to_tool_result(retriever.retrieve(question))
    loan = next(e for e in result["evidence"] if e["id"] == "sbn-loan-001")
    assert loan["page"] is None
    assert loan["section"] == "Eligibility"


def test_warm_up_loads_the_models(dense):
    embedder, reranker = FakeEmbedder(), FakeReranker()
    dense_index = DenseIndex(dense.collection, embedder)
    HybridRetriever(CHUNKS, BM25Index(CHUNKS), dense_index, reranker).warm_up()
    assert embedder.calls == 1
    assert reranker.calls == 1


def test_real_reranker_calls_cross_encoder_correctly(monkeypatch):
    seen = {}

    class FakeCrossEncoder:
        def __init__(self, model_name):
            seen["model"] = model_name

        def predict(self, pairs, **options):
            seen["pairs"] = pairs
            return [0.5 for _ in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    reranker = CrossEncoderReranker("some/cross-encoder")
    assert reranker.score("q", ["a", "b"]) == [0.5, 0.5]
    assert seen["pairs"] == [("q", "a"), ("q", "b")]
    assert reranker.score("q", []) == []


def test_create_document_search_from_settings(monkeypatch, tmp_path):
    class NamedEmbedder(FakeEmbedder):
        def __init__(self, model_name):
            super().__init__()
            self.model_name = model_name

    class NamedReranker(FakeReranker):
        def __init__(self, model_name):
            super().__init__()
            self.model_name = model_name

    config = RetrievalConfig(chunks_path=str(SAMPLE),
                             chroma_dir=str(tmp_path / "chroma"),
                             embedding_model="fake-embed", reranker_model="fake-rank")
    DenseIndex.build(service.open_chroma(config.chroma_dir),
                     NamedEmbedder("fake-embed"), CHUNKS)
    monkeypatch.setattr(service, "SentenceTransformerEmbedder", NamedEmbedder)
    monkeypatch.setattr(service, "CrossEncoderReranker", NamedReranker)

    document_search = service.create_document_search(config)
    result = document_search("How do I escalate a complaint?")
    ids = [e["id"] for e in result["evidence"]]
    assert "sbn-complaint-002" in ids


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses in the script need this
    spec.loader.exec_module(module)
    return module


SAMPLE_TESTS = ROOT / "tests" / "fixtures" / "sample_test_set.csv"


def test_sample_test_set_loads_in_the_lecturers_format(retriever):
    script = _load_script("evaluate_retrieval")
    cases = script.load_cases(SAMPLE_TESTS, set(retriever.chunks_by_id))
    assert len(cases) == 10
    assert {c.type for c in cases} == set(script.TYPES)
    unanswerable = next(c for c in cases if c.type == "unanswerable")
    assert unanswerable.gold == frozenset()
    assert unanswerable.reference_answer == "REFUSE"


def test_evaluate_script_compares_three_versions(retriever, tmp_path, capsys):
    script = _load_script("evaluate_retrieval")
    cases = script.load_cases(SAMPLE_TESTS, set(retriever.chunks_by_id))
    all_results = script.compare(script.variants(retriever), cases)
    assert list(all_results) == ["BM25 only", "BM25 + dense (RRF)",
                                 "BM25 + dense + rerank"]
    for results in all_results.values():
        scores = script.score(results)
        assert scores.questions == 8  # 10 cases minus unanswerable and tool
        assert 0.0 <= scores.recall_at_k <= 1.0
        assert 0.0 <= scores.context_precision <= 1.0
        assert 0 <= scores.found <= 8

    script.print_report(all_results)
    out = capsys.readouterr().out
    assert "10 questions (8 with a gold chunk)" in out
    assert "of 8" in out
    assert "p95 ms" in out
    assert "unanswerable  1 questions, no gold chunk" in out

    out_csv = tmp_path / "results.csv"
    script.write_results(out_csv, all_results)
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("version,type,question,gold_chunk_ids,top_5")
    assert len(lines) == 1 + 3 * 10


@pytest.mark.parametrize(
    "row, message",
    [
        ("fee,normal,x,typo-id", "unknown chunk id"),
        ("fee,weird,x,real-id", "type must be one of"),
        ("fee,normal,x,", "required for this type"),
        ("fee,unanswerable,REFUSE,real-id", "no gold chunk"),
        (",normal,x,real-id", "question is empty"),
    ],
)
def test_evaluate_script_rejects_bad_rows(tmp_path, row, message):
    script = _load_script("evaluate_retrieval")
    csv_path = tmp_path / "q.csv"
    csv_path.write_text("question,type,reference_answer,gold_chunk_ids\n" + row + "\n",
                        encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        script.load_cases(csv_path, {"real-id"})


def test_evaluate_script_needs_all_columns(tmp_path):
    script = _load_script("evaluate_retrieval")
    csv_path = tmp_path / "q.csv"
    csv_path.write_text("question,relevant_chunk_ids\nfee,real-id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        script.load_cases(csv_path, {"real-id"})


def test_weighted_settings_change_fusion(dense):
    bm25_heavy = HybridRetriever(CHUNKS, BM25Index(CHUNKS), dense,
                                 settings=RetrievalSettings(bm25_weight=1.0,
                                                            dense_weight=0.0))
    results = bm25_heavy.retrieve("late payment fee")
    assert all(r.bm25_rank is not None for r in results)
    with pytest.raises(ValueError):
        RetrievalSettings(bm25_weight=0.0, dense_weight=0.0)
    with pytest.raises(ValueError):
        RetrievalSettings(dense_weight=-1.0)


def test_config_reads_stopword_switch(monkeypatch):
    from serendib_assistant.retrieval.config import load_config

    monkeypatch.setenv("BM25_REMOVE_STOPWORDS", "true")
    assert load_config().bm25_remove_stopwords is True
    monkeypatch.setenv("BM25_REMOVE_STOPWORDS", "no")
    assert load_config().bm25_remove_stopwords is False
    monkeypatch.delenv("BM25_REMOVE_STOPWORDS")
    config = load_config()
    assert config.bm25_remove_stopwords is False
    assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"


def test_try_search_prints_each_stage(retriever, capsys):
    script = _load_script("try_search")
    script.show(retriever, "late payment fee", SearchFilter(category="credit_card"))
    out = capsys.readouterr().out
    assert "BM25 (keyword match)" in out
    assert "Dense (meaning match)" in out
    assert "Final (after fusion and reranking)" in out
    assert "sbn-tariff-001" not in out  # a savings chunk: filtered out
