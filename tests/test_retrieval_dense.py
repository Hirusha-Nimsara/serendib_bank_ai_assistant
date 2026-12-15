import importlib.util
import sys
import types
import uuid
from pathlib import Path

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings
from retrieval_fakes import FakeEmbedder

from serendib_assistant.retrieval.chunks import load_chunks
from serendib_assistant.retrieval.dense import (
    DenseIndex,
    IndexNotReadyError,
    SentenceTransformerEmbedder,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "fixtures" / "sample_chunks.jsonl"
CHUNKS = load_chunks(SAMPLE)


@pytest.fixture(scope="module")
def client():
    # In-memory Chroma: nothing is written to disk.
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


@pytest.fixture
def name():
    # Each test gets its own collection, so tests cannot affect each other.
    return f"test-{uuid.uuid4().hex[:12]}"


def test_build_then_search_finds_the_right_chunk(client, name):
    index = DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)
    hits = index.search("children's savings account under 18", top_k=3)
    assert hits[0][0] == "sbn-tariff-002"
    similarities = [score for _, score in hits]
    assert similarities == sorted(similarities, reverse=True)
    assert index.collection.count() == len(CHUNKS)


def test_small_batches_store_every_chunk(client, name):
    index = DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name,
                             batch_size=5)
    assert index.collection.count() == len(CHUNKS)


def test_allowed_ids_limit_dense_results(client, name):
    index = DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)
    allowed = {"sbs-tariff-001", "sbs-tariff-003"}
    hits = index.search("minimum balance", top_k=10, allowed_ids=allowed)
    assert {cid for cid, _ in hits} == allowed
    assert index.search("minimum balance", allowed_ids=set()) == []


def test_empty_question_or_zero_top_k(client, name):
    index = DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)
    assert index.search("  ") == []
    assert index.search("fee", top_k=0) == []


def test_open_checks_the_index_matches(client, name):
    with pytest.raises(IndexNotReadyError, match="No dense index"):
        DenseIndex.open(client, FakeEmbedder(), CHUNKS, collection_name=name)

    DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)
    opened = DenseIndex.open(client, FakeEmbedder(), CHUNKS, collection_name=name)
    assert opened.search("late payment fee")

    with pytest.raises(IndexNotReadyError, match="different chunks"):
        DenseIndex.open(client, FakeEmbedder(), CHUNKS[:-1], collection_name=name)

    other_model = FakeEmbedder()
    other_model.model_name = "another-model"
    with pytest.raises(IndexNotReadyError, match="another-model"):
        DenseIndex.open(client, other_model, CHUNKS, collection_name=name)


def test_incomplete_index_is_refused(client, name):
    index = DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)
    index.collection.delete(ids=[CHUNKS[0].chunk_id])  # as if the build stopped early
    with pytest.raises(IndexNotReadyError, match="stopped early"):
        DenseIndex.open(client, FakeEmbedder(), CHUNKS, collection_name=name)


def test_rebuild_replaces_the_old_index(client, name):
    DenseIndex.build(client, FakeEmbedder(), CHUNKS, collection_name=name)
    index = DenseIndex.build(client, FakeEmbedder(), CHUNKS[:3], collection_name=name)
    assert index.collection.count() == 3


def test_real_embedder_calls_sentence_transformers_correctly(monkeypatch):
    seen = {}

    class FakeModel:
        def __init__(self, model_name):
            seen["model"] = model_name

        def encode(self, texts, **options):
            seen["options"] = options
            return np.ones((len(texts), 3))

    fake_module = types.SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder("some/model")
    assert embedder.embed(["a", "b"]) == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert seen["model"] == "some/model"
    assert seen["options"]["normalize_embeddings"] is True


def test_build_index_script(monkeypatch, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "build_index", ROOT / "scripts" / "build_index.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    class NamedFake(FakeEmbedder):
        def __init__(self, model_name):
            super().__init__()
            self.model_name = model_name

    monkeypatch.setattr(script, "SentenceTransformerEmbedder", NamedFake)
    chroma_dir = tmp_path / "chroma"
    code = script.main(["--chunks", str(SAMPLE), "--chroma-dir", str(chroma_dir),
                        "--model", "fake-model"])
    assert code == 0
    assert "Indexed 24 chunks" in capsys.readouterr().out
    assert chroma_dir.exists()

    missing = script.main(["--chunks", str(tmp_path / "none.jsonl"),
                           "--chroma-dir", str(chroma_dir)])
    assert missing == 1
    assert "not found" in capsys.readouterr().err


def test_build_index_warns_about_long_chunks(monkeypatch, tmp_path, capsys):
    import json

    spec = importlib.util.spec_from_file_location(
        "build_index_long", ROOT / "scripts" / "build_index.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    class NamedFake(FakeEmbedder):
        def __init__(self, model_name):
            super().__init__()
            self.model_name = model_name

    monkeypatch.setattr(script, "SentenceTransformerEmbedder", NamedFake)
    long_text = " ".join(["fee"] * 300)
    chunk = {"chunk_id": "long-1", "document_id": "d", "text": long_text, "title": "T",
             "publisher": "P", "source_url": "https://example.org/t"}
    path = tmp_path / "long.jsonl"
    path.write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    code = script.main(["--chunks", str(path), "--chroma-dir", str(tmp_path / "c"),
                        "--model", "fake"])
    assert code == 0
    assert "1 of 1 chunks have more than 180 words" in capsys.readouterr().err
