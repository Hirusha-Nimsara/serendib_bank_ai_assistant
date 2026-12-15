import json
from pathlib import Path

import pytest

from serendib_assistant.retrieval.chunks import (
    ChunkFileError,
    check_chunks,
    chunk_from_dict,
    load_chunks,
    unused_keys,
)

SAMPLE = Path(__file__).parent / "fixtures" / "sample_chunks.jsonl"


def good_chunk(**changes):
    data = {
        "chunk_id": "c1",
        "document_id": "d1",
        "text": "Minimum balance is LKR 1,000.",
        "title": "Tariff",
        "publisher": "Sample Bank",
        "source_url": "https://example.org/t",
    }
    data.update(changes)
    return data


def write_lines(tmp_path, lines):
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_sample_file_loads_every_chunk():
    chunks = load_chunks(SAMPLE)
    assert len(chunks) == 24
    assert len({c.chunk_id for c in chunks}) == 24
    first = chunks[0]
    assert first.chunk_id == "sbn-tariff-001"
    assert first.page == 2
    assert first.source_format == "pdf"


def test_html_chunks_have_no_page():
    chunks = {c.chunk_id: c for c in load_chunks(SAMPLE)}
    assert chunks["sbn-loan-001"].page is None
    assert chunks["sbn-loan-001"].section == "Eligibility"


@pytest.mark.parametrize("field", ["chunk_id", "document_id", "text", "title",
                                   "publisher", "source_url"])
def test_missing_required_field_is_rejected(field):
    with pytest.raises(ChunkFileError, match=field):
        chunk_from_dict(good_chunk(**{field: "  "}))


def test_page_as_text_is_accepted_but_not_words():
    assert chunk_from_dict(good_chunk(page="4")).page == 4
    with pytest.raises(ChunkFileError, match="page"):
        chunk_from_dict(good_chunk(page="four"))
    with pytest.raises(ChunkFileError, match="page"):
        chunk_from_dict(good_chunk(page=0))
    with pytest.raises(ChunkFileError, match="page"):
        # superscript 2 passes str.isdigit() but is not a page number
        chunk_from_dict(good_chunk(page="\u00b2"))


@pytest.mark.parametrize("bad", ["01/03/2026", "20261215", "2026-02-30", 20261215,
                                 "2026-1-5"])
def test_bad_date_is_rejected(bad):
    with pytest.raises(ChunkFileError, match="effective_date"):
        chunk_from_dict(good_chunk(effective_date=bad))


def test_empty_date_is_allowed():
    assert chunk_from_dict(good_chunk(effective_date="")).effective_date == ""
    assert chunk_from_dict(good_chunk(effective_date=None)).effective_date == ""


def test_broken_json_reports_the_line(tmp_path):
    path = write_lines(tmp_path, [json.dumps(good_chunk()), "{not json"])
    with pytest.raises(ChunkFileError, match="line 2"):
        load_chunks(path)


def test_duplicate_chunk_id_is_rejected(tmp_path):
    line = json.dumps(good_chunk())
    path = write_lines(tmp_path, [line, line])
    with pytest.raises(ChunkFileError, match="duplicate"):
        load_chunks(path)


def test_blank_lines_are_skipped(tmp_path):
    path = write_lines(tmp_path, ["", json.dumps(good_chunk()), "   "])
    assert len(load_chunks(path)) == 1


def test_missing_and_empty_files_are_errors(tmp_path):
    with pytest.raises(ChunkFileError, match="not found"):
        load_chunks(tmp_path / "nope.jsonl")
    empty = write_lines(tmp_path, [""])
    with pytest.raises(ChunkFileError, match="empty"):
        load_chunks(empty)


def test_sample_chunks_pass_every_check():
    assert check_chunks(load_chunks(SAMPLE)) == []


def test_check_chunks_reports_each_problem():
    chunks = [
        chunk_from_dict(good_chunk(chunk_id="a", format="pdf")),  # no page
        chunk_from_dict(good_chunk(chunk_id="b", format="html")),  # no section
        chunk_from_dict(good_chunk(chunk_id="c", category="credit card",
                                   institution="X", format="pdf", page=1)),
        chunk_from_dict(good_chunk(chunk_id="d", text="\u0db6\u0dd0\u0d82\u0d9a\u0dd4 "
                                   "\u0d9c\u0dcf\u0dc3\u0dca\u0dad\u0dd4 fee")),
    ]
    report = " | ".join(check_chunks(chunks))
    assert "1 of 4 PDF chunks have no page number" in report
    assert "1 of 4 web-page chunks have no section" in report
    assert "outside the agreed list" in report
    assert "mostly not English" in report
    assert "have no institution" in report


def test_unused_keys_finds_typos(tmp_path):
    line = json.dumps(good_chunk(page_number=3, source_format="pdf", status="accepted"))
    path = write_lines(tmp_path, [line, line])
    assert unused_keys(path) == {"page_number": 2, "source_format": 2, "status": 2}
    assert unused_keys(SAMPLE) == {}
