# Test fixtures

`sample_chunks.jsonl` is **synthetic test data** written by hand for the
retrieval tests. The banks, regulator, fees and links in it are made up
(`example.org` is a reserved test domain). It is not real banking information
and must never be indexed as part of the real document collection.

Each line follows the chunk format the data pipeline produces (see
`src/serendib_assistant/retrieval/chunks.py`).
