"""Build the dense search index (Chroma) from the chunk file.

Run from the repository root, after the data pipeline has made the chunks:

    python scripts/build_index.py

Optional arguments override the .env settings:

    python scripts/build_index.py --chunks data/processed/chunks.jsonl \
        --chroma-dir chroma_db --model sentence-transformers/all-MiniLM-L6-v2

Run it again every time the chunk file changes. The search refuses to start
with an index that was built from other chunks.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# The project has no installable package yet, so add src/ to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv  # noqa: E402

from serendib_assistant.retrieval.chunks import (  # noqa: E402
    ChunkFileError,
    check_chunks,
    load_chunks,
    unused_keys,
)
from serendib_assistant.retrieval.config import load_config, open_chroma  # noqa: E402
from serendib_assistant.retrieval.dense import (  # noqa: E402
    DenseIndex,
    SentenceTransformerEmbedder,
)

LONG_WORDS = 180


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    config = load_config()

    parser = argparse.ArgumentParser(description="Build the Chroma search index.")
    parser.add_argument("--chunks", default=config.chunks_path)
    parser.add_argument("--chroma-dir", default=config.chroma_dir)
    parser.add_argument("--model", default=config.embedding_model)
    args = parser.parse_args(argv)

    try:
        chunks = load_chunks(args.chunks)
    except ChunkFileError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Report problems that do not stop the build but hurt citations or search.
    for warning in check_chunks(chunks):
        print(f"Check: {warning}.", file=sys.stderr)
    extra = unused_keys(args.chunks)
    if extra:
        listed = ", ".join(f"{key} ({n})" for key, n in extra.items())
        print(
            f"Check: keys the search does not read: {listed}. Fine for extra "
            "fields, but check for typos (page_number instead of page).",
            file=sys.stderr,
        )

    # all-MiniLM-L6-v2 reads at most 256 word pieces (about 180 English words,
    # fewer with many numbers). Longer chunks are cut, so warn about them.
    long_chunks = [c for c in chunks if len(f"{c.title} {c.text}".split()) > LONG_WORDS]
    if long_chunks:
        print(
            f"Warning: {len(long_chunks)} of {len(chunks)} chunks have more than "
            f"{LONG_WORDS} words. The embedding model may not read their end. "
            "Ask the data pipeline for shorter chunks.",
            file=sys.stderr,
        )

    started = time.perf_counter()
    DenseIndex.build(
        open_chroma(args.chroma_dir),
        SentenceTransformerEmbedder(args.model),
        chunks,
    )
    seconds = time.perf_counter() - started
    print(
        f"Indexed {len(chunks)} chunks from {args.chunks} into {args.chroma_dir} "
        f"with {args.model} in {seconds:.1f} s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
