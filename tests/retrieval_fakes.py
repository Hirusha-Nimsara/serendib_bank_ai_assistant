"""Small fake models for the retrieval tests.

The real embedding and reranking models are large downloads, so the unit
tests (and CI) use these instead. They are simple but behave like the real
thing: similar words give similar vectors and higher scores.
"""

import math
import zlib

from serendib_assistant.retrieval.bm25 import tokenize

DIMENSIONS = 64


class FakeEmbedder:
    """Bag-of-words vector: each word adds 1 to one of 64 slots."""

    model_name = "fake-bag-of-words"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for token in tokenize(text):
                vector[zlib.crc32(token.encode()) % DIMENSIONS] += 1.0
            length = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / length for v in vector])
        return vectors


class FakeReranker:
    """Scores a text by how many of the question's words it contains."""

    model_name = "fake-word-overlap"

    def __init__(self):
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        question = set(tokenize(query))
        return [float(len(question & set(tokenize(text)))) for text in texts]
