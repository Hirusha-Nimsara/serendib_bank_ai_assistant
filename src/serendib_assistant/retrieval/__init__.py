"""Hybrid retrieval for the Serendib Bank assistant.

The pieces are kept in small modules so each one can be tested and explained
on its own:

- chunks.py   loads and checks the chunk file made by the data pipeline
- bm25.py     keyword search (BM25)
- fusion.py   reciprocal rank fusion (merges two ranked lists)
- filters.py  metadata filter (institution, category, effective date)
- dense.py    meaning-based search with an embedding model and Chroma
- config.py   settings read from .env
- rerank.py   cross-encoder reranking
- search.py   HybridRetriever: puts all the stages together
- tool.py     document_search(question), the tool the agent calls
- metrics.py  Recall@k and MRR for the evaluation
- service.py  builds the real retriever once at start-up
"""
