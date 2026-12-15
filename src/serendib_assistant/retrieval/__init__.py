"""Hybrid retrieval for the Serendib Bank assistant.

The pieces are kept in small modules so each one can be tested and explained
on its own:

- chunks.py   loads and checks the chunk file made by the data pipeline
- bm25.py     keyword search (BM25)
- fusion.py   reciprocal rank fusion (merges two ranked lists)
"""
