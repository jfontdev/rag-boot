# RAG Search Engine Learning Project

This repository is an incremental learning project inspired by the Boot.dev course on retrieval-augmented generation.

The implementation starts with a simple inverted index over movie data, and adds features step by step:

- `build`: index documents and save cache files
- `search`: look up movies by term
- `tf`: return the term frequency of a token in a specific document
- `idf`: return the inverse document frequency of a term
- `tfidf`: return the TF-IDF score for a token in a specific document
- `bm25idf`: return the BM25 IDF score for a term using the stabilized formula `log((N - df + 0.5) / (df + 0.5) + 1)`

Cache files are stored in `cache/` using `pickle` so the index can be reloaded quickly.
