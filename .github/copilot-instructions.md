# Copilot Instructions

This repository is a learning project based on the Boot.dev course:
https://www.boot.dev/courses/learn-retrieval-augmented-generation

Key points for Copilot and reviewers:

- The project is being built incrementally, with complexity added step by step.
- The goal is to learn about retrieval-augmented generation (RAG) by implementing a simple search/indexing system over movie data.
- Keep changes easy to follow and educational rather than overly clever.
- Favor clear, explicit comments around indexing, tokenization, and term frequency logic.
- Use simple persistence with `pickle` in the `cache/` directory for the inverted index, document map, term frequencies, and document lengths.
- Centralize meaningful numeric defaults and formula offsets in `cli/lib/constants.py`, and document their values in `README.md`.
- Add CLI helpers that demonstrate how to build, query, and inspect the index, including TF, IDF, TF-IDF, BM25 IDF, and BM25 TF scoring commands with saturation and document-length normalization.
- BM25 TF examples should include both `k1` saturation and `b` document-length normalization with average document length, and show explicit `b` usage for normalized runs.
- BM25 search examples should combine BM25 TF and BM25 IDF into full BM25 document scores, sum scores across query tokens, and expose a `bm25search` CLI command with configurable result limits.
- BM25 document length normalization should use processed/indexed token counts so length stats align with term-frequency counters.
- BM25 TF normalization should round the document-length ratio (`doc_len / avg_doc_len`) to a documented precision constant before applying `b` normalization.
- Keep semantic search work isolated in `cli/semantic_search_cli.py` as a dedicated CLI entrypoint for embedding-based retrieval tasks.
- Semantic embedding setup should use `sentence-transformers` with `all-MiniLM-L6-v2` in `cli/lib/semantic_search.py` through a `SemanticSearch` class wrapper.
- Expose a semantic CLI `verify` command that instantiates `SemanticSearch` and prints model string representation plus `max_seq_length` for local setup checks.
- When making updates, explain what the code does and why it is useful for learning RAG.
- Keep documentation current after each task: update both `README.md` and `.github/copilot-instructions.md` when project behavior or capabilities change.
