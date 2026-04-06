# RAG Search Engine Learning Project

This repository is an incremental learning project inspired by the Boot.dev course on retrieval-augmented generation.

The implementation starts with a simple inverted index over movie data, and adds features step by step:

- `build`: index documents and save cache files
- `search`: look up movies by term
- `tf`: return the term frequency of a token in a specific document
- `idf`: return the inverse document frequency of a term
- `tfidf`: return the TF-IDF score for a token in a specific document
- `bm25idf`: return the BM25 IDF score for a term using the stabilized formula `log((N - df + 0.5) / (df + 0.5) + 1)`
- `bm25tf`: return the BM25 term-frequency component with saturation and document-length normalization using `(tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avg_doc_len)))` (defaults `k1=1.5`, `b=0.75`; CLI usage: `bm25tf <doc_id> <term> [k1] [b]`)
- `bm25search`: return top documents ranked by full BM25 score, where each query term contributes `bm25_tf * bm25_idf` and per-document totals are summed across query tokens (CLI usage: `bm25search <query> [--limit N]`)
- `semantic_search_cli.py verify`: load the `all-MiniLM-L6-v2` embedding model and print model metadata (`Model loaded: ...`, `Max sequence length: ...`) for setup verification

Cache files are stored in `cache/` using `pickle` so the index can be reloaded quickly (`index.pkl`, `docmap.pkl`, `term_frequencies.pkl`, and `doc_lengths.pkl`). BM25 document length is tracked as the processed/indexed token count (after normalization, stop-word filtering, and stemming), matching the term-frequency token space.

## Constants

Numeric defaults are centralized in `cli/lib/constants.py` so scoring behavior
and CLI behavior are easy to inspect and tune while learning.

| Constant | Value | Purpose |
| --- | --- | --- |
| `MAX_SEARCH_RESULTS` | `5` | Maximum number of results shown by search helpers and CLI search output. |
| `EXPECTED_SINGLE_TOKEN_COUNT` | `1` | Validation rule for APIs that require exactly one processed token. |
| `IDF_SMOOTHING_OFFSET` | `1.0` | Smoothing used by basic IDF/TF-IDF: `log((N + 1) / (df + 1))`. |
| `BM25_K1` | `1.5` | BM25 TF saturation control parameter. |
| `BM25_B` | `0.75` | BM25 document-length normalization strength. |
| `BM25_IDF_DF_OFFSET` | `0.5` | BM25 document-frequency stabilization term in IDF. |
| `BM25_IDF_LOG_OFFSET` | `1.0` | BM25 IDF additive offset inside log expression. |
| `BM25_LENGTH_RATIO_DECIMAL_PLACES` | `2` | Decimal precision used when rounding `doc_len / avg_doc_len` before BM25 TF length normalization. |
| `SCORE_DECIMAL_PLACES` | `2` | Decimal precision for printed scoring output in CLI commands. |
| `EXIT_FAILURE_CODE` | `1` | Process exit code used by CLI on failure paths. |

## Semantic Embeddings

Semantic embedding setup now uses `sentence-transformers` with the pre-trained model
`all-MiniLM-L6-v2` through `cli/lib/semantic_search.py`.

- Install dependency set with `uv add sentence-transformers`
- Verify model loading with `uv run python cli/semantic_search_cli.py verify`
- First run downloads model files; subsequent runs load from local cache
