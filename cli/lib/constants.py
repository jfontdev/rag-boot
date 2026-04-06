"""Shared constants used by retrieval scoring and CLI helpers."""

# Search behavior
MAX_SEARCH_RESULTS = 5

# Token validation helpers
EXPECTED_SINGLE_TOKEN_COUNT = 1

# Generic scoring smoothing value used in basic IDF/TF-IDF
IDF_SMOOTHING_OFFSET = 1.0

# BM25 scoring defaults
BM25_K1 = 1.5
BM25_B = 0.75
BM25_IDF_DF_OFFSET = 0.5
BM25_IDF_LOG_OFFSET = 1.0
BM25_LENGTH_RATIO_DECIMAL_PLACES = 2

# CLI output and process behavior
SCORE_DECIMAL_PLACES = 2
EXIT_FAILURE_CODE = 1