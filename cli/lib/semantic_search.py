"""Semantic search helpers for embedding-based retrieval experiments."""

from sentence_transformers import SentenceTransformer


class SemanticSearch:
    """Load and hold the embedding model used for semantic search."""

    def __init__(self):
        # The first load downloads model files; later runs use local cache.
        self.model = SentenceTransformer("all-MiniLM-L6-v2")


def verify_model():
    """Instantiate SemanticSearch and print key model metadata."""
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")