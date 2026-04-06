import json
import os
import string
import pickle
import math
from collections import Counter

from nltk.stem import PorterStemmer
from lib.constants import (
    BM25_B,
    BM25_IDF_DF_OFFSET,
    BM25_IDF_LOG_OFFSET,
    BM25_K1,
    BM25_LENGTH_RATIO_DECIMAL_PLACES,
    EXPECTED_SINGLE_TOKEN_COUNT,
    MAX_SEARCH_RESULTS,
)

# Get the directory of the current script to construct relative paths
script_dir = os.path.dirname(os.path.abspath(__file__))

# Shared cache directory used for persisted index artifacts.
CACHE_DIR = os.path.join(script_dir, '../..', 'cache')

# Construct the path to the movies.json file located in the data directory
data_path = os.path.join(script_dir, '../..', 'data', 'movies.json')

# Load the JSON data from the file to a Python dictionary
# This data contains a list of movies with their details
with open(data_path, 'r') as f:
    data = json.load(f)

# Define a set of common English stop words to filter out during text processing
STOP_WORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am',
    'an', 'and', 'any', 'are', 'aren', 'arent', 'as', 'at', 'be', 'because',
    'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can',
    'couldn', 'couldnt', 'd', 'did', 'didn', 'didnt', 'do', 'does', 'doesn',
    'doesnt', 'doing', 'don', 'dont', 'down', 'during', 'each', 'few', 'for',
    'from', 'further', 'had', 'hadn', 'hadnt', 'has', 'hasn', 'hasnt', 'have',
    'haven', 'havent', 'having', 'he', 'hed', 'hell', 'hes', 'her', 'here',
    'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', 'id', 'ill', 'im',
    'ive', 'if', 'in', 'into', 'is', 'isn', 'isnt', 'it', 'itd', 'itll',
    'its', 'itself', 'just', 'll', 'm', 'ma', 'me', 'mightn',
    'mightnt', 'more', 'most', 'mustn', 'mustnt', 'my', 'myself', 'needn',
    'neednt', 'no', 'nor', 'not', 'now', 'o', 'of', 'off', 'on', 'once', 'only',
    'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 're', 's',
    'same', 'shan', 'shant', 'she', 'shed', 'shell', 'shes', 'should',
    'shouldve', 'shouldn', 'shouldnt', 'so', 'some', 'such', 't', 'than',
    'that', 'thatll', 'the', 'their', 'theirs', 'them', 'themselves', 'then',
    'there', 'these', 'they', 'theyd', 'theyll', 'theyre', 'theyve', 'this',
    'those', 'through', 'to', 'too', 'under', 'until', 'up', 've', 'very', 'was',
    'wasn', 'wasnt', 'we', 'wed', 'well', 'were', 'weve', 'were', 'weren',
    'werent', 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why',
    'will', 'with', 'won', 'wont', 'wouldn', 'wouldnt', 'y', 'you', 'youd',
    'youll', 'youre', 'youve', 'your', 'yours', 'yourself', 'yourselves'
}

# Initialize a Porter Stemmer for stemming words during text processing
stemmer = PorterStemmer()
# Create a translation table to remove punctuation from text during normalization
PUNCTUATION_TABLE = str.maketrans('', '', string.punctuation)


def normalize_text(text):
    """Convert text to lowercase and remove punctuation."""
    return text.lower().translate(PUNCTUATION_TABLE)


def tokenize(text):
    """Split normalized text into individual words."""
    normalized = normalize_text(text)
    return normalized.split()


def process_text(text):
    """Perform full preprocessing: normalize, tokenize, stop-word filter, and stem."""
    tokens = tokenize(text)
    filtered = [token for token in tokens if token and token not in STOP_WORDS]
    return [stemmer.stem(token) for token in filtered]


def search_movies(query):
    """
    Search for movies whose titles contain the given query string (case-insensitive).
    Returns up to MAX_SEARCH_RESULTS movie titles that match,
    ordered by their ID (which corresponds to the order in the data).

    Args:
        query (str): The search query string.

    Returns:
        list: A list of up to MAX_SEARCH_RESULTS movie titles that contain
            the query in their title.
    """
    query_tokens = process_text(query)
    results = []

    for movie in data['movies']:
        title_tokens = process_text(movie['title'])
        if any(
            query_token in title_token
            for query_token in query_tokens
            for title_token in title_tokens
        ):
            results.append(movie['title'])
            if len(results) >= MAX_SEARCH_RESULTS:
                break

    return results


class InvertedIndex:
    """
    InvertedIndex class for efficient text search over movie documents.

    This class maintains an inverted index mapping tokens to document IDs,
    and a document map for quick access to full movie objects.
    """

    def __init__(self):
        """Initialize the inverted index, document map, and term frequencies."""
        self.index = {}  # dict[str, set[int]]: token -> set of document IDs
        self.docmap = {}  # dict[int, dict]: document ID -> movie object
        self.term_frequencies = {}  # dict[int, Counter]: document ID -> token counts
        self.doc_lengths = {}  # dict[int, int]: document ID -> total processed token count
        self.doc_lengths_path = os.path.join(CACHE_DIR, 'doc_lengths.pkl')

    def __add_document(self, doc_id, text):
        """
        Add a document to the inverted index.

        Tokenizes the text and maps each token to the document ID.

        Args:
            doc_id (int): The unique identifier for the document
            text (str): The text content to index
        """
        tokens = process_text(text)
        self.term_frequencies.setdefault(doc_id, Counter())
        # BM25 length normalization should use indexed token count.
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            # Increment the term frequency counter for this document and token.
            self.term_frequencies[doc_id][token] += 1

    def get_documents(self, term):
        """
        Retrieve document IDs containing the given term.

        Args:
            term (str): The search term to look up

        Returns:
            list[int]: Sorted list of document IDs containing the term
        """
        term = term.lower()
        if term in self.index:
            return sorted(list(self.index[term]))
        return []

    def get_tf(self, doc_id, term):
        """Return the frequency of a single term in the given document.

        This method tokenizes the supplied term and assumes exactly one
        token is provided. If more than one token is detected, it raises an
        exception because TF lookup is defined for a single term only.
        """
        tokens = process_text(term)
        if len(tokens) != EXPECTED_SINGLE_TOKEN_COUNT:
            raise ValueError("Expected exactly one token for term frequency lookup")
        token = tokens[0]
        return self.term_frequencies.get(doc_id, Counter()).get(token, 0)

    def __get_avg_doc_length(self) -> float:
        """Return the average processed token count across indexed documents."""
        if not self.doc_lengths:
            return 0.0
        total_doc_length = sum(self.doc_lengths.values())
        return total_doc_length / len(self.doc_lengths)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        """Return BM25-saturated term frequency for a document term.

        Uses BM25 TF saturation with document-length normalization:
        (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avg_doc_len)))
        where tf is the raw term frequency from get_tf.
        """
        tf = self.get_tf(doc_id, term)
        avg_doc_length = self.__get_avg_doc_length()
        if avg_doc_length == 0.0:
            return 0.0

        doc_length = self.doc_lengths.get(doc_id, 0)
        # Round length ratio for stable BM25 normalization output in CLI examples.
        length_ratio = round(
            doc_length / avg_doc_length,
            BM25_LENGTH_RATIO_DECIMAL_PLACES,
        )
        length_norm = 1 - b + b * length_ratio
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def get_bm25_idf(self, term: str) -> float:
        """Return the BM25 IDF score for a single term.

        Uses the BM25 IDF formula:
        log((N - df + 0.5) / (df + 0.5) + 1)
        where N is total document count and df is document frequency.
        """
        tokens = process_text(term)
        if len(tokens) != EXPECTED_SINGLE_TOKEN_COUNT:
            raise ValueError("Expected exactly one token for BM25 IDF lookup")

        token = tokens[0]
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.get_documents(token))
        return math.log(
            (
                (total_doc_count - term_match_doc_count + BM25_IDF_DF_OFFSET)
                / (term_match_doc_count + BM25_IDF_DF_OFFSET)
            )
            + BM25_IDF_LOG_OFFSET
        )

    def bm25(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        """Return the full BM25 score contribution for one document term.

        BM25 for a document-term pair is the product of BM25 TF and BM25 IDF.
        """
        bm25_tf = self.get_bm25_tf(doc_id, term, k1, b)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int = MAX_SEARCH_RESULTS):
        """Return top documents ranked by summed BM25 scores for query terms.

        The query is tokenized with process_text. For each indexed document,
        BM25 scores are summed across all query tokens.
        """
        query_tokens = process_text(query)
        if not query_tokens:
            return []

        scores = {}
        for doc_id in self.docmap:
            total_score = 0.0
            for token in query_tokens:
                total_score += self.bm25(doc_id, token)
            scores[doc_id] = total_score

        sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return sorted_scores[:limit]

    def build(self):
        """
        Build the inverted index from all movies in the dataset.

        Processes each movie's title and description, storing the full
        movie object in docmap and indexing the combined text.
        """
        for movie in data['movies']:
            self.docmap[movie['id']] = movie
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie['id'], text)

    def save(self):
        """
        Save the index, document map, and term frequencies to disk using pickle.

        Creates the cache directory if it doesn't exist.
        Files saved: cache/index.pkl, cache/docmap.pkl,
        cache/term_frequencies.pkl, cache/doc_lengths.pkl
        """
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(os.path.join(CACHE_DIR, 'index.pkl'), 'wb') as f:
            pickle.dump(self.index, f)
        with open(os.path.join(CACHE_DIR, 'docmap.pkl'), 'wb') as f:
            pickle.dump(self.docmap, f)
        # Persist raw term frequency counters for each indexed document.
        with open(os.path.join(CACHE_DIR, 'term_frequencies.pkl'), 'wb') as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, 'wb') as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        """
        Load the index and document map from disk using pickle.

        Files loaded: cache/index.pkl, cache/docmap.pkl,
        cache/term_frequencies.pkl, and cache/doc_lengths.pkl

        Raises:
            FileNotFoundError: If either index.pkl or docmap.pkl doesn't exist
        """
        index_path = os.path.join(CACHE_DIR, 'index.pkl')
        docmap_path = os.path.join(CACHE_DIR, 'docmap.pkl')
        term_freq_path = os.path.join(CACHE_DIR, 'term_frequencies.pkl')

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(docmap_path):
            raise FileNotFoundError(f"Document map file not found: {docmap_path}")
        if not os.path.exists(term_freq_path):
            raise FileNotFoundError(f"Term frequencies file not found: {term_freq_path}")
        if not os.path.exists(self.doc_lengths_path):
            raise FileNotFoundError(f"Document lengths file not found: {self.doc_lengths_path}")

        with open(index_path, 'rb') as f:
            self.index = pickle.load(f)
        with open(docmap_path, 'rb') as f:
            self.docmap = pickle.load(f)
        with open(term_freq_path, 'rb') as f:
            self.term_frequencies = pickle.load(f)
        with open(self.doc_lengths_path, 'rb') as f:
            self.doc_lengths = pickle.load(f)

        # Backward compatibility: older caches stored raw token counts.
        # Rebuild lengths from term frequencies so BM25 normalization
        # uses the same processed token space as indexing.
        for doc_id, term_counts in self.term_frequencies.items():
            expected_length = sum(term_counts.values())
            if self.doc_lengths.get(doc_id) != expected_length:
                self.doc_lengths[doc_id] = expected_length


def bm25_idf_command(term: str) -> float:
    """Load the index from disk and return BM25 IDF for a single term."""
    index = InvertedIndex()
    index.load()
    return index.get_bm25_idf(term)


def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
    """Load the index from disk and return BM25 TF for a document term."""
    index = InvertedIndex()
    index.load()
    return index.get_bm25_tf(doc_id, term, k1, b)


def bm25_search_command(query: str, limit: int = MAX_SEARCH_RESULTS):
    """Load the index from disk and return top BM25 search results."""
    index = InvertedIndex()
    index.load()
    return index.bm25_search(query, limit)