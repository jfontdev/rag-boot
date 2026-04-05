import json
import os
import string
import pickle

from nltk.stem import PorterStemmer

# Get the directory of the current script to construct relative paths
script_dir = os.path.dirname(os.path.abspath(__file__))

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
    Returns up to 5 movie titles that match, ordered by their ID (which corresponds to the order in the data).

    Args:
        query (str): The search query string.

    Returns:
        list: A list of up to 5 movie titles that contain the query in their title.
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
            if len(results) >= 5:
                break

    return results


class InvertedIndex:
    def __init__(self):
        self.index = {}  # dict[str, set[int]]
        self.docmap = {}  # dict[int, dict]

    def __add_document(self, doc_id, text):
        tokens = process_text(text)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)

    def get_documents(self, term):
        term = term.lower()
        if term in self.index:
            return sorted(list(self.index[term]))
        return []

    def build(self):
        for movie in data['movies']:
            self.docmap[movie['id']] = movie
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie['id'], text)

    def save(self):
        cache_dir = os.path.join(script_dir, '../..', 'cache')
        os.makedirs(cache_dir, exist_ok=True)
        with open(os.path.join(cache_dir, 'index.pkl'), 'wb') as f:
            pickle.dump(self.index, f)
        with open(os.path.join(cache_dir, 'docmap.pkl'), 'wb') as f:
            pickle.dump(self.docmap, f)