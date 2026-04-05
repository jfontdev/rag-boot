import json
import os

# Get the directory of the current script to construct relative paths
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the path to the movies.json file located in the data directory
data_path = os.path.join(script_dir, '../..', 'data', 'movies.json')

# Load the JSON data from the file to a Python dictionary
# This data contains a list of movies with their details
with open(data_path, 'r') as f:
    data = json.load(f)

def search_movies(query):
    """
    Search for movies whose titles contain the given query string (case-insensitive).
    Returns up to 5 movie titles that match, ordered by their ID (which corresponds to the order in the data).

    Args:
        query (str): The search query string.

    Returns:
        list: A list of up to 5 movie titles that contain the query in their title.
    """
    results = []  # Initialize an empty list to store matching movie titles

    query_lower = query.lower()  # Convert query to lowercase for case-insensitive matching

    for movie in data['movies']:  # Iterate through each movie in the dataset
        if query_lower in movie['title'].lower():  # Check if query is in the movie title (case-insensitive)
            results.append(movie['title'])  # Add the title to results
            if len(results) >= 5:  # Limit to 5 results
                break  # Stop searching once we have 5 results

    return results  # Return the list of matching titles