import argparse
import sys
import os

from lib.data_parsing import search_movies  # Import the search function from data_parsing

def main():
    """
    Main function to handle command-line interface for movie search.
    Parses arguments, performs search, and prints results in a formatted list.
    """
    parser = argparse.ArgumentParser(description='Keyword Search CLI')  # Initialize argument parser
    subparsers = parser.add_subparsers(dest='command', help='Available commands')  # Set up subcommands

    # Define the 'search' subcommand
    search_parser = subparsers.add_parser('search', help='Search movies using BM25')
    search_parser.add_argument('query', type=str, help='Search query')  # Require a query string

    args = parser.parse_args()  # Parse command-line arguments

    match args.command:  # Match the command provided
        case 'search':  # Handle the search command
            print(f'Searching for: {args.query}')  # Display the query being searched
            results = search_movies(args.query)  # Perform the search
            if results:  # If results are found
                for i, title in enumerate(results, 1):  # Number the results starting from 1
                    print(f'{i}. {title}')  # Print each result
            else:  # If no results
                print('No results found.')  # Inform user of no matches
        case _:  # Default case for invalid commands
            parser.print_help()  # Show help information

if __name__ == '__main__':
    main()  # Execute main function when script runs directly