import argparse
import sys
import math

from lib.constants import (
    BM25_B,
    BM25_K1,
    EXIT_FAILURE_CODE,
    EXPECTED_SINGLE_TOKEN_COUNT,
    IDF_SMOOTHING_OFFSET,
    MAX_SEARCH_RESULTS,
    SCORE_DECIMAL_PLACES,
)
from lib.data_parsing import (
    process_text,
    InvertedIndex,
    bm25_idf_command,
    bm25_tf_command,
    bm25_search_command,
)  # Import helpers from data_parsing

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

    # Define the 'build' subcommand
    build_parser = subparsers.add_parser('build', help='Build the inverted index')

    # Define the 'tf' subcommand
    tf_parser = subparsers.add_parser('tf', help='Print term frequency for a document')
    tf_parser.add_argument('doc_id', type=int, help='Document ID')
    tf_parser.add_argument('term', type=str, help='Term to look up')

    # Define the 'idf' subcommand
    idf_parser = subparsers.add_parser('idf', help='Print inverse document frequency for a term')
    idf_parser.add_argument('term', type=str, help='Term to look up')

    # Define the 'tfidf' subcommand
    tfidf_parser = subparsers.add_parser('tfidf', help='Print TF-IDF score for a document term')
    tfidf_parser.add_argument('doc_id', type=int, help='Document ID')
    tfidf_parser.add_argument('term', type=str, help='Term to look up')

    # Define the 'bm25idf' subcommand
    bm25_idf_parser = subparsers.add_parser('bm25idf', help='Get BM25 IDF score for a given term')
    bm25_idf_parser.add_argument('term', type=str, help='Term to get BM25 IDF score for')

    # Define the 'bm25tf' subcommand
    bm25_tf_parser = subparsers.add_parser('bm25tf', help='Get BM25 TF score for a given document ID and term')
    bm25_tf_parser.add_argument('doc_id', type=int, help='Document ID')
    bm25_tf_parser.add_argument('term', type=str, help='Term to get BM25 TF score for')
    bm25_tf_parser.add_argument('k1', type=float, nargs='?', default=BM25_K1, help='Tunable BM25 K1 parameter')
    bm25_tf_parser.add_argument('b', type=float, nargs='?', default=BM25_B, help='Tunable BM25 b parameter')

    # Define the 'bm25search' subcommand
    bm25search_parser = subparsers.add_parser('bm25search', help='Search movies using full BM25 scoring')
    bm25search_parser.add_argument('query', type=str, help='Search query')
    bm25search_parser.add_argument('--limit', type=int, default=MAX_SEARCH_RESULTS, help='Maximum results to return')

    args = parser.parse_args()  # Parse command-line arguments

    match args.command:  # Match the command provided
        case 'search':  # Handle the search command
            print(f'Searching for: {args.query}')  # Display the query being searched
            index = InvertedIndex()
            try:
                index.load()
            except FileNotFoundError as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)

            # Process query tokens and get matching documents
            query_tokens = process_text(args.query)
            matched_docs = set()
            for token in query_tokens:
                doc_ids = index.get_documents(token)
                matched_docs.update(doc_ids)
                if len(matched_docs) >= MAX_SEARCH_RESULTS:
                    break

            # Limit to MAX_SEARCH_RESULTS results.
            matched_docs = sorted(list(matched_docs))[:MAX_SEARCH_RESULTS]

            if matched_docs:
                for i, doc_id in enumerate(matched_docs, EXPECTED_SINGLE_TOKEN_COUNT):
                    title = index.docmap[doc_id]['title']
                    print(f'{i}. {title} (ID: {doc_id})')
            else:
                print('No results found.')
        case 'build':  # Handle the build command
            index = InvertedIndex()
            index.build()
            index.save()
        case 'tf':  # Handle the tf command
            index = InvertedIndex()
            try:
                index.load()
            except FileNotFoundError as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)

            try:
                tf_count = index.get_tf(args.doc_id, args.term)
                # Print the raw term frequency for the document; prints 0 if missing.
                print(tf_count)
            except ValueError as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)
        case 'idf':  # Handle the idf command
            index = InvertedIndex()
            try:
                index.load()
            except FileNotFoundError as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)

            processed_terms = process_text(args.term)
            term = processed_terms[0] if len(processed_terms) == EXPECTED_SINGLE_TOKEN_COUNT else ''
            total_doc_count = len(index.docmap)
            term_match_doc_count = len(index.get_documents(term))
            idf = math.log(
                (total_doc_count + IDF_SMOOTHING_OFFSET)
                / (term_match_doc_count + IDF_SMOOTHING_OFFSET)
            )
            print(
                f"Inverse document frequency of '{args.term}': "
                f"{idf:.{SCORE_DECIMAL_PLACES}f}"
            )
        case 'tfidf':  # Handle the tfidf command
            index = InvertedIndex()
            try:
                index.load()
            except FileNotFoundError as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)

            try:
                tf_count = index.get_tf(args.doc_id, args.term)
                processed_terms = process_text(args.term)
                if len(processed_terms) != EXPECTED_SINGLE_TOKEN_COUNT:
                    raise ValueError("Expected exactly one token for TF-IDF lookup")
                term = processed_terms[0]
                total_doc_count = len(index.docmap)
                term_match_doc_count = len(index.get_documents(term))
                idf = math.log(
                    (total_doc_count + IDF_SMOOTHING_OFFSET)
                    / (term_match_doc_count + IDF_SMOOTHING_OFFSET)
                )
                tf_idf = tf_count * idf
                print(
                    f"TF-IDF score of '{args.term}' in document '{args.doc_id}': "
                    f"{tf_idf:.{SCORE_DECIMAL_PLACES}f}"
                )
            except ValueError as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)
        case 'bm25idf':  # Handle the bm25idf command
            try:
                bm25idf = bm25_idf_command(args.term)
                print(f"BM25 IDF score of '{args.term}': {bm25idf:.{SCORE_DECIMAL_PLACES}f}")
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)
        case 'bm25tf':  # Handle the bm25tf command
            try:
                bm25tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
                print(
                    f"BM25 TF score of '{args.term}' in document '{args.doc_id}': "
                    f"{bm25tf:.{SCORE_DECIMAL_PLACES}f}"
                )
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)
        case 'bm25search':  # Handle the bm25search command
            try:
                if args.limit < EXPECTED_SINGLE_TOKEN_COUNT:
                    raise ValueError('Limit must be at least 1')

                results = bm25_search_command(args.query, args.limit)
                if not results:
                    print('No results found.')
                else:
                    index = InvertedIndex()
                    index.load()
                    for i, (doc_id, score) in enumerate(results, EXPECTED_SINGLE_TOKEN_COUNT):
                        title = index.docmap[doc_id]['title']
                        print(
                            f"{i}. ({doc_id}) {title} - Score: "
                            f"{score:.{SCORE_DECIMAL_PLACES}f}"
                        )
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {e}")
                sys.exit(EXIT_FAILURE_CODE)
        case _:  # Default case for invalid commands
            parser.print_help()  # Show help information

if __name__ == '__main__':
    main()  # Execute main function when script runs directly