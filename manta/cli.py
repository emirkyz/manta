#!/usr/bin/env python3
"""
Command-line interface for MANTA (Multi-lingual Advanced NMF-based Topic Analysis).

This module provides a command-line interface for the MANTA topic modeling
functionality, allowing users to analyze text data from CSV or Excel files
and extract topics using Non-negative Matrix Factorization.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from .manta_entry import run_manta_process
from .utils.console.console_manager import ConsoleManager


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description="MANTA - Multi-lingual Advanced NMF-based Topic Analysis tool for Turkish and English texts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze Turkish app reviews with 5 topics
  manta analyze reviews.csv --column REVIEW --language TR --topics 5
  
  # Analyze English documents with lemmatization, word clouds, and t-SNE visualization
  manta analyze docs.xlsx --column text --language EN --topics 10 --lemmatize --wordclouds --tsne-plot
  
  # Use BPE tokenizer for Turkish text
  manta analyze data.csv --column content --language TR --tokenizer bpe --topics 7
  
  # Filter by app name and country
  manta analyze reviews.csv --column REVIEW --language TR --topics 5 --filter-app MyApp --filter-country TR
  
  # Custom filtering columns
  manta analyze data.csv --column text --language TR --topics 5 --filter-app-column APP_ID --filter-country-column REGION
  
  # Disable emoji processing for faster processing
  manta analyze data.csv --column text --language EN --topics 5 --emoji-map False
  
  # Generate time-series t-SNE visualization
  manta analyze reviews.csv --column REVIEW --language TR --topics 5 --tsne-plot --tsne-time-column year --tsne-time-ranges "2020,2021,2022,2023" --tsne-cumulative
  
  # Generate interactive LDAvis-style topic exploration
  manta analyze docs.xlsx --column text --language EN --topics 8 --ldavis-plot

  # Discover n-grams for improved English topic modeling
  manta analyze papers.csv --column abstract --language EN --topics 10 --n-grams-to-discover 200
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Analyze command
    analyze_parser = subparsers.add_parser(
        'analyze', 
        help='Perform topic modeling analysis on text data'
    )
    
    # Required arguments
    analyze_parser.add_argument(
        'filepath',
        help='Path to input file (CSV or Excel format)'
    )
    
    analyze_parser.add_argument(
        '--column', '-c',
        required=True,
        help='Name of the column containing text data to analyze'
    )
    
    analyze_parser.add_argument(
        '--language', '-l',
        choices=['TR', 'EN'],
        required=True,
        help='Language of the text data (TR for Turkish, EN for English)'
    )
    
    analyze_parser.add_argument(
        '--topics', '-t',
        type=int,
        default=5,
        help='Number of topics to extract (default: 5)'
    )
    
    # Optional arguments
    analyze_parser.add_argument(
        '--output-name', '-o',
        help='Custom name for output files (default: derived from input filename)'
    )
    
    analyze_parser.add_argument(
        '--output-dir',
        help='Directory to save output files (default: current working directory)'
    )
    
    analyze_parser.add_argument(
        '--tokenizer',
        choices=['bpe', 'wordpiece'],
        default='bpe',
        help='Tokenizer type for Turkish text (default: bpe)'
    )
    
    analyze_parser.add_argument(
        '--nmf-method',
        choices=['nmf', 'pnmf', 'nmtf', 'dnmf'],
        default='nmf',
        help='NMF algorithm variant (default: nmf)'
    )
    
    analyze_parser.add_argument('--window-method', choices=['nmf', 'pnmf'], default='nmf')
    analyze_parser.add_argument('--window-topic-count', type=int)
    analyze_parser.add_argument('--window-k-candidates', type=int, nargs='+', help='Select yearly/window rank by mean top-ten term NPMI')
    analyze_parser.add_argument('--datetime-column')
    analyze_parser.add_argument('--time-grouping', choices=['year', 'quarter', 'month', 'week'])

    analyze_parser.add_argument(
        '--words-per-topic',
        type=int,
        default=15,
        help='Number of top words to display per topic (default: 15)'
    )
    
    analyze_parser.add_argument(
        '--lemmatize',
        action='store_true',
        help='Apply lemmatization for English text preprocessing'
    )
    
    analyze_parser.add_argument(
        '--emoji-map',
        type=lambda x: x.lower() == 'true',
        default=True,
        help='Enable emoji processing and mapping (default: True). Use --emoji-map False to disable'
    )
    
    analyze_parser.add_argument(
        '--wordclouds',
        action='store_true',
        help='Generate word cloud visualizations for topics'
    )
    
    analyze_parser.add_argument(
        '--excel',
        action='store_true',
        help='Export results to Excel format'
    )
    
    analyze_parser.add_argument(
        '--topic-distribution',
        action='store_true',
        help='Generate topic distribution plots'
    )
    
    analyze_parser.add_argument(
        '--tsne-plot',
        action='store_true',
        help='Generate t-SNE 2D visualization of document-topic relationships'
    )
    
    analyze_parser.add_argument(
        '--tsne-time-column',
        help='Column name containing time/date information for time-series t-SNE visualization'
    )
    
    analyze_parser.add_argument(
        '--tsne-time-ranges',
        help='Comma-separated time ranges for time-series visualization (e.g., "2020,2021,2022,2023")'
    )
    
    analyze_parser.add_argument(
        '--tsne-cumulative',
        action='store_true',
        help='Use cumulative time periods (show data "up to year X" instead of "only in year X")'
    )
    
    analyze_parser.add_argument(
        '--ldavis-plot',
        action='store_true',
        help='Generate interactive LDAvis-style topic exploration visualization'
    )
    
    analyze_parser.add_argument(
        '--separator',
        default=',',
        help='CSV separator character (default: |)'
    )
    
    analyze_parser.add_argument(
        '--filter-app',
        help='Filter data by specific app name (for app review datasets)'
    )
    
    analyze_parser.add_argument(
        '--filter-app-column',
        default='PACKAGE_NAME',
        help='Column name for app filtering (default: PACKAGE_NAME)'
    )
    
    analyze_parser.add_argument(
        '--filter-country',
        help='Filter data by country code (e.g., TR, US, GB)'
    )
    
    analyze_parser.add_argument(
        '--filter-country-column',
        default='COUNTRY',
        help='Column name for country filtering (default: COUNTRY)'
    )
    
    analyze_parser.add_argument(
        '--word-pairs',
        action='store_true',
        help='Generate word co-occurrence analysis and heatmap'
    )
    
    analyze_parser.add_argument(
        '--save-to-db',
        action='store_true',
        help='Save data to database for persistence'
    )

    analyze_parser.add_argument(
        '--n-grams-to-discover',
        type=int,
        default=None,
        help='Number of n-grams to discover via BPE for English text (default: None, disabled)'
    )

    analyze_parser.add_argument(
        '--n-grams-auto',
        action='store_true',
        help='Automatically calculate n-gram count based on vocabulary size (formula: sqrt(vocab_size) * k)'
    )

    analyze_parser.add_argument(
        '--n-grams-auto-k',
        type=float,
        default=0.5,
        help='Scaling constant k for auto n-gram formula (default: 0.5). Higher values = more n-grams'
    )

    analyze_parser.add_argument(
        '--keep-numbers',
        action='store_true',
        help='Preserve numbers during preprocessing to allow BPE merging (e.g., "covid19", "120mg"). '
             'Unmerged standalone numbers are filtered after BPE.'
    )

    analyze_parser.add_argument(
        '--no-pmi',
        action='store_true',
        help='Disable PMI scoring for BPE when --keep-numbers is used. By default, PMI scoring is '
             'enabled to help number-word pairs compete fairly with more frequent word-word pairs.'
    )

    analyze_parser.add_argument(
        '--pagerank-column',
        help='Column name containing PageRank scores to use for TF-IDF weighting (boosts high-PageRank documents)'
    )

    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    """Validate command-line arguments."""
    filepath = Path(args.filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Input file not found: {args.filepath}")
    
    if not filepath.suffix.lower() in {'.csv', '.xlsx', '.xls'}:
        raise ValueError("Input file must be in CSV or Excel format")
    
    if args.topics < 1:
        raise ValueError("Number of topics must be at least 1")
    
    if args.words_per_topic < 1:
        raise ValueError("Words per topic must be at least 1")


def build_options(args: argparse.Namespace) -> tuple[dict[str | Any, Any | None], str | Any]:
    """Build options dictionary from command-line arguments."""
    # Use boolean pattern for emoji map initialization (default: enabled)
    emoji_map = args.emoji_map
    
    # Generate output name if not provided
    if args.output_name:
        table_name = args.output_name
    else:
        filepath = Path(args.filepath)
        base_name = filepath.stem
        table_name = f"{base_name}_{args.nmf_method}_{args.tokenizer}_{args.topics}"
    
    options = {
        "LANGUAGE": args.language,
        "DESIRED_TOPIC_COUNT": args.topics,
        "N_TOPICS": args.words_per_topic,
        "LEMMATIZE": args.lemmatize,
        "tokenizer_type": args.tokenizer,
        "tokenizer": None,  # Will be initialized in run_standalone_nmf
        "nmf_type": args.nmf_method,
        "window_method": args.window_method,
        "window_topic_count": args.window_topic_count,
        "window_k_candidates": args.window_k_candidates,
        "datetime_column": args.datetime_column,
        "time_grouping": args.time_grouping,
        "separator": args.separator,
        "gen_cloud": args.wordclouds,
        "save_excel": args.excel,
        "gen_topic_distribution": args.topic_distribution,
        "gen_tsne_plot": args.tsne_plot,
        "tsne_time_column": args.tsne_time_column,
        "tsne_time_ranges": args.tsne_time_ranges.split(',') if args.tsne_time_ranges else None,
        "tsne_cumulative": args.tsne_cumulative,
        "gen_ldavis_plot": args.ldavis_plot,
        "filter_app": bool(args.filter_app or args.filter_country),
        "data_filter_options": {
            "filter_app_name": args.filter_app or "",
            "filter_app_column": args.filter_app_column,
            "filter_app_country": args.filter_country or "",
            "filter_app_country_column": args.filter_country_column,
        },
        "emoji_map": emoji_map,
        "word_pairs_out": args.word_pairs,
        "save_to_db": args.save_to_db,
        "n_grams_to_discover": "auto" if args.n_grams_auto else args.n_grams_to_discover,
        "ngram_auto_k": args.n_grams_auto_k,
        "keep_numbers": args.keep_numbers,
        "use_pmi": not args.no_pmi,  # PMI enabled by default, --no-pmi disables it
        "pagerank_column": args.pagerank_column
    }
    
    return options, table_name


def analyze_command(args: argparse.Namespace) -> int:
    """Execute the analyze command."""
    console = ConsoleManager()
    
    try:
        # Validate arguments with better error formatting
        console.print_status("Validating input arguments...", "processing")
        validate_arguments(args)
        
        # Build options
        options, table_name = build_options(args)
        
        # Convert to absolute path
        filepath = Path(args.filepath).resolve()
        
        console.print_status("Arguments validated successfully", "success")
        
        # Run the analysis (this will now show comprehensive output via ConsoleManager)
        result = run_manta_process(
            filepath=filepath,
            table_name=table_name,
            desired_columns=args.column,
            options=options,
            output_base_dir=args.output_dir
        )
        
        # The analysis summary is now handled by ConsoleManager in run_manta_process
        # Just return the appropriate exit code
        if result["state"] == "SUCCESS":
            return 0
        else:
            return 1
            
    except FileNotFoundError as e:
        console.print_status(f"Input file not found: {e}", "error")
        return 1
    except ValueError as e:
        console.print_status(f"Invalid argument: {e}", "error")
        return 1  
    except Exception as e:
        console.print_status(f"Unexpected error: {str(e)}", "error")
        return 1


def main() -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    
    args = parser.parse_args()
    
    if args.command == 'analyze':
        return analyze_command(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())