"""
Text processing pipeline for MANTA topic analysis.
"""

from typing import Dict, Any, Optional, Tuple

import pandas as pd

from .._functions.english.english_entry import process_english_file
from .._functions.turkish.turkish_entry import process_turkish_file
from ..utils.console.console_manager import ConsoleManager, get_console


class TextPipeline:
    """Handles language-specific text processing and feature extraction."""
    
    @staticmethod
    def perform_text_processing(
        df: pd.DataFrame,
        desired_columns: str,
        options: Dict[str, Any],
        console: Optional[ConsoleManager] = None,
        datetime_series=None,
        journal_series=None,
        affiliation_series=None,
    ) -> Tuple[Any, Any, Any, Any, Any, Any, Dict[str, Any], Any, Any]:
        """
        Perform language-specific text processing and feature extraction.

        Args:
            df: Preprocessed DataFrame
            desired_columns: Column containing text data
            options: Configuration options
            console: Console manager for status messages

        Returns:
            Tuple of (tdm, vocab, counterized_data, text_array, original_text_array, updated_options)
        """
        _console = console or get_console()
        _console.print_status(f"Starting text processing ({options['LANGUAGE']})...", "processing")

        # Preserve original text before preprocessing
        original_text_array = df[desired_columns].values.copy()

        # Get PageRank weights from options (may be None)
        pagerank_weights = options.get("pagerank_weights")

        if options["LANGUAGE"] == "TR":
            tdm, vocab, counterized_data, text_array, options["tokenizer"], options["emoji_map"], non_empty_mask = (
                process_turkish_file(
                    df,
                    desired_columns,
                    options["tokenizer"],
                    tokenizer_type=options["tokenizer_type"],
                    emoji_map=options["emoji_map"],
                    n_gram_discover_count=options.get("n_grams_to_discover", None),
                    min_pair_frequency=options.get("min_pair_frequency", 2),
                    pagerank_weights=pagerank_weights,
                    ngram_auto_k=options.get("ngram_auto_k", 0.5),
                    console=console
                )
            )
            original_text_array = original_text_array[non_empty_mask]
            if datetime_series is not None:
                datetime_series = datetime_series[non_empty_mask]
            if journal_series is not None:
                journal_series = journal_series[non_empty_mask]
            if affiliation_series is not None:
                affiliation_series = affiliation_series[non_empty_mask]
        elif options["LANGUAGE"] == "EN":
            tdm, vocab, counterized_data, text_array, options["emoji_map"], non_empty_mask = process_english_file(
                df,
                desired_columns,
                options["LEMMATIZE"],
                emoji_map=options["emoji_map"],
                n_gram_discover_count=options.get("n_grams_to_discover", None),
                ngram_vocab_limit=options.get("ngram_vocab_limit", 10000),
                min_pair_frequency=options.get("min_pair_frequency", 2),
                pagerank_weights=pagerank_weights,
                keep_numbers=options.get("keep_numbers", False),
                ngram_auto_k=options.get("ngram_auto_k", 0.5),
                filter_standalone_numbers=options.get("filter_standalone_numbers", True),
                use_pmi=options.get("use_pmi", True),
                min_df=options.get("min_df"),
                max_df=options.get("max_df"),
                extra_stopword_languages=options.get("extra_stopword_languages"),
                custom_stopwords=options.get("custom_stopwords"),
                console=console
            )
            original_text_array = original_text_array[non_empty_mask]
            if datetime_series is not None:
                datetime_series = datetime_series[non_empty_mask]
            if journal_series is not None:
                journal_series = journal_series[non_empty_mask]
            if affiliation_series is not None:
                affiliation_series = affiliation_series[non_empty_mask]
        else:
            raise ValueError(f"Invalid language: {options['LANGUAGE']}")

        _console.print_status("Text processing completed", "success")
        del df 
        
        return tdm, vocab, counterized_data, text_array, original_text_array, datetime_series, options, journal_series, affiliation_series
