import time
from typing import Optional

import numpy as np

from .turkish_preprocessor import clean_text_turkish
from .turkish_tokenizer_factory import init_tokenizer, train_tokenizer
from .turkish_text_encoder import counterize_turkish
from ..tfidf import tf_idf_turkish
from ..common_language.ngram_bpe import WordPairBPE
from ..common_language.ngram_tokenizer_wrapper import NgramTokenizerWrapper
from ...utils.console.console_manager import ConsoleManager, get_console


def process_turkish_file(df, desired_columns: str, tokenizer=None, tokenizer_type=None, emoji_map=None,
                        enable_ngram_bpe=False, ngram_vocab_limit=10000, min_pair_frequency=2, pagerank_weights=None,
                        console: Optional[ConsoleManager] = None):
    """
    Process Turkish text data for topic modeling using NMF.

    This function performs text preprocessing, tokenization, and TF-IDF transformation
    specifically for Turkish language texts. It handles text cleaning, emoji mapping,
    tokenizer training, and vectorization.

    Args:
        df (pd.DataFrame): Input DataFrame containing Turkish text data
        desired_columns (str): Name of the column containing text to analyze
        tokenizer (optional): Pre-trained tokenizer instance. If None, a new tokenizer
                             will be initialized based on tokenizer_type
        tokenizer_type (str, optional): Type of tokenizer to use. Options: "bpe" or "wordpiece"
        emoji_map (EmojiMap, optional): Emoji mapping instance for emoji processing
        enable_ngram_bpe (bool): Whether to apply n-gram BPE on top of existing tokenization
        ngram_vocab_limit (int): Maximum vocabulary size for n-gram BPE
        min_pair_frequency (int): Minimum frequency threshold for pair merging
        pagerank_weights (numpy.ndarray, optional): Per-document weights for TF-IDF boosting.
            Array of shape (N,) with weights typically in range [1, 2].
        console (ConsoleManager, optional): Console manager for output. If None, uses global console.

    Returns:
        tuple: A tuple containing:
            - tdm (scipy.sparse matrix): Term-document matrix (TF-IDF transformed)
            - vocabulary (list): Vocabulary list from the tokenizer (extended with n-grams if enabled)
            - counterized_data (list): Numerical representation of documents (with n-grams if enabled)
            - text_array (list): Cleaned text array
            - tokenizer: Trained tokenizer instance
            - emoji_map (EmojiMap): Emoji mapping instance used
            - non_empty_mask (numpy.ndarray): Boolean mask indicating which original documents
                                             survived text cleaning (were non-empty)

    Raises:
        ValueError: If tokenizer_type is not supported
        KeyError: If desired_columns is not found in the DataFrame
    """
    _console = console or get_console()

    text_array = clean_text_turkish(df, desired_columns, emoji_map=emoji_map)

    # Track text processing results
    original_doc_count = len(df[desired_columns].values)
    non_empty_docs = sum(1 for text in text_array if text and text.strip())
    empty_docs = original_doc_count - non_empty_docs
    _console.print_debug("Document statistics after cleaning:", tag="TEXT PROCESSING")
    _console.print_debug(f"  Original documents: {original_doc_count}", tag="TEXT PROCESSING")
    _console.print_debug(f"  Non-empty after cleaning: {non_empty_docs}", tag="TEXT PROCESSING")
    _console.print_debug(f"  Empty after cleaning: {empty_docs}", tag="TEXT PROCESSING")
    non_empty_mask = np.array([bool(t and t.strip()) for t in text_array])
    if empty_docs > 0:
        percent_empty = (empty_docs / original_doc_count * 100) if original_doc_count > 0 else 0
        _console.print_warning(f"{empty_docs} documents ({percent_empty:.1f}%) became empty during text cleaning!", tag="TEXT PROCESSING")
        text_array = [t for t, keep in zip(text_array, non_empty_mask) if keep]
        if pagerank_weights is not None:
            pagerank_weights = pagerank_weights[non_empty_mask]

    _console.print_debug(f"Number of documents: {len(text_array)}", tag="TEXT PROCESSING")

    # Initialize tokenizer if not provided
    if tokenizer is None:
        tokenizer = init_tokenizer(tokenizer_type=tokenizer_type)

    # Train the tokenizer
    tokenizer = train_tokenizer(tokenizer, text_array, tokenizer_type=tokenizer_type)
    vocabulary = list(tokenizer.get_vocab().keys())

    # sayısallaştır (counterize)
    counterized_data = counterize_turkish(text_array, tokenizer)

    # Apply n-gram BPE on token IDs if enabled
    if enable_ngram_bpe:
        _console.print_debug(f"Applying token-level n-gram BPE with vocab limit: {ngram_vocab_limit}", tag="N-GRAM BPE")
        bpe_start_time = time.time()

        # Initialize and train BPE encoder on token IDs
        ngram_bpe = WordPairBPE(vocab_limit=ngram_vocab_limit, min_pair_frequency=min_pair_frequency,
                                verbose=False, console=_console)
        counterized_data = ngram_bpe.fit_optimized(counterized_data, len(vocabulary), vocabulary)

        # Get n-gram information
        ngram_info = ngram_bpe.get_ngram_vocab_info()
        _console.print_debug(f"Token-level n-gram BPE completed in {time.time() - bpe_start_time:.2f} seconds", tag="N-GRAM BPE")
        _console.print_debug(f"Created {ngram_info['ngrams_created']} token-pair n-grams", tag="N-GRAM BPE")
        _console.print_debug(f"Vocabulary expanded from {ngram_info['original_vocab_size']} to {ngram_info['final_vocab_size']}", tag="N-GRAM BPE")

        # Extend vocabulary with token-pair n-gram entries
        extended_vocabulary = vocabulary[:]  # Copy original vocabulary
        for i in range(len(vocabulary), ngram_bpe.current_vocab_size):
            if i in ngram_bpe.id_to_pair:
                # Reconstruct token pair meaning
                token1_id, token2_id = ngram_bpe.id_to_pair[i]
                if token1_id < len(vocabulary) and token2_id < len(vocabulary):
                    token_pair_meaning = f"{vocabulary[token1_id]}+{vocabulary[token2_id]}"
                else:
                    token_pair_meaning = ngram_bpe.reconstruct_ngram_meaning(i, vocabulary)
                extended_vocabulary.append(token_pair_meaning)
            else:
                extended_vocabulary.append(f"TOKEN_NGRAM_{i}")

        vocabulary = extended_vocabulary
        _console.print_debug(f"Final vocabulary size: {len(vocabulary)}", tag="N-GRAM BPE")

        # Reconstruct text_array to reflect n-gram merges for coherence calculation
        text_array = [
            " ".join([vocabulary[token_id] if token_id < len(vocabulary) else f"UNK_{token_id}"
                      for token_id in doc])
            for doc in counterized_data
        ]
        _console.print_debug("Text array reconstructed with n-gram tokens for coherence calculation", tag="N-GRAM")

        # Create wrapped tokenizer that supports n-gram tokens
        wrapped_tokenizer = NgramTokenizerWrapper(
            original_tokenizer=tokenizer,
            ngram_bpe=ngram_bpe,
            extended_vocabulary=extended_vocabulary
        )

        _console.print_debug("Created n-gram aware tokenizer wrapper", tag="N-GRAM BPE")
        tokenizer = wrapped_tokenizer

    tdm = tf_idf_turkish(counterized_data, tokenizer, pagerank_weights=pagerank_weights)

    _console.print_debug(f"TF-IDF shape = {tdm.shape}, words = {tdm.shape[1]}, documents = {tdm.shape[0]}", tag="TF-IDF")

    return tdm, vocabulary, counterized_data, text_array, tokenizer, emoji_map, non_empty_mask
