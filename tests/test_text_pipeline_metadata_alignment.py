import pytest
import pandas as pd
import numpy as np
from manta.pipeline.text_pipeline import TextPipeline


def _make_en_df(n=5):
    return pd.DataFrame({
        "abstract": [
            "machine learning deep neural network",
            "natural language processing text mining",
            "image recognition convolutional features",
            "reinforcement learning reward policy",
            "graph neural network node embedding",
        ],
        "journal": ["Nature", "Science", "Cell", "PLOS", "PNAS"],
        "affiliation": ["MIT", "Harvard", "Stanford", "Oxford", "Cambridge"],
    })


def _base_options():
    return {
        "LANGUAGE": "EN",
        "LEMMATIZE": False,
        "tokenizer": None,
        "tokenizer_type": "bpe",
        "emoji_map": None,
        "n_grams_to_discover": None,
        "ngram_vocab_limit": 10000,
        "min_pair_frequency": 2,
        "pagerank_weights": None,
        "keep_numbers": False,
        "ngram_auto_k": 0.5,
        "filter_standalone_numbers": True,
        "use_pmi": True,
    }


def test_journal_series_aligned_to_non_empty_docs():
    df = _make_en_df()
    opts = {**_base_options(), "_journal_column": "journal", "_affiliation_column": None}
    journal_input = df["journal"].copy()

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        journal_series=journal_input,
        affiliation_series=None,
    )
    # result is now a 9-tuple
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result
    assert journal_out is not None
    assert len(journal_out) == len(text_array), "journal_series must be aligned with text_array"
    assert affil_out is None


def test_affiliation_series_aligned_to_non_empty_docs():
    df = _make_en_df()
    opts = {**_base_options(), "_journal_column": None, "_affiliation_column": "affiliation"}
    affil_input = df["affiliation"].copy()

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        journal_series=None,
        affiliation_series=affil_input,
    )
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result
    assert affil_out is not None
    assert len(affil_out) == len(text_array)
    assert journal_out is None


def test_no_metadata_series_returns_none():
    df = _make_en_df()
    opts = _base_options()

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        journal_series=None,
        affiliation_series=None,
    )
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result
    assert journal_out is None
    assert affil_out is None
