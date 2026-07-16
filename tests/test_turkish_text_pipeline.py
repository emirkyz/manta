import pytest
import pandas as pd
import numpy as np
from manta.pipeline.text_pipeline import TextPipeline


def _make_tr_df():
    return pd.DataFrame({
        "abstract": [
            "telefon çok güzel kamerası harika",
            "uygulama sürekli donuyor açılmıyor",
            "kargo hızlı geldi ürün sağlam",
            "fiyat performans olarak çok iyi",
            "müşteri hizmetleri hiç ilgilenmedi",
            "pil ömrü uzun ekran net görüntü",
            "!!! ??? ...",
        ],
        "journal": ["Nature", "Science", "Cell", "PLOS", "PNAS", "eLife", "IEEE"],
        "affiliation": ["MIT", "Harvard", "Stanford", "Oxford", "Cambridge", "ODTU", "ITU"],
    })


def _base_options():
    return {
        "LANGUAGE": "TR",
        "LEMMATIZE": False,
        "tokenizer": None,
        "tokenizer_type": "bpe",
        "emoji_map": None,
        "enable_ngram_bpe": False,
        "ngram_vocab_limit": 10000,
        "min_pair_frequency": 2,
        "pagerank_weights": None,
    }


def test_turkish_empty_docs_filtered():
    df = _make_tr_df()
    opts = _base_options()

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        journal_series=None,
        affiliation_series=None,
    )
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result

    assert len(text_array) == len(df) - 1
    assert tdm.shape[0] == len(text_array)


def test_turkish_metadata_series_aligned():
    df = _make_tr_df()
    opts = _base_options()
    journal_input = df["journal"].copy()
    affil_input = df["affiliation"].copy()

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        journal_series=journal_input,
        affiliation_series=affil_input,
    )
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result

    assert journal_out is not None
    assert affil_out is not None
    assert len(journal_out) == len(text_array)
    assert len(affil_out) == len(text_array)
    assert len(orig_array) == len(text_array)


def test_turkish_datetime_series_aligned():
    df = _make_tr_df()
    opts = _base_options()
    datetime_input = pd.Series(pd.date_range("2020-01-01", periods=len(df), freq="D"))

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        datetime_series=datetime_input,
        journal_series=None,
        affiliation_series=None,
    )
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result

    assert dt_series is not None
    assert len(dt_series) == len(text_array)


def test_turkish_no_metadata_returns_none():
    df = _make_tr_df()
    opts = _base_options()

    result = TextPipeline.perform_text_processing(
        df, "abstract", opts,
        journal_series=None,
        affiliation_series=None,
    )
    tdm, vocab, counterized, text_array, orig_array, dt_series, updated_opts, journal_out, affil_out = result

    assert journal_out is None
    assert affil_out is None
