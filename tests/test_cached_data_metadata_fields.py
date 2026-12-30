import pytest
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from manta.utils.processing_utils import CachedData


def _minimal_cached_data(**kwargs) -> CachedData:
    tdm = sparse.eye(3, format="csr")
    return CachedData(
        tdm=tdm,
        vocab=["a", "b"],
        text_array=["doc1", "doc2", "doc3"],
        original_text_array=["doc1", "doc2", "doc3"],
        **kwargs,
    )


def test_cached_data_has_journal_and_affiliation_fields():
    cd = _minimal_cached_data()
    assert cd.journal_series is None
    assert cd.affiliation_series is None
    assert cd.has_journal is False
    assert cd.has_affiliation is False


def test_cached_data_has_journal_true_when_series_set():
    s = pd.Series(["Nature", "Science", "Cell"])
    cd = _minimal_cached_data(journal_series=s)
    assert cd.has_journal is True
    assert cd.has_affiliation is False


def test_cached_data_has_affiliation_true_when_series_set():
    s = pd.Series(["MIT", "Harvard", "Stanford"])
    cd = _minimal_cached_data(affiliation_series=s)
    assert cd.has_affiliation is True
    assert cd.has_journal is False
