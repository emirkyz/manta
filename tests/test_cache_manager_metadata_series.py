"""Tests for journal and affiliation series persistence in cache_manager."""

import pytest
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from pathlib import Path
from manta.utils.cache_manager import CacheManager
from manta.utils.processing_utils import CachedData, ProcessingPaths


def _make_paths(tmp_path: Path) -> ProcessingPaths:
    return ProcessingPaths(
        output_dir=tmp_path,
        table_name="test_run_nmf_bpe_5",
        preprocessing_name="test_run_bpe",
    )


def _make_cached_data(journal=True, affiliation=True) -> CachedData:
    tdm = sparse.eye(4, format="csr")
    return CachedData(
        tdm=tdm,
        vocab=["word1", "word2"],
        text_array=["doc1", "doc2", "doc3", "doc4"],
        original_text_array=["orig1", "orig2", "orig3", "orig4"],
        journal_series=pd.Series(["Nature", "Science", "Cell", "PLOS"]) if journal else None,
        affiliation_series=pd.Series(["MIT", "Harvard", "Stanford", "Oxford"]) if affiliation else None,
    )


def test_journal_series_round_trips_through_cache(tmp_path):
    paths = _make_paths(tmp_path)
    data = _make_cached_data(journal=True, affiliation=False)
    CacheManager.save_cached_data(paths, data)
    loaded = CacheManager.load_cached_data(paths)
    assert loaded.journal_series is not None
    assert list(loaded.journal_series) == ["Nature", "Science", "Cell", "PLOS"]
    assert loaded.affiliation_series is None


def test_affiliation_series_round_trips_through_cache(tmp_path):
    paths = _make_paths(tmp_path)
    data = _make_cached_data(journal=False, affiliation=True)
    CacheManager.save_cached_data(paths, data)
    loaded = CacheManager.load_cached_data(paths)
    assert loaded.affiliation_series is not None
    assert list(loaded.affiliation_series) == ["MIT", "Harvard", "Stanford", "Oxford"]
    assert loaded.journal_series is None


def test_both_series_round_trip(tmp_path):
    paths = _make_paths(tmp_path)
    data = _make_cached_data(journal=True, affiliation=True)
    CacheManager.save_cached_data(paths, data)
    loaded = CacheManager.load_cached_data(paths)
    assert list(loaded.journal_series) == ["Nature", "Science", "Cell", "PLOS"]
    assert list(loaded.affiliation_series) == ["MIT", "Harvard", "Stanford", "Oxford"]


def test_no_series_loads_as_none(tmp_path):
    paths = _make_paths(tmp_path)
    data = _make_cached_data(journal=False, affiliation=False)
    CacheManager.save_cached_data(paths, data)
    loaded = CacheManager.load_cached_data(paths)
    assert loaded.journal_series is None
    assert loaded.affiliation_series is None


def test_format_version_is_current(tmp_path):
    import h5py
    from manta.utils.cache_manager import CACHE_FORMAT_VERSION
    paths = _make_paths(tmp_path)
    data = _make_cached_data()
    CacheManager.save_cached_data(paths, data)
    with h5py.File(str(paths.metadata_file), "r") as f:
        assert f["metadata"].attrs["format_version"] == CACHE_FORMAT_VERSION >= 5
