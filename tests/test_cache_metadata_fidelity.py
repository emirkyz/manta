"""Cached reruns must reproduce dates and missing metadata exactly.

The cache stored only year and month, so every date reloaded as the 1st of its
month, and str(np.nan) stored missing journals and affiliations as the text
"nan", which the metadata distribution then counted as a real value.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sparse

from manta.utils.cache_manager import CacheManager
from manta.utils.processing_utils import CachedData, ProcessingPaths


def _round_trip(tmp_path, **series):
    paths = ProcessingPaths(output_dir=tmp_path, table_name="t_nmf_bpe_2", preprocessing_name="t_bpe")
    CacheManager.save_cached_data(paths, CachedData(
        tdm=sparse.eye(3, format="csr"), vocab=["a", "b", "c"],
        text_array=["a", "b", "c"], original_text_array=["a", "b", "c"], **series))
    return CacheManager.load_cached_data(paths)


def test_dates_keep_day_and_time_precision_and_missing_dates(tmp_path):
    dates = pd.Series([pd.Timestamp("2025-01-12 08:30"), pd.NaT, pd.Timestamp("2025-01-28")])
    loaded = _round_trip(tmp_path, datetime_series=dates)
    assert loaded.datetime_series.isna().tolist() == [False, True, False]
    assert list(loaded.datetime_series.dropna()) == list(dates.dropna())


def test_missing_journal_and_affiliation_stay_missing(tmp_path):
    loaded = _round_trip(
        tmp_path,
        journal_series=pd.Series(["Nature", np.nan, None]),
        affiliation_series=pd.Series([np.nan, "MIT", None]),
    )
    assert loaded.journal_series.tolist()[0] == "Nature"
    assert loaded.journal_series.isna().tolist() == [False, True, True]
    assert loaded.affiliation_series.isna().tolist() == [True, False, True]
    assert "nan" not in loaded.journal_series.dropna().tolist()
