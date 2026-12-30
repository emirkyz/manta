import pytest
import numpy as np
import pandas as pd
from pathlib import Path


def _make_W(n_docs=12, n_topics=3, seed=42):
    rng = np.random.default_rng(seed)
    W = rng.random((n_docs, n_topics))
    # Make dominant topic clear for each doc
    W[0:4, 0] *= 5   # docs 0-3 dominant in topic 0
    W[4:8, 1] *= 5   # docs 4-7 dominant in topic 1
    W[8:12, 2] *= 5  # docs 8-11 dominant in topic 2
    return W


def _make_journal_series():
    return pd.Series([
        "Nature", "Nature", "Science", "Cell",      # topic 0 docs
        "PLOS", "PLOS", "PLOS", "PNAS",             # topic 1 docs
        "Lancet", "Lancet", "NEJM", "NEJM",         # topic 2 docs
    ])


def test_returns_dict_keyed_by_topic_index(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W()
    series = _make_journal_series()
    result = gen_metadata_topic_dist(W, series, "journal", tmp_path, "test_run", top_n=5)
    assert isinstance(result, dict)
    assert set(result.keys()) == {0, 1, 2}


def test_each_topic_has_top_n_or_fewer_entries(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W()
    series = _make_journal_series()
    result = gen_metadata_topic_dist(W, series, "journal", tmp_path, "test_run", top_n=3)
    for topic_idx, entries in result.items():
        assert len(entries) <= 3


def test_entries_have_required_keys(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W()
    series = _make_journal_series()
    result = gen_metadata_topic_dist(W, series, "journal", tmp_path, "test_run", top_n=5)
    for entries in result.values():
        for entry in entries:
            assert "value" in entry
            assert "count" in entry
            assert "weight" in entry


def test_dominant_topic_journals_match_expected(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W()
    series = _make_journal_series()
    result = gen_metadata_topic_dist(W, series, "journal", tmp_path, "test_run", top_n=5)
    # Topic 0: Nature appears twice (docs 0,1), Science once, Cell once
    topic0_values = [e["value"] for e in result[0]]
    assert "Nature" in topic0_values
    # Nature should be #1 for topic 0
    assert result[0][0]["value"] == "Nature"


def test_png_is_saved(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W()
    series = _make_journal_series()
    gen_metadata_topic_dist(W, series, "journal", tmp_path, "test_run", top_n=5)
    expected_png = tmp_path / "test_run_topic_journal_dist.png"
    assert expected_png.exists(), f"Expected PNG at {expected_png}"


def test_length_mismatch_raises_value_error(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W(n_docs=12)
    series = pd.Series(["Nature"] * 10)  # wrong length
    with pytest.raises(ValueError, match="must match"):
        gen_metadata_topic_dist(W, series, "journal", tmp_path, "test_run")


def test_affiliation_label_produces_affiliation_png(tmp_path):
    from manta.utils.visualization.topic_metadata_dist import gen_metadata_topic_dist
    W = _make_W()
    series = pd.Series(["MIT", "Harvard", "MIT", "Stanford",
                         "Oxford", "Oxford", "Cambridge", "Oxford",
                         "UCL", "UCL", "ETH", "ETH"])
    result = gen_metadata_topic_dist(W, series, "affiliation", tmp_path, "test_run", top_n=5)
    expected_png = tmp_path / "test_run_topic_affiliation_dist.png"
    assert expected_png.exists()
    assert isinstance(result, dict)
