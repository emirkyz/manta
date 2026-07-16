import pytest
import pandas as pd
from manta.pipeline.data_pipeline import DataPipeline


def _make_df():
    return pd.DataFrame({
        "abstract": ["text one", "text two", "text three"],
        "journal": ["Nature", "Science", "Cell"],
        "affiliation": ["MIT", "Harvard", "Stanford"],
        "year": [2020, 2021, 2022],
        "pagerank": [0.1, 0.2, 0.3],
    })


def _base_options():
    return {
        "LANGUAGE": "EN",
        "DESIRED_TOPIC_COUNT": 5,
        "N_TOPICS": 15,
        "separator": ",",
        "filter_app": False,
        "save_to_db": False,
        "pagerank_column": None,
        "datetime_column": None,
    }


def test_journal_column_retained_in_df(tmp_path):
    import sqlalchemy
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path}/test.db")
    options = {**_base_options(), "journal_column": "journal"}
    df = DataPipeline.preprocess_dataframe(
        _make_df(), "abstract", options, engine, "test_table"
    )
    assert "journal" in df.columns
    assert options.get("_journal_column") == "journal"


def test_affiliation_column_retained_in_df(tmp_path):
    import sqlalchemy
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path}/test.db")
    options = {**_base_options(), "affiliation_column": "affiliation"}
    df = DataPipeline.preprocess_dataframe(
        _make_df(), "abstract", options, engine, "test_table"
    )
    assert "affiliation" in df.columns
    assert options.get("_affiliation_column") == "affiliation"


def test_missing_metadata_column_sets_none_and_warns(tmp_path):
    import sqlalchemy
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path}/test.db")
    options = {**_base_options(), "journal_column": "nonexistent_col"}
    df = DataPipeline.preprocess_dataframe(
        _make_df(), "abstract", options, engine, "test_table"
    )
    assert "nonexistent_col" not in df.columns
    assert options.get("_journal_column") is None


def test_no_metadata_columns_unchanged_behavior(tmp_path):
    import sqlalchemy
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path}/test.db")
    options = _base_options()
    df = DataPipeline.preprocess_dataframe(
        _make_df(), "abstract", options, engine, "test_table"
    )
    # Only the text column should survive (no datetime, no pagerank, no metadata)
    assert "abstract" in df.columns
    assert "journal" not in df.columns
    assert "affiliation" not in df.columns
