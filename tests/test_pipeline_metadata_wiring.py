"""Integration test: verify journal/affiliation flow end-to-end via manta.run_topic_analysis."""
import pytest
import pandas as pd
import numpy as np


def _make_test_df(n=60):
    rng = np.random.default_rng(0)
    journals = ["Nature", "Science", "Cell", "PLOS", "PNAS"]
    affiliations = ["MIT", "Harvard", "Stanford", "Oxford", "Cambridge"]
    texts = [
        "machine learning deep neural network optimization gradient",
        "natural language processing text mining semantic embedding",
        "image recognition convolutional neural network features detection",
        "reinforcement learning reward policy agent environment",
        "graph neural network node edge embedding classification",
        "gene expression protein sequence biological pathway analysis",
    ] * (n // 6)
    return pd.DataFrame({
        "abstract": texts[:n],
        "journal": [journals[i % len(journals)] for i in range(n)],
        "affiliation": [affiliations[i % len(affiliations)] for i in range(n)],
    })


def test_topic_top_journals_in_result(tmp_path):
    import manta
    df = _make_test_df()
    result = manta.run_topic_analysis(
        dataframe=df,
        column="abstract",
        language="EN",
        topic_count=3,
        words_per_topic=5,
        journal_column="journal",
        generate_wordclouds=False,
        export_excel=False,
        word_pairs_out=False,
        topic_distribution=False,
        output_dir=str(tmp_path),
    )
    assert result["state"] == "SUCCESS", result.get("message")
    assert "topic_top_journals" in result
    ttj = result["topic_top_journals"]
    assert isinstance(ttj, dict)
    assert len(ttj) == 3  # one entry per topic
    for topic_entries in ttj.values():
        assert len(topic_entries) > 0
        assert "value" in topic_entries[0]
        assert "count" in topic_entries[0]


def test_topic_top_affiliations_in_result(tmp_path):
    import manta
    df = _make_test_df()
    result = manta.run_topic_analysis(
        dataframe=df,
        column="abstract",
        language="EN",
        topic_count=3,
        words_per_topic=5,
        affiliation_column="affiliation",
        generate_wordclouds=False,
        export_excel=False,
        word_pairs_out=False,
        topic_distribution=False,
        output_dir=str(tmp_path),
    )
    assert result["state"] == "SUCCESS"
    assert "topic_top_affiliations" in result
    tta = result["topic_top_affiliations"]
    assert len(tta) == 3
    for entries in tta.values():
        assert len(entries) > 0


def test_png_files_written(tmp_path):
    import manta
    df = _make_test_df()
    result = manta.run_topic_analysis(
        dataframe=df,
        column="abstract",
        language="EN",
        topic_count=3,
        words_per_topic=5,
        journal_column="journal",
        affiliation_column="affiliation",
        generate_wordclouds=False,
        export_excel=False,
        word_pairs_out=False,
        topic_distribution=False,
        output_dir=str(tmp_path),
    )
    assert result["state"] == "SUCCESS"
    # The pipeline writes outputs to <output_dir>/TopicAnalysis/Output/<data_name>/
    output_subdir = tmp_path / "TopicAnalysis" / "Output" / result["data_name"]
    png_files = list(output_subdir.glob("*_topic_journal_dist.png"))
    assert len(png_files) == 1, f"Expected journal PNG in {output_subdir}, found: {list(output_subdir.iterdir())}"
    affil_pngs = list(output_subdir.glob("*_topic_affiliation_dist.png"))
    assert len(affil_pngs) == 1


def test_no_metadata_columns_no_keys_in_result(tmp_path):
    import manta
    df = _make_test_df()
    result = manta.run_topic_analysis(
        dataframe=df,
        column="abstract",
        language="EN",
        topic_count=3,
        words_per_topic=5,
        generate_wordclouds=False,
        export_excel=False,
        word_pairs_out=False,
        topic_distribution=False,
        output_dir=str(tmp_path),
    )
    assert result["state"] == "SUCCESS"
    assert "topic_top_journals" not in result
    assert "topic_top_affiliations" not in result
