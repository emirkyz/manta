"""The saved NMTF model must contain the fitted S, not the plotting copy.

create_visualization replaced nmf_output["S"] with a column-normalized copy,
and the model was saved afterwards, so W @ S @ H in the saved file no longer
matched the fitted model. A barebones run skips plotting, so its S is the
fitted one; the full run must save the same matrix.
"""
import glob

import numpy as np

from tests.test_pipeline_metadata_wiring import _make_test_df


def _run(tmp_path, barebones):
    import manta
    return manta.run_topic_analysis(
        dataframe=_make_test_df(), column="abstract", language="EN",
        topic_count=3, words_per_topic=5, nmf_method="nmtf", barebones=barebones,
        generate_wordclouds=False, export_excel=False, word_pairs_out=False,
        topic_distribution=False, output_dir=str(tmp_path),
    )


def test_saved_nmtf_model_keeps_fitted_s(tmp_path):
    fitted = _run(tmp_path / "bare", barebones=True)
    assert fitted["state"] == "SUCCESS", fitted.get("message")
    full = _run(tmp_path / "full", barebones=False)
    assert full["state"] == "SUCCESS", full.get("message")

    [model_file] = glob.glob(str(tmp_path / "full" / "**" / "*_model_components.npz"), recursive=True)
    saved = np.load(model_file, allow_pickle=True)
    s_fitted = np.asarray(fitted["S"])
    assert not np.allclose(s_fitted.sum(axis=0), 1.0), "fixture must give an S that normalization changes"
    np.testing.assert_allclose(saved["S"], s_fitted, rtol=1e-6)
