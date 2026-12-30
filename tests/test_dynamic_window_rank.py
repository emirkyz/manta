import numpy as np
from scipy import sparse

from manta._functions.nmf import dynamic_nmf


def test_window_rank_selection_projects_correct_link_rows(monkeypatch):
    def factor(k, matrix, **kwargs):
        rows, cols = matrix.shape
        if rows == 5 and k == 2:  # Dynamic layer: distinguish each local topic.
            return {"W": np.arange(10).reshape(5, 2), "H": np.ones((2, cols))}
        return {"W": np.ones((rows, k)), "H": np.ones((k, cols))}

    monkeypatch.setattr(dynamic_nmf, "run_nmf", factor)
    monkeypatch.setattr(dynamic_nmf, "_window_coherence", lambda matrix, h: len(h))
    years = [2000, 2001, 2000, 2001, 2000, 2001, 2001]
    result = dynamic_nmf.run_dynamic_nmf(
        sparse.csr_matrix(np.ones((7, 4))), years, 2, 2, window_k_candidates=[2, 3])
    first, second = result["windows"]
    assert [first["selected_k"], second["selected_k"]] == [2, 3]
    assert second["coherence_by_k"] == {2: 2, 3: 3}
    np.testing.assert_array_equal(result["W"][0], [4, 8])
    np.testing.assert_array_equal(result["W"][1], [36, 42])


def test_window_coherence_rewards_terms_that_occur_together():
    presence = sparse.csc_matrix([[1., 1., 0.], [0., 0., 1.]])
    together = np.array([[1., 1., 0.]])
    apart = np.array([[1., 0., 1.]])
    assert dynamic_nmf._window_coherence(presence, together) == 1
    assert dynamic_nmf._window_coherence(presence, apart) == -1
