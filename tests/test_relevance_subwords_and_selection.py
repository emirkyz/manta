"""Coherence top words and topic-count selection.

Relevance top words were cut to top_n before WordPiece "##" subwords were
dropped, so a topic could be left with one or two words. Gensim scores a
one-word topic c_v = 1.0, which inflates the average and biases topic-count
selection. On 3,000 Turkish Fizy reviews with WordPiece, one topic kept a
single word out of 15. Selection also used np.argmax, which returns the index
of a NaN.
"""
import numpy as np

from manta.pipeline.optimization_pipeline import OptimizationPipeline
from manta.utils.analysis.gensim_coherence import extract_relevance_top_words


def test_subwords_are_skipped_before_taking_top_n():
    vocab = ["##a", "##b", "##c", "##d", "dog", "cat", "sun", "sea", "sky"]
    # One topic whose four highest-weighted tokens are all subwords.
    h = np.array([[9, 8, 7, 6, 5, 4, 3, 2, 1.0]])
    w = np.ones((3, 1))
    words = extract_relevance_top_words(h, w, vocab, None, lambda_val=1.0, top_n=4)["topic_01"]
    assert list(words) == ["dog", "cat", "sun", "sea"]


def test_selection_ignores_nan_coherence():
    assert OptimizationPipeline._select_optimal_index([0.45, float("nan"), 0.60]) == 2


def test_selection_with_only_nan_scores_raises():
    import pytest
    with pytest.raises(ValueError, match="coherence"):
        OptimizationPipeline._select_optimal_index([float("nan"), float("nan")])
