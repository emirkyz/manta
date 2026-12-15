import numpy as np

from manta._functions.common_language.topic_extractor import topic_extract
from manta.utils.analysis.gensim_coherence import extract_relevance_top_words
from manta.utils.analysis.relevance_scorer import get_topic_top_terms


def test_shared_dominant_cluster_preserves_distinct_topic_mixtures():
    w = np.eye(2)
    h = np.array([[5., 1., 2.], [1., 9., 2.]])
    s = np.array([[.95, .05], [.55, .45]])
    vocab = ["alpha", "beta", "gamma"]

    def extract(basis, coupling):
        return (
            extract_relevance_top_words(basis, w, vocab, coupling, lambda_val=0.6, top_n=3),
            get_topic_top_terms(basis, vocab, w_matrix=w, s_matrix=coupling),
            topic_extract(basis, w, 2, vocab=vocab, s_matrix=coupling),
        )

    actual = extract(h, s)
    assert actual == extract(s @ h, None)
    assert [next(iter(words)) for words in actual[0].values()] == ["alpha", "beta"]
