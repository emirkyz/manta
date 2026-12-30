"""NMTF relevance must use the corpus word distribution implied by W @ S @ H.

Relevance compares P(word|topic) with the overall P(word). For NMTF the overall
distribution was computed as sum_i |W[:, i]| * H[i], pairing document topic i with
word cluster i and ignoring S. When S links topic i to a different row of H,
topic sizes were attached to the wrong word distributions.

With S a permutation matrix P, W @ P @ H is exactly the plain NMF model with
H' = P @ H, so NMTF relevance must equal NMF relevance on (W, P @ H).
"""
import numpy as np

from manta.utils.analysis.gensim_coherence import extract_relevance_top_words
from manta.utils.analysis.relevance_scorer import get_topic_top_terms


def _model():
    rng = np.random.default_rng(0)
    n_topics, n_vocab = 4, 40
    # Unequal topic sizes so a mis-paired marginal actually differs.
    W = rng.random((30, n_topics)) * np.array([5.0, 1.0, 0.3, 2.0])
    H = rng.random((n_topics, n_vocab)) ** 4
    P = np.eye(n_topics)[[2, 0, 3, 1]]  # topic i links to word cluster P[i].argmax()
    vocab = [f"w{i}" for i in range(n_vocab)]
    return W, H, P, vocab


def test_pipeline_relevance_for_permuted_s_equals_nmf_on_permuted_h():
    W, H, P, vocab = _model()
    nmtf = extract_relevance_top_words(H, W, vocab, P, lambda_val=0.6, top_n=10)
    nmf = extract_relevance_top_words(P @ H, W, vocab, None, lambda_val=0.6, top_n=10)
    assert nmtf == nmf


def test_utility_relevance_for_permuted_s_equals_nmf_on_permuted_h():
    W, H, P, vocab = _model()
    nmtf = get_topic_top_terms(H, w_matrix=W, vocab=vocab, lambda_val=0.6, top_n=10, s_matrix=P)
    nmf = get_topic_top_terms(P @ H, w_matrix=W, vocab=vocab, lambda_val=0.6, top_n=10)
    assert nmtf == nmf
