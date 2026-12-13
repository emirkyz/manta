"""TF-IDF must weight term frequency, not merely term presence.

Regression test for a bug in which the matrix binarised to count document
frequency was also passed to the TF weighting function, so `1 + log2(tf)`
was always `1 + log2(1) = 1`. Term frequency was silently discarded: a term
appearing twelve times in a document counted exactly as much as one appearing
once. The effect on topic modelling was severe but quiet — documents about a
narrow subject never formed a tight enough cluster to claim a topic.
"""
import numpy as np
from scipy.sparse import csr_matrix

from manta._functions.tfidf import tf_idf_english


def _weights(matrix):
    """Each term's share of its document's total weight."""
    dense = csr_matrix(matrix).toarray()
    return dense / dense.sum(axis=1, keepdims=True)


def test_english_tfidf_distinguishes_term_frequency():
    # Document 0 uses term "a" five times; document 1 uses it once. Same DF.
    docs = [[0, 0, 0, 0, 0, 1], [0, 2]]
    share = _weights(tf_idf_english(2, vocab=["a", "b", "c"], data=docs,
                                    fieldname="t", lemmatize=False))
    assert share[0, 0] > share[1, 0], "a repeated term must outweigh a single mention"


def test_english_tfidf_follows_the_log_tf_curve():
    """The weighting is 1 + log2(tf), exact once document length is equalised.

    Pivoted normalisation divides by document length, so the two documents are
    padded with distinct filler terms to the same length; only then does the
    ratio isolate the TF curve.
    """
    docs = [[0] * 8 + [1, 2, 3], [0, 4, 5, 6]]
    vocab = ["a", "f1", "f2", "f3", "g1", "g2", "g3"]
    dense = csr_matrix(tf_idf_english(2, vocab=vocab, data=docs,
                                      fieldname="t", lemmatize=False)).toarray()
    lengths = np.array([len(d) for d in docs], dtype=float)
    pivots = 0.8 + 0.2 * (lengths / lengths.mean())
    observed = (dense[0, 0] * pivots[0]) / (dense[1, 0] * pivots[1])
    assert np.isclose(observed, 1 + np.log2(8), rtol=1e-6)


def test_document_frequency_still_counts_documents_not_occurrences():
    """DF must stay a document count, or IDF would reward repetition twice over."""
    # Term "a" appears 5 times but in one document only; "b" appears once in each.
    docs = [[0, 0, 0, 0, 0, 1], [1]]
    dense = csr_matrix(tf_idf_english(2, vocab=["a", "b"], data=docs,
                                      fieldname="t", lemmatize=False)).toarray()
    # "b" is in both documents, "a" in one, so "a" must carry the higher IDF and,
    # with a higher TF as well, the larger weight in document 0.
    assert dense[0, 0] > dense[0, 1]
