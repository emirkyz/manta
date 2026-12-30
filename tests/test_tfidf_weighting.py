"""TF-IDF weighting must stay finite and nonnegative, and survive sparse edge cases.

Covers the fixes from docs/manta-pipeline-review.md:
- Turkish used probabilistic IDF without the max(0, .) clip, so any term in more
  than half the documents got a negative weight. NMF requires nonnegative input.
- BM25 raised NameError, walked a CSC matrix as if it were CSR, used an IDF that
  goes negative, and the Turkish calculator ignored use_bm25.
- np.add.reduceat does not return 0 for empty segments: an unused last vocabulary
  column or an empty last document raised IndexError, and an empty middle
  document took the next document's length.
"""
import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from manta._functions.nmf.nmf_orchestrator import run_nmf
from manta._functions.tfidf import tf_idf_english
from manta._functions.tfidf.tfidf_idf_functions import idf_bm25, idf_p
from manta._functions.tfidf.tfidf_turkish_calculator import tf_idf_turkish
from manta.utils.cache_manager import CacheManager
from manta.utils.processing_utils import CachedData, ProcessingPaths


def _dense(m):
    return csr_matrix(m).toarray()


def _counts(docs, n_terms):
    c = np.zeros((len(docs), n_terms))
    for i, d in enumerate(docs):
        for t in d:
            c[i, t] += 1
    return c


def _reference_tfidf(docs, n_terms, slope=0.2):
    """Log TF x log2((N+1)/df) with pivoted length normalisation, computed densely."""
    c = _counts(docs, n_terms)
    n = len(docs)
    df = (c > 0).sum(axis=0)
    idf = np.log2((n + 1) / np.maximum(df, 1))
    tf = np.where(c > 0, 1 + np.log2(np.where(c > 0, c, 1)), 0.0)
    lengths = c.sum(axis=1)
    pivots = (1 - slope) + slope * lengths / lengths.mean()
    return tf * idf / pivots[:, None]


def _reference_bm25(docs, n_terms, k1=1.2, b=0.75):
    c = _counts(docs, n_terms)
    n = len(docs)
    df = (c > 0).sum(axis=0)
    idf = np.log2(1 + (n - df + 0.5) / (df + 0.5))
    lengths = c.sum(axis=1)
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    return np.where(c > 0, idf * c * (k1 + 1) / (c + norm[:, None]), 0.0)


def _tokenizer(n_terms):
    vocab = {f"t{i}": i for i in range(n_terms)}
    return Tokenizer(WordLevel(vocab, unk_token="t0"))


# --- IDF functions -----------------------------------------------------------

def test_probabilistic_idf_is_clipped_at_zero():
    values = idf_p(np.array([2, 3, 4, 6]), 6)
    assert np.all(values >= 0)
    assert np.isclose(values[0], np.log2(5 / 3))


def test_bm25_idf_is_positive_even_for_terms_in_every_document():
    assert np.all(idf_bm25(np.array([1, 3, 4, 6]), 6) > 0)


# --- Turkish -----------------------------------------------------------------

def test_turkish_tfidf_is_nonnegative_and_keeps_common_terms():
    # Term 0 is in every document, term 1 in two of three.
    docs = [[0, 1, 2], [0, 1, 3], [0, 4]]
    dense = _dense(tf_idf_turkish(docs, _tokenizer(5)))
    assert dense.min() >= 0
    assert np.all(dense[:, 0] > 0), "a term present in every document must keep a weight"
    assert np.allclose(dense, _reference_tfidf(docs, 5))


def test_turkish_tfidf_handles_empty_document_and_unused_last_token():
    docs = [[0, 1], [], [1, 2, 2]]
    dense = _dense(tf_idf_turkish(docs, _tokenizer(4)))
    assert dense.shape == (3, 4)
    assert np.all(dense[1] == 0) and np.all(dense[:, 3] == 0)
    assert np.allclose(dense, _reference_tfidf(docs, 4))


def test_turkish_honors_use_bm25():
    docs = [[0, 0, 1], [1, 2], [0, 2, 2, 2]]
    dense = _dense(tf_idf_turkish(docs, _tokenizer(3), use_bm25=True))
    assert np.allclose(dense, _reference_bm25(docs, 3))


# --- English -----------------------------------------------------------------

def _english(docs, n_terms, **kw):
    vocab = [f"w{i}" for i in range(n_terms)]
    return _dense(tf_idf_english(len(docs), vocab=vocab, data=docs, fieldname="t", **kw))


def test_english_bm25_matches_reference():
    docs = [[0, 0, 1], [1, 2], [0, 2, 2, 2]]
    assert np.allclose(_english(docs, 3, use_bm25=True), _reference_bm25(docs, 3))


def test_english_tfidf_tolerates_unused_last_vocabulary_term():
    docs = [[0, 1], [1, 2]]
    dense = _english(docs, 4)
    assert np.all(dense[:, 3] == 0)
    assert np.allclose(dense, _reference_tfidf(docs, 4))


def test_english_tfidf_tolerates_empty_last_document():
    docs = [[0, 1], [1, 2], []]
    dense = _english(docs, 3)
    assert np.all(dense[2] == 0)
    assert np.allclose(dense, _reference_tfidf(docs, 3))


def test_english_empty_middle_document_does_not_shift_lengths():
    docs = [[0, 1], [], [1, 2, 2, 2, 2, 2]]
    assert np.allclose(_english(docs, 3), _reference_tfidf(docs, 3))


# --- Guard before factorisation ---------------------------------------------

@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_run_nmf_rejects_negative_or_nonfinite_input(bad):
    m = np.abs(np.random.default_rng(0).random((6, 5)))
    m[2, 3] = bad
    with pytest.raises(ValueError, match="nonnegative|finite"):
        run_nmf(2, csr_matrix(m))


# --- Cache invalidation ------------------------------------------------------

def test_cache_written_with_old_tfidf_weighting_is_rejected(tmp_path):
    paths = ProcessingPaths(output_dir=tmp_path, table_name="x_nmf_bpe_2",
                            preprocessing_name="x_bpe")
    CacheManager.save_cached_data(paths, CachedData(
        tdm=csr_matrix(np.eye(2)), vocab=["a", "b"],
        text_array=["a", "b"], original_text_array=["a", "b"]))
    CacheManager.load_cached_data(paths)  # current format loads
    with h5py.File(paths.metadata_file, "r+") as f:
        f["metadata"].attrs["format_version"] = 4
    with pytest.raises(ValueError, match="TF-IDF"):
        CacheManager.load_cached_data(paths)
