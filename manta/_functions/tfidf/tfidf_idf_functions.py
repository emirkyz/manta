"""Inverse Document Frequency (IDF) weighting functions for TF-IDF calculations."""

import numpy as np


def idf_n(df: np.ndarray, document_count: int):
        return np.ones_like(df)

def idf_f(df: np.ndarray, document_count: int):
    return np.log2(document_count / df) + 1

def idf_t(df: np.ndarray, document_count: int):
    return np.log2((1 + document_count) / df)

def idf_p(df: np.ndarray, document_count: int):
    """Probabilistic IDF, clipped at zero as in the SMART definition.

    Without the clip, terms in more than half the documents get negative
    weights, which NMF cannot factorise.
    """
    return np.maximum(0.0, np.log2((document_count - df + 1) / (df + 1)))

def idf_bm25(df: np.ndarray, document_count: int):
    """BM25 IDF in the Lucene form, which stays positive for every df."""
    return np.log2(1 + (document_count - df + 0.5) / (df + 0.5))