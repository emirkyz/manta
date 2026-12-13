"""BM25 implementation for Turkish text processing."""

import numpy as np
from scipy.sparse import csr_matrix

from .tfidf_idf_functions import idf_bm25


def bm25_generator(matris: csr_matrix, df: np.ndarray, document_count: int, k1=1.2, b=0.75):
    """
    Generate BM25 scores for a given term-document matrix.
    
    BM25 formula: BM25(qi,D) = IDF(qi) × (f(qi,D) × (k1 + 1)) / (f(qi,D) + k1 × (1 - b + b × |D|/avgdl))
    
    Args:
        matris (csr_matrix): Document-term count matrix (any sparse format)
        df (np.ndarray): Document frequency for each term
        document_count (int): Total number of documents
        k1 (float): Term frequency saturation parameter (default: 1.2)
        b (float): Length normalization parameter (default: 0.75)
    
    Returns:
        csr_matrix: BM25 score matrix
    """
    
    idf = idf_bm25(df, document_count)

    # Work row by row on a CSR copy: indptr must index documents, not terms.
    bm25_matrix = matris.tocsr().astype(np.float64)
    doc_lengths = np.asarray(bm25_matrix.sum(axis=1)).ravel()
    avgdl = doc_lengths.mean()

    nnz_per_row = np.diff(bm25_matrix.indptr)
    norm = np.repeat(k1 * (1 - b + b * doc_lengths / avgdl), nnz_per_row)
    tf = bm25_matrix.data
    bm25_matrix.data = idf[bm25_matrix.indices] * tf * (k1 + 1) / (tf + norm)

    bm25_matrix.eliminate_zeros()
    return bm25_matrix
