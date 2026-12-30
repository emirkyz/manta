"""Two-layer topic factorization on a shared document-term vocabulary."""

import numpy as np
import pandas as pd
from scipy import sparse

from .nmf_orchestrator import run_nmf


def _window_coherence(presence, topics):
    """Mean document-level NPMI over each topic's ten highest positive terms."""
    scores = []
    for weights in topics:
        terms = np.flatnonzero(weights > 0)
        terms = terms[np.argsort(-weights[terms], kind="stable")[:10]]
        if len(terms) < 2:
            scores.append(-1.0)
            continue
        subset = presence[:, terms]
        joint = (subset.T @ subset).toarray() / presence.shape[0]
        left, right = np.triu_indices(len(terms), 1)
        p = joint[left, right]
        pairs = np.full(len(p), -1.0)
        pairs[p == 1] = 0.0  # Two ubiquitous terms give no specificity.
        valid = (p > 0) & (p < 1)
        independent = joint.diagonal()[left] * joint.diagonal()[right]
        pairs[valid] = np.log(p[valid] / independent[valid]) / -np.log(p[valid])
        scores.append(pairs.mean())
    return float(np.mean(scores))


def run_dynamic_nmf(matrix, dates, k_dynamic, k_window, window_method="nmf",
                    grouping="year", top_terms=20, window_k_candidates=None):
    """Return document and term factors plus the local topics and their links."""
    frequencies = {"year": "Y", "quarter": "Q", "month": "M", "week": "W"}
    if window_method not in {"nmf", "pnmf"} or grouping not in frequencies:
        raise ValueError("Unsupported window method or time grouping")
    if min(k_dynamic, k_window, top_terms) < 1:
        raise ValueError("Topic counts and top_terms must be positive")
    if dates is None or len(dates) != matrix.shape[0] or not len(dates):
        raise ValueError("Dynamic NMF requires one date per document")
    dates = pd.Series(dates).reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(dates):
        dates = dates.astype("Int64").astype("string")
    periods = pd.to_datetime(dates, errors="raise").dt.to_period(frequencies[grouping])
    if periods.isna().any():
        raise ValueError("Dynamic NMF requires a valid date for every document")

    matrix = matrix.tocsr().astype(float)
    ranks = [k_window] if window_k_candidates is None else sorted(set(window_k_candidates))
    if not ranks or any(type(k) not in (int, np.int64) or k < 1 for k in ranks):
        raise ValueError("Window rank candidates must be positive integers")
    windows = []
    topic_rows = []
    projections = []
    for period in sorted(periods.unique()):
        rows = np.flatnonzero(periods == period)
        block = matrix[rows]
        columns = np.unique(block.nonzero()[1])
        feasible = [k for k in ranks if k < min(len(rows), len(columns))]
        if not feasible:
            raise ValueError(f"{period}: no feasible window rank among {ranks} for "
                             f"{len(rows)} documents and {len(columns)} active terms")
        active = block[:, columns]
        if window_k_candidates is not None:
            presence = (active > 0).astype(float).tocsc()
        scores = {}
        best_score = -np.inf
        for k in feasible:
            candidate = run_nmf(k, active, nmf_method=window_method, norm_thresh=0.005)
            score = 0.0
            if window_k_candidates is not None:
                score = scores[k] = _window_coherence(presence, candidate["H"])
            if score > best_score:
                best_score, model, selected_k = score, candidate, k
        scales = []
        local_terms = []
        for weights in np.asarray(model["H"]):
            positive = np.flatnonzero(weights > 0)
            selected = positive[np.argsort(-weights[positive], kind="stable")[:top_terms]]
            values = weights[selected]
            scale = np.linalg.norm(values)
            scales.append(scale)
            local_terms.append(columns[selected])
            topic_rows.append(sparse.csr_matrix(
                (values / scale if scale else values, columns[selected], [0, len(values)]),
                shape=(1, matrix.shape[1])))
        projections.append(np.asarray(model["W"]) * scales)
        windows.append(dict(period=str(period), rows=rows, term_indices=local_terms,
                            selected_k=selected_k, coherence_by_k=scores))

    stacked = sparse.vstack(topic_rows, format="csr")
    if not stacked.nnz or k_dynamic >= min(stacked.shape):
        raise ValueError("Dynamic layer needs positive term weights and rank below both matrix dimensions")
    dynamic = run_nmf(k_dynamic, stacked, norm_thresh=0.005)
    links = dynamic["W"]
    documents = np.empty((matrix.shape[0], k_dynamic))
    offset = 0
    for window, projection in zip(windows, projections):
        window["links"] = links[offset:offset + window["selected_k"]]
        offset += window["selected_k"]
        documents[window["rows"]] = projection @ window["links"]
    return {"W": documents, "H": dynamic["H"], "windows": windows}
