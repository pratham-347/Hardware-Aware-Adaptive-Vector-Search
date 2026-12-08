import numpy as np


def ann_masked_search(
    query,
    query_idx,
    masks,
    index,
    k=10,
    candidate_k=500
):
    """
    Candidate-first filtered search.

    Retrieves global top candidate_k vectors from FAISS,
    applies the query-specific eligibility mask, and returns
    up to k eligible candidates.

    The caller is responsible for configuring index.nprobe.
    """

    if k <= 0:
        raise ValueError("k must be positive.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive.")

    query_array = np.ascontiguousarray(
        query.reshape(1, -1),
        dtype=np.float32
    )

    distances, indices = index.search(
        query_array,
        candidate_k
    )

    valid = indices[0] >= 0

    candidate_ids = indices[0][valid]
    candidate_scores = distances[0][valid]

    eligible_mask = masks[query_idx, candidate_ids]

    filtered_ids = candidate_ids[eligible_mask]
    filtered_scores = candidate_scores[eligible_mask]

    order = np.argsort(
        -filtered_scores,
        kind="stable"
    )[:k]

    return (
        filtered_ids[order],
        filtered_scores[order]
    )
