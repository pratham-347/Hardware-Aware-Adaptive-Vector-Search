import numpy as np

from .exact_search import exact_masked_search_optimized
from .candidate_search import ann_masked_search


def adaptive_masked_search(
    query,
    query_idx,
    masks,
    vectors,
    index,
    k=10,
    candidate_k=500,
    selectivity=None,
    threshold=0.275
):
    """
    Select Exact or candidate-first search based on selectivity.

    Exact is selected when selectivity <= threshold.
    Candidate-first is selected otherwise.

    If candidate-first returns fewer than k results,
    exact search is used as a completeness fallback.

    The caller must configure the FAISS index with the intended
    nprobe value before invoking this function.
    """

    if k <= 0:
        raise ValueError("k must be positive.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive.")

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    mask = masks[query_idx]

    if mask.ndim != 1:
        raise ValueError("Each query mask must be one-dimensional.")

    if selectivity is None:
        selectivity = np.count_nonzero(mask) / mask.size

    if not 0 <= selectivity <= 1:
        raise ValueError("selectivity must be between 0 and 1.")

    if selectivity <= threshold:

        result_ids, result_scores = exact_masked_search_optimized(
            query=query,
            query_idx=query_idx,
            masks=masks,
            vectors=vectors,
            k=k
        )

        selected_method = "Exact"

    else:

        result_ids, result_scores = ann_masked_search(
            query=query,
            query_idx=query_idx,
            masks=masks,
            index=index,
            k=k,
            candidate_k=candidate_k
        )

        selected_method = "ANN_nprobe_100"

        if len(result_ids) < k:

            result_ids, result_scores = exact_masked_search_optimized(
                query=query,
                query_idx=query_idx,
                masks=masks,
                vectors=vectors,
                k=k
            )

            selected_method = "ANN_to_Exact_Fallback"

    return result_ids, result_scores, selected_method
