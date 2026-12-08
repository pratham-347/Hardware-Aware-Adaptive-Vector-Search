import numpy as np


def exact_masked_search_optimized(
    query,
    query_idx,
    masks,
    vectors,
    k=10
):
    """
    Exact filter-first search.

    Finds all eligible vectors for a query, computes their
    inner-product similarities, and returns the top-k results.

    Vectors and queries should be L2-normalized if cosine
    similarity is intended.
    """

    if k <= 0:
        raise ValueError("k must be positive.")

    eligible_ids = np.flatnonzero(masks[query_idx])

    if len(eligible_ids) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32)
        )

    similarities = vectors[eligible_ids] @ query

    k_eff = min(k, len(eligible_ids))

    top_positions = np.argpartition(
        -similarities,
        k_eff - 1
    )[:k_eff]

    order = np.argsort(
        -similarities[top_positions],
        kind="stable"
    )

    top_positions = top_positions[order]

    return (
        eligible_ids[top_positions],
        similarities[top_positions]
    )
