def recall_at_k(result_ids, ground_truth_ids, k=10):
    """
    Calculate Recall@k using the expected top-k ground-truth IDs.
    """

    if k <= 0:
        raise ValueError("k must be positive.")

    result_set = set(result_ids)
    truth_set = set(ground_truth_ids[:k])

    if len(truth_set) == 0:
        return 0.0

    return len(result_set.intersection(truth_set)) / len(truth_set)


def is_complete(result_ids, k=10):
    """
    Return True when at least k results were returned.
    """

    return len(result_ids) >= k
