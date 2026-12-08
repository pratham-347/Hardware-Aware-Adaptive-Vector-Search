import numpy as np
import pytest

from src.exact_search import exact_masked_search_optimized
from src.candidate_search import ann_masked_search
from src.adaptive_policy import adaptive_masked_search
from src.evaluation import recall_at_k, is_complete


class FakeIndex:
    """Minimal FAISS-compatible index for deterministic unit tests."""

    def __init__(self, ids, scores):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.scores = np.asarray(scores, dtype=np.float32)
        self.last_query = None
        self.last_k = None

    def search(self, query, k):
        self.last_query = query.copy()
        self.last_k = k

        ids = np.full((1, k), -1, dtype=np.int64)
        scores = np.full((1, k), -np.inf, dtype=np.float32)

        count = min(k, len(self.ids))
        ids[0, :count] = self.ids[:count]
        scores[0, :count] = self.scores[:count]

        return scores, ids


@pytest.fixture
def small_dataset():
    # Deliberately distinct scores; no ties.
    vectors = np.array([
        [1.0, 0.0],   # ID 0
        [0.8, 0.2],   # ID 1
        [0.0, 1.0],   # ID 2
        [0.6, 0.4],   # ID 3
        [0.2, 0.8],   # ID 4
        [0.4, 0.6],   # ID 5
    ], dtype=np.float32)

    query = np.array([1.0, 0.0], dtype=np.float32)

    masks = np.array([
        [True, False, True, False, True, False],
        [True, True, False, True, False, True],
    ])

    return query, masks, vectors


def test_exact_search_returns_correct_top_k(small_dataset):
    query, masks, vectors = small_dataset

    ids, scores = exact_masked_search_optimized(
        query, 0, masks, vectors, k=2
    )

    expected_ids = np.array([0, 4])

    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(
        scores,
        vectors[expected_ids] @ query
    )


def test_exact_search_returns_all_when_fewer_than_k(small_dataset):
    query, masks, vectors = small_dataset

    ids, scores = exact_masked_search_optimized(
        query, 0, masks, vectors, k=10
    )

    assert len(ids) == 3
    assert len(scores) == 3
    assert set(ids) == {0, 2, 4}


def test_exact_search_handles_empty_mask(small_dataset):
    query, masks, vectors = small_dataset

    empty_masks = np.zeros_like(masks, dtype=bool)

    ids, scores = exact_masked_search_optimized(
        query, 0, empty_masks, vectors, k=3
    )

    assert len(ids) == 0
    assert len(scores) == 0


def test_exact_search_rejects_nonpositive_k(small_dataset):
    query, masks, vectors = small_dataset

    with pytest.raises(ValueError):
        exact_masked_search_optimized(
            query, 0, masks, vectors, k=0
        )


def test_candidate_search_filters_and_ranks_candidates(small_dataset):
    query, masks, vectors = small_dataset

    # Candidate order: 1, 0, 4, 2.
    # For mask 0, eligible candidates are 0, 4, 2.
    index = FakeIndex(
        ids=[1, 0, 4, 2],
        scores=[0.8, 1.0, 0.2, 0.0]
    )

    ids, scores = ann_masked_search(
        query, 0, masks, index, k=2, candidate_k=4
    )

    np.testing.assert_array_equal(ids, [0, 4])
    np.testing.assert_allclose(scores, [1.0, 0.2])

    assert index.last_query.shape == (1, 2)
    assert index.last_query.dtype == np.float32
    assert index.last_k == 4


def test_candidate_search_ignores_faiss_padding_ids(small_dataset):
    query, masks, vectors = small_dataset

    # Simulate FAISS returning -1 padding.
    index = FakeIndex(
        ids=[0, 2],
        scores=[1.0, 0.0]
    )

    ids, scores = ann_masked_search(
        query, 0, masks, index, k=5, candidate_k=5
    )

    np.testing.assert_array_equal(ids, [0, 2])
    assert len(scores) == 2


def test_candidate_search_rejects_invalid_parameters(small_dataset):
    query, masks, vectors = small_dataset
    index = FakeIndex([0], [1.0])

    with pytest.raises(ValueError):
        ann_masked_search(query, 0, masks, index, k=0)

    with pytest.raises(ValueError):
        ann_masked_search(query, 0, masks, index, candidate_k=0)


def test_adaptive_uses_exact_at_threshold(small_dataset):
    query, masks, vectors = small_dataset
    index = FakeIndex([1, 0, 4, 2], [0.8, 1.0, 0.2, 0.0])

    ids, scores, method = adaptive_masked_search(
        query=query,
        query_idx=0,
        masks=masks,
        vectors=vectors,
        index=index,
        k=2,
        candidate_k=4,
        selectivity=0.275,
        threshold=0.275
    )

    assert method == "Exact"
    np.testing.assert_array_equal(ids, [0, 4])


def test_adaptive_uses_candidate_first_above_threshold(small_dataset):
    query, masks, vectors = small_dataset
    index = FakeIndex([1, 0, 4, 2], [0.8, 1.0, 0.2, 0.0])

    ids, scores, method = adaptive_masked_search(
        query=query,
        query_idx=1,
        masks=masks,
        vectors=vectors,
        index=index,
        k=2,
        candidate_k=4,
        selectivity=0.5,
        threshold=0.275
    )

    assert method == "ANN_nprobe_100"
    np.testing.assert_array_equal(ids, [0, 1])


def test_adaptive_falls_back_when_candidate_count_is_insufficient(small_dataset):
    query, masks, vectors = small_dataset

    # Only ID 0 survives the candidate filter, fewer than k=3.
    index = FakeIndex(
        ids=[0, 2, 4],
        scores=[1.0, 0.0, 0.2]
    )

    ids, scores, method = adaptive_masked_search(
        query=query,
        query_idx=1,
        masks=masks,
        vectors=vectors,
        index=index,
        k=3,
        candidate_k=3,
        selectivity=0.5,
        threshold=0.275
    )

    assert method == "ANN_to_Exact_Fallback"
    assert len(ids) == 3
    np.testing.assert_array_equal(ids, [0, 1, 3])


def test_adaptive_does_not_fallback_when_k_candidates_exist(small_dataset):
    query, masks, vectors = small_dataset

    # Two eligible candidates are enough for k=2.
    # The policy accepts them without checking exact recall.
    index = FakeIndex(
        ids=[1, 0],
        scores=[0.8, 1.0]
    )

    ids, scores, method = adaptive_masked_search(
        query=query,
        query_idx=1,
        masks=masks,
        vectors=vectors,
        index=index,
        k=2,
        candidate_k=2,
        selectivity=0.5,
        threshold=0.275
    )

    assert method == "ANN_nprobe_100"
    assert len(ids) == 2


def test_adaptive_rejects_invalid_threshold(small_dataset):
    query, masks, vectors = small_dataset
    index = FakeIndex([0], [1.0])

    with pytest.raises(ValueError):
        adaptive_masked_search(
            query, 0, masks, vectors, index,
            threshold=1.5
        )


def test_adaptive_rejects_invalid_selectivity(small_dataset):
    query, masks, vectors = small_dataset
    index = FakeIndex([0], [1.0])

    with pytest.raises(ValueError):
        adaptive_masked_search(
            query, 0, masks, vectors, index,
            selectivity=-0.1
        )


def test_recall_at_k():
    result = [1, 2, 3]
    ground_truth = [1, 3, 4, 5]

    assert recall_at_k(result, ground_truth, k=3) == pytest.approx(2 / 3)


def test_recall_at_k_handles_empty_ground_truth():
    assert recall_at_k([], [], k=10) == 0.0


def test_recall_at_k_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        recall_at_k([1], [1], k=0)


def test_is_complete():
    assert is_complete([1, 2, 3], k=3)
    assert not is_complete([1, 2], k=3)
