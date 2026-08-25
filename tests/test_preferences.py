import numpy as np
import pandas as pd

from wearnex.recommendation.preferences import rerank_by_preference


def _results():
    # "far" has the largest query distance but its embedding lines up
    # exactly with the preference vector; "near" is the closest query
    # match but points away from it.
    results = pd.DataFrame(
        [
            {"item_id": "near", "distance": 0.1},
            {"item_id": "mid", "distance": 0.5},
            {"item_id": "far", "distance": 0.9},
        ]
    )
    embeddings = np.array(
        [
            [0.0, 1.0],  # near
            [0.7, 0.7],  # mid
            [1.0, 0.0],  # far
        ]
    )
    return results, embeddings


def test_weight_zero_keeps_query_order():
    results, embeddings = _results()
    preference_vector = np.array([1.0, 0.0])
    reranked = rerank_by_preference(results, embeddings, preference_vector, weight=0.0)
    assert reranked["item_id"].tolist() == ["near", "mid", "far"]


def test_weight_one_sorts_purely_by_preference_similarity():
    results, embeddings = _results()
    preference_vector = np.array([1.0, 0.0])
    reranked = rerank_by_preference(results, embeddings, preference_vector, weight=1.0)
    assert reranked["item_id"].tolist() == ["far", "mid", "near"]


def test_partial_weight_can_promote_a_preferred_item():
    results, embeddings = _results()
    preference_vector = np.array([1.0, 0.0])
    reranked = rerank_by_preference(results, embeddings, preference_vector, weight=0.9)
    assert reranked["item_id"].tolist()[0] == "far"
