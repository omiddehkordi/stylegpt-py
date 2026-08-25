import numpy as np
import pandas as pd
import pytest

from wearnex.recommendation.engine import RecommendationEngine


def _similarity_catalog():
    # Unit vectors at 0/30/60/90 degrees from the query direction [1, 0],
    # so query-similarity and preference-similarity are easy to reason about.
    metadata = pd.DataFrame(
        [
            {"item_id": "closest", "category": "hat", "image_path": "a"},
            {"item_id": "mid1", "category": "hat", "image_path": "b"},
            {"item_id": "mid2", "category": "hat", "image_path": "c"},
            {"item_id": "farpref", "category": "hat", "image_path": "d"},
        ]
    )
    angles = np.radians([0, 30, 60, 90])
    embeddings = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return embeddings, metadata


def _complementary_catalog():
    metadata = pd.DataFrame(
        [
            {"item_id": "shirt_q", "category": "shirt", "image_path": "a"},
            {"item_id": "jeans_near", "category": "jeans", "image_path": "b"},
            {"item_id": "jeans_far", "category": "jeans", "image_path": "c"},
        ]
    )
    embeddings = np.array(
        [
            [1.0, 0.0],  # shirt_q
            [1.0, 0.0],  # jeans_near -- identical angle to shirt_q
            [np.cos(np.radians(30)), np.sin(np.radians(30))],  # jeans_far -- 30deg off, aligned with preference below
        ]
    )
    return embeddings, metadata


def test_get_embedding_returns_matching_row():
    embeddings, metadata = _similarity_catalog()
    engine = RecommendationEngine()
    engine.build_index(embeddings, metadata)

    np.testing.assert_allclose(engine.get_embedding("mid2"), embeddings[2])


def test_get_embedding_unknown_item_id_raises():
    embeddings, metadata = _similarity_catalog()
    engine = RecommendationEngine()
    engine.build_index(embeddings, metadata)

    with pytest.raises(KeyError):
        engine.get_embedding("does-not-exist")


def test_recommend_similar_without_preference_is_pure_query_distance():
    embeddings, metadata = _similarity_catalog()
    engine = RecommendationEngine()
    engine.build_index(embeddings, metadata)

    results = engine.recommend_similar(np.array([1.0, 0.0]), k=2)
    assert results["item_id"].tolist() == ["closest", "mid1"]


def test_recommend_similar_with_preference_promotes_aligned_item():
    embeddings, metadata = _similarity_catalog()
    engine = RecommendationEngine()
    engine.build_index(embeddings, metadata)

    # Preference vector orthogonal to the query -- pulls the ranking toward
    # items that lean that way even though they're farther from the query.
    results = engine.recommend_similar(
        np.array([1.0, 0.0]), k=2, preference_vector=np.array([0.0, 1.0])
    )
    assert results["item_id"].tolist() == ["mid1", "closest"]
    assert len(results) == 2


def test_recommend_complementary_with_preference_reorders_candidate_pool():
    embeddings, metadata = _complementary_catalog()
    engine = RecommendationEngine()
    engine.build_index(embeddings, metadata)

    without_preference = engine.recommend_complementary("shirt_q", k=2)
    assert without_preference["item_id"].tolist() == ["jeans_near", "jeans_far"]

    with_preference = engine.recommend_complementary(
        "shirt_q", k=2, preference_vector=np.array([0.0, 1.0])
    )
    assert with_preference["item_id"].tolist() == ["jeans_far", "jeans_near"]
