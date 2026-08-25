"""Blend a caller-supplied user preference embedding into catalog ranking.

wearnex-ml has no concept of a "user" — that lives with whatever service
owns accounts (identity, and a per-user preference vector built from
their likes/dislikes, are the caller's responsibility). This module just
does the array math to re-rank an already-fetched candidate set by
similarity to a preference vector the caller passes in.

Embeddings are L2-normalized (see `EmbeddingExtractor`), so a plain dot
product against the preference vector is already cosine similarity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rerank_by_preference(
    results: pd.DataFrame,
    embeddings: np.ndarray,
    preference_vector: np.ndarray,
    weight: float,
) -> pd.DataFrame:
    """Re-sort `results` by a blend of query similarity and preference similarity.

    `results` must have a "distance" column (cosine distance to the query
    embedding); `embeddings[i]` must correspond to `results.iloc[i]`.
    Scores as `(1 - weight) * query_similarity + weight * preference_similarity`,
    where `query_similarity = 1 - distance`.
    """
    query_similarity = 1 - results["distance"].to_numpy()
    preference_similarity = embeddings @ np.asarray(preference_vector)
    combined = (1 - weight) * query_similarity + weight * preference_similarity
    return (
        results.assign(_personalized_score=combined)
        .sort_values("_personalized_score", ascending=False)
        .drop(columns="_personalized_score")
        .reset_index(drop=True)
    )
