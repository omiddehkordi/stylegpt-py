"""Nearest-neighbor recommendation index over garment embeddings.

Two recommendation modes:
  - `recommend_similar`: nearest neighbors in embedding space — "more
    like this item".
  - `recommend_complementary`: nearest neighbors *within* the set of
    categories that conventionally pair with the query item's category
    — "what goes with this item". See `compatibility.py`.

The index is built once (offline, via `scripts/build_index.py`) from a
catalog of preprocessed + embedded items, then loaded read-only by the
inference/API layer at request time.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from wearnex.config import PERSONALIZATION_WEIGHT, PREFERENCE_OVERFETCH_MULTIPLIER
from wearnex.recommendation.compatibility import complementary_categories
from wearnex.recommendation.outfit import assemble_outfits
from wearnex.recommendation.preferences import rerank_by_preference

REQUIRED_METADATA_COLUMNS = {"item_id", "category", "image_path"}


class RecommendationEngine:
    def __init__(self, metric: str = "cosine") -> None:
        self.metric = metric
        self.embeddings: np.ndarray | None = None
        self.metadata: pd.DataFrame | None = None
        self._index: NearestNeighbors | None = None
        # item_id -> row index, so lookups don't scan the whole catalog.
        self._item_id_to_index: dict[str, int] = {}
        # source category -> (local kNN index, its candidate embeddings,
        # its candidate metadata), so recommend_complementary doesn't
        # refit an index on every call for the same source category.
        self._complementary_cache: dict[str, tuple[NearestNeighbors, np.ndarray, pd.DataFrame] | None] = {}

    def build_index(self, embeddings: np.ndarray, metadata: pd.DataFrame) -> None:
        """Fit the index over a catalog's embeddings + metadata.

        `embeddings[i]` must correspond to `metadata.iloc[i]`; metadata
        must contain at least `REQUIRED_METADATA_COLUMNS`.
        """
        missing = REQUIRED_METADATA_COLUMNS - set(metadata.columns)
        if missing:
            raise ValueError(f"metadata is missing required columns: {missing}")
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"embeddings ({len(embeddings)}) and metadata ({len(metadata)}) length mismatch"
            )

        self.embeddings = embeddings
        self.metadata = metadata.reset_index(drop=True)
        self._index = NearestNeighbors(metric=self.metric).fit(embeddings)
        self._item_id_to_index = {item_id: idx for idx, item_id in enumerate(self.metadata["item_id"])}
        self._complementary_cache = {}

    def _require_index(self) -> None:
        if self._index is None:
            raise RuntimeError("Index not built — call build_index() or load() first")

    def _item_index(self, item_id: str) -> int:
        try:
            return self._item_id_to_index[item_id]
        except KeyError:
            raise KeyError(f"Unknown item_id: {item_id}") from None

    def get_embedding(self, item_id: str) -> np.ndarray:
        """The catalog embedding for `item_id` -- e.g. for a caller building
        a preference vector from items a user liked/disliked."""
        self._require_index()
        return self.embeddings[self._item_index(item_id)]

    def recommend_similar(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        exclude_item_id: str | None = None,
        preference_vector: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Top-k catalog items closest to `query_embedding`.

        If `preference_vector` is given (see `recommendation/preferences.py`),
        over-fetches candidates and re-ranks them by a blend of query
        similarity and similarity to that vector before truncating to `k`.
        """
        self._require_index()
        query = np.asarray(query_embedding).reshape(1, -1)
        fetch_k = k * PREFERENCE_OVERFETCH_MULTIPLIER if preference_vector is not None else k
        if exclude_item_id is not None:
            fetch_k += 1
        fetch_k = min(fetch_k, len(self.metadata))

        distances, indices = self._index.kneighbors(query, n_neighbors=fetch_k)
        results = self.metadata.iloc[indices[0]].copy()
        results["distance"] = distances[0]
        candidate_embeddings = self.embeddings[indices[0]]

        if exclude_item_id is not None:
            keep = (results["item_id"] != exclude_item_id).to_numpy()
            results, candidate_embeddings = results[keep], candidate_embeddings[keep]

        if preference_vector is not None:
            results = rerank_by_preference(results, candidate_embeddings, preference_vector, PERSONALIZATION_WEIGHT)

        return results.head(k).reset_index(drop=True)

    def recommend_complementary(
        self,
        item_id: str,
        k: int = 10,
        preference_vector: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Top-k items whose category pairs well with `item_id`'s category.

        Ranks candidates within the compatible-category subset by
        embedding distance to the query item, so suggestions are still
        stylistically close, not just category-matched at random. If
        `preference_vector` is given, fetches the whole compatible-category
        pool and re-ranks it by a blend of query and preference similarity
        (see `recommendation/preferences.py`) before truncating to `k`.
        """
        self._require_index()
        query_idx = self._item_index(item_id)
        query_category = self.metadata.loc[query_idx, "category"]

        if query_category not in self._complementary_cache:
            target_categories = complementary_categories(query_category)
            candidate_mask = self.metadata["category"].isin(target_categories)
            if not candidate_mask.any():
                self._complementary_cache[query_category] = None
            else:
                candidate_embeddings = self.embeddings[candidate_mask.to_numpy()]
                candidate_metadata = self.metadata[candidate_mask].reset_index(drop=True)
                local_index = NearestNeighbors(metric=self.metric).fit(candidate_embeddings)
                self._complementary_cache[query_category] = (local_index, candidate_embeddings, candidate_metadata)

        cached = self._complementary_cache[query_category]
        if cached is None:
            return self.metadata.iloc[0:0].copy()
        local_index, candidate_embeddings, candidate_metadata = cached

        query = self.embeddings[query_idx].reshape(1, -1)
        fetch_k = len(candidate_metadata) if preference_vector is not None else min(k, len(candidate_metadata))
        distances, indices = local_index.kneighbors(query, n_neighbors=fetch_k)

        results = candidate_metadata.iloc[indices[0]].copy()
        results["distance"] = distances[0]

        if preference_vector is not None:
            results = rerank_by_preference(
                results, candidate_embeddings[indices[0]], preference_vector, PERSONALIZATION_WEIGHT
            )

        return results.head(k).reset_index(drop=True)

    def assemble_outfit(
        self,
        item_ids: list[str],
        occasion: str | None = None,
        season: str | None = None,
        num_outfits: int = 1,
    ) -> list[dict]:
        """Compose up to `num_outfits` outfits from `item_ids` (e.g. a closet).

        Unlike `recommend_similar`/`recommend_complementary`, this doesn't
        search the whole catalog -- it fills outfit slots from the given
        candidate items, scored by color harmony, style coherence, and
        occasion/season fit. See `recommendation/outfit.py`.
        """
        self._require_index()
        return assemble_outfits(
            self.embeddings, self.metadata, item_ids,
            occasion=occasion, season=season, num_outfits=num_outfits,
        )

    def save(self, path: str | Path) -> None:
        self._require_index()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"embeddings": self.embeddings, "metadata": self.metadata, "metric": self.metric}, f)

    @classmethod
    def load(cls, path: str | Path) -> "RecommendationEngine":
        with open(path, "rb") as f:
            state = pickle.load(f)
        engine = cls(metric=state["metric"])
        engine.build_index(state["embeddings"], state["metadata"])
        return engine
