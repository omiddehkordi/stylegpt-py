"""Slot-based outfit assembly: compose full outfits from a set of candidate
items, rather than ranking single items (see `engine.py`'s `recommend_*`).

Given a pool of candidate items (e.g. a user's closet), this fills the
structural slots an outfit needs (see `config.OUTFIT_SLOTS`) -- a body
piece (either a dress, or a top + bottom), plus whichever optional
slots (outerwear, footwear, bag, headwear, accessory) have candidates
available -- greedily choosing, for each slot, whichever candidate
best complements what's already been picked. Candidates are scored on
color harmony and embedding "style" similarity between chosen items,
plus each item's individual fit to the requested occasion/season (see
`compatibility.py`).

This is deliberately a rule-based heuristic, not a learned model --
Loom's proposal is what motivated it (see the project memory on
integrating Loom/Slay-Net-style outfit recommendations). If a learned
compatibility model is ever built (the Slay-Net-style set-embedding
approach discussed for that integration), it would replace the scoring
functions this module calls, not this module's slot-filling structure.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from wearnex.config import CATEGORY_TO_SLOT
from wearnex.recommendation.compatibility import (
    color_harmony_score,
    occasion_score,
    season_score,
)

# A dress fills both the "top" and "bottom" role at once, so an outfit's
# body is either one dress, or a top + bottom pair -- never both at once.
_OPTIONAL_SLOTS = ("outerwear", "footwear", "bag", "headwear", "accessory")

WEIGHT_COLOR = 0.35
WEIGHT_STYLE = 0.25
WEIGHT_OCCASION = 0.25
WEIGHT_SEASON = 0.15


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Embeddings are L2-normalized (see `EmbeddingExtractor`), so their dot
    product is already cosine similarity; rescale [-1, 1] -> [0, 1] to match
    the other [0, 1] scoring signals."""
    return (float(np.dot(a, b)) + 1) / 2


def _item_fit_score(item: pd.Series, occasion: str | None, season: str | None) -> float:
    return (
        occasion_score(item.get("style"), occasion) * WEIGHT_OCCASION
        + season_score(item.get("season"), season) * WEIGHT_SEASON
    )


def _pairwise_score(item_a: pd.Series, item_b: pd.Series, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    return (
        color_harmony_score(item_a.get("color"), item_b.get("color")) * WEIGHT_COLOR
        + _cosine_similarity(embedding_a, embedding_b) * WEIGHT_STYLE
    )


def _best_candidate(
    chosen: dict[str, int],
    candidates: pd.DataFrame,
    metadata: pd.DataFrame,
    embeddings: np.ndarray,
    occasion: str | None,
    season: str | None,
) -> int | None:
    """Index of whichever candidate best complements the items already chosen."""
    best_idx, best_score = None, -1.0
    for idx, row in candidates.iterrows():
        score = _item_fit_score(row, occasion, season)
        score += sum(
            _pairwise_score(row, metadata.loc[other_idx], embeddings[idx], embeddings[other_idx])
            for other_idx in chosen.values()
        ) / len(chosen)
        if score > best_score:
            best_idx, best_score = idx, score
    return best_idx


def _outfit_score(
    chosen: dict[str, int], metadata: pd.DataFrame, embeddings: np.ndarray, occasion: str | None, season: str | None
) -> float:
    indices = list(chosen.values())
    parts = [_item_fit_score(metadata.loc[i], occasion, season) for i in indices]
    parts += [
        _pairwise_score(metadata.loc[a], metadata.loc[b], embeddings[a], embeddings[b])
        for a, b in itertools.combinations(indices, 2)
    ]
    return sum(parts) / len(parts) if parts else 0.0


def assemble_outfits(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    item_ids: list[str],
    occasion: str | None = None,
    season: str | None = None,
    num_outfits: int = 1,
) -> list[dict]:
    """Assemble up to `num_outfits` outfits from `item_ids` (e.g. a closet).

    `embeddings[i]` must correspond to `metadata.iloc[i]`, matching
    `RecommendationEngine`'s internal layout. Returns a list of
    `{"score": float, "slots": {slot_name: item_metadata_dict}}`,
    best-scoring first. Items whose category isn't in
    `CATEGORY_TO_SLOT`, or whose slot has no candidates in `item_ids`,
    are simply left out -- there's no error for an incomplete closet,
    just fewer/emptier outfits.
    """
    pool = metadata[metadata["item_id"].isin(item_ids)].copy()
    if pool.empty:
        return []

    pool["slot"] = pool["category"].map(CATEGORY_TO_SLOT)
    pool = pool.dropna(subset=["slot"])
    slots = {slot: rows for slot, rows in pool.groupby("slot")}

    # Every candidate "body" anchor an outfit can be built around.
    anchors: list[tuple[str, int]] = []
    if "dress" in slots:
        anchors += [("dress", idx) for idx in slots["dress"].index]
    if "top" in slots and "bottom" in slots:
        anchors += [("top", idx) for idx in slots["top"].index]
    if not anchors:
        return []

    candidate_outfits = []
    for anchor_slot, anchor_idx in anchors:
        chosen: dict[str, int] = {anchor_slot: anchor_idx}

        if anchor_slot == "top":
            best_bottom = _best_candidate(chosen, slots["bottom"], metadata, embeddings, occasion, season)
            if best_bottom is None:
                continue
            chosen["bottom"] = best_bottom

        for slot in _OPTIONAL_SLOTS:
            if slot not in slots:
                continue
            remaining = slots[slot][~slots[slot].index.isin(chosen.values())]
            best = _best_candidate(chosen, remaining, metadata, embeddings, occasion, season)
            if best is not None:
                chosen[slot] = best

        score = _outfit_score(chosen, metadata, embeddings, occasion, season)
        candidate_outfits.append({"score": score, "slots": chosen})

    candidate_outfits.sort(key=lambda o: o["score"], reverse=True)

    return [
        {
            "score": outfit["score"],
            "slots": {slot: metadata.loc[idx].to_dict() for slot, idx in outfit["slots"].items()},
        }
        for outfit in candidate_outfits[:num_outfits]
    ]
