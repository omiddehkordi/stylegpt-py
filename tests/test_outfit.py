import numpy as np
import pandas as pd

from wearnex.recommendation.compatibility import (
    color_harmony_score,
    occasion_score,
    season_score,
)
from wearnex.recommendation.outfit import assemble_outfits


def _catalog():
    # Orthogonal one-hot-ish embeddings so cosine similarity is easy to reason about.
    metadata = pd.DataFrame(
        [
            {"item_id": "shirt1", "category": "shirt", "color": "blue", "image_path": "a"},
            {"item_id": "jeans1", "category": "jeans", "color": "blue", "image_path": "b"},
            {"item_id": "shoes1", "category": "shoes", "color": "white", "image_path": "c"},
            {"item_id": "dress1", "category": "dress", "color": "red", "image_path": "d"},
            {"item_id": "bag1", "category": "bag", "color": "black", "image_path": "e"},
            # Not part of any item_ids pool passed in -- should never appear in output.
            {"item_id": "other", "category": "hat", "color": "green", "image_path": "f"},
        ]
    )
    embeddings = np.eye(len(metadata), dtype=np.float32)
    return embeddings, metadata


def test_assembles_top_bottom_footwear_outfit():
    embeddings, metadata = _catalog()
    outfits = assemble_outfits(embeddings, metadata, item_ids=["shirt1", "jeans1", "shoes1"], num_outfits=1)

    assert len(outfits) == 1
    slots = outfits[0]["slots"]
    assert slots["top"]["item_id"] == "shirt1"
    assert slots["bottom"]["item_id"] == "jeans1"
    assert slots["footwear"]["item_id"] == "shoes1"
    assert "other" not in {item["item_id"] for item in slots.values()}


def test_dress_fills_body_without_requiring_top_and_bottom():
    embeddings, metadata = _catalog()
    outfits = assemble_outfits(embeddings, metadata, item_ids=["dress1", "bag1"], num_outfits=1)

    assert len(outfits) == 1
    slots = outfits[0]["slots"]
    assert slots["dress"]["item_id"] == "dress1"
    assert "top" not in slots and "bottom" not in slots
    assert slots["bag"]["item_id"] == "bag1"


def test_no_body_candidates_yields_no_outfits():
    embeddings, metadata = _catalog()
    # Only an accessory-type item available -- no dress, no top+bottom pair.
    outfits = assemble_outfits(embeddings, metadata, item_ids=["bag1"], num_outfits=1)
    assert outfits == []


def test_unknown_item_ids_are_ignored():
    embeddings, metadata = _catalog()
    outfits = assemble_outfits(embeddings, metadata, item_ids=["shirt1", "jeans1", "does-not-exist"], num_outfits=1)
    assert len(outfits) == 1


def test_color_harmony_neutral_and_missing_metadata():
    assert color_harmony_score("black", "red") == 0.9  # neutral pairs with anything
    assert color_harmony_score("red", "red") == 1.0
    assert color_harmony_score(None, "red") == 0.5  # missing metadata -> neutral, not a clash


def test_occasion_and_season_score_default_neutral_when_untagged():
    # No item_style/season -> no opinion, not a penalty.
    assert occasion_score(None, "work") == 0.5
    assert season_score(None, "winter") == 0.5
    assert occasion_score("business", "work") == 1.0
    assert occasion_score("sporty", "work") == 0.2
