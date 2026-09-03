"""Rule-based category pairing used until a learned compatibility model exists.

`recommend_similar` in the engine (same embedding neighborhood) answers
"more like this". `recommend_complementary` answers "what goes with
this" — a different question that plain visual similarity can't answer,
since a similar-looking pair of jeans isn't an outfit suggestion. This
starts as a hand-authored category graph; swap `complementary_categories`
for a learned outfit-compatibility model (e.g. trained on co-purchase or
curated-outfit data) without changing the engine's call site.
"""

from __future__ import annotations

from wearnex.config import OCCASION_CATEGORIES, OUTFIT_STYLES, SEASON_CATEGORIES

_PAIRINGS: dict[str, list[str]] = {
    "top": ["jeans", "pants", "shorts", "jacket", "skirt", "coat"],
    "hoodie": ["jeans", "pants", "shorts"],
    "jacket": ["top", "jeans", "pants"],
    "coat": ["top", "dress", "pants"],
    "dress": ["jacket", "coat", "shoes", "bag"],
    "skirt": ["top"],
    "shorts": ["top", "hoodie"],
    "pants": ["top", "jacket"],
    "jeans": ["top", "jacket", "hoodie"],
    "shoes": ["dress", "jeans", "pants", "skirt", "shorts"],
    "bag": ["dress", "jeans", "pants", "skirt"],
    "hat": ["top", "jacket", "hoodie"],
    "accessory": ["dress", "top"],
}


def complementary_categories(category: str) -> list[str]:
    """Categories that are conventionally worn/paired with `category`."""
    return _PAIRINGS.get(category, [])


# --- Multi-signal scoring, used by the outfit assembler (recommendation/outfit.py) ---
#
# These score two garments -- or one garment against a requested context --
# on a single [0, 1] axis. Catalog items may not carry color/style/season
# metadata yet (nothing in the pipeline currently produces "style" or
# "season" tags), so every function here treats missing metadata as
# *neutral* (0.5) rather than raising or scoring it as a mismatch --
# these signals should sharpen results as richer metadata becomes
# available, not gate outfit assembly on having it.

NEUTRAL_COLORS = {"black", "white", "gray", "beige", "brown"}

# Approximate hue in degrees, for colors with a clear position on the
# color wheel. Neutrals and "multicolor" are handled as special cases
# in `color_harmony_score` instead, since hue doesn't apply to them.
_COLOR_HUE: dict[str, int] = {
    "red": 0,
    "orange": 30,
    "yellow": 60,
    "green": 120,
    "blue": 240,
    "purple": 280,
    "pink": 330,
}


def color_harmony_score(color_a: str | None, color_b: str | None) -> float:
    """How well two garment colors pair, on a simple color-wheel heuristic.

    Same color or a neutral paired with anything scores highest (a
    neutral goes with everything); analogous hues (close together) and
    complementary hues (~180 degrees apart) score well; hues roughly a
    third of the way around the wheel from each other (the least
    flattering pairing) score lowest.
    """
    if not color_a or not color_b:
        return 0.5
    if color_a == color_b:
        return 1.0
    if color_a in NEUTRAL_COLORS or color_b in NEUTRAL_COLORS:
        return 0.9
    if "multicolor" in (color_a, color_b):
        return 0.5

    hue_a, hue_b = _COLOR_HUE.get(color_a), _COLOR_HUE.get(color_b)
    if hue_a is None or hue_b is None:
        return 0.5

    diff = abs(hue_a - hue_b) % 360
    diff = min(diff, 360 - diff)
    if diff <= 30:
        return 0.8  # analogous
    if diff >= 150:
        return 0.85  # complementary
    return 0.4  # neither -- the "clashing" middle ground


# Which OUTFIT_STYLES conventionally suit each OCCASION_CATEGORIES entry.
OCCASION_TO_STYLE: dict[str, list[str]] = {
    "work": ["business", "formal"],
    "wedding": ["formal"],
    "vacation": ["casual"],
    "gym": ["sporty"],
    "date": ["casual", "formal"],
    "night_out": ["formal", "casual"],
    "beach": ["swimwear", "casual"],
    "party": ["formal", "casual"],
    "hiking": ["sporty"],
    "skiing": ["snowwear", "sporty"],
    "running": ["sporty"],
    "cycling": ["sporty"],
    "travel": ["casual"],
    "concert": ["casual"],
    "festival": ["casual"],
    "holiday": ["casual", "formal"],
    "casual_outing": ["casual"],
}

assert set(OCCASION_TO_STYLE) == set(OCCASION_CATEGORIES), (
    "OCCASION_TO_STYLE must have an entry for every OCCASION_CATEGORIES value"
)
assert all(style in OUTFIT_STYLES for styles in OCCASION_TO_STYLE.values() for style in styles), (
    "OCCASION_TO_STYLE references a style not in OUTFIT_STYLES"
)


def occasion_score(item_style: str | None, occasion: str | None) -> float:
    """How well a garment's style tag suits a requested occasion."""
    if occasion is None or not item_style:
        return 0.5
    return 1.0 if item_style in OCCASION_TO_STYLE.get(occasion, []) else 0.2


def season_score(item_season: str | None, season: str | None) -> float:
    """How well a garment's season tag suits a requested season."""
    if season is None or not item_season:
        return 0.5
    return 1.0 if item_season == season else 0.3

#prompts = {
#        "season": [f"a clothing item for {s}" for s in SEASON_CATEGORIES],
#        "style": [f"a {st} style garment" for st in OUTFIT_STYLES],
#        "occasion": [f"clothing suited for {o}" for o in OCCASION_CATEGORIES],
#    }