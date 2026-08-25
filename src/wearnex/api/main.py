"""FastAPI service exposing classification + recommendations to the web app.

Run locally with:
    uvicorn wearnex.api.main:app --reload

The inference pipeline (and its model weights) is loaded lazily on
first request rather than at import time, so the API can still start
— and report a clear 503 — before any models have been trained.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from wearnex.api.schemas import (
    AnalyzeResponse,
    ComplementaryRequest,
    ItemEmbeddingResponse,
    Outfit,
    OutfitRequest,
    OutfitResponse,
    RecommendationsResponse,
    RecommendedItem,
)
from wearnex.config import AI_NAME, APP_NAME
from wearnex.data.io import ImageLoadError, load_image_from_bytes
from wearnex.inference.predict import InferencePipeline

logger = logging.getLogger(__name__)

app = FastAPI(
    title=APP_NAME,
    description=f"Clothing classification and style recommendations, powered by {AI_NAME}.",
)


@lru_cache(maxsize=1)
def get_pipeline() -> InferencePipeline:
    """Load model weights + recommendation index once, on first use."""
    try:
        return InferencePipeline()
    except FileNotFoundError as exc:
        logger.error("Model artifacts not found: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Models are not yet trained/available. Run the training scripts first.",
        ) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)) -> AnalyzeResponse:
    """Classify an uploaded garment photo and return visually similar catalog items."""
    data = await file.read()
    try:
        image = load_image_from_bytes(data)
    except ImageLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pipeline = get_pipeline()
    result = pipeline.analyze(image)
    return AnalyzeResponse(**result)


@app.post("/recommend/similar", response_model=RecommendationsResponse)
async def recommend_similar(
    file: UploadFile = File(...), k: int = 10, preference_vector: str | None = Form(None)
) -> RecommendationsResponse:
    """Return catalog items visually similar to an uploaded photo.

    `preference_vector` (a JSON-encoded array, sent as a form field
    alongside the file) is caller-supplied -- see `ComplementaryRequest`
    for why wearnex-ml doesn't build or store this itself.
    """
    data = await file.read()
    try:
        image = load_image_from_bytes(data)
    except ImageLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pref = np.array(json.loads(preference_vector)) if preference_vector else None
    pipeline = get_pipeline()
    items = pipeline.recommend_similar(image, k=k, preference_vector=pref)
    return RecommendationsResponse(items=items.to_dict(orient="records"))


@app.post("/recommend/complementary/{item_id}", response_model=RecommendationsResponse)
def recommend_complementary(item_id: str, request: ComplementaryRequest = ComplementaryRequest()) -> RecommendationsResponse:
    """Return catalog items that pair well with a known catalog item (by id)."""
    pref = np.array(request.preference_vector) if request.preference_vector else None
    pipeline = get_pipeline()
    try:
        items = pipeline.recommend_complementary(item_id, k=request.k, preference_vector=pref)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return RecommendationsResponse(items=items.to_dict(orient="records"))


@app.get("/items/{item_id}/embedding", response_model=ItemEmbeddingResponse)
def get_item_embedding(item_id: str) -> ItemEmbeddingResponse:
    """A catalog item's embedding -- e.g. for a caller building a per-user
    preference vector from items a user liked/disliked (see
    `recommendation/preferences.py`)."""
    pipeline = get_pipeline()
    try:
        embedding = pipeline.get_item_embedding(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ItemEmbeddingResponse(item_id=item_id, embedding=embedding.tolist())


@app.post("/outfit/suggest", response_model=OutfitResponse)
def suggest_outfit(request: OutfitRequest) -> OutfitResponse:
    """Assemble outfits from a set of catalog item ids (e.g. a user's closet)."""
    pipeline = get_pipeline()
    outfits = pipeline.assemble_outfit(
        request.item_ids,
        occasion=request.occasion,
        season=request.season,
        num_outfits=request.num_outfits,
    )
    return OutfitResponse(
        occasion=request.occasion,
        season=request.season,
        outfits=[
            Outfit(
                score=outfit["score"],
                slots={
                    slot: RecommendedItem(
                        item_id=item["item_id"], category=item["category"], image_path=item["image_path"]
                    )
                    for slot, item in outfit["slots"].items()
                },
            )
            for outfit in outfits
        ],
    )
