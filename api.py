"""
Phase 4 — FastAPI serving layer for pre-computed recommendations.

Endpoints:
  GET /recommend/user/{user_id}?n=20       -> personalized homepage feed
  GET /recommend/similar/{item_id}?n=10    -> similar items (product page)
  GET /recommend/together/{item_id}?n=10   -> frequently viewed together
  GET /health                              -> liveness check

All endpoints filter out OOS/inactive items via the catalog table and fall
back to item_popularity for unknown user/item IDs.
"""

import os
import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, Query
from pydantic import BaseModel
from dotenv import load_dotenv

from db import get_client
from redis_cache import cache_get, cache_set

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DEFAULT_USER_N = int(os.getenv("DEFAULT_USER_N", "20"))
DEFAULT_ITEM_N = int(os.getenv("DEFAULT_ITEM_N", "10"))
DEFAULT_FALLBACK_N = int(os.getenv("DEFAULT_FALLBACK_N", "20"))

CATALOG_TABLE = os.getenv("CATALOG_TABLE", "catalog.products")
CATALOG_ID_COL = os.getenv("CATALOG_ID_COL", "id_product")
CATALOG_ACTIVE_COL = os.getenv("CATALOG_ACTIVE_COL", "active")


# ---------------------------------------------------------------------------
# ClickHouse helpers
# ---------------------------------------------------------------------------

def _active_item_ids(client, item_ids: List[str]) -> List[str]:
    """Filter a list of item_ids to those that are active in the catalog."""
    if not item_ids:
        return []
    ids_csv = ", ".join(f"'{i}'" for i in item_ids)
    rows = client.query(
        f"SELECT toString({CATALOG_ID_COL}) FROM {CATALOG_TABLE} "
        f"WHERE toString({CATALOG_ID_COL}) IN ({ids_csv}) AND {CATALOG_ACTIVE_COL} = 1"
    ).result_rows
    active = {r[0] for r in rows}
    return [i for i in item_ids if i in active]


def _popularity_fallback(client, category: str = "", n: int = DEFAULT_FALLBACK_N) -> List[str]:
    """Return popular item_ids, optionally filtered by category."""
    where = f"AND category = '{category}'" if category else ""
    rows = client.query(
        f"SELECT item_id FROM recommendations.item_popularity "
        f"WHERE 1=1 {where} "
        f"ORDER BY event_count DESC LIMIT {n * 2}"
    ).result_rows
    raw = [r[0] for r in rows]
    return _active_item_ids(client, raw)[:n]


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class RecommendationResponse(BaseModel):
    user_id: int | None = None
    item_id: str | None = None
    items: List[str]
    source: str


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Recommendation API starting up.")
    yield
    log.info("Recommendation API shutting down.")


app = FastAPI(title="Recommendation Engine", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend/user/{user_id}", response_model=RecommendationResponse)
def recommend_for_user(
    user_id: int,
    n: int = Query(DEFAULT_USER_N, ge=1, le=100),
    category: str = Query("", description="Optional category filter for cold-start fallback"),
):
    cache_key = f"reco:user:{user_id}:{n}:{category}"
    cached = cache_get(cache_key)
    if cached:
        return RecommendationResponse(**cached)

    client = get_client()
    rows = client.query(
        f"SELECT item_ids, scores FROM recommendations.user_recs "
        f"WHERE user_id = {user_id} LIMIT 1"
    ).result_rows

    if rows:
        raw_ids: List[str] = rows[0][0]
        active = _active_item_ids(client, raw_ids[:n * 2])[:n]
        if active:
            resp = RecommendationResponse(user_id=user_id, items=active, source="als")
            cache_set(cache_key, resp.model_dump(), 3600)
            return resp

    items = _popularity_fallback(client, category=category, n=n)
    resp = RecommendationResponse(user_id=user_id, items=items, source="popularity_fallback")
    cache_set(cache_key, resp.model_dump(), 3600)
    return resp


@app.get("/recommend/similar/{item_id}", response_model=RecommendationResponse)
def recommend_similar(
    item_id: str,
    n: int = Query(DEFAULT_ITEM_N, ge=1, le=50),
):
    cache_key = f"reco:item:{item_id}:similar:{n}"
    cached = cache_get(cache_key)
    if cached:
        return RecommendationResponse(**cached)

    client = get_client()
    rows = client.query(
        f"SELECT similar_item_ids FROM recommendations.item_similar "
        f"WHERE item_id = '{item_id}' LIMIT 1"
    ).result_rows

    if rows:
        raw_ids: List[str] = rows[0][0]
        active = _active_item_ids(client, raw_ids[:n * 2])[:n]
        if active:
            resp = RecommendationResponse(item_id=item_id, items=active, source="als_item_similarity")
            cache_set(cache_key, resp.model_dump(), 6 * 3600)
            return resp

    items = _popularity_fallback(client, n=n)
    resp = RecommendationResponse(item_id=item_id, items=items, source="popularity_fallback")
    cache_set(cache_key, resp.model_dump(), 6 * 3600)
    return resp


@app.get("/recommend/together/{item_id}", response_model=RecommendationResponse)
def recommend_together(
    item_id: str,
    n: int = Query(DEFAULT_ITEM_N, ge=1, le=50),
    pair_type: str = Query("session_coview"),
):
    cache_key = f"reco:item:{item_id}:together:{pair_type}:{n}"
    cached = cache_get(cache_key)
    if cached:
        return RecommendationResponse(**cached)

    client = get_client()
    rows = client.query(
        f"SELECT paired_item_ids FROM recommendations.item_pairs "
        f"WHERE item_id = '{item_id}' AND pair_type = '{pair_type}' LIMIT 1"
    ).result_rows

    if rows:
        raw_ids: List[str] = rows[0][0]
        active = _active_item_ids(client, raw_ids[:n * 2])[:n]
        if active:
            resp = RecommendationResponse(item_id=item_id, items=active, source=pair_type)
            cache_set(cache_key, resp.model_dump(), 6 * 3600)
            return resp

    rows2 = client.query(
        f"SELECT similar_item_ids FROM recommendations.item_similar "
        f"WHERE item_id = '{item_id}' LIMIT 1"
    ).result_rows
    if rows2:
        raw_ids = rows2[0][0]
        active = _active_item_ids(client, raw_ids[:n * 2])[:n]
        if active:
            resp = RecommendationResponse(item_id=item_id, items=active, source="als_item_similarity_fallback")
            cache_set(cache_key, resp.model_dump(), 6 * 3600)
            return resp

    items = _popularity_fallback(client, n=n)
    resp = RecommendationResponse(item_id=item_id, items=items, source="popularity_fallback")
    cache_set(cache_key, resp.model_dump(), 6 * 3600)
    return resp
