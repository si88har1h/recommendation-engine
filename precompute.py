"""
Phase 3 — Batch pre-compute recommendations and write to ClickHouse.

Reads the trained ALS model from disk and computes:
  - recommendations.user_recs   : top-50 personalized items per user
  - recommendations.item_similar : top-20 similar items per item (cosine similarity on ALS factors)

Run weekly after train.py completes.
"""

import logging
import os
import joblib
import numpy as np
from datetime import datetime, timezone
from db import get_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "als_model.pkl")
USER_RECS_N = int(os.getenv("USER_RECS_N", "50"))
ITEM_SIMILAR_N = int(os.getenv("ITEM_SIMILAR_N", "20"))
BATCH_SIZE = int(os.getenv("PRECOMPUTE_BATCH_SIZE", "5000"))

# Replace with your actual product catalog table
CATALOG_TABLE = os.getenv("CATALOG_TABLE", "catalog.products")
CATALOG_ID_COL = os.getenv("CATALOG_ID_COL", "id_product")
CATALOG_ACTIVE_COL = os.getenv("CATALOG_ACTIVE_COL", "active")


def load_active_item_ids(client) -> set:
    """Return the set of item IDs that are active in the product catalog."""
    rows = client.query(
        f"SELECT toString({CATALOG_ID_COL}) FROM {CATALOG_TABLE} WHERE {CATALOG_ACTIVE_COL} = 1"
    ).result_rows
    active = {r[0] for r in rows}
    log.info("Active item IDs loaded: %d", len(active))
    return active


def load_model():
    log.info("Loading model from %s ...", MODEL_PATH)
    payload = joblib.load(MODEL_PATH)
    return payload["model"], payload["user_enc"], payload["item_enc"], payload["mat"]


def precompute_user_recs(model, user_enc, item_enc, mat, client, active_ids: set):
    item_dec = {v: k for k, v in item_enc.items()}
    user_ids = list(user_enc.keys())
    computed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    log.info("Pre-computing user recommendations for %d users ...", len(user_ids))
    client.command("TRUNCATE TABLE IF EXISTS recommendations.user_recs")

    batch = []
    for i, uid in enumerate(user_ids):
        u_idx = user_enc[uid]
        item_indices, scores = model.recommend(
            u_idx, mat[u_idx], N=USER_RECS_N * 2, filter_already_liked_items=True
        )
        filtered = [(str(item_dec[j]), float(s)) for j, s in zip(item_indices, scores)
                    if str(item_dec[j]) in active_ids][:USER_RECS_N]
        if not filtered:
            continue
        item_ids, item_scores = zip(*filtered)
        batch.append([int(uid), list(item_ids), list(item_scores), computed_at])

        if len(batch) >= BATCH_SIZE:
            client.insert("recommendations.user_recs", batch,
                          column_names=["user_id", "item_ids", "scores", "computed_at"])
            log.info("  Inserted user recs batch up to user %d / %d", i + 1, len(user_ids))
            batch = []

    if batch:
        client.insert("recommendations.user_recs", batch,
                      column_names=["user_id", "item_ids", "scores", "computed_at"])

    log.info("user_recs written for %d users.", len(user_ids))


def precompute_item_similar(model, item_enc, client, active_ids: set):
    item_dec = {v: k for k, v in item_enc.items()}
    n_items = len(item_dec)
    computed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    log.info("Pre-computing item-item similarity for %d items ...", n_items)
    client.command("TRUNCATE TABLE IF EXISTS recommendations.item_similar")

    factors = np.array(model.item_factors, dtype=np.float32)
    norms = np.linalg.norm(factors, axis=1, keepdims=True)
    factors_norm = factors / np.where(norms == 0, 1, norms)

    candidates = ITEM_SIMILAR_N * 3

    batch = []
    for start in range(0, n_items, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_items)
        batch_factors = factors_norm[start:end]
        sims = batch_factors @ factors_norm.T

        for local_i in range(end - start):
            global_i = start + local_i
            row = sims[local_i].copy()
            row[global_i] = -1.0
            top_k = np.argpartition(row, -candidates)[-candidates:]
            top_k = top_k[np.argsort(row[top_k])[::-1]]

            filtered = [(str(item_dec[j]), float(row[j])) for j in top_k
                        if str(item_dec[j]) in active_ids][:ITEM_SIMILAR_N]
            if not filtered:
                continue
            sim_ids, sim_scores = zip(*filtered)

            batch.append([
                str(item_dec[global_i]),
                list(sim_ids),
                list(sim_scores),
                computed_at,
            ])

        client.insert("recommendations.item_similar", batch,
                      column_names=["item_id", "similar_item_ids", "scores", "computed_at"])
        log.info("  item_similar: %d / %d items done", end, n_items)
        batch = []

    log.info("item_similar written for %d items.", n_items)


def run():
    model, user_enc, item_enc, mat = load_model()
    client = get_client()
    active_ids = load_active_item_ids(client)
    precompute_user_recs(model, user_enc, item_enc, mat, client, active_ids)
    precompute_item_similar(model, item_enc, client, active_ids)
    try:
        from redis_cache import cache_del
        deleted_user = cache_del("reco:user:*")
        deleted_item = cache_del("reco:item:*")
        log.info("Invalidated %d user and %d item reco cache entries",
                 deleted_user, deleted_item)
    except Exception as e:
        log.warning("Reco cache invalidation skipped: %s", e)
    log.info("Precompute complete.")


if __name__ == "__main__":
    run()
