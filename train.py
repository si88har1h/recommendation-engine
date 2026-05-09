"""
Phase 2 — Train ALS model on the materialized user-item interaction matrix.

Reads from recommendations.user_item_interactions, trains an ALS model
with the implicit library, and saves the model + ID encoders to disk.

Run weekly after materialize.py completes.
"""

import logging
import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import implicit
from db import get_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "als_model.pkl")

ALS_FACTORS = int(os.getenv("ALS_FACTORS", "128"))
ALS_ITERATIONS = int(os.getenv("ALS_ITERATIONS", "20"))
ALS_REGULARIZATION = float(os.getenv("ALS_REGULARIZATION", "0.01"))


def load_interactions() -> pd.DataFrame:
    client = get_client()
    log.info("Loading user-item interactions from ClickHouse ...")
    df = client.query_df(
        "SELECT user_id, item_id, interaction_score "
        "FROM recommendations.user_item_interactions"
    )
    log.info("Loaded %d rows (%d users, %d items)",
             len(df), df["user_id"].nunique(), df["item_id"].nunique())
    return df


def build_sparse_matrix(df: pd.DataFrame):
    user_enc = {u: i for i, u in enumerate(df["user_id"].unique())}
    item_enc = {it: i for i, it in enumerate(df["item_id"].unique())}

    u_idx = df["user_id"].map(user_enc).to_numpy()
    i_idx = df["item_id"].map(item_enc).to_numpy()
    data = df["interaction_score"].astype(np.float32).to_numpy()

    mat = csr_matrix((data, (u_idx, i_idx)), shape=(len(user_enc), len(item_enc)))
    log.info("Sparse matrix shape: %s, nnz: %d", mat.shape, mat.nnz)
    return mat, user_enc, item_enc


def train(mat: csr_matrix) -> implicit.als.AlternatingLeastSquares:
    log.info(
        "Training ALS: factors=%d, iterations=%d, regularization=%.4f",
        ALS_FACTORS, ALS_ITERATIONS, ALS_REGULARIZATION,
    )
    model = implicit.als.AlternatingLeastSquares(
        factors=ALS_FACTORS,
        iterations=ALS_ITERATIONS,
        regularization=ALS_REGULARIZATION,
        calculate_training_loss=True,
    )
    model.fit(mat)
    log.info("ALS training complete. Item factors shape: %s", model.item_factors.shape)
    return model


def save(model, user_enc, item_enc, mat):
    payload = {
        "model": model,
        "user_enc": user_enc,
        "item_enc": item_enc,
        "mat": mat,
    }
    joblib.dump(payload, MODEL_PATH)
    log.info("Model saved to %s", MODEL_PATH)


def run():
    df = load_interactions()
    mat, user_enc, item_enc = build_sparse_matrix(df)
    model = train(mat)
    save(model, user_enc, item_enc, mat)


if __name__ == "__main__":
    run()
