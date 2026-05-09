"""
Phase 1 — Materialize user-item interaction matrix into ClickHouse.

The raw join of events (~700M) x event_items_denorm (~800M) is too large for
Python to handle directly, so we push the aggregation into ClickHouse and
store the result in recommendations.user_item_interactions.

Run this nightly (rolling 180-day window).

NOTE: Replace the placeholder identifiers below with your actual table names:
  - events.events                  → your raw clickstream events table
  - events.event_items_denorm      → event→item denormalisation
  - events.event_items             → event→item table with category
  - catalog.products               → product catalog (for active filtering)
"""

import logging
from db import get_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MATERIALIZE_SQL = """
INSERT INTO recommendations.user_item_interactions
SELECT
    e.user_id,
    ei.item_id,
    sumIf(1, e.event_type = 'view_item')       AS num_views,
    sumIf(1, e.event_type = 'add_to_cart')     AS num_add_to_cart,
    sumIf(1, e.event_type = 'add_to_wishlist') AS num_wishlist,
    sumIf(1, e.event_type = 'begin_checkout')  AS num_checkout,
    sumIf(1, e.event_type = 'purchase')        AS num_purchases,
    (
        sumIf(1, e.event_type = 'view_item')       * 1 +
        sumIf(1, e.event_type = 'add_to_wishlist') * 3 +
        sumIf(1, e.event_type = 'add_to_cart')     * 3 +
        sumIf(1, e.event_type = 'begin_checkout')  * 4 +
        sumIf(1, e.event_type = 'purchase')        * 5
    )                                          AS interaction_score,
    max(e.event_date)                          AS last_event_time
FROM events.events AS e
JOIN events.event_items_denorm AS ei
    ON toUInt64(e.event_id) = ei.event_id
WHERE e.user_id IS NOT NULL
  AND e.user_id != 0
  AND e.event_type IN ('view_item', 'add_to_cart', 'add_to_wishlist', 'begin_checkout', 'purchase')
  AND e.event_date >= now() - INTERVAL 180 DAY
GROUP BY e.user_id, ei.item_id
HAVING interaction_score > 0
"""

POPULARITY_SQL = """
INSERT INTO recommendations.item_popularity
SELECT
    ei.item_id,
    coalesce(ei.item_category_name, '') AS category,
    count()                             AS event_count,
    now()                               AS computed_at
FROM events.event_items AS ei
JOIN events.events AS e
    ON toInt64(ei.event_id) = toInt64(e.event_id)
WHERE ei.event_date >= now() - INTERVAL 30 DAY
  AND e.event_type IN ('view_item', 'add_to_cart', 'purchase')
GROUP BY ei.item_id, ei.item_category_name
ORDER BY ei.item_category_name, event_count DESC
"""

ITEM_PAIRS_SQL = """
INSERT INTO recommendations.item_pairs
SELECT
    sub.item_id,
    groupArray(20)(sub.paired_item)            AS paired_item_ids,
    groupArray(20)(toFloat32(sub.co_count))    AS pair_scores,
    'session_coview'                           AS pair_type,
    now()                                      AS computed_at
FROM (
    SELECT
        ei1.item_id,
        ei2.item_id AS paired_item,
        count()     AS co_count
    FROM events.event_items_denorm AS ei1
    JOIN events.event_items_denorm AS ei2 USING (event_id)
    WHERE ei1.item_id < ei2.item_id
      AND ei1.event_date >= now() - INTERVAL 90 DAY
    GROUP BY ei1.item_id, ei2.item_id
    HAVING co_count >= 5
    ORDER BY ei1.item_id, co_count DESC
    LIMIT 20 BY ei1.item_id
) AS sub
GROUP BY sub.item_id
"""


def run():
    client = get_client()

    log.info("Truncating recommendations.user_item_interactions ...")
    client.command("TRUNCATE TABLE IF EXISTS recommendations.user_item_interactions")

    log.info("Materializing user-item interaction matrix (180-day window) ...")
    client.command(MATERIALIZE_SQL, settings={"max_execution_time": 3600})
    row_count = client.query("SELECT count() FROM recommendations.user_item_interactions").result_rows[0][0]
    log.info("user_item_interactions populated: %d rows", row_count)

    log.info("Rebuilding item_popularity ...")
    client.command("TRUNCATE TABLE IF EXISTS recommendations.item_popularity")
    client.command(POPULARITY_SQL, settings={"max_execution_time": 600})

    log.info("Rebuilding item_pairs (session co-occurrence, 90-day window) ...")
    client.command("TRUNCATE TABLE IF EXISTS recommendations.item_pairs")
    client.command(ITEM_PAIRS_SQL, settings={"max_execution_time": 3600})
    pair_count = client.query("SELECT count() FROM recommendations.item_pairs").result_rows[0][0]
    log.info("item_pairs populated: %d rows", pair_count)

    log.info("Materialization complete.")


if __name__ == "__main__":
    run()
