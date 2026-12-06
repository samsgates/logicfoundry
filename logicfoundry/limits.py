"""Bounded, shared fixed-window admission limits for inference."""

import os, time
from .storage import tx, records, clause, put, get, fail, HTTPException, delete


def charge(p):
    rate = int(os.getenv("LF_REQUESTS_PER_MINUTE", "1800"))
    win = int(time.time()) // 60
    tenant = p["tenant"]
    key = p["id"]
    for _ in range(6):
        try:
            with tx(tenant):
                row = get(tenant, "rate", key, True)
                count = row["count"] if row and row["window"] == win else 0
                if count >= rate:
                    fail(429, "Rate limit exceeded. Retry in the next minute.")
                put(
                    tenant,
                    "rate",
                    {"window": win, "count": count + 1},
                    key,
                    row["rev"] if row else None,
                )
            return
        except HTTPException as e:
            if e.status_code != 409:
                raise
    fail(429, "Concurrent admission limit reached")
