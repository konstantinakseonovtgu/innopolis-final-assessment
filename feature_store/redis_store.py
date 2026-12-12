from __future__ import annotations

import json
import os
from typing import Any

import redis
import sqlalchemy as sa

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
KEY_PREFIX = "fs:issue:"


def get_redis() -> redis.Redis:
    return redis.Redis.from_url(REDIS_URL, decode_responses=True)


def materialize(engine: sa.engine.Engine, batch_size: int = 5000) -> int:
    r = get_redis()
    total = 0
    with engine.connect() as conn:
        result = conn.execution_options(stream_results=True).execute(
            sa.text("SELECT * FROM features.features ORDER BY id"))
        while True:
            rows = result.fetchmany(batch_size)
            if not rows:
                break
            pipe = r.pipeline()
            for row in rows:
                data = dict(row._mapping)
                key = KEY_PREFIX + str(data.pop("id"))
                pipe.hset(key, mapping={k: ("" if v is None else str(v)) for k, v in data.items()})
            pipe.execute()
            total += len(rows)
    return total


def get_features(issue_id: int, r: redis.Redis | None = None) -> dict[str, Any] | None:
    r = r or get_redis()
    raw = r.hgetall(KEY_PREFIX + str(issue_id))
    if not raw:
        return None
    out: dict[str, Any] = {}
    for k, v in raw.items():
        try:
            out[k] = float(v) if "." in v else int(v)
        except ValueError:
            out[k] = v
    return out


def put_features(issue_id: int, features: dict[str, Any],
                 r: redis.Redis | None = None) -> None:
    r = r or get_redis()
    r.hset(KEY_PREFIX + str(issue_id),
           mapping={k: ("" if v is None else str(v)) for k, v in features.items()})


if __name__ == "__main__":
    from src.data.db import get_engine

    n = materialize(get_engine())
    print(f"Материализовано в Redis: {n}")
    sample = get_features(1)
    print("Пример (id=1):", json.dumps(sample, ensure_ascii=False, default=str))
