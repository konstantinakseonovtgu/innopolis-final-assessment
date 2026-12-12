from __future__ import annotations

import argparse
import json
import os
import time

import sqlalchemy as sa
from kafka import KafkaProducer

TOPIC = "sprint-tasks"
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")


def make_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        key_serializer=lambda k: str(k).encode(),
        value_serializer=lambda v: json.dumps(v, default=str).encode(),
        acks="all",
    )


def stream_tasks(engine: sa.engine.Engine, limit: int | None = None,
                 delay: float = 0.0) -> int:
    producer = make_producer()
    query = "SELECT * FROM features.features ORDER BY id"
    if limit:
        query += f" LIMIT {int(limit)}"
    sent = 0
    with engine.connect() as conn:
        result = conn.execution_options(stream_results=True).execute(sa.text(query))
        for row in result.mappings():
            data = dict(row)
            producer.send(TOPIC, key=data.pop("id"), value=data)
            sent += 1
            if delay:
                time.sleep(delay)
    producer.flush()
    return sent


if __name__ == "__main__":
    from src.data.db import get_engine

    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--delay", type=float, default=0.0)
    args = p.parse_args()
    n = stream_tasks(get_engine(), args.limit, args.delay)
    print(f"Отправлено сообщений: {n}")
