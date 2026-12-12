from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from kafka import KafkaConsumer, OffsetAndMetadata
from kafka.structs import TopicPartition

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feature_store.redis_store import get_redis, put_features  # noqa: E402

TOPIC = "sprint-tasks"
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
GROUP_ID = "feature-store-writers"


def run(max_messages: int | None = None) -> int:
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=BOOTSTRAP,
        group_id=GROUP_ID,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        key_deserializer=lambda k: k.decode(),
        value_deserializer=lambda v: json.loads(v.decode()),
    )
    r = get_redis()
    processed = 0
    try:
        for msg in consumer:
            put_features(int(msg.key), msg.value, r=r)
            consumer.commit({
                TopicPartition(msg.topic, msg.partition):
                    OffsetAndMetadata(msg.offset + 1, None)
            })
            processed += 1
            if processed % 1000 == 0:
                print(f"обработано: {processed}", flush=True)
            if max_messages and processed >= max_messages:
                break
    finally:
        consumer.close()
    return processed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--max-messages", type=int, default=None)
    args = p.parse_args()
    n = run(args.max_messages)
    print(f"Записано в Redis: {n}")
