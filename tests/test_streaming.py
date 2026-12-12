import pytest
from kafka.errors import KafkaTimeoutError, MetadataEmptyBrokerList

from feature_store import redis_store
from src.data.db import get_engine


def test_producer_consumer_roundtrip():
    from streaming import consumer, producer
    try:
        sent = producer.stream_tasks(get_engine(), limit=10)
    except (KafkaTimeoutError, MetadataEmptyBrokerList):
        pytest.skip("Kafka недоступен")
    assert sent == 10
    processed = consumer.run(max_messages=10)
    assert processed == 10
    r = redis_store.get_redis()
    assert redis_store.get_features(10, r=r) is not None
