import pytest
import sqlalchemy as sa

from feature_store import pg_store, redis_store
from src.data.db import get_engine


@pytest.fixture(scope="module")
def engine():
    return get_engine()


def test_layers_row_counts(engine):
    with engine.connect() as conn:
        counts = {
            layer: conn.execute(sa.text(f"SELECT COUNT(*) FROM {t}")).scalar_one()
            for layer, t in [("raw", "raw.issues"),
                             ("cleaned", "cleaned.issues"),
                             ("features", "features.features")]
        }
    assert counts["raw"] > 20000
    assert 0 < counts["features"] < counts["cleaned"] <= counts["raw"]


def test_cleaned_markup_removed(engine):
    with engine.connect() as conn:
        bad = conn.execute(sa.text(
            "SELECT COUNT(*) FROM cleaned.issues "
            "WHERE text ~ '(<(p|br|div|span|a|b|i|ul|ol|li|table|tr|td|code|pre|img|h[1-6])[ />]"
            "|\\{html\\}|https?://\\S)'")).scalar_one()
    assert bad == 0


def test_project_stats_cover_all_projects(engine):
    with engine.connect() as conn:
        n_stats = conn.execute(sa.text(
            "SELECT COUNT(*) FROM features.project_stats")).scalar_one()
        n_proj = conn.execute(sa.text(
            "SELECT COUNT(DISTINCT project) FROM features.features")).scalar_one()
        bad = conn.execute(sa.text(
            "SELECT COUNT(*) FROM features.project_stats WHERE median_sp <= 0")).scalar_one()
    assert n_stats == n_proj >= 16
    assert bad == 0


def test_sql_functions(engine):
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT cleaned.to_fib(4)")).scalar_one() in (3, 5)
        assert conn.execute(sa.text("SELECT cleaned.to_fib(6.5)")).scalar_one() == 5
        assert conn.execute(sa.text(
            "SELECT cleaned.strip_markup('{html}<p>Hello</p>{html}')")).scalar_one() == "Hello"
        assert conn.execute(sa.text(
            "SELECT cleaned.strip_markup('see https://x.io now')")).scalar_one() == "see now"


def test_pg_store_point_read(engine):
    row = pg_store.get_features(engine, 1)
    assert row is not None
    assert "text" in row and "sp_fib" in row
    assert pg_store.get_features(engine, -1) is None


def test_pg_store_project_stats(engine):
    row = pg_store.get_project_stats(engine, "mesos")
    assert row is not None
    assert row["n_issues"] > 0
    assert pg_store.get_project_stats(engine, "no_such_project") is None


def test_training_frame_shape(engine):
    df = pg_store.get_training_frame(engine)
    assert df.shape[0] > 20000
    assert "sp_fib" in df.columns and "text" in df.columns


def test_redis_roundtrip():
    r = redis_store.get_redis()
    redis_store.put_features(999999999, {"sp_fib": 5, "text_words": 42,
                                         "issuekey": "TEST-1"}, r=r)
    got = redis_store.get_features(999999999, r=r)
    assert got["sp_fib"] == 5
    assert got["text_words"] == 42
    assert got["issuekey"] == "TEST-1"
    assert redis_store.get_features(-42, r=r) is None
    r.delete("fs:issue:999999999")
