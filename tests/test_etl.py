import sqlalchemy as sa

from src import etl_pipeline
from src.data.db import get_engine


def test_etl_layers_rebuild():
    engine = get_engine()
    assert etl_pipeline.build_cleaned(engine) > 0
    assert etl_pipeline.build_features(engine) > 0
    n_stats = etl_pipeline.build_project_stats(engine)
    with engine.connect() as conn:
        n_projects = conn.execute(sa.text(
            "SELECT COUNT(DISTINCT project) FROM features.features")).scalar_one()
        n_cleaned = conn.execute(sa.text(
            "SELECT COUNT(*) FROM cleaned.issues")).scalar_one()
        n_features = conn.execute(sa.text(
            "SELECT COUNT(*) FROM features.features")).scalar_one()
    assert n_stats == n_projects
    assert n_cleaned > n_features > 20000


def test_load_raw_is_idempotent():
    engine = get_engine()
    n1 = etl_pipeline.load_raw(engine)
    n2 = etl_pipeline.load_raw(engine)
    assert n1 == n2 > 20000
    with engine.connect() as conn:
        n = conn.execute(sa.text("SELECT COUNT(*) FROM raw.issues")).scalar_one()
    assert n == n1


def test_fib_mapping_in_db():
    engine = get_engine()
    with engine.connect() as conn:
        bad = conn.execute(sa.text(
            "SELECT COUNT(*) FROM cleaned.issues "
            "WHERE sp_fib NOT IN (1, 2, 3, 5, 8, 13)")).scalar_one()
        no_empty = conn.execute(sa.text(
            "SELECT COUNT(*) FROM cleaned.issues WHERE LENGTH(text) = 0")).scalar_one()
    assert bad == 0
    assert no_empty == 0
