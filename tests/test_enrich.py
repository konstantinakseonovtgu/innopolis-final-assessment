import sqlalchemy as sa

from feature_store import enrich
from src.data.db import get_engine
from src.utils.text_utils import clean_text, to_fib


def test_clean_text_strips_markup():
    assert clean_text("{html}<p>Hello</p>{html}") == "Hello"
    assert clean_text("see https://jira.x.io/ISS-1 now") == "see now"
    assert clean_text(None) == ""
    assert clean_text("a  b\tc") == "a b c"
    assert clean_text("{code:java}int x = 1;{code} done") == "int x = 1; done"


def test_to_fib_rounding():
    assert to_fib(4) in (3, 5)
    assert to_fib(6) == 5
    assert to_fib(7) == 8
    assert to_fib(20) == 13
    assert to_fib(1) == 1


def test_rebuild_project_stats():
    engine = get_engine()
    n = enrich.rebuild_project_stats(engine)
    medians = enrich.project_median_map(engine)
    with engine.connect() as conn:
        n_proj = conn.execute(sa.text(
            "SELECT COUNT(DISTINCT project) FROM features.features")).scalar_one()
        check = conn.execute(sa.text(
            "SELECT median_sp FROM features.project_stats WHERE project = 'mesos'"
        )).scalar_one()
    assert n == len(medians) == n_proj
    assert all(m > 0 for m in medians.values())
    assert check == medians["mesos"]
