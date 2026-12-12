from __future__ import annotations

import sqlalchemy as sa


def rebuild_project_stats(engine: sa.engine.Engine) -> int:
    with engine.begin() as conn:
        conn.execute(sa.text("TRUNCATE features.project_stats"))
        result = conn.execute(sa.text("""
            INSERT INTO features.project_stats
            SELECT
                project,
                COUNT(*),
                percentile_cont(0.5) WITHIN GROUP (ORDER BY sp_fib),
                AVG(text_words)
            FROM features.features
            GROUP BY project
        """))
        return result.rowcount


def project_median_map(engine: sa.engine.Engine) -> dict[str, float]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.text("SELECT project, median_sp FROM features.project_stats")).all()
    return {p: float(m) for p, m in rows}


if __name__ == "__main__":
    from src.data.db import get_engine

    n = rebuild_project_stats(get_engine())
    print(f"project_stats: {n} проектов")
