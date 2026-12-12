from __future__ import annotations

import pandas as pd
import sqlalchemy as sa


def get_training_frame(engine: sa.engine.Engine) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM features.features", engine).set_index("id")


def get_features(engine: sa.engine.Engine, issue_id: int) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            sa.text("SELECT * FROM features.features WHERE id = :i"),
            {"i": issue_id},
        ).mappings().first()
    return dict(row) if row else None


def get_project_stats(engine: sa.engine.Engine, project: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            sa.text("SELECT * FROM features.project_stats WHERE project = :p"),
            {"p": project},
        ).mappings().first()
    return dict(row) if row else None


def backfill(engine: sa.engine.Engine) -> int:
    with engine.begin() as conn:
        return conn.execute(sa.text("SELECT features.backfill_features()")).scalar_one()
