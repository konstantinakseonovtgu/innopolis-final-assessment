import os
from sqlalchemy import create_engine

DEFAULT_URL = "postgresql+psycopg2://final-assessment-db:final-assessment-db@postgres:5432/final-assessment-db"


def get_engine(url: str | None = None):
    db_url = url or os.getenv("DATABASE_URL", DEFAULT_URL)
    return create_engine(db_url)
