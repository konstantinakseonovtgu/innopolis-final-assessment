import glob
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.data.db import get_engine

RAW_DIR = Path("data/raw")
EXTERNAL_DIR = RAW_DIR / "external"


def read_main_datasets(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*.csv")):
        dataset = pd.read_csv(path)
        dataset["project"] = path.stem
        frames.append(dataset[["issuekey", "project", "title", "description", "storypoint"]])
    df = pd.concat(frames, ignore_index=True)
    df["source"] = "choetkiertikul"
    return df


def read_external_datasets(external_dir: Path = EXTERNAL_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(external_dir.glob("*_porru.csv")):
        dataset = pd.read_csv(path)
        dataset = dataset[dataset["storypoint"].notna()].copy()
        dataset["project"] = path.stem.replace("_porru", "")
        context = dataset["context"].fillna("")
        dataset["title"] = context.str.slice(0, 120)
        dataset["description"] = context
        frames.append(dataset[["issuekey", "project", "title", "description", "storypoint"]])
    df = pd.concat(frames, ignore_index=True)
    df["source"] = "porru"
    return df


def read_tawos_datasets(tawos_path: Path = RAW_DIR / "tawos" / "tawos_issues.csv") -> pd.DataFrame:
    dataset = pd.read_csv(tawos_path)
    dataset = dataset[["issuekey", "project", "title", "description", "storypoint"]]
    dataset["source"] = "tawos"
    return dataset


def load_raw(engine, raw_dir: Path = RAW_DIR, external_dir: Path = EXTERNAL_DIR) -> int:
    frames = [read_main_datasets(raw_dir),
              read_external_datasets(external_dir)]
    tawos_path = RAW_DIR / "tawos" / "tawos_issues.csv"
    if tawos_path.exists():
        frames.append(read_tawos_datasets(tawos_path))
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["storypoint"]).drop_duplicates(subset=["source", "issuekey"])
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE raw.issues RESTART IDENTITY"))
        df.to_sql("issues", conn, schema="raw", if_exists="append",
                  index=False, chunksize=5_000)
    return len(df)


def build_cleaned(engine) -> int:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE cleaned.issues"))
        result = conn.execute(text("""
            INSERT INTO cleaned.issues
            SELECT
                id,
                source,
                issuekey,
                project,
                cleaned.strip_markup(title),
                cleaned.strip_markup(description),
                TRIM(CONCAT_WS(' ',
                    cleaned.strip_markup(title),
                    cleaned.strip_markup(description))),
                (LENGTH(cleaned.strip_markup(description)) > 0)::int::SMALLINT,
                LENGTH(cleaned.strip_markup(title)),
                LENGTH(cleaned.strip_markup(description)),
                COALESCE(array_length(regexp_split_to_array(
                    TRIM(CONCAT_WS(' ',
                        cleaned.strip_markup(title),
                        cleaned.strip_markup(description))), '\\s+'), 1), 0),
                storypoint,
                cleaned.to_fib(storypoint)
            FROM raw.issues
            WHERE storypoint > 0
              AND LENGTH(TRIM(CONCAT_WS(' ',
                    cleaned.strip_markup(title),
                    cleaned.strip_markup(description)))) > 0
        """))
        return result.rowcount


def build_features(engine) -> int:
    with engine.begin() as conn:
        n = conn.execute(text("SELECT features.backfill_features()")).scalar()
        return n


def build_project_stats(engine) -> int:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE features.project_stats"))
        result = conn.execute(text("""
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


def main():
    engine = get_engine()
    n_raw = load_raw(engine)
    n_cleaned = build_cleaned(engine)
    n_features = build_features(engine)
    n_stats = build_project_stats(engine)
    print(f"RAW:      {n_raw}")
    print(f"CLEANED:  {n_cleaned}")
    print(f"FEATURES: {n_features}")
    print(f"STATS:    {n_stats}")


if __name__ == "__main__":
    main()
