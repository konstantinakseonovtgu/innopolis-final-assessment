DROP TABLE IF EXISTS cleaned.issues;
CREATE TABLE cleaned.issues (
    id              INTEGER PRIMARY KEY,
    source          TEXT NOT NULL,
    issuekey        TEXT NOT NULL,
    project         TEXT NOT NULL,
    title_clean     TEXT NOT NULL,
    description_clean TEXT NOT NULL,
    text            TEXT NOT NULL,
    has_description SMALLINT NOT NULL,
    title_len       INTEGER NOT NULL,
    desc_len        INTEGER NOT NULL,
    text_words      INTEGER NOT NULL,
    storypoint      DOUBLE PRECISION NOT NULL,
    sp_fib          INTEGER NOT NULL CHECK (sp_fib IN (1, 2, 3, 5, 8, 13))
);

DROP TABLE IF EXISTS features.features;
CREATE TABLE features.features (
    id              INTEGER PRIMARY KEY,
    issuekey        TEXT NOT NULL,
    project         TEXT NOT NULL,
    text            TEXT NOT NULL,
    has_description SMALLINT NOT NULL,
    title_len       INTEGER NOT NULL,
    desc_len        INTEGER NOT NULL,
    text_words      INTEGER NOT NULL,
    sp_fib          INTEGER NOT NULL
);

DROP TABLE IF EXISTS features.project_stats;
CREATE TABLE features.project_stats (
    project         TEXT PRIMARY KEY,
    n_issues        INTEGER NOT NULL,
    median_sp       DOUBLE PRECISION NOT NULL,
    mean_text_words DOUBLE PRECISION NOT NULL
);

DROP TABLE IF EXISTS features.predictions;
CREATE TABLE features.predictions (
    id          SERIAL PRIMARY KEY,
    issuekey    TEXT,
    predicted_sp INTEGER NOT NULL,
    proba       DOUBLE PRECISION,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
