CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;

DROP TABLE IF EXISTS raw.issues;
CREATE TABLE raw.issues (
    id          SERIAL PRIMARY KEY,
    source      TEXT NOT NULL,
    issuekey    TEXT NOT NULL,
    project     TEXT NOT NULL,
    title       TEXT,
    description TEXT,
    storypoint  DOUBLE PRECISION NOT NULL,
    UNIQUE (source, issuekey)
);
