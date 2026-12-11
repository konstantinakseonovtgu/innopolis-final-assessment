CREATE OR REPLACE FUNCTION cleaned.to_fib(p_sp DOUBLE PRECISION) RETURNS INTEGER
LANGUAGE sql IMMUTABLE AS $$
    SELECT f.sp
    FROM (VALUES (1), (2), (3), (5), (8), (13)) AS f(sp)
    ORDER BY ABS(f.sp - p_sp), f.sp
    LIMIT 1;
$$;

CREATE OR REPLACE FUNCTION cleaned.strip_markup(p_text TEXT) RETURNS TEXT
LANGUAGE sql IMMUTABLE AS $$
    SELECT TRIM(regexp_replace(
               regexp_replace(
                 regexp_replace(
                   regexp_replace(
                     regexp_replace(
                       regexp_replace(COALESCE(p_text, ''), '\{[a-zA-Z][^}]*\}', ' ', 'g'),
                       '<[^>]+>', ' ', 'gn'),
                     '</?[a-zA-Z][a-zA-Z0-9]{0,10}(?=\s|>|$)', ' ', 'g'),
                   'https?://\S*', ' ', 'g'),
                 '&(nbsp|amp|lt|gt|quot);?', ' ', 'g'),
               '\s+', ' ', 'g'));
$$;

CREATE OR REPLACE FUNCTION features.backfill_features() RETURNS INTEGER
LANGUAGE plpgsql AS $$
DECLARE
    n INTEGER;
BEGIN
    TRUNCATE features.features;
    INSERT INTO features.features
    SELECT id, issuekey, project, text, has_description,
           title_len, desc_len, text_words, sp_fib
    FROM cleaned.issues
    WHERE source IN ('choetkiertikul', 'tawos');
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$;
