SELECT sp_fib, COUNT(*) AS n, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM cleaned.issues
GROUP BY sp_fib
ORDER BY sp_fib;

SELECT project, COUNT(*) AS n, MIN(storypoint) AS min_sp, MAX(storypoint) AS max_sp
FROM raw.issues
GROUP BY project
ORDER BY n DESC;

SELECT COUNT(*) FILTER (WHERE storypoint NOT IN (1, 2, 3, 5, 8, 13)) AS non_fib,
       ROUND(100.0 * COUNT(*) FILTER (WHERE storypoint NOT IN (1, 2, 3, 5, 8, 13)) / COUNT(*), 1) AS non_fib_pct
FROM raw.issues;

SELECT has_description, COUNT(*) AS n
FROM cleaned.issues
GROUP BY has_description;

SELECT sp_fib,
       ROUND(AVG(title_len), 1) AS avg_title_len,
       ROUND(AVG(desc_len), 1) AS avg_desc_len,
       ROUND(AVG(text_words), 1) AS avg_words
FROM cleaned.issues
GROUP BY sp_fib
ORDER BY sp_fib;
