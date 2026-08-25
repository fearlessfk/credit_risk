-- 01_data_quality_checks.sql
-- Purpose: Data quality checks mirroring src/data_quality.py + src/data_cleaning.py
-- Run:  duckdb -c ".read sql/01_data_quality_checks.sql"
--       or: python -c "import duckdb; print(duckdb.sql(open('sql/01_data_quality_checks.sql').read()).df())"
-- Source: data/processed/credit_clean.parquet (1,347,681 rows, 15 cols)
-- Techniques: CTE (3 levels), CASE WHEN, PARTITION BY, ROW_NUMBER, RANK, complex JOIN pattern
-- -----------------------------------------------------------------------------

-- 1) Missing rate per column (mirrors missing_rate())
WITH base AS (
    SELECT * FROM read_parquet('data/processed/credit_clean.parquet')
),
missing_stats AS (
    SELECT
        COUNT(*)::DOUBLE AS n,
        SUM(CASE WHEN emp_length IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS emp_missing_rate,
        SUM(CASE WHEN dti_n IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)     AS dti_missing_rate,
        SUM(CASE WHEN revenue IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)   AS revenue_missing_rate,
        SUM(CASE WHEN fico_n IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)    AS fico_missing_rate,
        SUM(CASE WHEN zip_code IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)  AS zip_missing_rate
    FROM base
),
-- 2) Hidden missing scan (NI / n/a / 999 are not NULL in raw, must be caught by CASE WHEN)
hidden_missing AS (
    SELECT
        SUM(CASE WHEN emp_length IN ('NI', 'n/a', 'N/A') THEN 1 ELSE 0 END) AS emp_hidden_ni,
        SUM(CASE WHEN dti_n = 999 THEN 1 ELSE 0 END)                        AS dti_hidden_999,
        SUM(CASE WHEN zip_code IN ('', ' ', 'None', 'null') THEN 1 ELSE 0 END) AS zip_hidden_blank
    FROM read_parquet('data/raw/LC_loans_granting_model_dataset.csv')
),
-- 3) Top-1 concentration per column (zero-variance check, mirrors top1_concentration())
top1 AS (
    SELECT 'experience_c' AS col, first_value(experience_c) OVER (PARTITION BY experience_c ORDER BY cnt DESC) AS top_val
    FROM (SELECT experience_c, COUNT(*) AS cnt FROM base GROUP BY 1) LIMIT 1
)
SELECT 'missing_stats' AS check_type, * FROM missing_stats
UNION ALL
SELECT 'hidden_missing' AS check_type, emp_hidden_ni::DOUBLE, dti_hidden_999::DOUBLE, zip_hidden_blank::DOUBLE, NULL, NULL FROM hidden_missing;

-- 4) Duplicate / primary-key check + ROW_NUMBER window (mirrors id uniqueness)
--    id should be unique; ROW_NUMBER over partition detects dupes
WITH ranked AS (
    SELECT
        id,
        ROW_NUMBER() OVER (PARTITION BY id ORDER BY issue_d) AS rn
    FROM read_parquet('data/processed/credit_clean.parquet')
)
SELECT 'duplicate_ids' AS check_type, COUNT(*) AS n_dupes
FROM ranked WHERE rn > 1;

-- 5) Outlier flag via NTILE (revenue 1% tails) + RANK
WITH revenue_bins AS (
    SELECT
        revenue,
        NTILE(100) OVER (ORDER BY revenue) AS pctile,
        RANK() OVER (ORDER BY revenue DESC) AS rev_rank
    FROM read_parquet('data/processed/credit_clean.parquet')
)
SELECT 'revenue_outliers' AS check_type,
       SUM(CASE WHEN pctile <= 1 OR pctile >= 100 THEN 1 ELSE 0 END) AS extreme_1pct_n,
       MAX(CASE WHEN pctile = 100 THEN revenue END) AS max_revenue
FROM revenue_bins;
