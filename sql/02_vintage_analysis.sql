-- 02_vintage_analysis.sql
-- Purpose: Vintage analysis - default rate by origination time (mirrors src/backtesting.py + notebooks/m2_eda)
-- Run:  duckdb sql/02_vintage_analysis.sql
-- Source: data/processed/credit_clean.parquet
-- Techniques: CTE (3 levels), DATE_TRUNC, GROUP BY, LAG/LEAD, WINDOW AVG/SUM, CASE WHEN, PARTITION BY
-- Business: Vintage answers "did later originations perform worse?" - core for OOT validation narrative
-- -----------------------------------------------------------------------------

WITH base AS (
    SELECT
        DATE_TRUNC('month', issue_d) AS vintage_mth,
        DATE_TRUNC('year',  issue_d) AS vintage_yr,
        Default,
        loan_amnt,
        fico_n,
        -- CASE WHEN for risk tier (mirrors score band logic in src/scorecard.py)
        CASE
            WHEN fico_n < 650 THEN 'low (<650)'
            WHEN fico_n < 700 THEN 'mid (650-700)'
            ELSE 'high (700+)'
        END AS fico_band
    FROM read_parquet('data/processed/credit_clean.parquet')
),
monthly AS (
    SELECT
        vintage_mth,
        COUNT(*)::DOUBLE AS n,
        AVG(Default::DOUBLE) AS bad_rate,
        SUM(loan_amnt)::DOUBLE AS exposure,
        AVG(loan_amnt) AS avg_loan
    FROM base
    GROUP BY 1
),
with_window AS (
    SELECT
        vintage_mth,
        n,
        bad_rate,
        exposure,
        -- LAG: month-over-month change
        LAG(bad_rate, 1) OVER (ORDER BY vintage_mth) AS prev_bad_rate,
        bad_rate - LAG(bad_rate, 1) OVER (ORDER BY vintage_mth) AS mom_change,
        LEAD(bad_rate, 1) OVER (ORDER BY vintage_mth) AS next_bad_rate,
        -- WINDOW: 3-month and 12-month rolling averages
        AVG(bad_rate) OVER (ORDER BY vintage_mth ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS ma3,
        AVG(bad_rate) OVER (ORDER BY vintage_mth ROWS BETWEEN 11 PRECEDING AND CURRENT ROW) AS ma12,
        -- WINDOW cumulative
        SUM(n) OVER (ORDER BY vintage_mth) AS cum_n,
        -- RANK: worst vintage months
        RANK() OVER (ORDER BY bad_rate DESC) AS worst_rank
    FROM monthly
)
SELECT
    vintage_mth,
    n::BIGINT AS n,
    ROUND(bad_rate, 4) AS bad_rate,
    ROUND(mom_change, 4) AS mom_change,
    ROUND(ma3, 4) AS ma3,
    ROUND(ma12, 4) AS ma12,
    worst_rank,
    CASE WHEN bad_rate > ma12 THEN 'above_trend' ELSE 'below_trend' END AS vs_trend
FROM with_window
ORDER BY vintage_mth;

-- Yearly rollup with PARTITION BY fico_band (complex JOIN pattern: monthly JOIN yearly)
-- Uncomment to run:
/*
WITH base AS (
    SELECT DATE_TRUNC('year', issue_d) AS vintage_yr, fico_band, Default
    FROM (SELECT issue_d, Default,
                 CASE WHEN fico_n < 650 THEN 'low' WHEN fico_n < 700 THEN 'mid' ELSE 'high' END AS fico_band
          FROM read_parquet('data/processed/credit_clean.parquet'))
)
SELECT vintage_yr, fico_band, COUNT(*) AS n, ROUND(AVG(Default::DOUBLE),4) AS bad_rate,
       RANK() OVER (PARTITION BY vintage_yr ORDER BY AVG(Default::DOUBLE) DESC) AS band_rank_in_year
FROM base GROUP BY 1,2 ORDER BY 1, band_rank_in_year;
*/
